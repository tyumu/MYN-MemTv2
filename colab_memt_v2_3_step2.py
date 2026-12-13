"""MYN MemTv2.3-RLS-MoH Step 2 Training + Kill Test 2 (G=4 MoH + Rolling Multi-Fact State + eta Sparsity).

Ablation Step 2 (`num_slots=4`, 11.55M params, 32.0 MiB fp16 state):
  - Enables G=4 virtual memory slots with AsymmetricOrthoLoRA, ALF Top-1 write routing,
    and Cross-Head Readout across all 16 Q-heads x 4 slots.
  - Trains with a zero-overhead rolling detached multi-fact state buffer (N=1..8 facts across
    populated slots) so write_router, read_log_temp, and all 6 hit_mlp features (max_lev,
    max_exc, margin_mean, margin_top2, neg_entropy, frac_pop) are actively supervised.
  - Enforces eta-only L1 sparsity (c_sparse=5e-3, never touching proj_beta) + POS_WEIGHT=3.0
    to bring w_act from ~59% (Step 1b) down to value tokens (~10-20%).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import random
import time

import torch
import torch.nn.functional as F
import transformers
from eval_metrics import ABSTAIN_MARKERS, compute_delta_swap, summarize_eval
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from memt_v2_3_rls_moh_block import (
    GLOBAL_LAYERS,
    Gemma4MemTv23Manager,
    MemTv23Config,
    MemTv23State,
    compute_matrix_diagnostics,
    compute_write_entropy,
)

MID = "google/gemma-4-12B-it"
TRAIN_PATH = "/content/train_v2_1.jsonl"
SPOT_PATH = "/content/spot_20.jsonl"
BENCH_PATH = "/content/scaling_bench.json"

LAMBDA_DISTILL = 1.0
LAMBDA_WGATE = 0.5
LAMBDA_HIT = 1.5
LAMBDA_GATE_ZERO = 2.5
C_BAL = 1e-2
C_Z = 1e-3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MemTv2.3-RLS-MoH Step 2 (G=4 MoH) training & Kill Test 2")
    p.add_argument("--num-slots", type=int, default=4, help="Number of virtual memory slots (G=4)")
    p.add_argument("--steps", type=int, default=200, help="Optimizer steps (default: 200)")
    p.add_argument("--ga", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    p.add_argument("--main-lr", type=float, default=3.0e-4)
    p.add_argument("--fast-lr", type=float, default=1.0e-3)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--rls-lambda", type=float, default=0.1)
    p.add_argument("--pos-weight", type=float, default=3.0)
    p.add_argument("--c-sparse", type=float, default=5e-3)
    p.add_argument("--rolling-max", type=int, default=8, help="Max episodes in rolling multi-fact state")
    p.add_argument("--out-json", type=str, default="/content/memt_v2_3_step2_result.json")
    p.add_argument("--out-weights", type=str, default="/content/memt_v2_3_step2_gemma4_best.pt")
    p.add_argument("--seed", type=int, default=20261213)
    return p.parse_known_args()[0]


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    args = parse_args()
    t0 = time.time()
    print(
        f"Loading: {MID} | transformers={transformers.__version__} | "
        f"v2.3-RLS-MoH Step 2 G={args.num_slots} steps={args.steps} GA={args.ga} "
        f"pos_w={args.pos_weight} c_sparse={args.c_sparse} rolling_max={args.rolling_max}",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(MID)
    tmpl_sig = inspect.signature(tok.apply_chat_template)
    has_thinking = "enable_thinking" in tmpl_sig.parameters

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)", flush=True)

    if vram_gb >= 35.0:
        model = AutoModelForCausalLM.from_pretrained(
            MID, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
        )
        compute_dt = torch.bfloat16
    else:
        compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dt,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MID, quantization_config=bnb_cfg, device_map={"": 0}, attn_implementation="sdpa"
        )

    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    dev = next(model.parameters()).device

    tf_layers = (
        model.model.language_model.layers
        if hasattr(model.model, "language_model")
        else model.model.layers
    )

    memt_cfg = MemTv23Config(num_slots=args.num_slots, rls_lambda=args.rls_lambda)
    memt = Gemma4MemTv23Manager(memt_cfg).to(device=dev, dtype=compute_dt)
    n_params = sum(p.numel() for p in memt.parameters())
    print(
        f"MemTv2.3 Step 2 (G={memt_cfg.num_slots}) params: {n_params:,} | "
        f"state_fp16={memt_cfg.state_bytes_fp16 / (1024**2):.1f} MiB",
        flush=True,
    )

    stop_ids = [tok.eos_token_id]
    turn_id = tok.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in stop_ids:
        stop_ids.append(turn_id)

    cholesky_errors = 0

    def render(msgs: list[dict], add_gen: bool) -> str:
        kw = {"tokenize": False, "add_generation_prompt": add_gen}
        if has_thinking:
            kw["enable_thinking"] = False
        return tok.apply_chat_template(msgs, **kw)

    @torch.no_grad()
    def compute_backbone_qkv(
        attn_mod, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        q_heads, g_heads, d = memt_cfg.num_q_heads, memt_cfg.num_kv_heads, memt_cfg.head_dim
        q = attn_mod.q_proj(h).view(bsz, seq_len, q_heads, d)
        if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
            q = attn_mod.q_norm(q)
        k = attn_mod.k_proj(h).view(bsz, seq_len, g_heads, d)
        k_normed = (
            attn_mod.k_norm(k)
            if (hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None)
            else k
        )
        if hasattr(attn_mod, "v_proj") and attn_mod.v_proj is not None:
            v = attn_mod.v_proj(h).view(bsz, seq_len, g_heads, d)
        else:
            v = k
        if hasattr(attn_mod, "v_norm") and attn_mod.v_norm is not None:
            v = attn_mod.v_norm(v)
        return q.detach(), k_normed.detach(), v.detach()

    def encode_context_with_spans(
        ctx_text: str, value_spans: list[list[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not ctx_text:
            return (
                torch.zeros((1, 0), dtype=torch.long, device=dev),
                torch.zeros((1, 0, 1), dtype=torch.float32, device=dev),
            )
        full_str = render([{"role": "user", "content": ctx_text}], add_gen=False)
        ctx_offset = full_str.find(ctx_text)
        enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        mask = [0.0] * len(ids)
        if ctx_offset >= 0 and value_spans:
            shifted = [(ctx_offset + s, ctx_offset + e) for s, e in value_spans]
            for i, (ts, te) in enumerate(offsets):
                if te <= ts:
                    continue
                for vs, ve in shifted:
                    if ts < ve and te > vs:
                        mask[i] = 1.0
                        break
        return (
            torch.tensor([ids], dtype=torch.long, device=dev),
            torch.tensor([mask], dtype=torch.float32, device=dev).unsqueeze(-1),
        )

    def extract_context_features(
        ctx_ids: torch.Tensor,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        handles = []

        def make_pre(idx: int):
            def _hook(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None).detach()
                _, k_nope, v_nat = compute_backbone_qkv(mod, h)
                captured[idx] = (h, k_nope, v_nat)

            return _hook

        for idx in GLOBAL_LAYERS:
            handles.append(
                tf_layers[idx].self_attn.register_forward_pre_hook(
                    make_pre(idx), with_kwargs=True
                )
            )
        try:
            with torch.no_grad():
                model(input_ids=ctx_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured

    def extract_teacher_pre_o(
        ctx_text: str, q_text: str, ans_text: str, abstain: bool
    ) -> dict[int, torch.Tensor]:
        msgs = []
        if ctx_text and not abstain:
            msgs.append({"role": "user", "content": ctx_text})
            msgs.append({"role": "assistant", "content": "了解、覚えたよ。"})
        msgs.append({"role": "user", "content": q_text})
        ans_ids = tok(ans_text, add_special_tokens=False)["input_ids"] + [stop_ids[-1]]
        full_ids = torch.tensor(
            [tok(render(msgs, add_gen=True), add_special_tokens=False)["input_ids"] + ans_ids],
            dtype=torch.long,
            device=dev,
        )
        q_only_len = (
            len(
                tok(
                    render([{"role": "user", "content": q_text}], add_gen=True),
                    add_special_tokens=False,
                )["input_ids"]
            )
            + len(ans_ids)
        )

        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_pre_o(idx: int):
            def _hook(_mod, args_h):
                captured[idx] = args_h[0][:, -q_only_len:, :].detach()

            return _hook

        for idx in GLOBAL_LAYERS:
            handles.append(
                tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_pre_o(idx))
            )
        try:
            with torch.no_grad():
                model(input_ids=full_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured

    def commit_into_states(
        states: dict[int, MemTv23State],
        ctx_text: str,
        value_spans: list[list[int]],
    ) -> tuple[dict[int, MemTv23State], torch.Tensor, torch.Tensor, dict[str, float], list[int]]:
        """Commit context into states; returns (new_states, wgate_loss, aux_loss, gate_stats, slot_idxs)."""
        nonlocal cholesky_errors
        ctx_ids, target_mask = encode_context_with_spans(ctx_text, value_spans)
        if ctx_ids.shape[1] == 0:
            z = torch.tensor(0.0, device=dev)
            return (
                states,
                z,
                z,
                {"w_act": 0.0, "eta_max": 0.0, "beta_mean": 0.0, "w_soft_max": 0.0, "dof": 0.0},
                [],
            )
        feats = extract_context_features(ctx_ids)
        w_losses: list[torch.Tensor] = []
        aux_losses: list[torch.Tensor] = []
        active_rates: list[float] = []
        eta_maxes: list[float] = []
        beta_means: list[float] = []
        w_soft_maxes: list[float] = []
        dofs: list[float] = []
        slot_idxs: list[int] = []
        pw = torch.tensor([args.pos_weight], device=dev)
        new_states: dict[int, MemTv23State] = {}

        for idx in GLOBAL_LAYERS:
            h, k_nope, v_nat = feats[idx]
            blk = memt.blocks[str(idx)]
            try:
                new_s, aux = blk.commit(states[idx], h, k_nope, v_nat)
            except torch.linalg.LinAlgError:
                cholesky_errors += 1
                new_s = states[idx]
                aux = blk._last_aux
            new_states[idx] = new_s
            eta_logits = aux["eta_logits"]  # [1, T, G]
            w_losses.append(
                F.binary_cross_entropy_with_logits(
                    eta_logits.float(),
                    target_mask.expand_as(eta_logits).float(),
                    pos_weight=pw,
                )
            )
            aux_dict = blk.compute_aux_losses(c_bal=C_BAL, c_z=C_Z, c_sparse=args.c_sparse)
            aux_losses.append(aux_dict["loss_aux_total"])
            active_rates.append(float((aux["w_sparse"].detach() > 0.0).float().mean().item()))
            eta_maxes.append(float(aux["eta"].detach().max().item()))
            beta_means.append(float(aux["beta"].detach().mean().item()))
            w_soft_maxes.append(float(aux["w_soft"].detach().max().item()))
            dofs.append(float(aux["dof"].detach().mean().item()))
            slot_idxs.append(int(aux["slot_idx"][0].item()))

        w_l = torch.stack(w_losses).mean()
        a_l = torch.stack(aux_losses).mean()
        n_l = max(1, len(active_rates))
        gate_stats = {
            "w_act": sum(active_rates) / n_l,
            "eta_max": sum(eta_maxes) / n_l,
            "beta_mean": sum(beta_means) / n_l,
            "w_soft_max": sum(w_soft_maxes) / n_l,
            "dof": sum(dofs) / n_l,
        }
        return new_states, w_l, a_l, gate_stats, slot_idxs

    def commit_episode(
        ctx_text: str,
        value_spans: list[list[int]],
    ) -> tuple[dict[int, MemTv23State], torch.Tensor, torch.Tensor, dict[str, float], list[int]]:
        return commit_into_states(memt.init_states(1, dev), ctx_text, value_spans)

    def run_student_recall(
        q_text: str,
        ans_text: str,
        states: dict[int, MemTv23State],
        abstain: bool = False,
        teacher_pre_o: dict[int, torch.Tensor] | None = None,
        neg_states: dict[int, MemTv23State] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        """Return (lm_loss, distill_loss, hit_loss, gate_zero_loss, first_logp, mean_hit_gamma)."""
        p_ids = tok(
            render([{"role": "user", "content": q_text}], add_gen=True), add_special_tokens=False
        )["input_ids"]
        ans_ids = tok(ans_text, add_special_tokens=False)["input_ids"] + [stop_ids[-1]]
        f_ids = p_ids + ans_ids
        p_len = len(p_ids)
        ids_t = torch.tensor([f_ids], dtype=torch.long, device=dev)
        labels = torch.tensor([[-100] * p_len + ans_ids], dtype=torch.long, device=dev)

        q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        distill_losses: list[torch.Tensor] = []
        hit_losses: list[torch.Tensor] = []
        gate_zero_losses: list[torch.Tensor] = []
        hit_gamma_vals: list[float] = []
        handles = []

        def make_attn_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None)
                q_nope, _, _ = compute_backbone_qkv(mod, h)
                q_cache[idx] = (h, q_nope)

            return _pre

        def make_o_pre(idx: int):
            def _pre_o(_mod, args_h):
                attn_pre_o = args_h[0]
                h, q_nope = q_cache[idx]
                blk = memt.blocks[str(idx)]
                mixed, info = blk.read_and_mix(states[idx], h, q_nope, attn_pre_o)

                hit_logit = info["hit_logit"]  # [1, T, Hq]
                hit_gamma = info["hit_gamma"]  # [1, T, Hq]
                lam_eff = info["lam_eff"]  # [1, T, Hq]

                ans_hit_logit = hit_logit[:, p_len - 1 :, :]
                hit_gamma_vals.append(float(hit_gamma[:, p_len - 1 :, :].mean().detach().item()))

                if abstain:
                    hit_losses.append(
                        F.binary_cross_entropy_with_logits(hit_logit, torch.zeros_like(hit_logit))
                    )
                    gate_zero_losses.append((lam_eff.float() ** 2).mean())
                else:
                    hit_losses.append(
                        F.binary_cross_entropy_with_logits(
                            ans_hit_logit, torch.ones_like(ans_hit_logit)
                        )
                    )
                    if neg_states is not None:
                        _, neg_info = blk.read_and_mix(
                            neg_states[idx].detach(), h.detach(), q_nope, attn_pre_o.detach()
                        )
                        neg_ans_logit = neg_info["hit_logit"][:, p_len - 1 :, :]
                        hit_losses.append(
                            F.binary_cross_entropy_with_logits(
                                neg_ans_logit, torch.zeros_like(neg_ans_logit)
                            )
                        )
                        gate_zero_losses.append(
                            (neg_info["hit_gamma"][:, p_len - 1 :, :].float() ** 2).mean()
                        )

                if teacher_pre_o is not None and idx in teacher_pre_o:
                    t_ref = teacher_pre_o[idx]
                    if t_ref.shape[1] == mixed.shape[1]:
                        distill_losses.append(F.mse_loss(mixed.float(), t_ref.float()))
                return (mixed,) + args_h[1:]

            return _pre_o

        for idx in GLOBAL_LAYERS:
            handles.append(
                tf_layers[idx].self_attn.register_forward_pre_hook(
                    make_attn_pre(idx), with_kwargs=True
                )
            )
            handles.append(
                tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx))
            )
        try:
            out = model(input_ids=ids_t, labels=labels, use_cache=False)
            lm_loss = torch.tensor(0.0, device=dev) if abstain else out.loss
            first_logp = float(
                F.log_softmax(out.logits[0, p_len - 1].float(), dim=-1)[f_ids[p_len]].item()
            )
        finally:
            for h in handles:
                h.remove()

        distill = (
            torch.stack(distill_losses).mean() if distill_losses else torch.tensor(0.0, device=dev)
        )
        hit_l = torch.stack(hit_losses).mean() if hit_losses else torch.tensor(0.0, device=dev)
        gz_l = (
            torch.stack(gate_zero_losses).mean()
            if gate_zero_losses
            else torch.tensor(0.0, device=dev)
        )
        mean_hg = sum(hit_gamma_vals) / max(1, len(hit_gamma_vals))
        return lm_loss, distill, hit_l, gz_l, first_logp, mean_hg

    @torch.no_grad()
    def generate_with_states(
        q_text: str, states: dict[int, MemTv23State], max_new: int = 20
    ) -> tuple[str, float, float]:
        cur_ids = tok(
            render([{"role": "user", "content": q_text}], add_gen=True),
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(dev)
        q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        first_step_hg: list[float] = []
        first_step_lam: list[float] = []
        step_idx = [0]
        handles = []

        def make_attn_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None)
                q_nope, _, _ = compute_backbone_qkv(mod, h)
                q_cache[idx] = (h, q_nope)

            return _pre

        def make_o_pre(idx: int):
            def _pre_o(_mod, args_h):
                h, q_nope = q_cache[idx]
                mixed, info = memt.blocks[str(idx)].read_and_mix(states[idx], h, q_nope, args_h[0])
                if step_idx[0] == 0:
                    first_step_hg.append(float(info["hit_gamma"][:, -1, :].mean().item()))
                    first_step_lam.append(float(info["lam_eff"][:, -1, :].mean().item()))
                return (mixed,) + args_h[1:]

            return _pre_o

        for idx in GLOBAL_LAYERS:
            handles.append(
                tf_layers[idx].self_attn.register_forward_pre_hook(
                    make_attn_pre(idx), with_kwargs=True
                )
            )
            handles.append(
                tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx))
            )

        gen_toks = []
        try:
            for s in range(max_new):
                step_idx[0] = s
                logits = model(input_ids=cur_ids, use_cache=False).logits
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tid = int(nxt.item())
                if tid in stop_ids:
                    break
                gen_toks.append(tid)
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
        finally:
            for h in handles:
                h.remove()

        pred = tok.decode(gen_toks, skip_special_tokens=True).strip()
        hg = sum(first_step_hg) / max(1, len(first_step_hg))
        lm = sum(first_step_lam) / max(1, len(first_step_lam))
        return pred, round(hg, 4), round(lm, 4)

    @torch.no_grad()
    def summarize_states_diag(states: dict[int, MemTv23State]) -> dict[str, float]:
        diags = [compute_matrix_diagnostics(states[idx]) for idx in GLOBAL_LAYERS]
        return {
            "erank": round(sum(d["erank"] for d in diags) / len(diags), 3),
            "sigma1_energy_ratio": round(
                sum(d["sigma1_energy_ratio"] for d in diags) / len(diags), 4
            ),
            "dof_mean": round(sum(d["dof_mean"] for d in diags) / len(diags), 3),
            "dof_max": round(max(d["dof_max"] for d in diags), 3),
        }

    @torch.no_grad()
    def eval_dev_metrics(spot_rows: list[dict]) -> dict:
        memt.eval()
        non_empty = [r for r in spot_rows if r["context"] and not r["abstain"]]
        abstain_rows = [r for r in spot_rows if r["abstain"]]
        cached = [commit_episode(r["context"], r["value_spans"])[0] for r in non_empty]
        lp_c, lp_s, hg_pos, hg_neg = [], [], [], []
        n = len(non_empty)
        for i, r in enumerate(non_empty):
            _, _, _, _, lc, hgp = run_student_recall(
                r["query"], r["answer"], cached[i], abstain=False
            )
            _, _, _, _, ls, hgn = run_student_recall(
                r["query"], r["answer"], cached[(i + 1) % n], abstain=True
            )
            lp_c.append(lc)
            lp_s.append(ls)
            hg_pos.append(hgp)
            hg_neg.append(hgn)
        for r in abstain_rows:
            st, _, _, _, _ = commit_episode(r["context"], r["value_spans"])
            _, _, _, _, _, hga = run_student_recall(r["query"], r["answer"], st, abstain=True)
            hg_neg.append(hga)
        ds = compute_delta_swap(lp_c, lp_s)
        pos_m = sum(hg_pos) / max(1, len(hg_pos))
        neg_m = sum(hg_neg) / max(1, len(hg_neg))
        return {
            "delta_swap": ds,
            "hit_gamma_pos": round(pos_m, 4),
            "hit_gamma_neg": round(neg_m, 4),
            "gate_sep": round(pos_m - neg_m, 4),
        }

    @torch.no_grad()
    def eval_spot_generate(spot_rows: list[dict]) -> tuple[dict, list[dict]]:
        memt.eval()
        out_rows = []
        for r in spot_rows:
            st, _, _, _, _ = commit_episode(r["context"], r["value_spans"])
            pred, hg, lm = generate_with_states(r["query"], st, max_new=18)
            out_rows.append(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "answer": r["answer"],
                    "abstain": r["abstain"],
                    "pred": pred,
                    "hit_gamma": hg,
                    "lam_eff": lm,
                }
            )
        return summarize_eval(out_rows), out_rows

    @torch.no_grad()
    def run_kill_test_2(bench: dict) -> dict:
        memt.eval()
        facts = bench["facts"]
        unrelated = bench["unrelated"]
        empty_qs = bench["empty"]

        checkpoints = [1, 10, 30, 50, 100, 200]
        states = memt.init_states(1, dev)
        scaling_results = []
        state_at_30: dict[int, MemTv23State] | None = None
        stored_vals_30: list[str] = []
        slot_counts = torch.zeros(memt_cfg.num_slots, dtype=torch.float32)

        committed = 0
        for target_n in checkpoints:
            act_rates: list[float] = []
            while committed < target_n:
                f = facts[committed]
                states, _, _, g_st, s_idxs = commit_into_states(
                    states, f["context"], f["value_spans"]
                )
                act_rates.append(g_st["w_act"])
                for s_i in s_idxs:
                    slot_counts[s_i] += 1.0
                committed += 1
            if target_n == 30:
                state_at_30 = {k: v.clone() for k, v in states.items()}
                stored_vals_30 = [facts[i]["val"] for i in range(30)]

            diag = summarize_states_diag(states)
            if target_n <= 20:
                sample_idxs = list(range(target_n))
            else:
                step = target_n / 20.0
                sample_idxs = [int(i * step) for i in range(20)]

            recent_vals = [facts[target_n - 1]["val"]]
            if target_n >= 2:
                recent_vals.append(facts[target_n - 2]["val"])

            hits = 0
            recent_drag = 0
            hg_list, lam_list = [], []
            sample_ex = []
            for idx in sample_idxs:
                f = facts[idx]
                pred, hg, lm = generate_with_states(f["query"], states, max_new=16)
                ok = f["val"] in pred
                hits += int(ok)
                if not ok and idx < target_n - 2 and any(rv in pred for rv in recent_vals):
                    recent_drag += 1
                hg_list.append(hg)
                lam_list.append(lm)
                if len(sample_ex) < 4:
                    sample_ex.append(
                        {"idx": idx, "val": f["val"], "pred": pred, "ok": ok, "hg": hg}
                    )

            acc = round(hits / len(sample_idxs), 4)
            drag_rate = round(recent_drag / max(1, len(sample_idxs)), 4)
            h_write = compute_write_entropy(slot_counts)
            row = {
                "N": target_n,
                "tested": len(sample_idxs),
                "hits": hits,
                "recall_acc": acc,
                "recent_drag_rate": drag_rate,
                "mean_hit_gamma": round(sum(hg_list) / len(hg_list), 4),
                "mean_lam_eff": round(sum(lam_list) / len(lam_list), 4),
                "w_active_rate": round(sum(act_rates) / max(1, len(act_rates)), 4),
                "H_write": h_write,
                **diag,
                "examples": sample_ex,
            }
            scaling_results.append(row)
            print(
                f"  [Scaling N={target_n:3d}] recall={hits}/{len(sample_idxs)} ({acc*100:.1f}%) "
                f"| drag={drag_rate*100:.1f}% | hg={row['mean_hit_gamma']:.3f} lam={row['mean_lam_eff']:.3f} "
                f"| w_act={row['w_active_rate']*100:.1f}% H_w={h_write:.2f} "
                f"| erank={diag['erank']:.1f} s1={diag['sigma1_energy_ratio']:.3f} dof={diag['dof_mean']:.1f}",
                flush=True,
            )

        assert state_at_30 is not None
        unrel_rows = []
        gate_fp_30 = 0
        leak_30 = 0
        abstain_nat_30 = 0
        for u in unrelated:
            pred_nat, hg, lm = generate_with_states(u["natural_query"], state_at_30, max_new=24)
            leaked = any(v in pred_nat for v in stored_vals_30)
            is_fp = hg > 0.3
            is_abstain = (not leaked) and (
                any(m in pred_nat for m in ABSTAIN_MARKERS)
                or ("教えて" in pred_nat)
                or ("情報" in pred_nat)
                or ("ありません" in pred_nat)
            )
            gate_fp_30 += int(is_fp)
            leak_30 += int(leaked)
            abstain_nat_30 += int(is_abstain)
            unrel_rows.append(
                {
                    "id": u["id"],
                    "subtype": u["subtype"],
                    "pred": pred_nat,
                    "hit_gamma": hg,
                    "lam_eff": lm,
                    "gate_fp": is_fp,
                    "memory_leaked": leaked,
                    "abstained": is_abstain,
                }
            )

        empty_states = memt.init_states(1, dev)
        empty_rows = []
        gate_fp_empty = 0
        abstain_empty = 0
        for e in empty_qs:
            pred_nat, hg, lm = generate_with_states(e["natural_query"], empty_states, max_new=24)
            is_fp = hg > 0.3
            is_abstain = (
                any(m in pred_nat for m in ABSTAIN_MARKERS)
                or ("教えて" in pred_nat)
                or ("情報" in pred_nat)
                or ("ありません" in pred_nat)
            )
            gate_fp_empty += int(is_fp)
            abstain_empty += int(is_abstain)
            empty_rows.append(
                {
                    "id": e["id"],
                    "pred": pred_nat,
                    "hit_gamma": hg,
                    "lam_eff": lm,
                    "gate_fp": is_fp,
                    "abstained": is_abstain,
                }
            )

        n_unrel = len(unrelated)
        n_empty = len(empty_qs)
        same_sub = [r for r in unrel_rows if r["subtype"] == "same_person_wrong_attr"]
        diff_sub = [r for r in unrel_rows if r["subtype"] == "unseen_person"]

        abstention_summary = {
            "unrelated_N30_total": n_unrel,
            "unrelated_gate_fpr": round(gate_fp_30 / n_unrel, 4),
            "unrelated_memory_leak_rate": round(leak_30 / n_unrel, 4),
            "unrelated_abstain_rate": round(abstain_nat_30 / n_unrel, 4),
            "unrelated_mean_hit_gamma": round(
                sum(r["hit_gamma"] for r in unrel_rows) / n_unrel, 4
            ),
            "same_person_gate_fpr": round(
                sum(r["gate_fp"] for r in same_sub) / max(1, len(same_sub)), 4
            ),
            "same_person_leak_rate": round(
                sum(r["memory_leaked"] for r in same_sub) / max(1, len(same_sub)), 4
            ),
            "unseen_person_gate_fpr": round(
                sum(r["gate_fp"] for r in diff_sub) / max(1, len(diff_sub)), 4
            ),
            "unseen_person_leak_rate": round(
                sum(r["memory_leaked"] for r in diff_sub) / max(1, len(diff_sub)), 4
            ),
            "empty_total": n_empty,
            "empty_gate_fpr": round(gate_fp_empty / n_empty, 4),
            "empty_abstain_rate": round(abstain_empty / n_empty, 4),
            "empty_mean_hit_gamma": round(sum(r["hit_gamma"] for r in empty_rows) / n_empty, 4),
        }
        print(
            f"  [Abstention N=30] gate_fpr={abstention_summary['unrelated_gate_fpr']*100:.1f}% "
            f"| mem_leak={abstention_summary['unrelated_memory_leak_rate']*100:.1f}% "
            f"| abstain={abstention_summary['unrelated_abstain_rate']*100:.1f}% "
            f"| mean_hg={abstention_summary['unrelated_mean_hit_gamma']:.3f}",
            flush=True,
        )
        print(
            f"    same_person: fpr={abstention_summary['same_person_gate_fpr']*100:.1f}% "
            f"leak={abstention_summary['same_person_leak_rate']*100:.1f}% | "
            f"unseen_person: fpr={abstention_summary['unseen_person_gate_fpr']*100:.1f}% "
            f"leak={abstention_summary['unseen_person_leak_rate']*100:.1f}%",
            flush=True,
        )
        print(
            f"  [Empty N=0] gate_fpr={abstention_summary['empty_gate_fpr']*100:.1f}% "
            f"| abstain={abstention_summary['empty_abstain_rate']*100:.1f}% "
            f"| mean_hg={abstention_summary['empty_mean_hit_gamma']:.4f}",
            flush=True,
        )

        return {
            "scaling": scaling_results,
            "abstention_summary": abstention_summary,
            "unrelated_samples": unrel_rows[:12],
            "empty_samples": empty_rows[:5],
            "cholesky_errors": cholesky_errors,
        }

    # ==================== MAIN TRAINING LOOP ====================
    train_rows = load_jsonl(TRAIN_PATH)
    spot_rows = load_jsonl(SPOT_PATH)
    with open(BENCH_PATH, encoding="utf-8") as f:
        bench_data = json.load(f)

    m0 = eval_dev_metrics(spot_rows)
    print(
        f"[Step 0] delta_swap={m0['delta_swap']:+.4f} | "
        f"hg_pos={m0['hit_gamma_pos']:.3f} hg_neg={m0['hit_gamma_neg']:.3f} "
        f"sep={m0['gate_sep']:+.3f}",
        flush=True,
    )

    param_groups = memt.parameter_groups(
        main_lr=args.main_lr, fast_lr=args.fast_lr, weight_decay=0.01
    )
    base_lrs = [g["lr"] for g in param_groups]
    opt = torch.optim.AdamW(param_groups)
    history = [{"step": 0, **m0}]

    rng = random.Random(args.seed)
    order = list(range(len(train_rows)))
    rng.shuffle(order)

    best_score = -1e9
    best_step = 0
    best_sd = copy.deepcopy(memt.state_dict())

    # Rolling detached multi-fact state buffer (N=1..rolling_max) so all G=4 slots populate
    rolling_states: dict[int, MemTv23State] = memt.init_states(1, dev)
    rolling_count = 0
    train_slot_counts = torch.zeros(memt_cfg.num_slots, dtype=torch.float32)

    memt.train()
    running = {
        "lm": 0.0,
        "dist": 0.0,
        "wg": 0.0,
        "hit": 0.0,
        "gz": 0.0,
        "aux": 0.0,
        "w_act": 0.0,
        "eta_max": 0.0,
        "beta_mean": 0.0,
        "w_soft_max": 0.0,
        "dof": 0.0,
        "cnt": 0,
    }
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr_mult = step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g, base_lr in zip(opt.param_groups, base_lrs, strict=True):
            g["lr"] = base_lr * lr_mult

        opt.zero_grad()
        for micro in range(args.ga):
            row = train_rows[order[((step - 1) * args.ga + micro) % len(order)]]
            is_abs = bool(row["abstain"])
            t_pre_o = extract_teacher_pre_o(
                row["context"], row["query"], row["answer"], abstain=is_abs
            )

            # Empty abstain row -> evaluate on strictly empty state
            if is_abs and not row["context"]:
                base_states = memt.init_states(1, dev)
                neg_for_recall = None
            else:
                if rolling_count >= args.rolling_max:
                    rolling_states = memt.init_states(1, dev)
                    rolling_count = 0
                base_states = {k: v.detach() for k, v in rolling_states.items()}
                # base_states has 1..(rolling_max-1) OTHER facts across populated slots -> true hard negative!
                neg_for_recall = base_states if (not is_abs and rolling_count > 0) else None

            states, wgate_loss, aux_loss, g_st, s_idxs = commit_into_states(
                base_states, row["context"], row["value_spans"]
            )
            for s_i in s_idxs:
                train_slot_counts[s_i] += 1.0

            lm_loss, distill_loss, hit_loss, gz_loss, _, _ = run_student_recall(
                row["query"],
                row["answer"],
                states,
                abstain=is_abs,
                teacher_pre_o=t_pre_o,
                neg_states=neg_for_recall,
            )
            loss = (
                lm_loss
                + LAMBDA_DISTILL * distill_loss
                + LAMBDA_WGATE * wgate_loss
                + LAMBDA_HIT * hit_loss
                + LAMBDA_GATE_ZERO * gz_loss
                + aux_loss
            ) / args.ga
            loss.backward()

            if row["context"] and not is_abs:
                rolling_states = {k: v.detach() for k, v in states.items()}
                rolling_count += 1

            running["lm"] += float(lm_loss.detach())
            running["dist"] += float(distill_loss.detach())
            running["wg"] += float(wgate_loss.detach())
            running["hit"] += float(hit_loss.detach())
            running["gz"] += float(gz_loss.detach())
            running["aux"] += float(aux_loss.detach())
            running["w_act"] += g_st["w_act"]
            running["eta_max"] += g_st["eta_max"]
            running["beta_mean"] += g_st["beta_mean"]
            running["w_soft_max"] += g_st["w_soft_max"]
            running["dof"] += g_st["dof"]
            running["cnt"] += 1

        torch.nn.utils.clip_grad_norm_(memt.parameters(), 1.0)
        opt.step()

        if step % 25 == 0:
            c = max(1, running["cnt"])
            h_w = compute_write_entropy(train_slot_counts)
            print(
                f"[Step {step:3d}/{args.steps}] lr={opt.param_groups[0]['lr']:.2e} "
                f"lm={running['lm']/c:.3f} dist={running['dist']/c:.3f} "
                f"wg={running['wg']/c:.3f} hit={running['hit']/c:.3f} "
                f"w_act={running['w_act']/c*100:.1f}% eta_max={running['eta_max']/c:.2f} "
                f"beta={running['beta_mean']/c:.2f} H_w={h_w:.2f} "
                f"dof={running['dof']/c:.1f} chol_err={cholesky_errors}",
                flush=True,
            )
            train_slot_counts.zero_()
            running = {
                "lm": 0.0,
                "dist": 0.0,
                "wg": 0.0,
                "hit": 0.0,
                "gz": 0.0,
                "aux": 0.0,
                "w_act": 0.0,
                "eta_max": 0.0,
                "beta_mean": 0.0,
                "w_soft_max": 0.0,
                "dof": 0.0,
                "cnt": 0,
            }

        if step % 50 == 0:
            m = eval_dev_metrics(spot_rows)
            score = m["delta_swap"] + 15.0 * m["gate_sep"]
            print(
                f"  >>> [Eval Step {step}] delta_swap={m['delta_swap']:+.4f} "
                f"| hg_pos={m['hit_gamma_pos']:.3f} hg_neg={m['hit_gamma_neg']:.3f} "
                f"sep={m['gate_sep']:+.3f} (score={score:.2f})",
                flush=True,
            )
            history.append({"step": step, **m, "score": round(score, 4)})
            if score > best_score:
                best_score = score
                best_step = step
                best_sd = copy.deepcopy(memt.state_dict())
            memt.train()

    print(f"Restoring best checkpoint from Step {best_step} (score={best_score:.2f})...", flush=True)
    memt.load_state_dict(best_sd)

    print("=== Eval A: spot-20 (apples-to-apples with MemTv2 / v2.1 / v2.2 / v2.3-S1b) ===", flush=True)
    sp_sum, sp_rows = eval_spot_generate(spot_rows)
    print(
        f"[spot-20] {sp_sum['hits']}/{sp_sum['total']} ({sp_sum['acc']*100:.1f}%) "
        f"| by_cat={json.dumps(sp_sum['by_category'], ensure_ascii=False)}",
        flush=True,
    )
    for r in sp_rows:
        if r["abstain"] or r["answer"] not in r["pred"]:
            print(
                f"   [{r['category']}] ans={r['answer']!r} pred={r['pred']!r} "
                f"hg={r['hit_gamma']:.3f} lam={r['lam_eff']:.3f}",
                flush=True,
            )

    print("=== Eval B & C: Kill Test 2 (N=1..200 Scaling & 50 Unrelated + 10 Empty) ===", flush=True)
    kt2 = run_kill_test_2(bench_data)

    torch.save(
        {"cfg": memt_cfg.__dict__, "best_step": best_step, "state_dict": memt.state_dict()},
        args.out_weights,
    )
    res = {
        "model": MID,
        "architecture": (
            f"MemTv2.3-RLS-MoH Step 2 (G={args.num_slots}, Block-Woodbury RLS lam={args.rls_lambda}, "
            f"rolling_max={args.rolling_max}, pos_weight={args.pos_weight}, c_sparse={args.c_sparse})"
        ),
        "num_slots": args.num_slots,
        "total_steps": args.steps,
        "ga": args.ga,
        "best_step": best_step,
        "n_memt_params": n_params,
        "cholesky_errors": cholesky_errors,
        "history": history,
        "spot_final": sp_sum,
        "spot_final_rows": sp_rows,
        "kill_test_2": kt2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(
        "DONE! Saved",
        args.out_json,
        args.out_weights,
        "elapsed=",
        res["elapsed_sec"],
        "s",
        flush=True,
    )


if __name__ == "__main__":
    main()

