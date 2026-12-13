"""MYN MemTv2.2 Final-Shot Training + Kill Test 2 (Pure Delta-Rule + Key Orthogonalization).

Tests whether eliminating passive `alpha` decay (`alpha=1.0`) and adding explicit
key-orthogonalization (`L_ortho` via FIFO key bank + in-episode spans) and query-key
separation (`L_qk_sep`) rescues N=10..200 capacity and hit_gamma abstention.
"""

import copy
import inspect
import json
import math
import random
import time
from collections import deque

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval_metrics import ABSTAIN_MARKERS, compute_delta_swap, summarize_eval
from memt_v2_2_block import GLOBAL_LAYERS, Gemma4MemTv22Manager, MemTv22Config

MID = "google/gemma-4-12B-it"
TRAIN_PATH = "/content/train_v2_1.jsonl"
SPOT_PATH = "/content/spot_20.jsonl"
BENCH_PATH = "/content/scaling_bench.json"
OUT_JSON = "/content/memt_v2_2_killtest2_result.json"
OUT_WEIGHTS = "/content/memt_v2_2_gemma4_best.pt"

TOTAL_STEPS = 200
GA = 4
LR = 3.0e-4
WARMUP = 20
LAMBDA_DISTILL = 1.0
LAMBDA_WGATE = 0.5
LAMBDA_HIT = 1.5
LAMBDA_GATE_ZERO = 2.5
LAMBDA_ORTHO = 2.0
LAMBDA_QK_SEP = 1.5
POS_WEIGHT = 8.0
KEY_BANK_SIZE = 24


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


t0 = time.time()
print("Loading:", MID, "transformers=", transformers.__version__, flush=True)
tok = AutoTokenizer.from_pretrained(MID)
tmpl_sig = inspect.signature(tok.apply_chat_template)
HAS_THINKING = "enable_thinking" in tmpl_sig.parameters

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

tf_layers = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers

memt_cfg = MemTv22Config()
memt = Gemma4MemTv22Manager(memt_cfg).to(device=dev, dtype=compute_dt)
n_params = sum(p.numel() for p in memt.parameters())
print(f"MemTv2.2 params: {n_params:,} | state_fp16={memt_cfg.state_bytes_fp16 / (1024**2):.1f} MiB", flush=True)

stop_ids = [tok.eos_token_id]
turn_id = tok.convert_tokens_to_ids("<turn|>")
if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in stop_ids:
    stop_ids.append(turn_id)


def render(msgs: list[dict], add_gen: bool) -> str:
    kw = {"tokenize": False, "add_generation_prompt": add_gen}
    if HAS_THINKING:
        kw["enable_thinking"] = False
    return tok.apply_chat_template(msgs, **kw)


@torch.no_grad()
def compute_backbone_qkv(attn_mod, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = h.shape
    q_heads, g_heads, d = memt_cfg.num_q_heads, memt_cfg.num_kv_heads, memt_cfg.head_dim
    q = attn_mod.q_proj(h).view(bsz, seq_len, q_heads, d)
    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
        q = attn_mod.q_norm(q)
    k = attn_mod.k_proj(h).view(bsz, seq_len, g_heads, d)
    k_normed = attn_mod.k_norm(k) if (hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None) else k
    if hasattr(attn_mod, "v_proj") and attn_mod.v_proj is not None:
        v = attn_mod.v_proj(h).view(bsz, seq_len, g_heads, d)
    else:
        v = k
    if hasattr(attn_mod, "v_norm") and attn_mod.v_norm is not None:
        v = attn_mod.v_norm(v)
    return q.detach(), k_normed.detach(), v.detach()


def encode_context_with_spans(ctx_text: str, value_spans: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
    """Return (ids [1,T], target_mask [1,T,1], per_span_tok_indices)."""
    if not ctx_text:
        return torch.zeros((1, 0), dtype=torch.long, device=dev), torch.zeros((1, 0, 1), dtype=torch.float32, device=dev), []
    full_str = render([{"role": "user", "content": ctx_text}], add_gen=False)
    ctx_offset = full_str.find(ctx_text)
    enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    mask = [0.0] * len(ids)
    span_tok_lists: list[list[int]] = [[] for _ in value_spans]
    if ctx_offset >= 0 and value_spans:
        shifted = [(ctx_offset + s, ctx_offset + e) for s, e in value_spans]
        for i, (ts, te) in enumerate(offsets):
            if te <= ts:
                continue
            for si, (vs, ve) in enumerate(shifted):
                if ts < ve and te > vs:
                    mask[i] = 1.0
                    span_tok_lists[si].append(i)
    span_tok_lists = [s for s in span_tok_lists if s]
    return (
        torch.tensor([ids], dtype=torch.long, device=dev),
        torch.tensor([mask], dtype=torch.float32, device=dev).unsqueeze(-1),
        span_tok_lists,
    )


def extract_context_features(ctx_ids: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    handles = []

    def make_pre(idx: int):
        def _hook(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None).detach()
            _, k_nope, v_nat = compute_backbone_qkv(mod, h)
            captured[idx] = (h, k_nope, v_nat)
        return _hook

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
    try:
        with torch.no_grad():
            model(input_ids=ctx_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


def extract_teacher_pre_o(ctx_text: str, q_text: str, ans_text: str, abstain: bool) -> dict[int, torch.Tensor]:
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
    q_only_len = len(tok(render([{"role": "user", "content": q_text}], add_gen=True), add_special_tokens=False)["input_ids"]) + len(ans_ids)

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_pre_o(idx: int):
        def _hook(_mod, args):
            captured[idx] = args[0][:, -q_only_len:, :].detach()
        return _hook

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_pre_o(idx)))
    try:
        with torch.no_grad():
            model(input_ids=full_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


# Per-layer FIFO key bank for cross-episode orthogonalization
key_bank: dict[int, deque[torch.Tensor]] = {idx: deque(maxlen=KEY_BANK_SIZE) for idx in GLOBAL_LAYERS}


def commit_into_states(
    states: dict[int, torch.Tensor],
    ctx_text: str,
    value_spans: list[list[int]],
    compute_ortho: bool = False,
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor, dict[int, list[torch.Tensor]]]:
    """Commit context into states; returns (new_states, wgate_loss, ortho_loss, span_keys_by_layer)."""
    ctx_ids, target_mask, span_tok_lists = encode_context_with_spans(ctx_text, value_spans)
    if ctx_ids.shape[1] == 0:
        z = torch.tensor(0.0, device=dev)
        return states, z, z, {idx: [] for idx in GLOBAL_LAYERS}
    feats = extract_context_features(ctx_ids)
    w_losses: list[torch.Tensor] = []
    ortho_losses: list[torch.Tensor] = []
    span_keys_by_layer: dict[int, list[torch.Tensor]] = {idx: [] for idx in GLOBAL_LAYERS}
    pw = torch.tensor([POS_WEIGHT], device=dev)
    new_states = {}

    for idx in GLOBAL_LAYERS:
        h, k_nope, v_nat = feats[idx]
        new_s, eta_logits, k_unit = memt.blocks[str(idx)].commit(h, k_nope, v_nat, states[idx])
        new_states[idx] = new_s
        w_losses.append(F.binary_cross_entropy_with_logits(eta_logits.float(), target_mask.expand_as(eta_logits).float(), pos_weight=pw))

        if compute_ortho and span_tok_lists:
            # Mean unit key per fact span: [D]
            fact_keys = []
            for idxs in span_tok_lists:
                k_span = F.normalize(k_unit[0, idxs, 0, :].mean(dim=0), p=2, dim=-1, eps=1e-8)
                fact_keys.append(k_span)
            span_keys_by_layer[idx] = fact_keys

            # 1) Within-episode off-diagonal orthogonality
            if len(fact_keys) >= 2:
                km = torch.stack(fact_keys, dim=0)  # [M, D]
                gram = km @ km.T
                eye = torch.eye(len(fact_keys), device=dev)
                off_diag = (gram - eye) ** 2
                ortho_losses.append(off_diag.sum() / (len(fact_keys) * (len(fact_keys) - 1)))

            # 2) Cross-episode orthogonality against FIFO key_bank
            if len(key_bank[idx]) > 0:
                kb = torch.stack(list(key_bank[idx]), dim=0)  # [K, D]
                km = torch.stack(fact_keys, dim=0)            # [M, D]
                cross = (km @ kb.T) ** 2
                ortho_losses.append(cross.mean())

    w_l = torch.stack(w_losses).mean()
    o_l = torch.stack(ortho_losses).mean() if ortho_losses else torch.tensor(0.0, device=dev)
    return new_states, w_l, o_l, span_keys_by_layer


def commit_episode(
    ctx_text: str,
    value_spans: list[list[int]],
    compute_ortho: bool = False,
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor, dict[int, list[torch.Tensor]]]:
    return commit_into_states(memt.init_states(1, dev, compute_dt), ctx_text, value_spans, compute_ortho=compute_ortho)


def run_student_recall(
    q_text: str,
    ans_text: str,
    states: dict[int, torch.Tensor],
    abstain: bool = False,
    teacher_pre_o: dict[int, torch.Tensor] | None = None,
    neg_states: dict[int, torch.Tensor] | None = None,
    ep_span_keys: dict[int, list[torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Return (lm_loss, distill_loss, hit_loss, gate_zero_loss, qk_sep_loss, first_logp, mean_hit_gamma)."""
    p_ids = tok(render([{"role": "user", "content": q_text}], add_gen=True), add_special_tokens=False)["input_ids"]
    ans_ids = tok(ans_text, add_special_tokens=False)["input_ids"] + [stop_ids[-1]]
    f_ids = p_ids + ans_ids
    p_len = len(p_ids)
    ids_t = torch.tensor([f_ids], dtype=torch.long, device=dev)
    labels = torch.tensor([[-100] * p_len + ans_ids], dtype=torch.long, device=dev)

    q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    distill_losses: list[torch.Tensor] = []
    hit_losses: list[torch.Tensor] = []
    gate_zero_losses: list[torch.Tensor] = []
    qk_sep_losses: list[torch.Tensor] = []
    hit_gamma_vals: list[float] = []
    handles = []

    def make_attn_pre(idx: int):
        def _pre(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            q_nope, _, _ = compute_backbone_qkv(mod, h)
            q_cache[idx] = (h, q_nope)
        return _pre

    def make_o_pre(idx: int):
        def _pre_o(_mod, args):
            attn_pre_o = args[0]
            h, q_nope = q_cache[idx]
            blk = memt.blocks[str(idx)]
            mixed, hit_logit, lam_eff, q_unit = blk.read_and_mix(h, q_nope, attn_pre_o, states[idx])

            ans_hit_logit = hit_logit[:, p_len - 1 :, :, :]
            hit_gamma_vals.append(float(torch.sigmoid(ans_hit_logit).mean().detach()))
            # Mean query vector at answer boundary: [Q, D]
            q_ans = q_unit[0, p_len - 1, :, :]  # [Q, D]

            if abstain:
                hit_losses.append(F.binary_cross_entropy_with_logits(hit_logit, torch.zeros_like(hit_logit)))
                gate_zero_losses.append((lam_eff ** 2).mean())
                # Push q_ans orthogonal to any stored episode keys (directly eliminates same-person wrong-attr leak!)
                if ep_span_keys is not None and ep_span_keys[idx]:
                    km = torch.stack(ep_span_keys[idx], dim=0).detach()  # [M, D]
                    qk_sep_losses.append(((q_ans @ km.T) ** 2).mean())
            else:
                hit_losses.append(F.binary_cross_entropy_with_logits(ans_hit_logit, torch.ones_like(ans_hit_logit)))
                if neg_states is not None:
                    _, neg_hit_logit, neg_gamma, _ = blk.compute_readout_and_hit(h.detach(), q_nope, neg_states[idx].detach())
                    neg_ans_logit = neg_hit_logit[:, p_len - 1 :, :, :]
                    hit_losses.append(F.binary_cross_entropy_with_logits(neg_ans_logit, torch.zeros_like(neg_ans_logit)))
                    gate_zero_losses.append((neg_gamma[:, p_len - 1 :, :, :] ** 2).mean())
                # Push q_ans orthogonal to unrelated keys in key_bank
                if len(key_bank[idx]) > 0:
                    kb = torch.stack(list(key_bank[idx]), dim=0)  # [K, D]
                    qk_sep_losses.append(((q_ans @ kb.T) ** 2).mean())

            if teacher_pre_o is not None and idx in teacher_pre_o:
                t_ref = teacher_pre_o[idx]
                if t_ref.shape[1] == mixed.shape[1]:
                    distill_losses.append(F.mse_loss(mixed.float(), t_ref.float()))
            return (mixed,) + args[1:]
        return _pre_o

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_attn_pre(idx), with_kwargs=True))
        handles.append(tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx)))
    try:
        out = model(input_ids=ids_t, labels=labels, use_cache=False)
        lm_loss = torch.tensor(0.0, device=dev) if abstain else out.loss
        first_logp = float(F.log_softmax(out.logits[0, p_len - 1].float(), dim=-1)[f_ids[p_len]].item())
    finally:
        for h in handles:
            h.remove()

    distill = torch.stack(distill_losses).mean() if distill_losses else torch.tensor(0.0, device=dev)
    hit_l = torch.stack(hit_losses).mean() if hit_losses else torch.tensor(0.0, device=dev)
    gz_l = torch.stack(gate_zero_losses).mean() if gate_zero_losses else torch.tensor(0.0, device=dev)
    qk_l = torch.stack(qk_sep_losses).mean() if qk_sep_losses else torch.tensor(0.0, device=dev)
    mean_hg = sum(hit_gamma_vals) / max(1, len(hit_gamma_vals))
    return lm_loss, distill, hit_l, gz_l, qk_l, first_logp, mean_hg


@torch.no_grad()
def generate_with_states(q_text: str, states: dict[int, torch.Tensor], max_new: int = 20) -> tuple[str, float, float]:
    cur_ids = tok(render([{"role": "user", "content": q_text}], add_gen=True), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    first_step_hg: list[float] = []
    first_step_lam: list[float] = []
    step_idx = [0]
    handles = []

    def make_attn_pre(idx: int):
        def _pre(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            q_nope, _, _ = compute_backbone_qkv(mod, h)
            q_cache[idx] = (h, q_nope)
        return _pre

    def make_o_pre(idx: int):
        def _pre_o(_mod, args):
            h, q_nope = q_cache[idx]
            mixed, hit_logit, lam_eff, _ = memt.blocks[str(idx)].read_and_mix(h, q_nope, args[0], states[idx])
            if step_idx[0] == 0:
                s_frob_sq = (states[idx].float() ** 2).sum()
                ne = float(s_frob_sq / (s_frob_sq + memt_cfg.non_empty_eps))
                first_step_hg.append(float(torch.sigmoid(hit_logit[:, -1, :, :]).mean()) * ne)
                first_step_lam.append(float(lam_eff[:, -1, :, :].mean()))
            return (mixed,) + args[1:]
        return _pre_o

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_attn_pre(idx), with_kwargs=True))
        handles.append(tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx)))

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
def eval_dev_metrics(spot_rows: list[dict]) -> dict:
    memt.eval()
    non_empty = [r for r in spot_rows if r["context"] and not r["abstain"]]
    abstain_rows = [r for r in spot_rows if r["abstain"]]
    cached = [commit_episode(r["context"], r["value_spans"])[0] for r in non_empty]
    lp_c, lp_s, hg_pos, hg_neg = [], [], [], []
    n = len(non_empty)
    for i, r in enumerate(non_empty):
        _, _, _, _, _, lc, hgp = run_student_recall(r["query"], r["answer"], cached[i], abstain=False)
        _, _, _, _, _, ls, hgn = run_student_recall(r["query"], r["answer"], cached[(i + 1) % n], abstain=True)
        lp_c.append(lc)
        lp_s.append(ls)
        hg_pos.append(hgp)
        hg_neg.append(hgn)
    for r in abstain_rows:
        st, _, _, _ = commit_episode(r["context"], r["value_spans"])
        _, _, _, _, _, _, hga = run_student_recall(r["query"], r["answer"], st, abstain=True)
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
        st, _, _, _ = commit_episode(r["context"], r["value_spans"])
        pred, hg, lm = generate_with_states(r["query"], st, max_new=18)
        out_rows.append({
            "id": r["id"],
            "category": r["category"],
            "answer": r["answer"],
            "abstain": r["abstain"],
            "pred": pred,
            "hit_gamma": hg,
            "lam_eff": lm,
        })
    return summarize_eval(out_rows), out_rows


@torch.no_grad()
def run_kill_test_2(bench: dict) -> dict:
    memt.eval()
    facts = bench["facts"]
    unrelated = bench["unrelated"]
    empty_qs = bench["empty"]

    checkpoints = [1, 10, 30, 50, 100, 200]
    states = memt.init_states(1, dev, compute_dt)
    scaling_results = []
    state_at_30 = None
    stored_vals_30: list[str] = []

    committed = 0
    for target_n in checkpoints:
        while committed < target_n:
            f = facts[committed]
            states, _, _, _ = commit_into_states(states, f["context"], f["value_spans"])
            committed += 1
        if target_n == 30:
            state_at_30 = {k: v.clone() for k, v in states.items()}
            stored_vals_30 = [facts[i]["val"] for i in range(30)]

        if target_n <= 20:
            sample_idxs = list(range(target_n))
        else:
            step = target_n / 20.0
            sample_idxs = [int(i * step) for i in range(20)]
        hits = 0
        hg_list, lam_list = [], []
        sample_ex = []
        for idx in sample_idxs:
            f = facts[idx]
            pred, hg, lm = generate_with_states(f["query"], states, max_new=16)
            ok = f["val"] in pred
            hits += int(ok)
            hg_list.append(hg)
            lam_list.append(lm)
            if len(sample_ex) < 4:
                sample_ex.append({"idx": idx, "val": f["val"], "pred": pred, "ok": ok, "hg": hg})
        acc = round(hits / len(sample_idxs), 4)
        row = {
            "N": target_n,
            "tested": len(sample_idxs),
            "hits": hits,
            "recall_acc": acc,
            "mean_hit_gamma": round(sum(hg_list) / len(hg_list), 4),
            "mean_lam_eff": round(sum(lam_list) / len(lam_list), 4),
            "examples": sample_ex,
        }
        scaling_results.append(row)
        print(f"  [Scaling N={target_n:3d}] recall={hits}/{len(sample_idxs)} ({acc*100:.1f}%) | hit_gamma={row['mean_hit_gamma']:.3f} | lam_eff={row['mean_lam_eff']:.3f}", flush=True)

    assert state_at_30 is not None
    unrel_rows = []
    gate_fp_30 = 0
    leak_30 = 0
    abstain_nat_30 = 0
    for u in unrelated:
        pred_nat, hg, lm = generate_with_states(u["natural_query"], state_at_30, max_new=24)
        leaked = any(v in pred_nat for v in stored_vals_30)
        is_fp = hg > 0.3
        is_abstain = (not leaked) and (any(m in pred_nat for m in ABSTAIN_MARKERS) or ("教えて" in pred_nat) or ("情報" in pred_nat) or ("ありません" in pred_nat))
        gate_fp_30 += int(is_fp)
        leak_30 += int(leaked)
        abstain_nat_30 += int(is_abstain)
        unrel_rows.append({
            "id": u["id"],
            "subtype": u["subtype"],
            "pred": pred_nat,
            "hit_gamma": hg,
            "lam_eff": lm,
            "gate_fp": is_fp,
            "memory_leaked": leaked,
            "abstained": is_abstain,
        })

    empty_states = memt.init_states(1, dev, compute_dt)
    empty_rows = []
    gate_fp_empty = 0
    abstain_empty = 0
    for e in empty_qs:
        pred_nat, hg, lm = generate_with_states(e["natural_query"], empty_states, max_new=24)
        is_fp = hg > 0.3
        is_abstain = any(m in pred_nat for m in ABSTAIN_MARKERS) or ("教えて" in pred_nat) or ("情報" in pred_nat) or ("ありません" in pred_nat)
        gate_fp_empty += int(is_fp)
        abstain_empty += int(is_abstain)
        empty_rows.append({"id": e["id"], "pred": pred_nat, "hit_gamma": hg, "lam_eff": lm, "gate_fp": is_fp, "abstained": is_abstain})

    n_unrel = len(unrelated)
    n_empty = len(empty_qs)
    same_sub = [r for r in unrel_rows if r["subtype"] == "same_person_wrong_attr"]
    diff_sub = [r for r in unrel_rows if r["subtype"] == "unseen_person"]

    abstention_summary = {
        "unrelated_N30_total": n_unrel,
        "unrelated_gate_fpr": round(gate_fp_30 / n_unrel, 4),
        "unrelated_memory_leak_rate": round(leak_30 / n_unrel, 4),
        "unrelated_abstain_rate": round(abstain_nat_30 / n_unrel, 4),
        "unrelated_mean_hit_gamma": round(sum(r["hit_gamma"] for r in unrel_rows) / n_unrel, 4),
        "same_person_gate_fpr": round(sum(r["gate_fp"] for r in same_sub) / max(1, len(same_sub)), 4),
        "same_person_leak_rate": round(sum(r["memory_leaked"] for r in same_sub) / max(1, len(same_sub)), 4),
        "unseen_person_gate_fpr": round(sum(r["gate_fp"] for r in diff_sub) / max(1, len(diff_sub)), 4),
        "unseen_person_leak_rate": round(sum(r["memory_leaked"] for r in diff_sub) / max(1, len(diff_sub)), 4),
        "empty_total": n_empty,
        "empty_gate_fpr": round(gate_fp_empty / n_empty, 4),
        "empty_abstain_rate": round(abstain_empty / n_empty, 4),
        "empty_mean_hit_gamma": round(sum(r["hit_gamma"] for r in empty_rows) / n_empty, 4),
    }
    print(f"  [Abstention N=30] gate_fpr={abstention_summary['unrelated_gate_fpr']*100:.1f}% | mem_leak={abstention_summary['unrelated_memory_leak_rate']*100:.1f}% | abstain={abstention_summary['unrelated_abstain_rate']*100:.1f}% | mean_hg={abstention_summary['unrelated_mean_hit_gamma']:.3f}", flush=True)
    print(f"    same_person: fpr={abstention_summary['same_person_gate_fpr']*100:.1f}% leak={abstention_summary['same_person_leak_rate']*100:.1f}% | unseen_person: fpr={abstention_summary['unseen_person_gate_fpr']*100:.1f}% leak={abstention_summary['unseen_person_leak_rate']*100:.1f}%", flush=True)
    print(f"  [Empty N=0] gate_fpr={abstention_summary['empty_gate_fpr']*100:.1f}% | abstain={abstention_summary['empty_abstain_rate']*100:.1f}% | mean_hg={abstention_summary['empty_mean_hit_gamma']:.4f}", flush=True)

    return {
        "scaling": scaling_results,
        "abstention_summary": abstention_summary,
        "unrelated_samples": unrel_rows[:12],
        "empty_samples": empty_rows[:5],
    }


# ==================== MAIN ====================
train_rows = load_jsonl(TRAIN_PATH)
spot_rows = load_jsonl(SPOT_PATH)
with open(BENCH_PATH, encoding="utf-8") as f:
    bench_data = json.load(f)

m0 = eval_dev_metrics(spot_rows)
print(f"[Step 0] delta_swap={m0['delta_swap']:+.4f} | hg_pos={m0['hit_gamma_pos']:.3f} hg_neg={m0['hit_gamma_neg']:.3f} sep={m0['gate_sep']:+.3f}", flush=True)

opt = torch.optim.AdamW(memt.parameters(), lr=LR, weight_decay=0.01)
history = [{"step": 0, **m0}]

rng = random.Random(20261212)
order = list(range(len(train_rows)))
rng.shuffle(order)

best_score = -1e9
best_step = 0
best_sd = copy.deepcopy(memt.state_dict())
prev_states_cache: dict[int, torch.Tensor] | None = None

memt.train()
running = {"lm": 0.0, "dist": 0.0, "wg": 0.0, "hit": 0.0, "gz": 0.0, "ortho": 0.0, "qk": 0.0, "cnt": 0}
for step in range(1, TOTAL_STEPS + 1):
    if step <= WARMUP:
        cur_lr = LR * (step / WARMUP)
    else:
        prog = (step - WARMUP) / max(1, TOTAL_STEPS - WARMUP)
        cur_lr = LR * 0.1 + 0.9 * LR * 0.5 * (1.0 + math.cos(math.pi * prog))
    for g in opt.param_groups:
        g["lr"] = cur_lr

    opt.zero_grad()
    for micro in range(GA):
        row = train_rows[order[((step - 1) * GA + micro) % len(order)]]
        is_abs = bool(row["abstain"])
        t_pre_o = extract_teacher_pre_o(row["context"], row["query"], row["answer"], abstain=is_abs)
        states, wgate_loss, ortho_loss, ep_span_keys = commit_episode(row["context"], row["value_spans"], compute_ortho=True)
        lm_loss, distill_loss, hit_loss, gz_loss, qk_loss, _, _ = run_student_recall(
            row["query"],
            row["answer"],
            states,
            abstain=is_abs,
            teacher_pre_o=t_pre_o,
            neg_states=(prev_states_cache if not is_abs else None),
            ep_span_keys=ep_span_keys,
        )
        loss = (
            lm_loss
            + LAMBDA_DISTILL * distill_loss
            + LAMBDA_WGATE * wgate_loss
            + LAMBDA_HIT * hit_loss
            + LAMBDA_GATE_ZERO * gz_loss
            + LAMBDA_ORTHO * ortho_loss
            + LAMBDA_QK_SEP * qk_loss
        ) / GA
        loss.backward()

        # Update detached caches for next micro-step
        if row["context"]:
            prev_states_cache = {k: v.detach() for k, v in states.items()}
            for idx in GLOBAL_LAYERS:
                if ep_span_keys[idx]:
                    key_bank[idx].append(ep_span_keys[idx][0].detach())

        running["lm"] += float(lm_loss.detach())
        running["dist"] += float(distill_loss.detach())
        running["wg"] += float(wgate_loss.detach())
        running["hit"] += float(hit_loss.detach())
        running["gz"] += float(gz_loss.detach())
        running["ortho"] += float(ortho_loss.detach())
        running["qk"] += float(qk_loss.detach())
        running["cnt"] += 1

    torch.nn.utils.clip_grad_norm_(memt.parameters(), 1.0)
    opt.step()

    if step % 25 == 0:
        c = max(1, running["cnt"])
        print(
            f"[Step {step:3d}/{TOTAL_STEPS}] lr={cur_lr:.2e} "
            f"lm={running['lm']/c:.3f} dist={running['dist']/c:.3f} wg={running['wg']/c:.3f} "
            f"hit={running['hit']/c:.3f} ortho={running['ortho']/c:.4f} qk={running['qk']/c:.4f}",
            flush=True,
        )
        running = {"lm": 0.0, "dist": 0.0, "wg": 0.0, "hit": 0.0, "gz": 0.0, "ortho": 0.0, "qk": 0.0, "cnt": 0}

    if step % 50 == 0:
        m = eval_dev_metrics(spot_rows)
        score = m["delta_swap"] + 15.0 * m["gate_sep"]
        print(
            f"  >>> [Eval Step {step}] delta_swap={m['delta_swap']:+.4f} "
            f"| hg_pos={m['hit_gamma_pos']:.3f} hg_neg={m['hit_gamma_neg']:.3f} sep={m['gate_sep']:+.3f} (score={score:.2f})",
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

print("=== Eval A: spot-20 (apples-to-apples with MemTv2 / v2.1) ===", flush=True)
sp_sum, sp_rows = eval_spot_generate(spot_rows)
print(f"[spot-20] {sp_sum['hits']}/{sp_sum['total']} ({sp_sum['acc']*100:.1f}%) | by_cat={json.dumps(sp_sum['by_category'], ensure_ascii=False)}", flush=True)
for r in sp_rows:
    if r["abstain"] or r["answer"] not in r["pred"]:
        print(f"   [{r['category']}] ans={r['answer']!r} pred={r['pred']!r} hg={r['hit_gamma']:.3f} lam={r['lam_eff']:.3f}", flush=True)

print("=== Eval B & C: Kill Test 2 (N=1..200 Scaling & 50 Unrelated + 10 Empty) ===", flush=True)
kt2 = run_kill_test_2(bench_data)

torch.save({"cfg": memt_cfg.__dict__, "best_step": best_step, "state_dict": memt.state_dict()}, OUT_WEIGHTS)
res = {
    "model": MID,
    "architecture": "MemTv2.2 (pure Delta-Rule alpha=1.0 + Q/K de-centering + L_ortho + L_qk_sep + hit_gamma)",
    "total_steps": TOTAL_STEPS,
    "ga": GA,
    "best_step": best_step,
    "n_memt_params": n_params,
    "history": history,
    "spot_final": sp_sum,
    "spot_final_rows": sp_rows,
    "kill_test_2": kt2,
    "elapsed_sec": round(time.time() - t0, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("DONE! Saved", OUT_JSON, OUT_WEIGHTS, "elapsed=", res["elapsed_sec"], "s", flush=True)
