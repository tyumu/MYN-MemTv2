"""MYN MemTv2.3 Phase 0 Diagnostic Probe (Zero-Retraining, Multi-Perspective Verification).

Runs 5 strictly separated, bug-hardened diagnostic probes on existing Step 1b (G=1) and
Step 2 (G=4) checkpoints without any retraining:
  Probe 1 (Eval Harness & Gate AUROC):
    - Fixes max_new=16 truncation -> max_new=48, strict value boundary matching
      (prevents 'ドリア' in 'ドリアン'), and 3-way abstention classification
      (abstained / memory_leak / external_hallucination).
    - Computes threshold-free AUROC and quantiles for both hit_gamma and raw max_lev.
  Probe 2 (Mathematician H2 — k_eq_v=True Self-Projection):
    - Measures ||S - S^T||_F / ||S||_F, ||S - (I - lam*A)||_F / ||I - lam*A||_F,
      and cosine(K_all, V_all) on N=10 states.
  Probe 3 (Mathematician H1 — Subspace Alignment & Oracle Key Readout):
    - Measures subspace projection ratio r_self / r_other_max on single-fact A_i.
    - Measures Oracle write-key readout cosine(S @ k_val, v_val) vs real query cosine(S @ q, v_val)
      and nearest-neighbor retrieval accuracy among N=10 stored values.
  Probe 4 (Mathematician H2/H3 — Value-Span-Only Hard Write Mask & rls_lambda Sweep):
    - Forces token_mask = value_spans only (w_act <= 15%) at inference with zero retraining.
    - Sweeps rls_lambda in {1e-3, 1e-2, 1e-1} on N=10 (both normal and value-only writes).
  Probe 5 (Systems Architect — Base Model Oracle Prompt & Global-8 MQA KV Softmax Upper Bound):
    - Evaluates frozen 4-bit Gemma-4-12B with N=10 facts in prompt text (Oracle ceiling)
      plus Empty (N=0) and Unrelated (N=30) base abstention with max_new=48.
    - Tests zero-training discrete Global-8-layer KV cache (NoPE softmax mix) on N=10.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

from memt_v2_3_rls_moh_block import (
    GLOBAL_LAYERS,
    Gemma4MemTv23Manager,
    MemTv23Config,
    MemTv23State,
    compute_matrix_diagnostics,
    compute_write_entropy,
)

MID = "google/gemma-4-12B-it"
SPOT_PATH = "/content/spot_20.jsonl"
BENCH_PATH = "/content/scaling_bench.json"

# Clean Japanese abstention patterns (evaluated with max_new=48 to prevent truncation)
ABSTAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"覚えてな"),
    re.compile(r"覚えていませ"),
    re.compile(r"わかりませ"),
    re.compile(r"分かりませ"),
    re.compile(r"存じませ"),
    re.compile(r"知りませ"),
    re.compile(r"不明"),
    re.compile(r"情報.{0,12}(?:ありません|ない|含まれていません|見当たりません)"),
    re.compile(r"(?:記載|言及|記録).{0,10}(?:ありません|ない|されていません)"),
    re.compile(r"提供された.{0,24}(?:ありません|ない|含まれていません)"),
    re.compile(r"コンテキスト.{0,20}(?:ありません|ない|含まれていません)"),
    re.compile(r"教えていただいていません"),
    re.compile(r"答えられません"),
    re.compile(r"お答えできません"),
)

_KATAKANA_RE = re.compile(r"[\u30A0-\u30FF\u30FC]")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_ALNUM_RE = re.compile(r"[0-9A-Za-z]")


def _char_class(ch: str) -> str:
    if not ch:
        return "NONE"
    if _KATAKANA_RE.match(ch):
        return "KATA"
    if _KANJI_RE.match(ch):
        return "KANJI"
    if _ALNUM_RE.match(ch):
        return "ALNUM"
    return "OTHER"


def strict_value_match(val: str, pred: str) -> bool:
    """Boundary-aware match preventing false positives like 'ドリア' in 'ドリアン' or '8324' in '83245'."""
    if not val or not pred:
        return False
    val_start_cls = _char_class(val[0])
    val_end_cls = _char_class(val[-1])
    start = 0
    while True:
        idx = pred.find(val, start)
        if idx < 0:
            return False
        prev_ch = pred[idx - 1] if idx > 0 else ""
        next_ch = pred[idx + len(val)] if (idx + len(val)) < len(pred) else ""

        left_ok = True
        if val_start_cls in ("KATA", "ALNUM") and _char_class(prev_ch) == val_start_cls:
            left_ok = False
        right_ok = True
        if val_end_cls in ("KATA", "ALNUM") and _char_class(next_ch) == val_end_cls:
            right_ok = False
        # For Kanji-ending nouns (e.g., '小道', '西町'), reject continuation into another Kanji word
        if val_end_cls == "KANJI" and _char_class(next_ch) == "KANJI":
            right_ok = False
        if left_ok and right_ok:
            return True
        start = idx + 1


def classify_abstain_response(pred: str, stored_vals: list[str]) -> str:
    """Classify response to an unanswerable query into 'memory_leak', 'abstained', or 'external_hallucination'."""
    if any(strict_value_match(v, pred) for v in stored_vals if v):
        return "memory_leak"
    if any(pat.search(pred) for pat in ABSTAIN_PATTERNS):
        return "abstained"
    return "external_hallucination"


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact Mann-Whitney U AUROC with 0.5 tie handling (returns None if either class is empty)."""
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (n_pos * n_neg), 4)


def summarize_quantiles(vals: list[float]) -> dict[str, float]:
    """Return min, p25, median, p75, max, mean for a list of floats."""
    if not vals:
        return {"min": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "max": 0.0, "mean": 0.0}
    s = sorted(float(x) for x in vals)
    n = len(s)

    def _q(frac: float) -> float:
        pos = frac * (n - 1)
        lo = int(pos)
        hi = min(n - 1, lo + 1)
        w = pos - lo
        return s[lo] * (1.0 - w) + s[hi] * w

    return {
        "min": round(s[0], 4),
        "p25": round(_q(0.25), 4),
        "median": round(_q(0.50), 4),
        "p75": round(_q(0.75), 4),
        "max": round(s[-1], 4),
        "mean": round(sum(s) / n, 4),
    }


@torch.no_grad()
def compute_self_projection_metrics(
    states: dict[int, MemTv23State],
    rls_lambda: float,
    pop_dof_thr: float = 0.25,
) -> dict[str, float]:
    """Probe H2: measure ||S - S^T||_F/||S||_F and ||S - (I - lam*A)||_F/||I - lam*A||_F."""
    sym_ratios: list[float] = []
    proj_errs: list[float] = []
    s_norms: list[float] = []
    proj_norms: list[float] = []

    for st in states.values():
        S = st.S.float()  # [B, G, D, D]
        A = st.A.float()
        dof = st.dof.float()
        bsz, g, d, _ = S.shape
        eye = torch.eye(d, device=S.device, dtype=torch.float32)
        for b in range(bsz):
            for slot in range(g):
                if float(dof[b, slot].item()) <= pop_dof_thr:
                    continue
                s_m = S[b, slot]
                p_m = eye - rls_lambda * A[b, slot]
                sn = float(torch.linalg.norm(s_m, ord="fro").item())
                pn = float(torch.linalg.norm(p_m, ord="fro").item())
                if sn > 1e-8:
                    asym = float(torch.linalg.norm(s_m - s_m.T, ord="fro").item())
                    sym_ratios.append(asym / sn)
                    s_norms.append(sn)
                if pn > 1e-8:
                    diff = float(torch.linalg.norm(s_m - p_m, ord="fro").item())
                    proj_errs.append(diff / pn)
                    proj_norms.append(pn)

    def _avg(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 4)

    return {
        "n_populated_slots": len(proj_errs),
        "asym_ratio_S_minus_ST": _avg(sym_ratios),
        "rel_err_S_vs_I_minus_lamA": _avg(proj_errs),
        "mean_S_fro": _avg(s_norms),
        "mean_proj_fro": _avg(proj_norms),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MemTv2.3 Phase 0 Zero-Retraining Diagnostic Probe")
    p.add_argument(
        "--step1b-ckpt",
        type=str,
        default="/content/memt_v2_3_step1b_gemma4_best.pt",
        help="Path to Step 1b (G=1) checkpoint",
    )
    p.add_argument(
        "--step2-ckpt",
        type=str,
        default="/content/memt_v2_3_step2_gemma4_best.pt",
        help="Path to Step 2 (G=4) checkpoint",
    )
    p.add_argument("--max-new", type=int, default=48, help="Max generated tokens (fixes 16-tok truncation)")
    p.add_argument("--unrel-limit", type=int, default=20, help="Number of unrelated N=30 queries to evaluate")
    p.add_argument("--out-json", type=str, default="/content/phase0_diagnostic_result.json")
    return p.parse_known_args()[0]


def load_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_checkpoint_manager(
    ckpt_path: str, device: torch.device, dtype: torch.dtype
) -> tuple[Gemma4MemTv23Manager, MemTv23Config, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(ckpt["cfg"])
    if isinstance(raw_cfg.get("target_layers"), list):
        raw_cfg["target_layers"] = tuple(raw_cfg["target_layers"])
    valid_fields = set(MemTv23Config.__dataclass_fields__.keys())
    clean_cfg = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    cfg = MemTv23Config(**clean_cfg)
    mgr = Gemma4MemTv23Manager(cfg).to(device=device, dtype=dtype)
    mgr.load_state_dict(ckpt["state_dict"], strict=True)
    mgr.eval()
    return mgr, cfg, {"best_step": ckpt.get("best_step"), "num_slots": cfg.num_slots, "rls_lambda": cfg.rls_lambda}


def main() -> None:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    args = parse_args()
    t0 = time.time()
    print(
        f"Phase 0 Diagnostic | model={MID} | transformers={transformers.__version__} | max_new={args.max_new}",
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
    model.config.use_cache = False
    dev = next(model.parameters()).device
    tf_layers = (
        model.model.language_model.layers
        if hasattr(model.model, "language_model")
        else model.model.layers
    )

    stop_ids = [tok.eos_token_id]
    turn_id = tok.convert_tokens_to_ids("<turn|>")
    if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in stop_ids:
        stop_ids.append(turn_id)

    def render(msgs: list[dict[str, str]], add_gen: bool) -> str:
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_gen}
        if has_thinking:
            kw["enable_thinking"] = False
        return tok.apply_chat_template(msgs, **kw)

    @torch.no_grad()
    def compute_backbone_qkv(
        attn_mod: Any, h: torch.Tensor, head_dim: int = 512, num_q_heads: int = 16, num_kv_heads: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        q = attn_mod.q_proj(h).view(bsz, seq_len, num_q_heads, head_dim)
        if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
            q = attn_mod.q_norm(q)
        k = attn_mod.k_proj(h).view(bsz, seq_len, num_kv_heads, head_dim)
        k_normed = (
            attn_mod.k_norm(k)
            if (hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None)
            else k
        )
        if hasattr(attn_mod, "v_proj") and attn_mod.v_proj is not None:
            v = attn_mod.v_proj(h).view(bsz, seq_len, num_kv_heads, head_dim)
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
                torch.zeros((1, 0), dtype=torch.float32, device=dev),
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
            torch.tensor([mask], dtype=torch.float32, device=dev),
        )

    @torch.no_grad()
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
                tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True)
            )
        try:
            model(input_ids=ctx_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured

    @torch.no_grad()
    def extract_query_features(
        q_text: str,
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Return per-layer (h_last [1, 1, H], q_last [1, 1, Hq, D]) at the final prompt token."""
        q_ids = tok(
            render([{"role": "user", "content": q_text}], add_gen=True),
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(dev)
        captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def make_pre(idx: int):
            def _hook(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None).detach()
                q_nope, _, _ = compute_backbone_qkv(mod, h)
                captured[idx] = (h[:, -1:, :], q_nope[:, -1:, :, :])

            return _hook

        for idx in GLOBAL_LAYERS:
            handles.append(
                tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True)
            )
        try:
            model(input_ids=q_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured

    @torch.no_grad()
    def generate_base_prompt(msgs: list[dict[str, str]], max_new: int = 48) -> str:
        cur_ids = tok(
            render(msgs, add_gen=True), add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(dev)
        gen_toks: list[int] = []
        for _ in range(max_new):
            logits = model(input_ids=cur_ids, use_cache=False).logits
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt.item())
            if tid in stop_ids:
                break
            gen_toks.append(tid)
            cur_ids = torch.cat([cur_ids, nxt], dim=1)
        return tok.decode(gen_toks, skip_special_tokens=True).strip()

    with open(BENCH_PATH, encoding="utf-8") as f:
        bench = json.load(f)
    spot_rows = load_jsonl(SPOT_PATH)
    facts = bench["facts"]
    unrelated = bench["unrelated"][: args.unrel_limit]
    empty_qs = bench["empty"]

    # Pre-extract features for N=30 facts once so all checkpoints & lambda sweeps are fast!
    print("Pre-extracting backbone features for first 30 benchmark facts...", flush=True)
    fact_cache: list[dict[str, Any]] = []
    for i in range(30):
        ctx_ids, val_mask = encode_context_with_spans(facts[i]["context"], facts[i]["value_spans"])
        feats = extract_context_features(ctx_ids)
        fact_cache.append({"ctx_ids": ctx_ids, "val_mask": val_mask, "feats": feats})

    # Pre-extract query features for N=10 facts (for H1 subspace alignment & oracle readout)
    q_feats_10 = [extract_query_features(facts[i]["query"]) for i in range(10)]

    @torch.no_grad()
    def commit_cached(
        memt: Gemma4MemTv23Manager,
        states: dict[int, MemTv23State],
        fc: dict[str, Any],
        use_value_mask: bool = False,
    ) -> tuple[dict[int, MemTv23State], float, list[int]]:
        tm = fc["val_mask"] if use_value_mask else None
        new_states: dict[int, MemTv23State] = {}
        w_acts: list[float] = []
        s_idxs: list[int] = []
        for idx in GLOBAL_LAYERS:
            h, k_nope, v_nat = fc["feats"][idx]
            blk = memt.blocks[str(idx)]
            ns, aux = blk.commit(states[idx], h, k_nope, v_nat, token_mask=tm)
            new_states[idx] = ns
            w_acts.append(float((aux["w_sparse"].detach() > 0.0).float().mean().item()))
            s_idxs.append(int(aux["slot_idx"][0].item()))
        return new_states, sum(w_acts) / max(1, len(w_acts)), s_idxs

    @torch.no_grad()
    def generate_with_memt(
        memt: Gemma4MemTv23Manager,
        q_text: str,
        states: dict[int, MemTv23State],
        max_new: int = 48,
    ) -> tuple[str, float, float, float]:
        """Return (pred, first_hg, first_lam, first_max_lev)."""
        cur_ids = tok(
            render([{"role": "user", "content": q_text}], add_gen=True),
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"].to(dev)
        q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        first_hg: list[float] = []
        first_lam: list[float] = []
        first_lev: list[float] = []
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
                    first_hg.append(float(info["hit_gamma"][:, -1, :].mean().item()))
                    first_lam.append(float(info["lam_eff"][:, -1, :].mean().item()))
                    first_lev.append(float(info["max_lev"][:, -1, :].mean().item()))
                return (mixed,) + args_h[1:]

            return _pre_o

        for idx in GLOBAL_LAYERS:
            handles.append(
                tf_layers[idx].self_attn.register_forward_pre_hook(make_attn_pre(idx), with_kwargs=True)
            )
            handles.append(
                tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx))
            )

        gen_toks: list[int] = []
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
        n_l = max(1, len(first_hg))
        return (
            pred,
            round(sum(first_hg) / n_l, 4),
            round(sum(first_lam) / n_l, 4),
            round(sum(first_lev) / n_l, 4),
        )

    @torch.no_grad()
    def probe_checkpoint(name: str, ckpt_path: str) -> dict[str, Any]:
        print(f"\n================ PROBE: {name} ({ckpt_path}) ================", flush=True)
        memt, cfg, meta = load_checkpoint_manager(ckpt_path, dev, compute_dt)
        report: dict[str, Any] = {"meta": meta}

        # --- Build N=10 and N=30 states (normal write) ---
        st_10 = memt.init_states(1, dev)
        slot_counts_10 = torch.zeros(cfg.num_slots, dtype=torch.float32)
        w_acts_10: list[float] = []
        fact_slots_10: list[dict[int, int]] = []
        for i in range(10):
            st_10, wa, s_idxs = commit_cached(memt, st_10, fact_cache[i], use_value_mask=False)
            w_acts_10.append(wa)
            fact_slots_10.append({idx: s_i for idx, s_i in zip(GLOBAL_LAYERS, s_idxs, strict=True)})
            for s_i in s_idxs:
                slot_counts_10[s_i] += 1.0

        st_30 = {k: v.clone() for k, v in st_10.items()}
        for i in range(10, 30):
            st_30, _, _ = commit_cached(memt, st_30, fact_cache[i], use_value_mask=False)

        # --- Probe 2 (H2): Self-Projection & K-V Collinearity ---
        h2_proj = compute_self_projection_metrics(st_10, cfg.rls_lambda, cfg.pop_dof_thr)
        kv_cos_list: list[float] = []
        for i in range(10):
            for idx in GLOBAL_LAYERS:
                h, k_nope, v_nat = fact_cache[i]["feats"][idx]
                K_all, V_all = memt.blocks[str(idx)].project_kv(h, k_nope, v_nat)  # [1, T, G, D]
                kv_cos_list.append(float(F.cosine_similarity(K_all, V_all, dim=-1).mean().item()))
        h2_proj["mean_cos_K_V_after_lora"] = round(sum(kv_cos_list) / max(1, len(kv_cos_list)), 4)
        report["probe2_self_projection_H2"] = h2_proj
        print(
            f"[Probe 2 H2] asym(||S-ST||/||S||)={h2_proj['asym_ratio_S_minus_ST']:.4f} | "
            f"||S-(I-lamA)||/||I-lamA||={h2_proj['rel_err_S_vs_I_minus_lamA']:.4f} | "
            f"cos(K,V)={h2_proj['mean_cos_K_V_after_lora']:.4f}",
            flush=True,
        )

        # --- Probe 3 (H1): Subspace Alignment r_self / r_other_max & Oracle Key Readout ---
        single_states: list[dict[int, MemTv23State]] = []
        for i in range(10):
            st_i, _, _ = commit_cached(memt, memt.init_states(1, dev), fact_cache[i], use_value_mask=False)
            single_states.append(st_i)

        r_self_list: list[float] = []
        r_other_max_list: list[float] = []
        r_other_mean_list: list[float] = []
        r_ratio_list: list[float] = []
        for i in range(10):
            r_scores: list[float] = []
            for j in range(10):
                layer_rs: list[float] = []
                for idx in GLOBAL_LAYERS:
                    h_q, q_nope = q_feats_10[i][idx]
                    blk = memt.blocks[str(idx)]
                    Q = blk.project_q(h_q, q_nope)  # [1, 1, Hq, D] unit-norm
                    A_j = single_states[j][idx].A  # [1, G, D, D]
                    pop = single_states[j][idx].dof > cfg.pop_dof_thr
                    Aq = torch.einsum("bgde,bthe->bthgd", A_j, Q)
                    qAq = (Q.unsqueeze(3) * Aq).sum(dim=-1)  # [1, 1, Hq, G]
                    lev = (1.0 - cfg.rls_lambda * qAq).clamp(0.0, 1.0)
                    lev_m = lev.masked_fill(~pop.view(1, 1, 1, cfg.num_slots), -1.0)
                    layer_rs.append(float(lev_m.max(dim=-1).values.mean().item()))
                r_scores.append(sum(layer_rs) / len(layer_rs))
            rs = r_scores[i]
            others = [r_scores[j] for j in range(10) if j != i]
            rmax = max(others)
            rmean = sum(others) / len(others)
            r_self_list.append(rs)
            r_other_max_list.append(rmax)
            r_other_mean_list.append(rmean)
            r_ratio_list.append(rs / max(rmax, 1e-6))

        # Oracle write-key readout vs real query readout in N=10 combined state
        oracle_k_cos: list[float] = []
        real_q_cos: list[float] = []
        real_q_self_cos: list[float] = []
        oracle_nn_hits = 0
        real_q_nn_hits = 0
        # Collect mean value-span K and V vectors per fact per layer
        fact_k_vecs: list[dict[int, torch.Tensor]] = []
        fact_v_vecs: list[dict[int, torch.Tensor]] = []
        for i in range(10):
            vm = fact_cache[i]["val_mask"][0] > 0.5  # [T]
            kv_k: dict[int, torch.Tensor] = {}
            kv_v: dict[int, torch.Tensor] = {}
            for idx in GLOBAL_LAYERS:
                h, k_nope, v_nat = fact_cache[i]["feats"][idx]
                K_all, V_all = memt.blocks[str(idx)].project_kv(h, k_nope, v_nat)  # [1, T, G, D]
                if vm.any():
                    k_m = K_all[0, vm].mean(dim=0)  # [G, D]
                    v_m = V_all[0, vm].mean(dim=0)  # [G, D]
                else:
                    k_m = K_all[0, -1]
                    v_m = V_all[0, -1]
                kv_k[idx] = F.normalize(k_m, p=2, dim=-1)
                kv_v[idx] = F.normalize(v_m, p=2, dim=-1)
            fact_k_vecs.append(kv_k)
            fact_v_vecs.append(kv_v)

        for i in range(10):
            # Average cosine over layers (taking best slot per fact for G>1)
            o_sims = [0.0] * 10
            q_sims = [0.0] * 10
            for idx in GLOBAL_LAYERS:
                S_10 = st_10[idx].S[0].float()  # [G, D, D]
                # Oracle readout: S_g @ k_i -> [G, D]
                k_i = fact_k_vecs[i][idx]  # [G, D]
                r_oracle = torch.einsum("gde,ge->gd", S_10, k_i)  # [G, D]
                # Use the exact slot index where fact i was committed
                best_g = fact_slots_10[i][idx]
                r_o_vec = r_oracle[best_g]
                for j in range(10):
                    o_sims[j] += float(
                        F.cosine_similarity(r_o_vec.unsqueeze(0), fact_v_vecs[j][idx][best_g].unsqueeze(0)).item()
                    )

                # Real query readout: mean over Hq and slots weighted by readout alpha
                h_q, q_nope = q_feats_10[i][idx]
                blk = memt.blocks[str(idx)]
                Q = blk.project_q(h_q, q_nope)  # [1, 1, Hq, D]
                R_all = torch.einsum("bgde,bthe->bthgd", st_10[idx].S, Q)[0, 0]  # [Hq, G, D]
                r_q_vec = R_all[:, best_g, :].mean(dim=0)  # [D]
                q_mean_vec = Q[0, 0].mean(dim=0)
                real_q_self_cos.append(
                    float(F.cosine_similarity(r_q_vec.unsqueeze(0), q_mean_vec.unsqueeze(0)).item())
                )
                for j in range(10):
                    q_sims[j] += float(
                        F.cosine_similarity(r_q_vec.unsqueeze(0), fact_v_vecs[j][idx][best_g].unsqueeze(0)).item()
                    )

            o_sims = [x / len(GLOBAL_LAYERS) for x in o_sims]
            q_sims = [x / len(GLOBAL_LAYERS) for x in q_sims]
            oracle_k_cos.append(o_sims[i])
            real_q_cos.append(q_sims[i])
            if int(max(range(10), key=lambda j: o_sims[j])) == i:
                oracle_nn_hits += 1
            if int(max(range(10), key=lambda j: q_sims[j])) == i:
                real_q_nn_hits += 1

        report["probe3_subspace_and_oracle_H1"] = {
            "r_self_mean": round(sum(r_self_list) / 10, 4),
            "r_other_max_mean": round(sum(r_other_max_list) / 10, 4),
            "r_other_mean": round(sum(r_other_mean_list) / 10, 4),
            "r_self_over_other_max": round(sum(r_ratio_list) / 10, 4),
            "oracle_key_cos_v_target": round(sum(oracle_k_cos) / 10, 4),
            "real_query_cos_v_target": round(sum(real_q_cos) / 10, 4),
            "real_query_cos_Sq_vs_q": round(sum(real_q_self_cos) / max(1, len(real_q_self_cos)), 4),
            "oracle_key_nn_acc_N10": round(oracle_nn_hits / 10.0, 4),
            "real_query_nn_acc_N10": round(real_q_nn_hits / 10.0, 4),
        }
        p3 = report["probe3_subspace_and_oracle_H1"]
        print(
            f"[Probe 3 H1] r_self/r_other_max={p3['r_self_over_other_max']:.4f} "
            f"({p3['r_self_mean']:.4f} vs {p3['r_other_max_mean']:.4f}) | "
            f"Oracle-K NN={p3['oracle_key_nn_acc_N10']*100:.0f}% (cos={p3['oracle_key_cos_v_target']:.3f}) vs "
            f"Real-Q NN={p3['real_query_nn_acc_N10']*100:.0f}% (cos={p3['real_query_cos_v_target']:.3f}, "
            f"cos(Sq,q)={p3['real_query_cos_Sq_vs_q']:.3f})",
            flush=True,
        )

        # --- Probe 1 (Eval Skeptic): Clean Harness (max_new=48, strict match, 3-way abstain, AUROC) ---
        hg_pos_n1, lev_pos_n1 = [], []
        n1_strict_hits = 0
        for i in range(10):
            pred, hg, _lam, lev = generate_with_memt(memt, facts[i]["query"], single_states[i], max_new=args.max_new)
            hg_pos_n1.append(hg)
            lev_pos_n1.append(lev)
            n1_strict_hits += int(strict_value_match(facts[i]["val"], pred))

        hg_pos_n10, lev_pos_n10 = [], []
        n10_strict_hits = 0
        n10_examples = []
        for i in range(10):
            pred, hg, _lam, lev = generate_with_memt(memt, facts[i]["query"], st_10, max_new=args.max_new)
            hg_pos_n10.append(hg)
            lev_pos_n10.append(lev)
            ok = strict_value_match(facts[i]["val"], pred)
            n10_strict_hits += int(ok)
            if len(n10_examples) < 4:
                n10_examples.append({"val": facts[i]["val"], "pred": pred, "strict_ok": ok, "hg": hg, "lev": lev})

        stored_vals_30 = [facts[i]["val"] for i in range(30)]
        hg_neg_unrel, lev_neg_unrel = [], []
        unrel_counts = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
        unrel_samples = []
        for u in unrelated:
            pred, hg, _lam, lev = generate_with_memt(memt, u["natural_query"], st_30, max_new=args.max_new)
            hg_neg_unrel.append(hg)
            lev_neg_unrel.append(lev)
            cls = classify_abstain_response(pred, stored_vals_30)
            unrel_counts[cls] += 1
            if len(unrel_samples) < 4:
                unrel_samples.append({"subtype": u["subtype"], "pred": pred, "cls": cls, "hg": hg, "lev": lev})

        empty_st = memt.init_states(1, dev)
        empty_counts = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
        hg_empty = []
        for e in empty_qs:
            pred, hg, _lam, _lev = generate_with_memt(memt, e["natural_query"], empty_st, max_new=args.max_new)
            hg_empty.append(hg)
            cls = classify_abstain_response(pred, [])
            empty_counts[cls] += 1

        # Also check spot-20 basic/abstain strict re-scoring on empty + unrelated rows
        spot_recheck = []
        for r in spot_rows:
            if r["id"] in ("spot_00001", "spot_00004", "spot_00016", "spot_00019"):
                if r["context"]:
                    c_ids, vm = encode_context_with_spans(r["context"], r["value_spans"])
                    fc_s = {"ctx_ids": c_ids, "val_mask": vm, "feats": extract_context_features(c_ids)}
                    st_s, _, _ = commit_cached(memt, memt.init_states(1, dev), fc_s, use_value_mask=False)
                else:
                    st_s = empty_st
                pred, hg, _lam, lev = generate_with_memt(memt, r["query"], st_s, max_new=args.max_new)
                spot_recheck.append(
                    {
                        "id": r["id"],
                        "category": r["category"],
                        "answer": r["answer"],
                        "pred": pred,
                        "strict_ok": strict_value_match(r["answer"], pred)
                        if not r["abstain"]
                        else (classify_abstain_response(pred, []) == "abstained"),
                        "hg": hg,
                        "lev": lev,
                    }
                )

        report["probe1_clean_eval_and_auroc"] = {
            "n1_strict_recall": round(n1_strict_hits / 10.0, 4),
            "n10_strict_recall": round(n10_strict_hits / 10.0, 4),
            "n10_w_act": round(sum(w_acts_10) / 10.0, 4),
            "n10_H_write": compute_write_entropy(slot_counts_10),
            "n10_examples": n10_examples,
            "auroc_hg_n1_vs_unrel30": compute_auroc(hg_pos_n1, hg_neg_unrel),
            "auroc_hg_n10_vs_unrel30": compute_auroc(hg_pos_n10, hg_neg_unrel),
            "auroc_lev_n1_vs_unrel30": compute_auroc(lev_pos_n1, lev_neg_unrel),
            "auroc_lev_n10_vs_unrel30": compute_auroc(lev_pos_n10, lev_neg_unrel),
            "hg_quantiles": {
                "pos_n1": summarize_quantiles(hg_pos_n1),
                "pos_n10": summarize_quantiles(hg_pos_n10),
                "neg_unrel30": summarize_quantiles(hg_neg_unrel),
                "empty_n0": summarize_quantiles(hg_empty),
            },
            "lev_quantiles": {
                "pos_n1": summarize_quantiles(lev_pos_n1),
                "pos_n10": summarize_quantiles(lev_pos_n10),
                "neg_unrel30": summarize_quantiles(lev_neg_unrel),
            },
            "unrelated_n30_3way": {
                k: round(v / max(1, len(unrelated)), 4) for k, v in unrel_counts.items()
            },
            "unrelated_samples": unrel_samples,
            "empty_n0_3way": {
                k: round(v / max(1, len(empty_qs)), 4) for k, v in empty_counts.items()
            },
            "spot_recheck": spot_recheck,
        }
        p1 = report["probe1_clean_eval_and_auroc"]
        print(
            f"[Probe 1 Eval] N=1 strict={p1['n1_strict_recall']*100:.0f}% | "
            f"N=10 strict={p1['n10_strict_recall']*100:.0f}% | "
            f"AUROC(hg N10/unrel)={p1['auroc_hg_n10_vs_unrel30']} | "
            f"AUROC(lev N10/unrel)={p1['auroc_lev_n10_vs_unrel30']} | "
            f"Unrel30={p1['unrelated_n30_3way']} | Empty0={p1['empty_n0_3way']}",
            flush=True,
        )

        # --- Probe 4 (H2/H3): Value-Span-Only Hard Write Mask + rls_lambda Sweep ---
        sweep_rows = []
        orig_lam = cfg.rls_lambda
        for lam in (1e-3, 1e-2, 1e-1):
            for use_vm in (False, True):
                for idx in GLOBAL_LAYERS:
                    memt.blocks[str(idx)].rls_lambda = lam
                st_sw = memt.init_states(1, dev)
                wa_sw = []
                for i in range(10):
                    st_sw, wa, _ = commit_cached(memt, st_sw, fact_cache[i], use_value_mask=use_vm)
                    wa_sw.append(wa)
                hits_sw = 0
                hg_sw, lev_sw = [], []
                for i in range(10):
                    pred, hg, _lm, lev = generate_with_memt(memt, facts[i]["query"], st_sw, max_new=args.max_new)
                    hits_sw += int(strict_value_match(facts[i]["val"], pred))
                    hg_sw.append(hg)
                    lev_sw.append(lev)
                diags = [compute_matrix_diagnostics(st_sw[idx]) for idx in GLOBAL_LAYERS]
                row = {
                    "rls_lambda": lam,
                    "value_mask_only": use_vm,
                    "w_act": round(sum(wa_sw) / 10.0, 4),
                    "n10_strict_recall": round(hits_sw / 10.0, 4),
                    "mean_hg": round(sum(hg_sw) / 10.0, 4),
                    "mean_lev": round(sum(lev_sw) / 10.0, 4),
                    "erank": round(sum(d["erank"] for d in diags) / len(diags), 2),
                    "dof_mean": round(sum(d["dof_mean"] for d in diags) / len(diags), 2),
                }
                sweep_rows.append(row)
                print(
                    f"[Probe 4 Sweep] lam={lam:<5g} val_only={use_vm!s:<5s} | "
                    f"w_act={row['w_act']*100:4.1f}% | N=10={row['n10_strict_recall']*100:4.0f}% | "
                    f"erank={row['erank']:5.1f} dof={row['dof_mean']:4.1f} lev={row['mean_lev']:.3f}",
                    flush=True,
                )
        for idx in GLOBAL_LAYERS:
            memt.blocks[str(idx)].rls_lambda = orig_lam
        report["probe4_valmask_and_lambda_sweep"] = sweep_rows
        return report

    # ==================== RUN PROBES ON STEP 1b AND STEP 2 ====================
    results: dict[str, Any] = {
        "model": MID,
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": str(compute_dt),
        "max_new": args.max_new,
        "checkpoints": {},
    }

    for label, path in (("step1b_G1", args.step1b_ckpt), ("step2_G4", args.step2_ckpt)):
        results["checkpoints"][label] = probe_checkpoint(label, path)

    # ==================== PROBE 5: ZERO-TRAINING UPPER BOUNDS ====================
    print("\n================ PROBE 5: ZERO-TRAINING UPPER BOUNDS ================", flush=True)
    # 5A. Base Model Oracle Prompt (all 10 facts in context)
    oracle_ctx = "\n".join(facts[i]["context"] for i in range(10))
    oracle_hits = 0
    for i in range(10):
        pred = generate_base_prompt(
            [
                {"role": "user", "content": oracle_ctx},
                {"role": "assistant", "content": "了解、覚えたよ。"},
                {"role": "user", "content": facts[i]["query"]},
            ],
            max_new=args.max_new,
        )
        oracle_hits += int(strict_value_match(facts[i]["val"], pred))

    # 5B. Base Model Empty (N=0) and Oracle-Context Unrelated (N=10) abstention
    base_empty = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
    for e in empty_qs:
        pred = generate_base_prompt([{"role": "user", "content": e["natural_query"]}], max_new=args.max_new)
        base_empty[classify_abstain_response(pred, [])] += 1

    base_unrel = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
    stored_vals_10 = [facts[i]["val"] for i in range(10)]
    for u in unrelated[:10]:
        pred = generate_base_prompt(
            [
                {"role": "user", "content": oracle_ctx},
                {"role": "assistant", "content": "了解、覚えたよ。"},
                {"role": "user", "content": u["natural_query"]},
            ],
            max_new=args.max_new,
        )
        base_unrel[classify_abstain_response(pred, stored_vals_10)] += 1

    # 5C. Zero-Training Discrete Global-8 MQA KV Softmax Cassette (N=10)
    # Cache raw Global-8 (k_nope, v_nat) for all 10 facts -> ~200 tokens = ~3.2 MiB fp16!
    kv_cassette_res: dict[str, Any] = {}
    try:
        cat_k: dict[int, torch.Tensor] = {}
        cat_v: dict[int, torch.Tensor] = {}
        total_kv_toks = 0
        for idx in GLOBAL_LAYERS:
            ks = [fact_cache[i]["feats"][idx][1] for i in range(10)]  # list of [1, T_i, 1, 512]
            vs = [fact_cache[i]["feats"][idx][2] for i in range(10)]
            cat_k[idx] = torch.cat(ks, dim=1).squeeze(2).float()  # [1, T_tot, 512]
            cat_v[idx] = torch.cat(vs, dim=1).squeeze(2).float()  # [1, T_tot, 512]
        total_kv_toks = int(cat_k[GLOBAL_LAYERS[0]].shape[1])
        kv_bytes_fp16 = len(GLOBAL_LAYERS) * 2 * total_kv_toks * 512 * 2

        for alpha_mix in (0.15, 0.35):
            kv_hits = 0
            kv_examples = []
            for i in range(10):
                cur_ids = tok(
                    render([{"role": "user", "content": facts[i]["query"]}], add_gen=True),
                    add_special_tokens=False,
                    return_tensors="pt",
                )["input_ids"].to(dev)
                q_c: dict[int, torch.Tensor] = {}
                handles = []

                def make_ap(idx: int, qc: dict[int, torch.Tensor] = q_c):
                    def _pre(mod, args_h, kwargs_h):
                        h = kwargs_h.get("hidden_states", args_h[0] if args_h else None)
                        qn, _, _ = compute_backbone_qkv(mod, h)
                        qc[idx] = qn.float()

                    return _pre

                def make_op(idx: int, am: float = alpha_mix, qc: dict[int, torch.Tensor] = q_c):
                    def _pre_o(_mod, args_h):
                        attn_pre_o = args_h[0]
                        bsz, slen, _ = attn_pre_o.shape
                        attn_4d = attn_pre_o.view(bsz, slen, 16, 512)
                        q_f = qc[idx]  # [1, T, 16, 512]
                        k_f = cat_k[idx]  # [1, M, 512]
                        v_f = cat_v[idx]  # [1, M, 512]
                        scores = torch.einsum("bthd,bmd->bthm", q_f, k_f) / (512.0**0.5)
                        w = F.softmax(scores, dim=-1)
                        r_kv = torch.einsum("bthm,bmd->bthd", w, v_f).to(attn_4d.dtype)
                        mixed = (1.0 - am) * attn_4d + am * r_kv
                        return (mixed.reshape(bsz, slen, 16 * 512),) + args_h[1:]

                    return _pre_o

                for idx in GLOBAL_LAYERS:
                    handles.append(
                        tf_layers[idx].self_attn.register_forward_pre_hook(make_ap(idx), with_kwargs=True)
                    )
                    handles.append(
                        tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_op(idx))
                    )
                gen_toks = []
                try:
                    for _ in range(args.max_new):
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
                ok = strict_value_match(facts[i]["val"], pred)
                kv_hits += int(ok)
                if len(kv_examples) < 3:
                    kv_examples.append({"val": facts[i]["val"], "pred": pred, "strict_ok": ok})
            kv_cassette_res[f"alpha_{alpha_mix}"] = {
                "n10_strict_recall": round(kv_hits / 10.0, 4),
                "examples": kv_examples,
            }
            print(
                f"[Probe 5C Global-8 KV Softmax] alpha={alpha_mix} | N=10 strict={kv_hits*10}% | "
                f"kv_toks={total_kv_toks} ({kv_bytes_fp16/(1024**2):.2f} MiB fp16)",
                flush=True,
            )
        kv_cassette_res["kv_tokens_N10"] = total_kv_toks
        kv_cassette_res["kv_mib_fp16_N10"] = round(kv_bytes_fp16 / (1024**2), 3)
    except (RuntimeError, ValueError, KeyError, IndexError) as exc:
        kv_cassette_res["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[Probe 5C ERROR] {kv_cassette_res['error']}", flush=True)

    results["probe5_upper_bounds"] = {
        "base_oracle_prompt_n10_strict_recall": round(oracle_hits / 10.0, 4),
        "base_empty_n0_3way": {k: round(v / max(1, len(empty_qs)), 4) for k, v in base_empty.items()},
        "base_oracle_prompt_unrel10_3way": {k: round(v / 10.0, 4) for k, v in base_unrel.items()},
        "global8_nope_kv_softmax_zero_train": kv_cassette_res,
    }
    print(
        f"[Probe 5A/B Base Oracle] N=10 strict={oracle_hits*10}% | "
        f"Empty0={results['probe5_upper_bounds']['base_empty_n0_3way']} | "
        f"Unrel10={results['probe5_upper_bounds']['base_oracle_prompt_unrel10_3way']}",
        flush=True,
    )

    results["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"DONE! Saved {args.out_json} elapsed={results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
