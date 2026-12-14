"""MYN-MemTv2 Kill Test 3 (Issue #10): LSM-Tree Hybrid Updates & Coarse-Grained CacheBlend.

Verifies the two practical memory-update / multi-cassette paths remaining after Kill Test 1 & 2:
  Part A: LSM-Tree Hybrid Update on Quantized Full-48 Base KV (N_base=100, ~3.6k tok noisy)
    - Compiles a frozen static base cassette once (chunk_size=512) in BF16, q8_0, and q4_0.
    - Appends two live multi-turn delta waves on top of the frozen base KV:
        Wave 1: +10 new facts + 6 overwrites (2 Head / 2 Mid / 2 Tail) + chatter.
        Wave 2: +10 new facts + 6 second-step overwrites + 6 fresh overwrites + chatter.
    - Measures:
        * Base retention (n=36 untouched facts across Head/Mid/Tail)
        * New delta recall (n=20 newly added facts)
        * Overwrite priority (n=12: 6 single-overwrite + 6 double-overwrite) & stale leak
        * Delta append latency (ms) vs full re-compaction latency (s)

  Part B: Coarse-Grained Topic Cassettes (M=3 x 15 facts = 45 facts) + Lightweight CacheBlend
    - Tests whether coarse-grained BOS-anchored independent cassettes (15 facts/cassette)
      recover from Stage A0.5's fine-grained concat collapse (20-50%), and whether
      recomputing only the first K boundary tokens (K=8, K=24) per cassette seam + live
      footer closes the gap to the Single-Prefill Oracle.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import torch

from colab_kill_test_1_swa_bench import (
    NOISE_FILLER_LINES,
    OVERWRITE_POOL,
    build_memory_text,
    sample_stratified_indices,
    summarize_rate,
)
from colab_kill_test_2_kv_quant_rag import quantize_dynamic_cache
from colab_phase0_diagnostic import strict_value_match
from colab_stage_a0_5_bos_cassette import resolve_rotary_emb_per_layer
from kv_cassette import (
    clone_cache,
    concat_kv_cassettes,
    get_cache_kv,
    get_cache_seq_len,
    get_num_cache_layers,
    set_cache_kv,
    slice_cache,
)

MID = "google/gemma-4-12B-it"
BENCH_PATH = "/content/scaling_bench.json"


def build_lsm_delta_waves(
    base_facts: list[dict[str, Any]],
    new_facts_w1: list[dict[str, Any]],
    new_facts_w2: list[dict[str, Any]],
    stratified: dict[str, list[int]],
) -> tuple[str, str, list[dict[str, Any]], list[int]]:
    """Construct Wave 1 & Wave 2 delta texts, overwrite eval items, and untouched base indices.

    Overwrite plan (12 facts total, 4 per Head/Mid/Tail):
      - First 2 per bucket (6 total): overwritten in Wave 1 AND overwritten again in Wave 2 (double).
      - Next 2 per bucket (6 total): overwritten in Wave 2 only (single).
    Untouched base eval set: remaining 12 per bucket (36 total).
    """
    double_targets: list[tuple[str, dict[str, Any]]] = []
    single_targets: list[tuple[str, dict[str, Any]]] = []
    untouched_indices: list[int] = []

    for bucket in ("head", "mid", "tail"):
        idxs = stratified[bucket]
        for idx in idxs[:2]:
            double_targets.append((bucket, base_facts[idx]))
        for idx in idxs[2:4]:
            single_targets.append((bucket, base_facts[idx]))
        untouched_indices.extend(idxs[4:16])

    pool_cursor: dict[str, int] = {}

    def pick_pair(attr: str, orig_val: str) -> tuple[str, str]:
        pool = OVERWRITE_POOL.get(attr, [("新候補A", "新候補B")])
        cur = pool_cursor.get(attr, 0)
        v1, v2 = pool[cur % len(pool)]
        pool_cursor[attr] = cur + 1
        if v1 == orig_val:
            v1 = f"{v1}改"
        if v2 == orig_val or v2 == v1:
            v2 = f"{v2}特選"
        return v1, v2

    w1_lines: list[str] = ["新しい出来事と変更点を伝えるね。"]
    w2_lines: list[str] = ["さらに最新の追加と変更点があるよ。"]
    ow_items: list[dict[str, Any]] = []

    for i, f in enumerate(new_facts_w1):
        w1_lines.append(f["context"])
        if (i + 1) % 5 == 0:
            w1_lines.append(NOISE_FILLER_LINES[i % len(NOISE_FILLER_LINES)])

    for i, (bucket, f) in enumerate(double_targets):
        v1, v2 = pick_pair(f["attr"], f["val"])
        ctx1 = f["context"].replace(f["val"], v1, 1) if f["val"] in f["context"] else f"{f['name']}は{v1}に変更。"
        ctx2 = f["context"].replace(f["val"], v2, 1) if f["val"] in f["context"] else f"{f['name']}はさらに{v2}に変更。"
        w1_lines.append(f"変更があって、{ctx1}")
        w2_lines.append(f"さらに最新情報として、{ctx2}")
        ow_items.append(
            {
                "kind": "double_overwrite",
                "bucket": bucket,
                "idx": f["idx"],
                "name": f["name"],
                "orig_val": f["val"],
                "v1": v1,
                "latest_val": v2,
                "query": f["query"],
            }
        )

    for i, f in enumerate(new_facts_w2):
        w2_lines.append(f["context"])
        if (i + 1) % 5 == 0:
            w2_lines.append(NOISE_FILLER_LINES[(i + 4) % len(NOISE_FILLER_LINES)])

    for i, (bucket, f) in enumerate(single_targets):
        v1, _v2 = pick_pair(f["attr"], f["val"])
        ctx1 = f["context"].replace(f["val"], v1, 1) if f["val"] in f["context"] else f"{f['name']}は{v1}に変更。"
        w2_lines.append(f"最新情報なんだけど、{ctx1}")
        ow_items.append(
            {
                "kind": "single_overwrite",
                "bucket": bucket,
                "idx": f["idx"],
                "name": f["name"],
                "orig_val": f["val"],
                "v1": "",
                "latest_val": v1,
                "query": f["query"],
            }
        )

    return "\n".join(w1_lines), "\n".join(w2_lines), ow_items, untouched_indices


def replace_cache_span(
    target_cache: Any,
    replacement_cache: Any,
    start: int,
    length: int,
) -> Any:
    """Replace token slice [start : start + length] in target_cache using the tail of replacement_cache."""
    out = clone_cache(target_cache)
    n_layers = get_num_cache_layers(out)
    for i in range(n_layers):
        tk, tv = get_cache_kv(out, i)
        rk, rv = get_cache_kv(replacement_cache, i)
        # Take the last `length` newly computed tokens from replacement_cache
        new_k = rk[:, :, -length:, :]
        new_v = rv[:, :, -length:, :]
        tk[:, :, start : start + length, :] = new_k
        tv[:, :, start : start + length, :] = new_v
        orig_cum = None
        if hasattr(out, "layers"):
            orig_cum = getattr(out.layers[i], "cumulative_length", None)
        set_cache_kv(out, i, tk, tv, total_seq_len=orig_cum)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Kill Test 3: LSM-Tree Hybrid Updates & Coarse CacheBlend")
    parser.add_argument("--bench-path", default=BENCH_PATH)
    parser.add_argument("--out-json", default="/content/kill_test_3_lsm_and_blend_result.json")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--max-new", type=int, default=32)
    args, _unknown = parser.parse_known_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    dev = torch.device("cuda")
    compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dt,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(
        MID, quantization_config=bnb, device_map="auto", dtype=compute_dt
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    tf_layers = lm.layers
    rot_per_layer, _layer_types = resolve_rotary_emb_per_layer(model, lm, tf_layers)

    stop_ids = {tok.eos_token_id}
    for tok_str in ("<end_of_turn>", "<turn|>"):
        tid = tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    def render_messages(msgs: list[dict[str, str]], add_gen: bool = True) -> str:
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)

    def encode_ids(text: str) -> torch.Tensor:
        return tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)

    _sent_mem = "__MEMT_MEM_SENTINEL__"
    _sent_delta = "__MEMT_DELTA_SENTINEL__"
    _sent_q = "__MEMT_Q_SENTINEL__"

    # Extract exact turn delimiters for 1-turn base, appended delta turn, and query turn
    m1 = [
        {"role": "user", "content": _sent_mem},
        {"role": "assistant", "content": "了解、覚えたよ。"},
    ]
    m2 = m1 + [
        {"role": "user", "content": _sent_delta},
        {"role": "assistant", "content": "了解、最新の情報として覚えたよ。"},
    ]
    m3 = m2 + [{"role": "user", "content": _sent_q}]
    s1 = render_messages(m1, add_gen=False)
    s2 = render_messages(m2, add_gen=False)
    s3 = render_messages(m3, add_gen=True)
    assert s2.startswith(s1) and s3.startswith(s2)
    hdr_str, ftr_str = s1.split(_sent_mem, 1)
    delta_turn_tmpl = s2[len(s1) :]
    query_turn_tmpl = s3[len(s2) :]

    @torch.no_grad()
    def chunked_prefill(text: str, chunk_size: int = 512) -> tuple[Any, int, float, float]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        p_ids = encode_ids(text)
        slen = int(p_ids.shape[1])
        cache = None
        torch.cuda.synchronize(dev)
        t_s = time.perf_counter()
        for start in range(0, slen, chunk_size):
            chunk_ids = p_ids[:, start : start + chunk_size]
            c_len = int(chunk_ids.shape[1])
            cpos = torch.arange(start, start + c_len, device=dev, dtype=torch.long)
            out = model(input_ids=chunk_ids, past_key_values=cache, cache_position=cpos, use_cache=True)
            cache = out.past_key_values
            del out
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t_s
        peak_mib = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
        return cache, slen, round(dt, 4), peak_mib

    @torch.no_grad()
    def append_text_to_cache(base_cache: Any, base_len: int, append_text: str) -> tuple[Any, int, float]:
        a_ids = encode_ids(append_text)
        a_len = int(a_ids.shape[1])
        work = clone_cache(base_cache)
        cpos = torch.arange(base_len, base_len + a_len, device=dev, dtype=torch.long)
        torch.cuda.synchronize(dev)
        t_s = time.perf_counter()
        out = model(input_ids=a_ids, past_key_values=work, cache_position=cpos, use_cache=True)
        torch.cuda.synchronize(dev)
        dt_ms = round((time.perf_counter() - t_s) * 1000.0, 2)
        return out.past_key_values, base_len + a_len, dt_ms

    @torch.no_grad()
    def append_ids_to_cache(base_cache: Any, base_len: int, a_ids: torch.Tensor) -> Any:
        a_len = int(a_ids.shape[1])
        work = clone_cache(base_cache)
        cpos = torch.arange(base_len, base_len + a_len, device=dev, dtype=torch.long)
        out = model(input_ids=a_ids, past_key_values=work, cache_position=cpos, use_cache=True)
        return out.past_key_values

    @torch.no_grad()
    def generate_from_cache(base_cache: Any, prefix_len: int, query_str: str) -> tuple[str, float]:
        suffix = query_turn_tmpl.replace(_sent_q, query_str)
        q_ids = encode_ids(suffix)
        q_len = int(q_ids.shape[1])
        work = clone_cache(base_cache)
        cpos = torch.arange(prefix_len, prefix_len + q_len, device=dev, dtype=torch.long)
        gen_toks: list[int] = []
        torch.cuda.synchronize(dev)
        t_q = time.perf_counter()
        out = model(input_ids=q_ids, past_key_values=work, cache_position=cpos, use_cache=True)
        next_id = int(out.logits[0, -1].argmax().item())
        torch.cuda.synchronize(dev)
        ttft_ms = round((time.perf_counter() - t_q) * 1000.0, 2)

        cur_pos = prefix_len + q_len
        for _ in range(args.max_new):
            if next_id in stop_ids:
                break
            gen_toks.append(next_id)
            step_ids = torch.tensor([[next_id]], device=dev, dtype=torch.long)
            step_cpos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
            out = model(input_ids=step_ids, past_key_values=work, cache_position=step_cpos, use_cache=True)
            cur_pos += 1
            next_id = int(out.logits[0, -1].argmax().item())
        return tok.decode(gen_toks, skip_special_tokens=True).strip(), ttft_ms

    bench = json.load(open(args.bench_path, encoding="utf-8"))
    all_facts: list[dict[str, Any]] = bench["facts"]

    results: dict[str, Any] = {
        "model": MID,
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": str(compute_dt),
        "part_a_lsm_hybrid_update": {},
        "part_b_coarse_cacheblend": {},
    }

    # =========================================================================
    # Part A: LSM-Tree Hybrid Update on Frozen Quantized Base KV (N_base=100)
    # =========================================================================
    base_facts = all_facts[:100]
    new_w1 = all_facts[100:110]
    new_w2 = all_facts[110:120]
    strat_base = sample_stratified_indices(100, per_bucket=16)

    base_mem_text = build_memory_text(base_facts, noise_every=2, noise_lines_per_gap=2)
    w1_text, w2_text, ow_items, untouched_idxs = build_lsm_delta_waves(
        base_facts, new_w1, new_w2, strat_base
    )

    base_prefix_str = f"{hdr_str}{base_mem_text}{ftr_str}"
    base_bf16, base_len, base_psec, base_peak = chunked_prefill(base_prefix_str, chunk_size=args.chunk_size)
    base_q8, q8_stats = quantize_dynamic_cache(base_bf16, bits=8, group_size=32)
    base_q4, q4_stats = quantize_dynamic_cache(base_bf16, bits=4, group_size=32)

    w1_turn_str = delta_turn_tmpl.replace(_sent_delta, w1_text)
    w2_turn_str = delta_turn_tmpl.replace(_sent_delta, w2_text)
    w1_toks = int(encode_ids(w1_turn_str).shape[1])
    w2_toks = int(encode_ids(w2_turn_str).shape[1])

    print(
        f"\n[KT3-A] Base N=100 ({base_len} tok, prefill={base_psec}s, peak={base_peak} MiB) "
        f"+ Wave1 ({w1_toks} tok) + Wave2 ({w2_toks} tok)"
    )

    part_a: dict[str, Any] = {
        "base_n_facts": 100,
        "base_tokens": base_len,
        "base_prefill_sec": base_psec,
        "base_peak_vram_mib": base_peak,
        "wave1_tokens": w1_toks,
        "wave2_tokens": w2_toks,
        "quant_stats": {"q8_0": q8_stats, "q4_0": q4_stats},
        "modes": {},
    }

    for mname, b_cache in (("full48_bf16_base", base_bf16), ("full48_q8_0_base", base_q8), ("full48_q4_0_base", base_q4)):
        c_w1, len_w1, dt1_ms = append_text_to_cache(b_cache, base_len, w1_turn_str)
        c_w2, len_w2, dt2_ms = append_text_to_cache(c_w1, len_w1, w2_turn_str)
        del c_w1

        # 1. Base retention (n=36 untouched facts)
        base_hits = 0
        base_fails = []
        ttfts: list[float] = []
        for idx in untouched_idxs:
            f = base_facts[idx]
            pred, ttft = generate_from_cache(c_w2, len_w2, f["query"])
            ttfts.append(ttft)
            if strict_value_match(f["val"], pred):
                base_hits += 1
            elif len(base_fails) < 6:
                base_fails.append({"idx": f["idx"], "name": f["name"], "expected": f["val"], "pred": pred[:80]})

        # 2. New delta facts (n=20: 10 Wave1 + 10 Wave2)
        new_hits = 0
        new_fails = []
        for f in new_w1 + new_w2:
            pred, ttft = generate_from_cache(c_w2, len_w2, f["query"])
            ttfts.append(ttft)
            if strict_value_match(f["val"], pred):
                new_hits += 1
            elif len(new_fails) < 6:
                new_fails.append({"idx": f["idx"], "name": f["name"], "expected": f["val"], "pred": pred[:80]})

        # 3. Overwrite priority (n=12: 6 single + 6 double)
        ow_hits = 0
        ow_stale = 0
        ow_fails = []
        for item in ow_items:
            pred, ttft = generate_from_cache(c_w2, len_w2, item["query"])
            ttfts.append(ttft)
            ok = strict_value_match(item["latest_val"], pred)
            stale = (not ok) and (
                strict_value_match(item["orig_val"], pred)
                or (bool(item["v1"]) and strict_value_match(item["v1"], pred))
            )
            if ok:
                ow_hits += 1
            if stale:
                ow_stale += 1
            if not ok:
                ow_fails.append(
                    {
                        "kind": item["kind"],
                        "name": item["name"],
                        "orig": item["orig_val"],
                        "latest": item["latest_val"],
                        "pred": pred[:80],
                        "stale": stale,
                    }
                )

        mres = {
            "total_tokens": len_w2,
            "wave1_append_ms": dt1_ms,
            "wave2_append_ms": dt2_ms,
            "speedup_vs_full_prefill": round((base_psec * 1000.0) / max(1.0, dt1_ms + dt2_ms), 2),
            "base_retention": summarize_rate(base_hits, len(untouched_idxs)),
            "new_delta_recall": summarize_rate(new_hits, len(new_w1) + len(new_w2)),
            "overwrite_latest": summarize_rate(ow_hits, len(ow_items)),
            "overwrite_stale_leak": summarize_rate(ow_stale, len(ow_items)),
            "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "base_failures": base_fails,
            "new_failures": new_fails,
            "overwrite_failures": ow_fails,
        }
        part_a["modes"][mname] = mres
        print(
            f"  [{mname}] append={dt1_ms:.0f}+{dt2_ms:.0f}ms ({mres['speedup_vs_full_prefill']}x faster) | "
            f"base={base_hits}/{len(untouched_idxs)} ({mres['base_retention']['rate']*100:.1f}%) | "
            f"new={new_hits}/20 ({mres['new_delta_recall']['rate']*100:.1f}%) | "
            f"overwrite={ow_hits}/12 ({mres['overwrite_latest']['rate']*100:.1f}%, stale={ow_stale}/12) | "
            f"ttft={mres['ttft_ms_median']}ms"
        )
        del c_w2
        torch.cuda.empty_cache()

    results["part_a_lsm_hybrid_update"] = part_a
    del base_bf16, base_q8, base_q4
    torch.cuda.empty_cache()

    # =========================================================================
    # Part B: Coarse-Grained Topic Cassettes (M=3 x 15 facts) + CacheBlend
    # =========================================================================
    coarse_facts = all_facts[:45]
    chunks_facts = [coarse_facts[0:15], coarse_facts[15:30], coarse_facts[30:45]]
    chunk_texts = ["\n".join(f["context"] for f in cf) + "\n" for cf in chunks_facts]

    # B0. Single-Prefill Oracle (all 45 facts together)
    full_coarse_text = "".join(chunk_texts).rstrip("\n")
    oracle_cache, oracle_len, oracle_psec, _ = chunked_prefill(
        f"{hdr_str}{full_coarse_text}{ftr_str}", chunk_size=args.chunk_size
    )

    # Shared BOS anchor (<bos> + turn header)
    anchor_ids = encode_ids(hdr_str)
    l_anchor = int(anchor_ids.shape[1])
    anchor_cache, _, _, _ = chunked_prefill(hdr_str, chunk_size=args.chunk_size)

    # Independently encode each coarse 15-fact cassette on top of shared anchor
    chunk_ids_list: list[torch.Tensor] = []
    chunk_slices: list[Any] = []
    for ct in chunk_texts:
        c_ids = encode_ids(ct)
        chunk_ids_list.append(c_ids)
        full_c = append_ids_to_cache(anchor_cache, l_anchor, c_ids)
        chunk_slices.append(slice_cache(full_c, l_anchor, None))
        del full_c

    cassettes_list = [anchor_cache] + chunk_slices
    enc_starts = [0] + [l_anchor] * len(chunk_slices)
    seam_offsets = [l_anchor]
    for cs in chunk_slices[:-1]:
        seam_offsets.append(seam_offsets[-1] + get_cache_seq_len(cs, 0))
    body_len = seam_offsets[-1] + get_cache_seq_len(chunk_slices[-1], 0)

    # B1. Pure RoPE concat + live footer (recompute_k = 0)
    concat_body_0 = concat_kv_cassettes(
        cassettes_list,
        apply_rope_shift=True,
        rotary_emb_per_layer=rot_per_layer,
        encoded_start_positions=enc_starts,
    )
    concat_k0, len_k0, dt_k0_ms = append_text_to_cache(concat_body_0, body_len, ftr_str)

    def build_cacheblend_cache(recompute_k: int) -> tuple[Any, int, float]:
        t_b = time.perf_counter()
        cur_cache = clone_cache(concat_body_0)
        # Recompute first `recompute_k` tokens at seam of Cassette 1 and Cassette 2
        for ci in (1, 2):
            seam_pos = seam_offsets[ci]
            c_ids = chunk_ids_list[ci]
            k_eff = min(recompute_k, int(c_ids.shape[1]))
            prefix_before_seam = slice_cache(cur_cache, 0, seam_pos)
            recomp_ids = c_ids[:, :k_eff]
            updated_prefix = append_ids_to_cache(prefix_before_seam, seam_pos, recomp_ids)
            cur_cache = replace_cache_span(cur_cache, updated_prefix, start=seam_pos, length=k_eff)
            del prefix_before_seam, updated_prefix
        final_c, final_len, _ = append_text_to_cache(cur_cache, body_len, ftr_str)
        torch.cuda.synchronize(dev)
        blend_ms = round((time.perf_counter() - t_b) * 1000.0, 2)
        del cur_cache
        return final_c, final_len, blend_ms

    concat_k8, len_k8, dt_k8_ms = build_cacheblend_cache(8)
    concat_k24, len_k24, dt_k24_ms = build_cacheblend_cache(24)

    def eval_coarse(cache: Any, plen: int) -> dict[str, Any]:
        per_cassette: dict[str, Any] = {}
        total_hits = 0
        total_n = 0
        edge_hits = 0
        edge_n = 0
        fails = []
        for ci, cf in enumerate(chunks_facts):
            hits = 0
            for fi, f in enumerate(cf):
                pred, _ = generate_from_cache(cache, plen, f["query"])
                ok = strict_value_match(f["val"], pred)
                if ok:
                    hits += 1
                elif len(fails) < 8:
                    fails.append({"cassette": ci, "pos_in_c": fi, "name": f["name"], "expected": f["val"], "pred": pred[:80]})
                if ci > 0 and fi < 2:
                    edge_n += 1
                    if ok:
                        edge_hits += 1
            per_cassette[f"cassette_{ci}"] = summarize_rate(hits, len(cf))
            total_hits += hits
            total_n += len(cf)
        return {
            "overall": summarize_rate(total_hits, total_n),
            "per_cassette": per_cassette,
            "seam_edge_facts": summarize_rate(edge_hits, edge_n),
            "sample_failures": fails,
        }

    part_b: dict[str, Any] = {
        "n_cassettes": 3,
        "facts_per_cassette": 15,
        "total_facts": 45,
        "anchor_tokens": l_anchor,
        "cassette_token_lens": [int(x.shape[1]) for x in chunk_ids_list],
        "oracle_prefill_sec": oracle_psec,
        "modes": {},
    }
    for mname, mc, ml, dms in (
        ("single_prefill_oracle", oracle_cache, oracle_len, round(oracle_psec * 1000.0, 2)),
        ("coarse_rope_k0", concat_k0, len_k0, dt_k0_ms),
        ("coarse_cacheblend_k8", concat_k8, len_k8, dt_k8_ms),
        ("coarse_cacheblend_k24", concat_k24, len_k24, dt_k24_ms),
    ):
        res = eval_coarse(mc, ml)
        res["assemble_ms"] = dms
        part_b["modes"][mname] = res
        pc = res["per_cassette"]
        print(
            f"[KT3-B] {mname}: {res['overall']['hits']}/45 ({res['overall']['rate']*100:.1f}%) "
            f"[C0={pc['cassette_0']['rate']*100:.0f}% C1={pc['cassette_1']['rate']*100:.0f}% C2={pc['cassette_2']['rate']*100:.0f}%] "
            f"seam_edge={res['seam_edge_facts']['hits']}/{res['seam_edge_facts']['n']} ({dms:.0f}ms)"
        )

    results["part_b_coarse_cacheblend"] = part_b
    results["elapsed_sec"] = round(time.time() - t0, 2)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[KT3] Saved results to {args.out_json} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
