"""MYN-MemTv2 Kill Test 2 (Issue #9): Full-48 KV Quantization + Chunked Prefill vs Text RAG.

Head-to-head comparison on the exact same hardware (Google Colab GPU) and backbone
(google/gemma-4-12B-it 4-bit NF4), using the same stratified Head/Mid/Tail (n=48)
Regime M (N=100, ~3.6k tok noisy) and Regime L (N=200, ~7.1k tok noisy) benchmarks
from Kill Test 1:
  1. Full-48 BF16 with Chunked Prefill (chunk_size=512): verifies whether peak VRAM
     at 7.1k tok drops below 12 GiB (RTX 3060 12GB budget) without losing 97.9% recall.
  2. Full-48 KV Quantized q8_0 (block-32 symmetric INT8) & q4_0 (block-32 symmetric INT4):
     exact llama.cpp-equivalent blockwise KV quantization applied to all 48 layers.
  3. Text RAG Baseline (Japanese char 2/3-gram TF-IDF Top-K, K=5 and K=10):
     fresh prompt prefill per query, measuring retriever Hit@K, E2E recall, TTFT, and VRAM.
  4. Multi-Overwrite Stress Test (n=12, 2 sequential updates):
     Full-48 (BF16 / q8_0 / q4_0) vs Text RAG (K=5).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from typing import Any

import torch

from colab_kill_test_1_swa_bench import (
    build_memory_text,
    build_overwrite_suite,
    inspect_cache_geometry,
    sample_stratified_indices,
    summarize_rate,
)
from colab_phase0_diagnostic import strict_value_match
from kv_cassette import (
    clone_cache,
    get_cache_kv,
    get_num_cache_layers,
    resolve_layer_types,
    set_cache_kv,
)

MID = "google/gemma-4-12B-it"
BENCH_PATH = "/content/scaling_bench.json"


# =============================================================================
# 1. Exact llama.cpp-style Blockwise Symmetric KV Quantization (q8_0 / q4_0)
# =============================================================================
def quantize_dequantize_blockwise(
    x: torch.Tensor,
    bits: int,
    group_size: int = 32,
) -> tuple[torch.Tensor, int]:
    """Simulate exact symmetric blockwise quantization (q8_0 / q4_0) along the last dim.

    Args:
        x: Tensor of shape [B, H, T, D] where D is divisible by group_size.
        bits: 8 (q8_0, signed [-127, 127]) or 4 (q4_0, signed [-7, 7]).
        group_size: Elements per quantization block (default 32, matching llama.cpp).

    Returns:
        (dequantized_tensor_in_orig_dtype, packed_storage_bytes)
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    orig_dtype = x.dtype
    orig_shape = x.shape
    d = orig_shape[-1]
    if d % group_size != 0:
        raise ValueError(f"head_dim ({d}) must be divisible by group_size ({group_size})")

    qmax = 127 if bits == 8 else 7
    xf = x.float().reshape(*orig_shape[:-1], d // group_size, group_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / float(qmax)).clamp(min=1e-8)
    # Match fp16 scale storage precision used by llama.cpp q8_0 / q4_0
    scale_fp16 = scale.to(torch.float16).float().clamp(min=1e-8)
    q = torch.round(xf / scale_fp16).clamp(-qmax, qmax)
    deq = (q * scale_fp16).reshape(orig_shape).to(orig_dtype)

    n_elems = int(x.numel())
    n_blocks = n_elems // group_size
    # Packed data bytes + fp16 (2-byte) scale per block
    data_bytes = n_elems if bits == 8 else (n_elems + 1) // 2
    scale_bytes = n_blocks * 2
    return deq, int(data_bytes + scale_bytes)


def quantize_dynamic_cache(
    cache: Any,
    *,
    bits: int,
    group_size: int = 32,
) -> tuple[Any, dict[str, float]]:
    """Return a cloned DynamicCache with all layers' (K, V) quantized/dequantized blockwise."""
    q_cache = clone_cache(cache)
    n_layers = get_num_cache_layers(q_cache)
    total_packed_bytes = 0
    total_bf16_bytes = 0

    for i in range(n_layers):
        k, v = get_cache_kv(q_cache, i)
        total_bf16_bytes += int(k.numel() * k.element_size() + v.numel() * v.element_size())
        kq, kb = quantize_dequantize_blockwise(k, bits=bits, group_size=group_size)
        vq, vb = quantize_dequantize_blockwise(v, bits=bits, group_size=group_size)
        total_packed_bytes += kb + vb
        # Preserve original cumulative_length via total_seq_len=None? No, read layer's cumulative_length!
        orig_cum = None
        if hasattr(q_cache, "layers"):
            orig_cum = getattr(q_cache.layers[i], "cumulative_length", None)
        set_cache_kv(q_cache, i, kq, vq, total_seq_len=orig_cum)

    mib = float(1024**2)
    stats = {
        "bits": bits,
        "group_size": group_size,
        "bf16_mib": round(total_bf16_bytes / mib, 3),
        "packed_quant_mib": round(total_packed_bytes / mib, 3),
        "compression_ratio": round(total_bf16_bytes / max(1, total_packed_bytes), 2),
    }
    return q_cache, stats


# =============================================================================
# 2. Zero-Dependency Japanese Char 2/3-Gram TF-IDF Retriever (Text RAG Baseline)
# =============================================================================
def char_ngrams(text: str) -> Counter[str]:
    """Extract character 2-grams and 3-grams (strong lexical representation for Japanese)."""
    cleaned = "".join(ch for ch in text.strip() if not ch.isspace() and ch not in "。、！？「」『』（）・")
    grams: list[str] = []
    n = len(cleaned)
    for k in (2, 3):
        if n >= k:
            grams.extend(cleaned[i : i + k] for i in range(n - k + 1))
    return Counter(grams)


class JapaneseCharTfIdfRetriever:
    """Fast, deterministic char 2/3-gram TF-IDF cosine retriever for Japanese memory lines."""

    def __init__(self, docs: list[str]) -> None:
        self.docs = list(docs)
        self.n_docs = len(docs)
        doc_tfs = [char_ngrams(d) for d in docs]
        df: Counter[str] = Counter()
        for tf in doc_tfs:
            for term in tf:
                df[term] += 1
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs + 1.0) / (cnt + 1.0)) + 1.0 for term, cnt in df.items()
        }
        self.doc_vecs: list[dict[str, float]] = []
        self.doc_norms: list[float] = []
        for tf in doc_tfs:
            vec = {t: (1.0 + math.log(c)) * self.idf[t] for t, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vecs.append(vec)
            self.doc_norms.append(norm)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[int, float, str]]:
        q_tf = char_ngrams(query)
        q_vec = {t: (1.0 + math.log(c)) * self.idf[t] for t, c in q_tf.items() if t in self.idf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scored: list[tuple[float, int]] = []
        for idx, (d_vec, d_norm) in enumerate(zip(self.doc_vecs, self.doc_norms)):
            dot = 0.0
            for t, w in q_vec.items():
                dw = d_vec.get(t)
                if dw is not None:
                    dot += w * dw
            if dot > 0.0:
                scored.append((dot / (q_norm * d_norm), idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(idx, round(score, 4), self.docs[idx]) for score, idx in scored[:top_k]]

    def index_size_kib(self) -> float:
        raw_bytes = sum(len(d.encode("utf-8")) for d in self.docs)
        # Approximate float32 inverted index footprint
        vec_entries = sum(len(v) for v in self.doc_vecs)
        return round((raw_bytes + vec_entries * 12) / 1024.0, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kill Test 2: Full-48 KV Quant + Chunked Prefill vs Text RAG")
    parser.add_argument("--bench-path", default=BENCH_PATH)
    parser.add_argument("--out-json", default="/content/kill_test_2_kv_quant_rag_result.json")
    parser.add_argument("--per-bucket", type=int, default=16)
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
    n_layers = len(tf_layers)
    layer_types = resolve_layer_types(model, n_layers)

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
    _sent_q = "__MEMT_Q_SENTINEL__"

    pref_msgs = [
        {"role": "user", "content": _sent_mem},
        {"role": "assistant", "content": "了解、覚えたよ。"},
    ]
    full_msgs = pref_msgs + [{"role": "user", "content": _sent_q}]
    pref_tmpl = render_messages(pref_msgs, add_gen=False)
    full_tmpl = render_messages(full_msgs, add_gen=True)
    assert full_tmpl.startswith(pref_tmpl)
    hdr_plain, ftr_plain = pref_tmpl.split(_sent_mem, 1)
    q_tmpl_plain = full_tmpl[len(pref_tmpl) :]

    @torch.no_grad()
    def chunked_prefill_prefix(prefix_text: str, chunk_size: int) -> tuple[Any, int, float, float]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        p_ids = encode_ids(prefix_text)
        slen = int(p_ids.shape[1])
        cache = None
        torch.cuda.synchronize(dev)
        t_s = time.perf_counter()
        for start in range(0, slen, chunk_size):
            chunk_ids = p_ids[:, start : start + chunk_size]
            c_len = int(chunk_ids.shape[1])
            cpos = torch.arange(start, start + c_len, device=dev, dtype=torch.long)
            out = model(
                input_ids=chunk_ids,
                past_key_values=cache,
                cache_position=cpos,
                use_cache=True,
            )
            cache = out.past_key_values
            del out
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t_s
        peak_mib = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
        return cache, slen, round(dt, 4), peak_mib

    @torch.no_grad()
    def generate_from_prefix(
        base_cache: Any,
        prefix_len: int,
        suffix_text: str,
        *,
        max_new: int = 32,
    ) -> tuple[str, float]:
        q_ids = encode_ids(suffix_text)
        q_len = int(q_ids.shape[1])
        work_cache = clone_cache(base_cache)
        gen_toks: list[int] = []
        cpos = torch.arange(prefix_len, prefix_len + q_len, device=dev, dtype=torch.long)
        torch.cuda.synchronize(dev)
        t_q = time.perf_counter()
        out = model(
            input_ids=q_ids,
            past_key_values=work_cache,
            cache_position=cpos,
            use_cache=True,
        )
        next_id = int(out.logits[0, -1].argmax().item())
        torch.cuda.synchronize(dev)
        ttft_ms = round((time.perf_counter() - t_q) * 1000.0, 2)

        cur_pos = prefix_len + q_len
        for _ in range(max_new):
            if next_id in stop_ids:
                break
            gen_toks.append(next_id)
            step_ids = torch.tensor([[next_id]], device=dev, dtype=torch.long)
            step_cpos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
            out = model(
                input_ids=step_ids,
                past_key_values=work_cache,
                cache_position=step_cpos,
                use_cache=True,
            )
            cur_pos += 1
            next_id = int(out.logits[0, -1].argmax().item())
        return tok.decode(gen_toks, skip_special_tokens=True).strip(), ttft_ms

    @torch.no_grad()
    def generate_text_rag(
        retrieved_lines: list[str],
        query_str: str,
        *,
        max_new: int = 32,
    ) -> tuple[str, float, int]:
        ctx = "\n".join(retrieved_lines)
        prompt = f"{hdr_plain}{ctx}{ftr_plain}{q_tmpl_plain.replace(_sent_q, query_str)}"
        p_ids = encode_ids(prompt)
        slen = int(p_ids.shape[1])
        cpos = torch.arange(slen, device=dev, dtype=torch.long)
        gen_toks: list[int] = []
        torch.cuda.synchronize(dev)
        t_q = time.perf_counter()
        out = model(input_ids=p_ids, cache_position=cpos, use_cache=True)
        work_cache = out.past_key_values
        next_id = int(out.logits[0, -1].argmax().item())
        torch.cuda.synchronize(dev)
        ttft_ms = round((time.perf_counter() - t_q) * 1000.0, 2)

        cur_pos = slen
        for _ in range(max_new):
            if next_id in stop_ids:
                break
            gen_toks.append(next_id)
            step_ids = torch.tensor([[next_id]], device=dev, dtype=torch.long)
            step_cpos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
            out = model(
                input_ids=step_ids,
                past_key_values=work_cache,
                cache_position=step_cpos,
                use_cache=True,
            )
            cur_pos += 1
            next_id = int(out.logits[0, -1].argmax().item())
        return tok.decode(gen_toks, skip_special_tokens=True).strip(), ttft_ms, slen

    def eval_kv_mode(
        cache: Any,
        prefix_len: int,
        facts_subset: list[dict[str, Any]],
        stratified: dict[str, list[int]],
        query_key: str,
    ) -> dict[str, Any]:
        bucket_stats: dict[str, Any] = {}
        total_hits = 0
        total_n = 0
        ttfts: list[float] = []
        failures: list[dict[str, Any]] = []
        for bname in ("head", "mid", "tail"):
            hits = 0
            idxs = stratified[bname]
            for idx in idxs:
                f = facts_subset[idx]
                q_str = f.get(query_key, f["query"])
                suffix = q_tmpl_plain.replace(_sent_q, q_str)
                pred, ttft_ms = generate_from_prefix(cache, prefix_len, suffix, max_new=args.max_new)
                ttfts.append(ttft_ms)
                if strict_value_match(f["val"], pred):
                    hits += 1
                elif len(failures) < 10:
                    failures.append(
                        {"bucket": bname, "idx": f["idx"], "name": f["name"], "expected": f["val"], "pred": pred[:80]}
                    )
            bucket_stats[bname] = summarize_rate(hits, len(idxs))
            total_hits += hits
            total_n += len(idxs)
        return {
            "overall": summarize_rate(total_hits, total_n),
            "buckets": bucket_stats,
            "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "sample_failures": failures,
        }

    def eval_rag_mode(
        retriever: JapaneseCharTfIdfRetriever,
        facts_subset: list[dict[str, Any]],
        stratified: dict[str, list[int]],
        query_key: str,
        top_k: int,
    ) -> dict[str, Any]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        bucket_stats: dict[str, Any] = {}
        total_hits = 0
        total_ret_hits = 0
        total_n = 0
        ttfts: list[float] = []
        prompt_lens: list[int] = []
        failures: list[dict[str, Any]] = []
        for bname in ("head", "mid", "tail"):
            hits = 0
            idxs = stratified[bname]
            for idx in idxs:
                f = facts_subset[idx]
                q_str = f.get(query_key, f["query"])
                t_r0 = time.perf_counter()
                top_docs = retriever.retrieve(q_str, top_k=top_k)
                ret_ms = (time.perf_counter() - t_r0) * 1000.0
                lines = [d for _i, _s, d in top_docs]
                ret_hit = any(f["val"] in ln and f["name"] in ln for ln in lines)
                if ret_hit:
                    total_ret_hits += 1
                pred, llm_ttft_ms, plen = generate_text_rag(lines, q_str, max_new=args.max_new)
                ttfts.append(round(ret_ms + llm_ttft_ms, 2))
                prompt_lens.append(plen)
                if strict_value_match(f["val"], pred):
                    hits += 1
                elif len(failures) < 10:
                    failures.append(
                        {
                            "bucket": bname,
                            "idx": f["idx"],
                            "name": f["name"],
                            "expected": f["val"],
                            "ret_hit": ret_hit,
                            "pred": pred[:80],
                        }
                    )
            bucket_stats[bname] = summarize_rate(hits, len(idxs))
            total_hits += hits
            total_n += len(idxs)
        peak_mib = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
        return {
            "top_k": top_k,
            "retriever_hit_at_k": summarize_rate(total_ret_hits, total_n),
            "overall": summarize_rate(total_hits, total_n),
            "buckets": bucket_stats,
            "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "prompt_tokens_median": round(statistics.median(prompt_lens), 1) if prompt_lens else 0.0,
            "peak_vram_mib": peak_mib,
            "sample_failures": failures,
        }

    bench = json.load(open(args.bench_path, encoding="utf-8"))
    all_facts: list[dict[str, Any]] = bench["facts"]

    results: dict[str, Any] = {
        "model": MID,
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": str(compute_dt),
        "chunk_size": args.chunk_size,
        "per_bucket": args.per_bucket,
        "regimes": {},
        "multi_overwrite": {},
    }

    regime_specs = [
        {"name": "regime_M_noisy_N100", "n_facts": 100, "eval_natural": True, "rag_ks": [5, 10]},
        {"name": "regime_L_noisy_N200", "n_facts": 200, "eval_natural": False, "rag_ks": [5]},
    ]

    for spec in regime_specs:
        rname = spec["name"]
        n_f = spec["n_facts"]
        sub_facts = all_facts[:n_f]
        strat = sample_stratified_indices(n_f, per_bucket=args.per_bucket)
        mem_text = build_memory_text(sub_facts, noise_every=2, noise_lines_per_gap=2)
        mem_lines = mem_text.splitlines()
        retriever = JapaneseCharTfIdfRetriever(mem_lines)

        prefix_text = f"{hdr_plain}{mem_text}{ftr_plain}"
        cache_bf16, plen, p_sec, peak_mib = chunked_prefill_prefix(prefix_text, chunk_size=args.chunk_size)
        geom = inspect_cache_geometry(cache_bf16, layer_types)
        cache_q8, q8_stats = quantize_dynamic_cache(cache_bf16, bits=8, group_size=32)
        cache_q4, q4_stats = quantize_dynamic_cache(cache_bf16, bits=4, group_size=32)

        print(
            f"\n[KT2] === {rname}: N={n_f}, plen={plen} tok, chunk={args.chunk_size}, "
            f"prefill={p_sec}s, peak_vram={peak_mib} MiB (<12GiB={peak_mib < 12288}), "
            f"bf16={q8_stats['bf16_mib']} MiB / q8={q8_stats['packed_quant_mib']} MiB / q4={q4_stats['packed_quant_mib']} MiB ==="
        )

        rec: dict[str, Any] = {
            "n_facts": n_f,
            "prefix_tokens": plen,
            "raw_utf8_kib": round(len(mem_text.encode("utf-8")) / 1024.0, 2),
            "rag_index_kib": retriever.index_size_kib(),
            "chunked_prefill_sec": p_sec,
            "chunked_prefill_peak_vram_mib": peak_mib,
            "fits_rtx3060_12gb": bool(peak_mib < 11800.0),
            "cache_geometry_bf16": geom,
            "quant_footprint": {"q8_0": q8_stats, "q4_0": q4_stats},
            "template_query": {},
        }

        for mname, mcache in (("full48_bf16", cache_bf16), ("full48_q8_0", cache_q8), ("full48_q4_0", cache_q4)):
            res = eval_kv_mode(mcache, plen, sub_facts, strat, "query")
            rec["template_query"][mname] = res
            print(
                f"  [Template/{mname}] {res['overall']['hits']}/{res['overall']['n']} ({res['overall']['rate']*100:.1f}%) "
                f"H={res['buckets']['head']['rate']*100:.0f}% M={res['buckets']['mid']['rate']*100:.0f}% T={res['buckets']['tail']['rate']*100:.0f}% "
                f"ttft={res['ttft_ms_median']}ms"
            )

        for k in spec["rag_ks"]:
            rres = eval_rag_mode(retriever, sub_facts, strat, "query", top_k=k)
            rec["template_query"][f"text_rag_k{k}"] = rres
            print(
                f"  [Template/text_rag_k{k}] {rres['overall']['hits']}/{rres['overall']['n']} ({rres['overall']['rate']*100:.1f}%) "
                f"ret_hit={rres['retriever_hit_at_k']['rate']*100:.1f}% ttft={rres['ttft_ms_median']}ms peak={rres['peak_vram_mib']} MiB"
            )

        if spec["eval_natural"]:
            rec["natural_query"] = {}
            for mname, mcache in (("full48_bf16", cache_bf16), ("full48_q8_0", cache_q8), ("full48_q4_0", cache_q4)):
                res = eval_kv_mode(mcache, plen, sub_facts, strat, "natural_query")
                rec["natural_query"][mname] = res
                print(
                    f"  [Natural /{mname}] {res['overall']['hits']}/{res['overall']['n']} ({res['overall']['rate']*100:.1f}%) "
                    f"ttft={res['ttft_ms_median']}ms"
                )
            for k in spec["rag_ks"]:
                rres = eval_rag_mode(retriever, sub_facts, strat, "natural_query", top_k=k)
                rec["natural_query"][f"text_rag_k{k}"] = rres
                print(
                    f"  [Natural /text_rag_k{k}] {rres['overall']['hits']}/{rres['overall']['n']} ({rres['overall']['rate']*100:.1f}%) "
                    f"ret_hit={rres['retriever_hit_at_k']['rate']*100:.1f}% ttft={rres['ttft_ms_median']}ms"
                )

        results["regimes"][rname] = rec
        del cache_bf16, cache_q8, cache_q4
        torch.cuda.empty_cache()

    # =========================================================================
    # Part 2: Multi-Overwrite Head-to-Head (Full-48 BF16/q8_0/q4_0 vs Text RAG K=5)
    # =========================================================================
    m_facts = all_facts[:100]
    m_strat = sample_stratified_indices(100, per_bucket=args.per_bucket)
    tail_lines, ow_items = build_overwrite_suite(m_facts, m_strat, per_bucket=4)
    ow_mem_text = build_memory_text(m_facts, noise_every=2, noise_lines_per_gap=2, extra_tail_lines=tail_lines)
    ow_retriever = JapaneseCharTfIdfRetriever(ow_mem_text.splitlines())

    ow_bf16, ow_plen, ow_psec, ow_peak = chunked_prefill_prefix(
        f"{hdr_plain}{ow_mem_text}{ftr_plain}", chunk_size=args.chunk_size
    )
    ow_q8, _ = quantize_dynamic_cache(ow_bf16, bits=8, group_size=32)
    ow_q4, _ = quantize_dynamic_cache(ow_bf16, bits=4, group_size=32)

    ow_out: dict[str, Any] = {
        "prefix_tokens": ow_plen,
        "chunked_prefill_sec": ow_psec,
        "chunked_prefill_peak_vram_mib": ow_peak,
    }
    for mname, mcache in (("full48_bf16", ow_bf16), ("full48_q8_0", ow_q8), ("full48_q4_0", ow_q4)):
        latest_ok = 0
        stale_hits = 0
        fails = []
        for item in ow_items:
            suffix = q_tmpl_plain.replace(_sent_q, item["query"])
            pred, _ = generate_from_prefix(mcache, ow_plen, suffix, max_new=args.max_new)
            ok = strict_value_match(item["latest_val"], pred)
            stale = (not ok) and (strict_value_match(item["orig_val"], pred) or strict_value_match(item["v1"], pred))
            if ok:
                latest_ok += 1
            if stale:
                stale_hits += 1
            if not ok:
                fails.append({"name": item["name"], "latest": item["latest_val"], "pred": pred[:80], "stale": stale})
        ow_out[mname] = {
            "latest_recall": summarize_rate(latest_ok, len(ow_items)),
            "stale_leak": summarize_rate(stale_hits, len(ow_items)),
            "failures": fails,
        }

    # Text RAG K=5 on Multi-Overwrite
    rag_latest_ok = 0
    rag_stale = 0
    rag_fails = []
    for item in ow_items:
        top_docs = ow_retriever.retrieve(item["query"], top_k=5)
        lines = [d for _i, _s, d in top_docs]
        pred, _, _ = generate_text_rag(lines, item["query"], max_new=args.max_new)
        ok = strict_value_match(item["latest_val"], pred)
        stale = (not ok) and (strict_value_match(item["orig_val"], pred) or strict_value_match(item["v1"], pred))
        if ok:
            rag_latest_ok += 1
        if stale:
            rag_stale += 1
        if not ok:
            rag_fails.append({"name": item["name"], "latest": item["latest_val"], "pred": pred[:80], "stale": stale})
    ow_out["text_rag_k5"] = {
        "latest_recall": summarize_rate(rag_latest_ok, len(ow_items)),
        "stale_leak": summarize_rate(rag_stale, len(ow_items)),
        "failures": rag_fails,
    }
    print(
        f"\n[KT2] Multi-Overwrite (n={len(ow_items)}): "
        f"BF16={ow_out['full48_bf16']['latest_recall']['rate']*100:.1f}% | "
        f"q8_0={ow_out['full48_q8_0']['latest_recall']['rate']*100:.1f}% | "
        f"q4_0={ow_out['full48_q4_0']['latest_recall']['rate']*100:.1f}% | "
        f"TextRAG_K5={ow_out['text_rag_k5']['latest_recall']['rate']*100:.1f}% (stale={ow_out['text_rag_k5']['stale_leak']['rate']*100:.1f}%)"
    )
    results["multi_overwrite"] = ow_out

    results["elapsed_sec"] = round(time.time() - t0, 2)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[KT2] Saved results to {args.out_json} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
