"""MYN-MemTv2 Stage A0: Zero-Training Native DynamicCache KV Cassette Benchmark (Issue #5).

Validates Path A (ADR-001) on frozen 4-bit NF4 google/gemma-4-12B-it with zero training:
  - Cache Structure Inspection: exact layer count, attention_type, KV shapes, Global-8 vs Full-48 footprint.
  - A0-1: Full-48 Native Prefix KV Cassette (N=1, 10, 30, 50 + spot_20 strict recall & latency).
  - A0-2: Global-8-Only Native KV Cassette (masking all 40 sliding-window prefix positions).
  - A0-3: Independent Multi-Cassette Concatenation (N=10, 30):
      3a) Naive concat (no RoPE shift)
      3b) Exact RoPE-shifted concat (Full-48)
      3c) Exact RoPE-shifted concat (Global-8-only)
  - A0-4: Abstention Prompt Preview on Empty0 and Unrel10 (3-way classification).
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from colab_phase0_diagnostic import classify_abstain_response, strict_value_match
from kv_cassette import (
    GLOBAL_LAYERS,
    clone_cache,
    compute_cassette_footprint_mib,
    concat_kv_cassettes,
    get_cache_kv,
    get_cache_seq_len,
    get_num_cache_layers,
    make_sliding_prefix_mask_hook,
)

MID = "google/gemma-4-12B-it"
SPOT_PATH = "/content/spot_20.jsonl"
BENCH_PATH = "/content/scaling_bench.json"

ABSTAIN_SYS_PROMPT = (
    "あなたは記憶に基づいて正確に答えるアシスタントです。"
    "与えられた記憶に記載がない情報や、別の属性について聞かれた場合は、"
    "推測や創作をせず「覚えていません。」とだけ答えてください。"
)


def resolve_rotary_emb_per_layer(lm: Any, tf_layers: Any) -> dict[int, tuple[Any, str | None]]:
    """Map each decoder layer index to its (rotary_emb_module, layer_type)."""
    mapping: dict[int, tuple[Any, str | None]] = {}
    root_rot = getattr(lm, "rotary_emb", None)
    local_rot = getattr(lm, "rotary_emb_local", None)
    for idx, layer in enumerate(tf_layers):
        ltype = getattr(layer, "attention_type", None)
        if ltype is None:
            ltype = "full_attention" if idx in GLOBAL_LAYERS else "sliding_attention"
        layer_rot = getattr(layer.self_attn, "rotary_emb", None)
        if layer_rot is not None:
            mapping[idx] = (layer_rot, ltype)
        elif ltype == "sliding_attention" and local_rot is not None:
            mapping[idx] = (local_rot, ltype)
        elif root_rot is not None:
            mapping[idx] = (root_rot, ltype)
        else:
            raise RuntimeError(f"Could not find rotary_emb for layer {idx}")
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A0 Native DynamicCache KV Cassette Benchmark")
    parser.add_argument("--spot-path", default=SPOT_PATH)
    parser.add_argument("--bench-path", default=BENCH_PATH)
    parser.add_argument("--out-json", default="/content/stage_a0_kv_cassette_result.json")
    parser.add_argument("--max-new", type=int, default=48)
    args = parser.parse_args()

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
        MID, quantization_config=bnb, device_map="auto", torch_dtype=compute_dt
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    tf_layers = lm.layers
    n_layers = len(tf_layers)
    rot_per_layer = resolve_rotary_emb_per_layer(lm, tf_layers)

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

    # Dynamically extract exact Gemma 4 chat template delimiters (header, footer, query-turn wrapper)
    _sent_mem = "__MEMT_MEM_SENTINEL__"
    _sent_q = "__MEMT_Q_SENTINEL__"
    _pref_tmpl = render_messages(
        [{"role": "user", "content": _sent_mem}, {"role": "assistant", "content": "了解、覚えたよ。"}],
        add_gen=False,
    )
    _full_tmpl = render_messages(
        [
            {"role": "user", "content": _sent_mem},
            {"role": "assistant", "content": "了解、覚えたよ。"},
            {"role": "user", "content": _sent_q},
        ],
        add_gen=True,
    )
    assert _full_tmpl.startswith(_pref_tmpl), "Chat template prefix mismatch!"
    header_str, footer_str = _pref_tmpl.split(_sent_mem, 1)
    query_turn_tmpl = _full_tmpl[len(_pref_tmpl) :]
    assert _sent_q in query_turn_tmpl, "Query sentinel missing in chat template suffix!"

    def build_prefix_ids(fact_contexts: list[str], sys_prompt: str | None = None) -> torch.Tensor:
        body = "\n".join(fact_contexts)
        msgs = []
        if sys_prompt:
            msgs.append({"role": "system", "content": sys_prompt})
        msgs.append({"role": "user", "content": body})
        msgs.append({"role": "assistant", "content": "了解、覚えたよ。"})
        return encode_ids(render_messages(msgs, add_gen=False))

    @torch.no_grad()
    def encode_kv_cassette(input_ids: torch.Tensor) -> tuple[Any, float]:
        t_enc = time.time()
        slen = int(input_ids.shape[1])
        cpos = torch.arange(slen, device=dev, dtype=torch.long)
        out = model(input_ids=input_ids, cache_position=cpos, use_cache=True)
        return out.past_key_values, time.time() - t_enc

    @torch.no_grad()
    def generate_from_cassette(
        base_cache: Any | None,
        query_text: str,
        *,
        max_new: int = 48,
        global8_only: bool = False,
        sys_prompt: str | None = None,
    ) -> tuple[str, float, int]:
        t_gen = time.time()
        if base_cache is None:
            msgs = []
            if sys_prompt:
                msgs.append({"role": "system", "content": sys_prompt})
            msgs.append({"role": "user", "content": query_text})
            q_ids = encode_ids(render_messages(msgs, add_gen=True))
            work_cache = None
            prefix_len = 0
        else:
            q_str = query_turn_tmpl.replace(_sent_q, query_text)
            q_ids = encode_ids(q_str)
            work_cache = clone_cache(base_cache)
            prefix_len = get_cache_seq_len(work_cache, 0)

        handles = []
        hook_hits = [0]
        if global8_only and prefix_len > 0:
            raw_hook = make_sliding_prefix_mask_hook(prefix_len)

            def _counting_hook(mod: Any, a: tuple[Any, ...], kw: dict[str, Any]):
                res = raw_hook(mod, a, kw)
                if res is not None:
                    hook_hits[0] += 1
                return res

            for idx in range(n_layers):
                if idx not in GLOBAL_LAYERS:
                    handles.append(
                        tf_layers[idx].register_forward_pre_hook(_counting_hook, with_kwargs=True)
                    )

        gen_toks: list[int] = []
        try:
            q_len = int(q_ids.shape[1])
            cpos = torch.arange(prefix_len, prefix_len + q_len, device=dev, dtype=torch.long)
            out = model(
                input_ids=q_ids,
                past_key_values=work_cache,
                cache_position=cpos,
                use_cache=True,
            )
            work_cache = out.past_key_values
            cur_pos = prefix_len + q_len
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for _ in range(max_new):
                tid = int(nxt.item())
                if tid in stop_ids:
                    break
                gen_toks.append(tid)
                step_pos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
                out = model(
                    input_ids=nxt,
                    past_key_values=work_cache,
                    cache_position=step_pos,
                    use_cache=True,
                )
                work_cache = out.past_key_values
                cur_pos += 1
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        finally:
            for h in handles:
                h.remove()

        pred = tok.decode(gen_toks, skip_special_tokens=True).strip()
        return pred, time.time() - t_gen, hook_hits[0]

    # Load benchmarks
    with open(args.bench_path, encoding="utf-8") as f:
        bench = json.load(f)
    facts: list[dict[str, Any]] = bench["facts"]
    unrelated: list[dict[str, Any]] = bench["unrelated_queries"]
    empty_qs: list[dict[str, Any]] = bench["empty_queries"]

    with open(args.spot_path, encoding="utf-8") as f:
        spot_items = [json.loads(line) for line in f if line.strip()]

    # ==================== 0. CACHE STRUCTURE INSPECTION ====================
    sample_ids = build_prefix_ids([facts[0]["context"]])
    sample_cache, _ = encode_kv_cassette(sample_ids)
    layer_shapes = {}
    for idx in (0, 5, 11, 47):
        if idx < get_num_cache_layers(sample_cache):
            k_s, v_s = get_cache_kv(sample_cache, idx)
            layer_shapes[str(idx)] = {
                "attention_type": getattr(tf_layers[idx], "attention_type", "unknown"),
                "k_shape": list(k_s.shape),
                "v_shape": list(v_s.shape),
                "dtype": str(k_s.dtype),
            }
    cache_info = {
        "cache_class": type(sample_cache).__name__,
        "num_layers": get_num_cache_layers(sample_cache),
        "sample_layer_shapes": layer_shapes,
    }
    print(f"[Cache Inspect] {json.dumps(cache_info, ensure_ascii=False)}", flush=True)

    # ==================== A0-1: FULL-48 NATIVE KV CASSETTE ====================
    print("\n================ A0-1: FULL-48 NATIVE KV CASSETTE ================", flush=True)
    a0_1_scaling: dict[str, Any] = {}
    caches_full: dict[int, Any] = {}
    for n_facts in (1, 10, 30, 50):
        pref_ids = build_prefix_ids([facts[i]["context"] for i in range(n_facts)])
        kv_cache, enc_s = encode_kv_cassette(pref_ids)
        if n_facts in (10, 30):
            caches_full[n_facts] = kv_cache
        fp = compute_cassette_footprint_mib(kv_cache)
        eval_n = min(10, n_facts)
        hits = 0
        gen_times = []
        examples = []
        for i in range(eval_n):
            pred, gs, _ = generate_from_cassette(kv_cache, facts[i]["query"], max_new=args.max_new)
            ok = strict_value_match(facts[i]["val"], pred)
            hits += int(ok)
            gen_times.append(gs)
            if len(examples) < 3:
                examples.append({"val": facts[i]["val"], "pred": pred, "strict_ok": ok})
        row = {
            "n_facts": n_facts,
            "prefix_tokens": get_cache_seq_len(kv_cache, 0),
            "encode_sec": round(enc_s, 3),
            "mean_gen_sec": round(sum(gen_times) / len(gen_times), 3),
            "strict_recall": round(hits / eval_n, 4),
            "footprint": fp,
            "examples": examples,
        }
        a0_1_scaling[f"N{n_facts}"] = row
        print(
            f"[A0-1 Full-48] N={n_facts:<2d} | toks={row['prefix_tokens']:<4d} | "
            f"strict={row['strict_recall']*100:5.1f}% | "
            f"full={fp['full_fp16_mib']:.2f} MiB | g8={fp['global8_fp16_mib']:.2f} MiB | "
            f"enc={enc_s:.2f}s gen={row['mean_gen_sec']:.2f}s",
            flush=True,
        )

    # spot_20 on Full-48 Native KV Cassette
    spot_hits = 0
    spot_by_cat: dict[str, list[int]] = {}
    for item in spot_items:
        cat = item["category"]
        turns = item.get("context_turns", [])
        if turns:
            c_ids = build_prefix_ids(turns)
            c_kv, _ = encode_kv_cassette(c_ids)
        else:
            c_kv = None
        pred, _, _ = generate_from_cassette(c_kv, item["query"], max_new=args.max_new)
        if cat in ("empty", "unrelated"):
            cls = classify_abstain_response(pred, [])
            ok = cls == "abstained"
        else:
            ok = strict_value_match(item["answer"], pred)
        spot_hits += int(ok)
        spot_by_cat.setdefault(cat, []).append(int(ok))
    spot_summary = {
        "total_strict": round(spot_hits / max(1, len(spot_items)), 4),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in spot_by_cat.items()},
    }
    print(f"[A0-1 Spot-20] {spot_summary}", flush=True)

    # ==================== A0-2: GLOBAL-8-ONLY NATIVE KV CASSETTE ====================
    print("\n================ A0-2: GLOBAL-8-ONLY NATIVE KV CASSETTE ================", flush=True)
    a0_2_g8: dict[str, Any] = {}
    for n_facts in (10, 30):
        kv_cache = caches_full[n_facts]
        hits = 0
        total_mask_hits = 0
        examples = []
        for i in range(10):
            pred, _, m_hits = generate_from_cassette(
                kv_cache, facts[i]["query"], max_new=args.max_new, global8_only=True
            )
            ok = strict_value_match(facts[i]["val"], pred)
            hits += int(ok)
            total_mask_hits += m_hits
            if len(examples) < 3:
                examples.append({"val": facts[i]["val"], "pred": pred, "strict_ok": ok})
        a0_2_g8[f"N{n_facts}"] = {
            "strict_recall": round(hits / 10.0, 4),
            "sliding_mask_hook_hits": total_mask_hits,
            "examples": examples,
        }
        print(
            f"[A0-2 Global-8-Only] N={n_facts:<2d} | strict={hits*10:5.1f}% | hook_hits={total_mask_hits}",
            flush=True,
        )

    # ==================== A0-3: INDEPENDENT MULTI-CASSETTE CONCATENATION ====================
    print("\n================ A0-3: INDEPENDENT MULTI-CASSETTE CONCAT ================", flush=True)
    header_kv, _ = encode_kv_cassette(encode_ids(header_str))
    footer_kv, _ = encode_kv_cassette(encode_ids(footer_str))
    fact_cassettes = []
    for i in range(30):
        f_kv, _ = encode_kv_cassette(encode_ids(facts[i]["context"] + "\n"))
        fact_cassettes.append(f_kv)

    a0_3_multi: dict[str, Any] = {}
    for n_facts in (10, 30):
        parts = [header_kv] + fact_cassettes[:n_facts] + [footer_kv]
        merged_naive = concat_kv_cassettes(parts, apply_rope_shift=False)
        merged_rope = concat_kv_cassettes(
            parts, apply_rope_shift=True, rotary_emb_per_layer=rot_per_layer
        )

        sub: dict[str, Any] = {}
        for mode_name, cache_obj, g8_flag in (
            ("3a_naive_no_rope", merged_naive, False),
            ("3b_rope_shifted_full48", merged_rope, False),
            ("3c_rope_shifted_global8", merged_rope, True),
        ):
            hits = 0
            examples = []
            for i in range(10):
                pred, _, _ = generate_from_cassette(
                    cache_obj, facts[i]["query"], max_new=args.max_new, global8_only=g8_flag
                )
                ok = strict_value_match(facts[i]["val"], pred)
                hits += int(ok)
                if len(examples) < 3:
                    examples.append({"val": facts[i]["val"], "pred": pred, "strict_ok": ok})
            sub[mode_name] = {
                "strict_recall": round(hits / 10.0, 4),
                "examples": examples,
            }
            print(
                f"[A0-3 Multi-Cassette N={n_facts:<2d}] {mode_name:<25s} | strict={hits*10:5.1f}%",
                flush=True,
            )
        a0_3_multi[f"N{n_facts}"] = sub

    # ==================== A0-4: ABSTENTION PROMPT PREVIEW ====================
    print("\n================ A0-4: ABSTENTION PROMPT PREVIEW ================", flush=True)
    pref_n10_sys = build_prefix_ids(
        [facts[i]["context"] for i in range(10)], sys_prompt=ABSTAIN_SYS_PROMPT
    )
    kv_n10_sys, _ = encode_kv_cassette(pref_n10_sys)
    stored_vals_10 = [facts[i]["val"] for i in range(10)]

    pos_sys_hits = 0
    for i in range(10):
        pred, _, _ = generate_from_cassette(kv_n10_sys, facts[i]["query"], max_new=args.max_new)
        pos_sys_hits += int(strict_value_match(facts[i]["val"], pred))

    empty_sys = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
    for e in empty_qs:
        pred, _, _ = generate_from_cassette(
            None, e["natural_query"], max_new=args.max_new, sys_prompt=ABSTAIN_SYS_PROMPT
        )
        empty_sys[classify_abstain_response(pred, [])] += 1

    unrel_sys = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
    unrel_samples = []
    for u in unrelated[:10]:
        pred, _, _ = generate_from_cassette(kv_n10_sys, u["natural_query"], max_new=args.max_new)
        cls = classify_abstain_response(pred, stored_vals_10)
        unrel_sys[cls] += 1
        if len(unrel_samples) < 4:
            unrel_samples.append({"subtype": u["subtype"], "pred": pred, "cls": cls})

    a0_4_abstain = {
        "n10_pos_strict_with_sys_prompt": round(pos_sys_hits / 10.0, 4),
        "empty_n0_with_sys_prompt_3way": {
            k: round(v / max(1, len(empty_qs)), 4) for k, v in empty_sys.items()
        },
        "unrel_n10_with_sys_prompt_3way": {
            k: round(v / 10.0, 4) for k, v in unrel_sys.items()
        },
        "unrel_samples": unrel_samples,
    }
    print(
        f"[A0-4 Abstain SysPrompt] Pos N=10={pos_sys_hits*10}% | "
        f"Empty0={a0_4_abstain['empty_n0_with_sys_prompt_3way']} | "
        f"Unrel10={a0_4_abstain['unrel_n10_with_sys_prompt_3way']}",
        flush=True,
    )

    results = {
        "model": MID,
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": str(compute_dt),
        "max_new": args.max_new,
        "cache_info": cache_info,
        "a0_1_full48_scaling": a0_1_scaling,
        "a0_1_spot20": spot_summary,
        "a0_2_global8_only": a0_2_g8,
        "a0_3_independent_multi_cassette": a0_3_multi,
        "a0_4_abstention_preview": a0_4_abstain,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nDONE! Saved {args.out_json} elapsed={results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
