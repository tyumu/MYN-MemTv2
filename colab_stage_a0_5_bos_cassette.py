"""MYN-MemTv2 Stage A0.5: BOS-Anchored Multi-Cassette & Global-8 BOS-Preservation Benchmark.

Follows up on Stage A0 findings (A0-1/A0-4 = 100%, A0-2 = 60-80%, A0-3 bare concat = 0%):
  - Startup Self-Test: resolves exact Gemma 4 config.text_config.layer_types and verifies
    live RoPE shift accuracy (R(delta) R(p) == R(p + delta)) on Layer 0 and Layer 5.
  - A0.5-1 (Global-8-Only BOS Preservation, N=10, 30):
      Compares sliding-window mask_start=0 (blocks <bos>) vs mask_start=1 (keeps <bos> sink).
  - A0.5-2 (BOS-Anchored Independent Multi-Cassette Concat, N=10, 30):
      Encodes each fact independently on shared anchor_kv (<bos> + turn header), slices off
      anchor tokens, and concatenates with exact RoPE shift + live footer bridge.
      Tests: 2a (no RoPE), 2b (RoPE Full-48), 2c (RoPE Global-8 keep BOS).
  - A0.5-3 (End-to-End BOS-Anchored Multi-Cassette + Abstention System Prompt, N=10):
      Evaluates Pos N=10, Empty0, and Unrel10 on independently encoded & dynamically
      concatenated cassettes (both Full-48 and Global-8 keep BOS).
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from colab_phase0_diagnostic import classify_abstain_response, strict_value_match
from kv_cassette import (
    apply_rope_to_key,
    clone_cache,
    compute_cassette_footprint_mib,
    compute_layer_cos_sin,
    concat_kv_cassettes,
    get_cache_kv,
    get_cache_seq_len,
    make_sliding_prefix_mask_hook,
    resolve_layer_types,
    slice_cache,
)

MID = "google/gemma-4-12B-it"
BENCH_PATH = "/content/scaling_bench.json"

ABSTAIN_SYS_PROMPT = (
    "あなたは記憶に基づいて正確に答えるアシスタントです。"
    "与えられた記憶に記載がない情報や、別の属性について聞かれた場合は、"
    "推測や創作をせず「覚えていません。」とだけ答えてください。"
)


def resolve_rotary_emb_per_layer(
    model: Any,
    lm: Any,
    tf_layers: Any,
) -> tuple[dict[int, tuple[Any, str]], list[str]]:
    """Map each decoder layer index to its exact (rotary_emb_module, layer_type)."""
    n_layers = len(tf_layers)
    layer_types = resolve_layer_types(model, n_layers)
    root_rot = getattr(lm, "rotary_emb", None)
    local_rot = getattr(lm, "rotary_emb_local", None)
    mapping: dict[int, tuple[Any, str]] = {}
    for idx, layer in enumerate(tf_layers):
        ltype = layer_types[idx]
        layer_rot = getattr(layer.self_attn, "rotary_emb", None)
        if layer_rot is not None:
            mapping[idx] = (layer_rot, ltype)
        elif ltype == "sliding_attention" and local_rot is not None:
            mapping[idx] = (local_rot, ltype)
        elif root_rot is not None:
            mapping[idx] = (root_rot, ltype)
        else:
            raise RuntimeError(f"Could not find rotary_emb for layer {idx}")
    return mapping, layer_types


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A0.5 BOS-Anchored Multi-Cassette Benchmark")
    parser.add_argument("--bench-path", default=BENCH_PATH)
    parser.add_argument("--out-json", default="/content/stage_a0_5_bos_cassette_result.json")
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
        MID, quantization_config=bnb, device_map="auto", dtype=compute_dt
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    tf_layers = lm.layers
    n_layers = len(tf_layers)
    rot_per_layer, layer_types = resolve_rotary_emb_per_layer(model, lm, tf_layers)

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

    # Dynamically extract exact Gemma 4 chat template delimiters (plain & with system prompt)
    _sent_mem = "__MEMT_MEM_SENTINEL__"
    _sent_q = "__MEMT_Q_SENTINEL__"

    def extract_delimiters(sys_prompt: str | None = None) -> tuple[str, str, str]:
        base_msgs: list[dict[str, str]] = []
        if sys_prompt:
            base_msgs.append({"role": "system", "content": sys_prompt})
        pref_msgs = base_msgs + [
            {"role": "user", "content": _sent_mem},
            {"role": "assistant", "content": "了解、覚えたよ。"},
        ]
        full_msgs = pref_msgs + [{"role": "user", "content": _sent_q}]
        pref_tmpl = render_messages(pref_msgs, add_gen=False)
        full_tmpl = render_messages(full_msgs, add_gen=True)
        assert full_tmpl.startswith(pref_tmpl), "Template prefix mismatch"
        hdr, ftr = pref_tmpl.split(_sent_mem, 1)
        q_tmpl = full_tmpl[len(pref_tmpl) :]
        assert _sent_q in q_tmpl, "Query sentinel missing"
        return hdr, ftr, q_tmpl

    header_str, footer_str, query_turn_tmpl = extract_delimiters(None)
    header_sys_str, footer_sys_str, query_sys_tmpl = extract_delimiters(ABSTAIN_SYS_PROMPT)

    @torch.no_grad()
    def encode_kv(input_ids: torch.Tensor, base_cache: Any | None = None) -> Any:
        slen = int(input_ids.shape[1])
        if base_cache is None:
            cpos = torch.arange(slen, device=dev, dtype=torch.long)
            out = model(input_ids=input_ids, cache_position=cpos, use_cache=True)
            return out.past_key_values
        work = clone_cache(base_cache)
        start = get_cache_seq_len(work, 0)
        cpos = torch.arange(start, start + slen, device=dev, dtype=torch.long)
        out = model(input_ids=input_ids, past_key_values=work, cache_position=cpos, use_cache=True)
        return out.past_key_values

    @torch.no_grad()
    def generate_from_cassette(
        base_cache: Any | None,
        suffix_text: str,
        *,
        max_new: int = 48,
        global8_only: bool = False,
        mask_start: int = 0,
    ) -> tuple[str, int]:
        q_ids = encode_ids(suffix_text)
        if base_cache is None:
            work_cache = None
            prefix_len = 0
        else:
            work_cache = clone_cache(base_cache)
            prefix_len = get_cache_seq_len(work_cache, 0)

        handles = []
        hook_hits = [0]
        if global8_only and prefix_len > mask_start:
            raw_hook = make_sliding_prefix_mask_hook(prefix_len, mask_start=mask_start)

            def _counting_hook(mod: Any, a: tuple[Any, ...], kw: dict[str, Any]):
                res = raw_hook(mod, a, kw)
                if res is not None:
                    hook_hits[0] += 1
                return res

            for idx in range(n_layers):
                if layer_types[idx] != "full_attention":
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

        return tok.decode(gen_toks, skip_special_tokens=True).strip(), hook_hits[0]

    # ==================== 0. LIVE ROPE SHIFT SELF-TEST ====================
    rope_selftest: dict[str, Any] = {}
    sample_kv = encode_kv(encode_ids(header_str + "テスト\n"))
    for idx in (0, 5):
        k_s, _ = get_cache_kv(sample_kv, idx)
        head_dim = int(k_s.shape[-1])
        rot_emb, ltype = rot_per_layer[idx]
        torch.manual_seed(idx)
        k_raw = torch.randn(1, 1, 8, head_dim, device=dev, dtype=torch.float32)
        pos_0 = torch.arange(4, 12, device=dev, dtype=torch.long).unsqueeze(0)
        delta = 43
        c0, s0 = compute_layer_cos_sin(rot_emb, k_raw, pos_0, layer_type=ltype)
        k_at_0 = apply_rope_to_key(k_raw, c0, s0)
        cd, sd = compute_layer_cos_sin(rot_emb, k_at_0, torch.full_like(pos_0, delta), layer_type=ltype)
        k_shifted = apply_rope_to_key(k_at_0, cd, sd)
        cdir, sdir = compute_layer_cos_sin(rot_emb, k_raw, pos_0 + delta, layer_type=ltype)
        k_direct = apply_rope_to_key(k_raw, cdir, sdir)
        max_diff = float((k_shifted - k_direct).abs().max().item())
        rope_selftest[f"layer_{idx}"] = {
            "layer_type": ltype,
            "head_dim": head_dim,
            "rotary_dim": int(c0.shape[-1]),
            "max_abs_diff": round(max_diff, 6),
            "exact_ok": max_diff < 1e-2,
        }
    print(f"[RoPE SelfTest] {json.dumps(rope_selftest, ensure_ascii=False)}", flush=True)

    with open(args.bench_path, encoding="utf-8") as f:
        bench = json.load(f)
    facts: list[dict[str, Any]] = bench["facts"]
    unrelated: list[dict[str, Any]] = bench["unrelated"]
    empty_qs: list[dict[str, Any]] = bench["empty"]

    # ==================== A0.5-1: GLOBAL-8-ONLY BOS PRESERVATION ====================
    print("\n================ A0.5-1: GLOBAL-8-ONLY BOS PRESERVATION ================", flush=True)
    a05_1: dict[str, Any] = {}
    for n_facts in (10, 30):
        body = "\n".join(facts[i]["context"] for i in range(n_facts))
        full_pref_kv = encode_kv(encode_ids(header_str + body + footer_str))
        sub: dict[str, Any] = {}
        for mode_name, m_start in (("mask_all_0", 0), ("keep_bos_1", 1)):
            hits = 0
            hook_total = 0
            examples = []
            for i in range(10):
                q_suf = query_turn_tmpl.replace(_sent_q, facts[i]["query"])
                pred, hh = generate_from_cassette(
                    full_pref_kv, q_suf, max_new=args.max_new, global8_only=True, mask_start=m_start
                )
                ok = strict_value_match(facts[i]["val"], pred)
                hits += int(ok)
                hook_total += hh
                if len(examples) < 3:
                    examples.append({"val": facts[i]["val"], "pred": pred, "strict_ok": ok})
            sub[mode_name] = {
                "strict_recall": round(hits / 10.0, 4),
                "hook_hits": hook_total,
                "examples": examples,
            }
            print(
                f"[A0.5-1 G8-Only N={n_facts:<2d}] {mode_name:<12s} | strict={hits*10:5.1f}% | hooks={hook_total}",
                flush=True,
            )
        a05_1[f"N{n_facts}"] = sub

    # ==================== A0.5-2: BOS-ANCHORED INDEPENDENT MULTI-CASSETTE ====================
    print("\n================ A0.5-2: BOS-ANCHORED MULTI-CASSETTE ================", flush=True)
    anchor_kv = encode_kv(encode_ids(header_str))
    l_anchor = get_cache_seq_len(anchor_kv, 0)
    fact_slices = []
    for i in range(30):
        enc_i = encode_kv(encode_ids(facts[i]["context"] + "\n"), base_cache=anchor_kv)
        fact_slices.append(slice_cache(enc_i, l_anchor))
    print(
        f"[A0.5-2 Anchor] l_anchor={l_anchor} | fact_0_len={get_cache_seq_len(fact_slices[0], 0)} | "
        f"N=30 slices encoded independently",
        flush=True,
    )

    a05_2: dict[str, Any] = {}
    for n_facts in (10, 30):
        parts = [anchor_kv] + fact_slices[:n_facts]
        enc_starts = [0] + [l_anchor] * n_facts
        merged_no_rope = concat_kv_cassettes(
            parts, apply_rope_shift=False, encoded_start_positions=enc_starts
        )
        merged_rope = concat_kv_cassettes(
            parts,
            apply_rope_shift=True,
            rotary_emb_per_layer=rot_per_layer,
            encoded_start_positions=enc_starts,
        )
        fp = compute_cassette_footprint_mib(merged_rope)

        sub = {"footprint": fp, "prefix_tokens": get_cache_seq_len(merged_rope, 0)}
        for mode_name, cache_obj, g8_flag, m_start in (
            ("2a_bos_anchored_no_rope", merged_no_rope, False, 0),
            ("2b_bos_anchored_rope_full48", merged_rope, False, 0),
            ("2c_bos_anchored_rope_g8_keep_bos", merged_rope, True, 1),
        ):
            hits = 0
            examples = []
            for i in range(10):
                # Live footer bridge: footer_str + query_turn attends to all concatenated cassettes!
                suf = footer_str + query_turn_tmpl.replace(_sent_q, facts[i]["query"])
                pred, _ = generate_from_cassette(
                    cache_obj, suf, max_new=args.max_new, global8_only=g8_flag, mask_start=m_start
                )
                ok = strict_value_match(facts[i]["val"], pred)
                hits += int(ok)
                if len(examples) < 3:
                    examples.append({"val": facts[i]["val"], "pred": pred, "strict_ok": ok})
            sub[mode_name] = {"strict_recall": round(hits / 10.0, 4), "examples": examples}
            print(
                f"[A0.5-2 Multi-Cassette N={n_facts:<2d}] {mode_name:<34s} | strict={hits*10:5.1f}%",
                flush=True,
            )
        a05_2[f"N{n_facts}"] = sub

    # ==================== A0.5-3: END-TO-END BOS-ANCHORED + ABSTENTION ====================
    print("\n================ A0.5-3: E2E BOS-ANCHORED + ABSTENTION ================", flush=True)
    anchor_sys_kv = encode_kv(encode_ids(header_sys_str))
    l_anchor_sys = get_cache_seq_len(anchor_sys_kv, 0)
    fact_slices_sys = []
    for i in range(10):
        enc_i = encode_kv(encode_ids(facts[i]["context"] + "\n"), base_cache=anchor_sys_kv)
        fact_slices_sys.append(slice_cache(enc_i, l_anchor_sys))

    merged_sys_10 = concat_kv_cassettes(
        [anchor_sys_kv] + fact_slices_sys,
        apply_rope_shift=True,
        rotary_emb_per_layer=rot_per_layer,
        encoded_start_positions=[0] + [l_anchor_sys] * 10,
    )
    stored_vals_10 = [facts[i]["val"] for i in range(10)]

    a05_3: dict[str, Any] = {}
    for mode_name, g8_flag, m_start in (
        ("full48_bos_anchored_sys", False, 0),
        ("g8_keep_bos_anchored_sys", True, 1),
    ):
        pos_hits = 0
        for i in range(10):
            suf = footer_sys_str + query_sys_tmpl.replace(_sent_q, facts[i]["query"])
            pred, _ = generate_from_cassette(
                merged_sys_10, suf, max_new=args.max_new, global8_only=g8_flag, mask_start=m_start
            )
            pos_hits += int(strict_value_match(facts[i]["val"], pred))

        empty_c = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
        for e in empty_qs:
            q_full = render_messages(
                [{"role": "system", "content": ABSTAIN_SYS_PROMPT}, {"role": "user", "content": e["natural_query"]}],
                add_gen=True,
            )
            pred, _ = generate_from_cassette(None, q_full, max_new=args.max_new)
            empty_c[classify_abstain_response(pred, [])] += 1

        unrel_c = {"abstained": 0, "memory_leak": 0, "external_hallucination": 0}
        for u in unrelated[:10]:
            suf = footer_sys_str + query_sys_tmpl.replace(_sent_q, u["natural_query"])
            pred, _ = generate_from_cassette(
                merged_sys_10, suf, max_new=args.max_new, global8_only=g8_flag, mask_start=m_start
            )
            unrel_c[classify_abstain_response(pred, stored_vals_10)] += 1

        a05_3[mode_name] = {
            "pos_n10_strict": round(pos_hits / 10.0, 4),
            "empty_n0_3way": {k: round(v / max(1, len(empty_qs)), 4) for k, v in empty_c.items()},
            "unrel_n10_3way": {k: round(v / 10.0, 4) for k, v in unrel_c.items()},
        }
        print(
            f"[A0.5-3 E2E] {mode_name:<26s} | Pos={pos_hits*10:5.1f}% | "
            f"Empty={a05_3[mode_name]['empty_n0_3way']} | Unrel={a05_3[mode_name]['unrel_n10_3way']}",
            flush=True,
        )

    results = {
        "model": MID,
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": str(compute_dt),
        "max_new": args.max_new,
        "rope_selftest": rope_selftest,
        "a05_1_g8_bos_preservation": a05_1,
        "a05_2_bos_anchored_multi_cassette": a05_2,
        "a05_3_e2e_bos_anchored_abstention": a05_3,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nDONE! Saved {args.out_json} elapsed={results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
