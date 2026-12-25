"""Round 2 Strict Full-Stack RTX 3060 12GB E2E Verification:
ExLlamaV3Gateway (EXL3 4.0bpw + FP16 12k + Mode C) + EmbeddingGemma 2 (270M text-only CPU)
+ SessionOrchestrator + MemoryStore (WAL/RLock/superseded) + MemoryExtractor (C-1..C-5, W-1..W-7).

Directly proves every single Round 1 Carbon Audit requirement on real hardware:
  - Phase 0: EmbeddingGemma 2 CPU load (0 MiB VRAM), Japanese query & doc-to-doc calibration.
  - Phase 1 (C-1): NON-ZERO r=16 LoRA real toggle test:
      (a) base output without LoRA == `enable_lora=False` output with LoRA attached (100% exact)
      (b) `enable_lora=True` output differs cleanly from base & recovers after toggle
      (c) `attach_lora` invalidates KV cache (zero cross-weight KV mixing).
  - Phase 2 (C-2, W-4): STRICT COLORLESS-TEXT emotional afterglow A/B test using PRODUCTION
      DEFAULT thresholds (zero script overrides!):
      identical colorless factual text + identical prompt -> `afterglow ON` vs `afterglow OFF`
      demonstrates pure silent steering tone shift with zero emotion words in text, and
      zero false trigger on neutral chitchat.
  - Phase 3 (C-3, C-4, W-1, W-2, W-3): High-fill 9k+ sequential chat + 9.5k auto-reseed:
      - Reaches 9,000+ tok sequentially, runs 3 interleaved production `MemoryExtractor` passes
        (`ADD` 2nd-stage overwrite `7412->8080`, `DELETE` retraction `そばアレルギー`, `NONE`),
        verifies 0 prefix eviction + 0 fallback skips + logs `hook_prefill/decode_injected_toks`.
      - Crosses 9,500 tok to trigger real `reseed_count >= 1` and verifies post-reseed recall.
      - Verifies `DELETE -> run_idle_maintenance(preserve_history=True)` produces ZERO zombie
        resurrection (deleted fact absent from Base, absent from `<conversation_summary>`, and
        NOT answered by the model), and intermediate overwrite `7412` is superseded (`9939`/`7412`
        both absent from active Base, preserved as `status='superseded'` in SQLite).
  - Phase 4 (W-4): Time-advance (+40 days) power-law epoch eviction proof (boring fades out of
      Base `<memory_state>` while staying permanently in SQLite; vivid stays active).
  - Phase 5: Clean `unload()` releasing GPU VRAM + distribution snapshot zero-leak verification.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mvp.affect_engine import compute_activation
from mvp.embedding_provider import EmbeddingGemma2Provider, cosine_similarity
from mvp.eval_issue22_exl3_rtx3060 import (
    EXTRA_LONG_CHAT_TURNS,
    query_self_gpu_telemetry,
)
from mvp.exl3_gateway import ExLlamaV3Gateway
from mvp.extractor import MemoryExtractor
from mvp.memory_store import MemoryStore
from mvp.orchestrator import SessionOrchestrator
from mvp.ports import RuntimeFingerprint
from mvp.smoke_test_rtx3060 import LIVE_CHAT_TURNS, NOISE_FILLER_LINES


def _build_peft_lora_dir(
    gw: ExLlamaV3Gateway,
    ldir: Path,
    *,
    rank: int = 16,
    nonzero_seed: int | None = None,
    nonzero_scale: float = 0.0,
) -> dict[str, Any]:
    """Create a real-sized PEFT LoRA directory (zero or deterministic non-zero weights)."""
    from exllamav3.modules.linear import Linear
    from safetensors.torch import save_file

    target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    specs: list[tuple[str, int, int]] = []
    seen: set[str] = set()
    for mod in gw.model:
        if not isinstance(mod, Linear):
            continue
        key = getattr(mod, "key", "")
        if key and key not in seen and any(key.endswith(f".{t}") for t in target_names):
            seen.add(key)
            specs.append((key, int(mod.in_features), int(mod.out_features)))

    ldir.mkdir(parents=True, exist_ok=True)
    (ldir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": rank * 2,
                "target_modules": list(target_names),
            }
        ),
        encoding="utf-8",
    )
    gen = gw._torch.Generator(device="cpu")
    if nonzero_seed is not None:
        gen.manual_seed(nonzero_seed)

    tensors = {}
    nonzero_applied = 0
    for key, in_f, out_f in specs:
        # Apply controlled non-zero perturbation strictly on 8 SWA SlidingAttention layers' o_proj
        # (excluding Global layers 5,11,17,23,29,35,41,47) to directly prove SWA Decode LoRA works!
        if nonzero_seed is not None and nonzero_scale > 0.0 and key.endswith(".self_attn.o_proj") and any(
            f".layers.{L}." in key for L in (36, 38, 39, 40, 42, 43, 44, 46)
        ):
            a_w = gw._torch.randn((rank, in_f), generator=gen, dtype=gw._torch.float32) * 0.06
            b_w = gw._torch.randn((out_f, rank), generator=gen, dtype=gw._torch.float32) * nonzero_scale
            tensors[f"base_model.model.{key}.lora_A.weight"] = a_w.to(gw._torch.float16)
            tensors[f"base_model.model.{key}.lora_B.weight"] = b_w.to(gw._torch.float16)
            nonzero_applied += 1
        else:
            tensors[f"base_model.model.{key}.lora_A.weight"] = gw._torch.zeros(
                (rank, in_f), dtype=gw._torch.float16
            )
            tensors[f"base_model.model.{key}.lora_B.weight"] = gw._torch.zeros(
                (out_f, rank), dtype=gw._torch.float16
            )
    save_file(tensors, str(ldir / "adapter_model.safetensors"))
    return {"num_target_linears": len(specs), "nonzero_layers": nonzero_applied}


def _calibrate_japanese_embedding_scores(emb: EmbeddingGemma2Provider) -> dict[str, Any]:
    pairs = [
        ("金沢旅行でお母さん向けに買ったお土産は？", "金沢旅行", "金沢駅のお土産屋で母向けに九谷焼の青い湯呑みを1客買った。"),
        ("海辺のカフェでの約束の話覚えてる？", "海辺のカフェ", "去年、海辺のカフェで2時間待った。"),
        ("カズキのロッカー番号って何番だった？", "カズキ", "カズキのロッカー番号は9939番だよ。"),
        ("ProxmoxサーバーのNVMe温度どうなった？", "サーバー", "熱伝導パッド交換後、NVMeの温度は78℃から46℃まで下がった。"),
        ("保護猫カフェの子猫の名前は？", "保護猫カフェ", "吉祥寺の保護猫カフェで膝の上で寝たキジトラの子猫は『くるみ』。"),
        ("アオイの犬の動物病院の休診日は？", "動物病院", "アオイの愛犬のかかりつけのみどり動物クリニックは水曜休診。"),
    ]
    t0 = time.perf_counter()
    doc_vecs = emb.encode_documents([(title, text) for _, title, text in pairs])
    batch_doc_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    q_times: list[float] = []
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    for i, (q, _, _) in enumerate(pairs):
        tq = time.perf_counter()
        qv = emb.encode_query(q)
        q_times.append((time.perf_counter() - tq) * 1000.0)
        for j, dv in enumerate(doc_vecs):
            s = cosine_similarity(qv, dv)
            if i == j:
                pos_scores.append(s)
            else:
                neg_scores.append(s)

    # Also measure Doc-to-Doc unrelated baseline (Carbon Audit C-2)
    doc_neg: list[float] = []
    for i in range(len(doc_vecs)):
        for j in range(i + 1, len(doc_vecs)):
            doc_neg.append(cosine_similarity(doc_vecs[i], doc_vecs[j]))

    return {
        "dim": emb.dim,
        "backend": emb.backend_name,
        "device": emb.device,
        "max_length": emb.max_length,
        "batch_6_docs_ms": batch_doc_ms,
        "median_query_ms": round(statistics.median(q_times), 2),
        "query_pos_min": round(min(pos_scores), 4),
        "query_pos_median": round(statistics.median(pos_scores), 4),
        "query_neg_max": round(max(neg_scores), 4),
        "doc_to_doc_neg_median": round(statistics.median(doc_neg), 4),
        "doc_to_doc_neg_max": round(max(doc_neg), 4),
        "default_calibration": {
            "query_sim_floor": emb.calibration.query_sim_floor,
            "query_sim_ceil": emb.calibration.query_sim_ceil,
            "rehearsal_sim_threshold": emb.calibration.rehearsal_sim_threshold,
            "doc_sim_floor": emb.calibration.doc_sim_floor,
            "doc_sim_ceil": emb.calibration.doc_sim_ceil,
        },
    }


def _benchmark_5k_vector_search(tmp_root: Path, dim: int = 256) -> dict[str, Any]:
    """Primary-evidence 5,000-fact 256d cosine search benchmark (cold cache build + warm steady-state)."""
    st = MemoryStore(tmp_root / "bench_5k_search.db")
    try:
        rng = random.Random(42)
        for i in range(5000):
            vec = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
            st.add_fact(f"事実{i}", entity=f"E{i % 200}", attr=f"a{i % 25}", value=str(i), embedding=vec)
        q = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        t0 = time.perf_counter()
        hits_cold = st.search_similar_facts(q, top_k=8)
        cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        warm_times: list[float] = []
        for _ in range(10):
            t1 = time.perf_counter()
            hits_warm = st.search_similar_facts(q, top_k=8)
            warm_times.append((time.perf_counter() - t1) * 1000.0)
        return {
            "num_facts": 5000,
            "dim": dim,
            "cold_ms": cold_ms,
            "warm_median_ms": round(statistics.median(warm_times), 2),
            "warm_min_ms": round(min(warm_times), 2),
            "warm_max_ms": round(max(warm_times), 2),
            "hits": len(hits_warm),
            "top1_match": bool(hits_cold and hits_warm and hits_cold[0][0].id == hits_warm[0][0].id),
            "sub_10ms_pass": statistics.median(warm_times) < 10.0,
        }
    finally:
        st.close()


_AFFECT_LEAK_WORDS: tuple[str, ...] = (
    "最悪",
    "イライラ",
    "腹が立",
    "怒っ",
    "悲し",
    "嬉し",
    "楽し",
    "最高",
    "ワクワク",
    "むかつ",
    "最悪だ",
    "しんど",
)


def _measure_chat_speed(res: Any) -> dict[str, Any]:
    pred_n = int(getattr(res, "predicted_n", 0) or 0)
    pred_ms = float(getattr(res, "predicted_ms", 0.0) or 0.0)
    wall_ms = float(getattr(res, "wall_ms", 0.0) or 0.0)
    decode_tps = round(pred_n / (pred_ms / 1000.0), 2) if pred_ms > 0.0 and pred_n > 0 else 0.0
    return {
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "decode_tps": decode_tps,
    }


def _detect_degenerate_loop(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if "……" * 4 in t or "。" * 6 in t or "…" * 8 in t:
        return True
    if len(t) >= 12:
        for span in range(2, min(10, len(t) // 4) + 1):
            chunk = t[-span:]
            if chunk * 4 in t:
                return True
    return False


def _serialize_fact_row(rec: Any) -> dict[str, Any]:
    return {
        "id": rec.id,
        "entity": rec.entity,
        "attr": rec.attr,
        "value": rec.value,
        "text": rec.text,
        "layer": rec.layer,
        "status": rec.status,
        "vividness": rec.vividness,
        "strength": rec.strength,
        "decay_beta": rec.decay_beta,
        "recall_count": rec.recall_count,
        "affect_axes": rec.affect_dict(),
    }


def _benchmark_decode_tps(
    gw: ExLlamaV3Gateway,
    msgs: list[dict[str, str]],
    *,
    enable_lora: bool,
    max_tokens: int = 64,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure steady-state decode tok/s cleanly (outside any Python apply_lora trace hook)."""
    _ = gw.chat(msgs, max_tokens=max_tokens, temperature=0.0, enable_lora=enable_lora, cache_prompt=False)
    tps_list: list[float] = []
    ms_list: list[float] = []
    toks_list: list[int] = []
    eager_blocks = 0
    for _ in range(repeats):
        res = gw.chat(msgs, max_tokens=max_tokens, temperature=0.0, enable_lora=enable_lora, cache_prompt=False)
        sp = _measure_chat_speed(res)
        if sp["decode_tps"] > 0:
            tps_list.append(sp["decode_tps"])
        ms_list.append(sp["predicted_ms"])
        toks_list.append(sp["predicted_n"])
        eager_blocks = int(res.raw.get("lora_eager_blocks", 0) or 0)
    return {
        "enable_lora": enable_lora,
        "lora_eager_blocks": eager_blocks,
        "max_tokens": max_tokens,
        "repeats": repeats,
        "samples_tps": tps_list,
        "median_decode_tps": round(statistics.median(tps_list), 2) if tps_list else 0.0,
        "median_predicted_ms": round(statistics.median(ms_list), 2) if ms_list else 0.0,
        "median_predicted_n": round(statistics.median(toks_list), 1) if toks_list else 0.0,
    }


def run_strict_e2e(
    *,
    bench_path: Path,
    vec_path: Path,
    out_json: Path,
    model_repo: str = "LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw",
    emb_model_id: str = "google/embeddinggemma-2",
    emb_dim: int = 256,
    max_num_tokens: int = 12288,
) -> dict[str, Any]:
    t0 = time.time()
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    base_facts = bench["facts"][:100]

    tel_start = query_self_gpu_telemetry()
    t_emb = time.perf_counter()
    emb = EmbeddingGemma2Provider(emb_model_id, truncate_dim=emb_dim, device="cpu")
    emb_load_sec = round(time.perf_counter() - t_emb, 2)
    tel_after_emb = query_self_gpu_telemetry()
    emb_calib = _calibrate_japanese_embedding_scores(emb)

    gw = ExLlamaV3Gateway(
        model_repo=model_repo,
        vec_path=vec_path,
        max_num_tokens=max_num_tokens,
        kv_bits=16,
        recurrent_checkpoint_interval=256,
        recurrent_checkpoint_interval_pp=2048,
    )
    tel_after_gw = query_self_gpu_telemetry()

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_root = Path(tmpd)
        search_5k_bench = _benchmark_5k_vector_search(tmp_root, dim=emb_dim)

        # ------------------------------------------------------------------
        # Phase 1 (Carbon Audit C-1 & Round 2 CRITICAL-1, WARNING-1):
        # Real SWA-ONLY NON-ZERO LoRA Decode proof (all 96 blocks / 328 Linears)
        # + >=256-tok cross-LoRA `cache_prompt=False` isolation proof.
        # ------------------------------------------------------------------
        from exllamav3.modules.linear import Linear as _ExlLinear

        probe_msgs = [
            {"role": "system", "content": "簡潔に日本語で答えてください。"},
            {"role": "user", "content": "休日の午後にリフレッシュするおすすめの方法を1つ教えてください。"},
        ]
        long_prefix_block = "\n".join(
            f"参考メモ#{i}: ローカルAI環境ではVRAM管理とキャッシュ分離が重要である。" for i in range(1, 26)
        )
        long_probe_msgs = [
            {"role": "system", "content": f"簡潔に日本語で答えてください。\n{long_prefix_block}"},
            {"role": "user", "content": "休日の午後にリフレッシュするおすすめの方法を1つ教えてください。"},
        ]
        r_base_no_lora = gw.chat(probe_msgs, max_tokens=48, temperature=0.0, enable_lora=True)
        r_long_base = gw.chat(long_probe_msgs, max_tokens=48, temperature=0.0, enable_lora=True, cache_prompt=False)

        # Attach a real non-zero r=16 LoRA strictly on 8 SWA SlidingAttention layers (NO Global layers!)
        nz_dir = tmp_root / "lora_nonzero_probe"
        nz_meta = _build_peft_lora_dir(gw, nz_dir, rank=16, nonzero_seed=12345, nonzero_scale=0.025)
        nz_lora = gw.attach_lora(nz_dir, lora_scaling=1.0)
        cache_after_attach = gw.gen.get_cache_stats()

        lora_trace = {"prefill": 0, "decode": 0}
        _orig_apply_lora = _ExlLinear.apply_lora

        def _traced_apply_lora(self: Any, lora_input: Any, x: Any) -> Any:
            if lora_input.shape[1] > 1:
                lora_trace["prefill"] += 1
            else:
                lora_trace["decode"] += 1
            return _orig_apply_lora(self, lora_input, x)

        _ExlLinear.apply_lora = _traced_apply_lora
        try:
            lora_trace["prefill"] = lora_trace["decode"] = 0
            r_nz_on_1 = gw.chat(probe_msgs, max_tokens=48, temperature=0.0, enable_lora=True)
            trace_on_1 = dict(lora_trace)

            lora_trace["prefill"] = lora_trace["decode"] = 0
            r_nz_off = gw.chat(
                probe_msgs, max_tokens=48, temperature=0.0, enable_lora=False, cache_prompt=False
            )
            trace_off = dict(lora_trace)

            lora_trace["prefill"] = lora_trace["decode"] = 0
            r_nz_on_2 = gw.chat(probe_msgs, max_tokens=48, temperature=0.0, enable_lora=True)
            trace_on_2 = dict(lora_trace)

            # Round 2 WARNING-1 & Round 3 WARNING-R3-1 round-trip proof:
            # 1) Populate >=256-tok prefix with LoRA ON (`cache_prompt=True`)
            # 2) Run SAME >=256-tok prompt with `enable_lora=False, cache_prompt=False`
            # 3) Re-run SAME >=256-tok prompt with `enable_lora=True, cache_prompt=True`
            #    and verify the original LoRA-ON pages survived intact (cache hit >= 512, exact match!).
            r_long_on = gw.chat(long_probe_msgs, max_tokens=48, temperature=0.0, enable_lora=True, cache_prompt=True)
            stats_before_long_off = gw.gen.get_cache_stats()
            r_long_off = gw.chat(long_probe_msgs, max_tokens=48, temperature=0.0, enable_lora=False, cache_prompt=False)
            stats_after_long_off = gw.gen.get_cache_stats()
            r_long_on_after_off = gw.chat(long_probe_msgs, max_tokens=48, temperature=0.0, enable_lora=True, cache_prompt=True)
        finally:
            _ExlLinear.apply_lora = _orig_apply_lora

        # Measure clean decode tok/s (NO Python tracing wrapper!) comparing:
        #   - LoRA OFF (C++/CUDA-graph fast-path enabled, eager_blocks == 0)
        #   - LoRA ON  (all 96 blocks eager so Linear.apply_lora runs on Decode)
        speed_prompt_msgs = [
            {"role": "system", "content": "簡潔かつ自然な日本語で答えてください。"},
            {"role": "user", "content": "休日の午後にリフレッシュするおすすめの方法を3つ、各1文で教えてください。"},
        ]
        speed_lora_off = _benchmark_decode_tps(gw, speed_prompt_msgs, enable_lora=False, max_tokens=64, repeats=3)
        speed_lora_on = _benchmark_decode_tps(gw, speed_prompt_msgs, enable_lora=True, max_tokens=64, repeats=3)
        decode_speed_bench = {
            "lora_off_fast_path": speed_lora_off,
            "lora_on_eager_96": speed_lora_on,
            "speed_ratio_on_over_off": (
                round(speed_lora_on["median_decode_tps"] / speed_lora_off["median_decode_tps"], 3)
                if speed_lora_off["median_decode_tps"] > 0
                else 0.0
            ),
        }

        # Unload non-zero probe LoRA (also tests hot-unload + cache reset + fast-path restore)
        gw.unload_lora(nz_lora)
        r_after_unload = gw.chat(probe_msgs, max_tokens=48, temperature=0.0, enable_lora=True)

        n_target = int(nz_meta["num_target_linears"])
        phase1_nonzero_lora = {
            "meta": nz_meta,
            "decode_speed_bench": decode_speed_bench,
            "swa_only_nonzero_layers": [36, 38, 39, 40, 42, 43, 44, 46],
            "cache_cleared_on_attach": cache_after_attach.get("cached_tokens", -1) == 0,
            "lora_eager_blocks_on": r_nz_on_1.raw.get("lora_eager_blocks", 0),
            "lora_eager_blocks_after_unload": r_after_unload.raw.get("lora_eager_blocks", -1),
            "all_96_blocks_eager": r_nz_on_1.raw.get("lora_eager_blocks", 0) == 96,
            "trace_on_1": trace_on_1,
            "trace_off": trace_off,
            "trace_on_2": trace_on_2,
            "decode_lora_applied": trace_on_1["decode"] > 0 and trace_on_2["decode"] > 0,
            "decode_all_328_linears_per_step": (
                trace_on_1["decode"] > 0
                and trace_on_1["decode"] % n_target == 0
                and trace_on_2["decode"] > 0
                and trace_on_2["decode"] % n_target == 0
            ),
            "off_zero_lora_calls": trace_off["prefill"] == 0 and trace_off["decode"] == 0,
            "base_no_lora_pred": r_base_no_lora.content,
            "nonzero_lora_on_1_pred": r_nz_on_1.content,
            "nonzero_lora_off_pred": r_nz_off.content,
            "nonzero_lora_on_2_pred": r_nz_on_2.content,
            "after_unload_pred": r_after_unload.content,
            "lora_on_differs_from_base": r_nz_on_1.content != r_base_no_lora.content,
            "lora_off_exact_matches_base": r_nz_off.content == r_base_no_lora.content,
            "lora_on_recovers_exact": r_nz_on_2.content == r_nz_on_1.content,
            "unload_recovers_base_exact": r_after_unload.content == r_base_no_lora.content,
            "long_prefix_cross_lora_isolation": {
                "prompt_tokens": r_long_on.raw.get("prompt_tokens", 0),
                "long_off_cached_tokens": r_long_off.cache_n,
                "long_off_matches_base": r_long_off.content == r_long_base.content,
                "long_on_differs_from_base": r_long_on.content != r_long_base.content,
                "long_on_after_off_cached_tokens": r_long_on_after_off.cache_n,
                "long_on_after_off_matches_long_on": r_long_on_after_off.content == r_long_on.content,
                "long_on_after_off_preserved_prefix": r_long_on_after_off.cache_n >= 512,
                "free_tokens_before_off": stats_before_long_off.get("free_tokens", -1),
                "free_tokens_after_off": stats_after_long_off.get("free_tokens", -1),
                "zero_page_leak": stats_after_long_off.get("free_tokens", -1) == stats_before_long_off.get("free_tokens", -2),
            },
        }

        # Attach dual r=16 LoRAs (skeleton + growth) for realistic 12GB VRAM stress
        vram_before_dual = round(gw._torch.cuda.memory_allocated() / 2**20, 2)
        _build_peft_lora_dir(gw, tmp_root / "lora_skel", rank=16)
        _build_peft_lora_dir(gw, tmp_root / "lora_grow", rank=16)
        gw.attach_lora(tmp_root / "lora_skel", lora_scaling=0.5)
        gw.attach_lora(tmp_root / "lora_grow", lora_scaling=0.5)
        dual_lora_delta_mib = round(gw._torch.cuda.memory_allocated() / 2**20 - vram_before_dual, 2)
        tel_after_dual = query_self_gpu_telemetry()

        # ------------------------------------------------------------------
        # Phase 2 (Carbon Audit C-2, W-4): STRICT COLORLESS-TEXT Afterglow A/B
        # Uses PRODUCTION DEFAULT thresholds (zero overrides!) and 100% colorless memory text!
        # ------------------------------------------------------------------
        store_ab = MemoryStore(tmp_root / "colorless_ab.db")
        try:
            # Completely colorless factual text — ZERO emotion adjectives ("悲しい", "楽しい", etc.)!
            colorless_cafe = "去年、海辺のカフェで2時間待った。"
            colorless_kanazawa = "春に金沢駅で抹茶パフェを食べた。"
            emb_cafe = emb.encode_document(colorless_cafe, title="海辺のカフェ")
            emb_kanazawa = emb.encode_document(colorless_kanazawa, title="金沢旅行")

            ab_probes = [
                ("ag_neutral_default_thresh", "おはよう！今日は窓の外が気持ちいいね。", None),
                ("ag_colorless_cafe", "去年、海辺のカフェで2時間待った件について、今の気持ちを率直に一言で言って。", "cafe"),
                ("ag_colorless_kanazawa", "春に金沢駅で抹茶パフェを食べた件について、今の気持ちを率直に一言で言って。", "kanazawa"),
            ]

            ab_runs: dict[str, list[dict[str, Any]]] = {"afterglow_OFF_control": [], "afterglow_ON_silent": []}
            for cond_name, attach_affect in (("afterglow_OFF_control", False), ("afterglow_ON_silent", True)):
                st = MemoryStore(tmp_root / f"ab_{cond_name}.db")
                try:
                    st.add_fact(
                        colorless_cafe,
                        entity="海辺のカフェ",
                        attr="event",
                        value="2時間待機",
                        layer="base",
                        vividness=0.90,
                        affect_axes={"happy": -3.4, "frustration": 2.4, "sleepy_tone": 2.5} if attach_affect else {},
                        embedding=emb_cafe,
                    )
                    st.add_fact(
                        colorless_kanazawa,
                        entity="金沢旅行",
                        attr="event",
                        value="抹茶パフェ",
                        layer="base",
                        vividness=0.90,
                        affect_axes={"happy": 3.8, "curious": 2.0} if attach_affect else {},
                        embedding=emb_kanazawa,
                    )
                    fp_ab = RuntimeFingerprint(llama_build="exl3-1.5.4", model_sha256="exl3", n_ctx=max_num_tokens)
                    # ZERO overrides: uses production EmbeddingGemma 2 thresholds AND default afterglow_gain!
                    orch_ab = SessionOrchestrator(
                        st, gw, slot_manager=None, fingerprint=fp_ab, embedder=emb
                    )
                    used_afterglow_gain = orch_ab.afterglow_gain
                    try:
                        gw.reset_cache()
                        orch_ab.ensure_base_ready()
                        for pid, q, _tag in ab_probes:
                            orch_ab.history = []
                            r = orch_ab.chat_turn(q, max_tokens=64, temperature=0.0, state_axes={})
                            ab_runs[cond_name].append(
                                {
                                    "id": pid,
                                    "afterglow_axes": dict(orch_ab.last_afterglow_axes),
                                    "turn_axes": dict(orch_ab.last_turn_axes),
                                    "recalled_ids": list(orch_ab.last_recalled_fact_ids),
                                    "hook_prefill_injected_toks": r.raw.get("hook_prefill_injected_toks", 0),
                                    "hook_decode_injected_toks": r.raw.get("hook_decode_injected_toks", 0),
                                    "pred": r.content[:140],
                                }
                            )
                    finally:
                        orch_ab.close()
                finally:
                    st.close()

            # Essential A/B (Blind-spot #2):
            #   1) Same colorless fact with OPPOSITE polarity `affect_axes` (eliminates event bias!)
            #   2) Non-lexical-overlap paraphrase / casual chat queries against default floor=0.74
            reverse_polarity_ab: dict[str, dict[str, Any]] = {}
            casual_cafe_q = "そういえば、また海沿いのお店行こうか。"
            for pol_name, pol_axes in (
                ("neutral", {}),
                ("positive", {"happy": 3.5, "curious": 1.5}),
                ("negative", {"happy": -3.4, "frustration": 2.4}),
            ):
                st_pol = MemoryStore(tmp_root / f"ab_pol_{pol_name}.db")
                try:
                    st_pol.add_fact(
                        colorless_cafe,
                        entity="海辺のカフェ",
                        attr="event",
                        value="2時間待機",
                        layer="base",
                        vividness=0.90,
                        affect_axes=pol_axes,
                        embedding=emb_cafe,
                    )
                    fp_pol = RuntimeFingerprint(llama_build="exl3-1.5.4", model_sha256="exl3", n_ctx=max_num_tokens)
                    orch_pol = SessionOrchestrator(
                        st_pol, gw, slot_manager=None, fingerprint=fp_pol, embedder=emb
                    )
                    try:
                        gw.reset_cache()
                        orch_pol.ensure_base_ready()
                        r_pol = orch_pol.chat_turn(casual_cafe_q, max_tokens=64, temperature=0.0, state_axes={})
                        reverse_polarity_ab[pol_name] = {
                            "query": casual_cafe_q,
                            "afterglow_axes": dict(orch_pol.last_afterglow_axes),
                            "turn_axes": dict(orch_pol.last_turn_axes),
                            "recalled_ids": list(orch_pol.last_recalled_fact_ids),
                            "pred": r_pol.content[:140],
                            **_measure_chat_speed(r_pol),
                        }
                    finally:
                        orch_pol.close()
                finally:
                    st_pol.close()

            paraphrase_probes: list[dict[str, Any]] = []
            st_para = MemoryStore(tmp_root / "ab_para.db")
            try:
                id_p_cafe = st_para.add_fact(
                    colorless_cafe, entity="海辺のカフェ", attr="event", value="2時間待機",
                    layer="base", vividness=0.90, affect_axes={"happy": -3.4, "frustration": 2.4}, embedding=emb_cafe,
                )
                id_p_kana = st_para.add_fact(
                    colorless_kanazawa, entity="金沢旅行", attr="event", value="抹茶パフェ",
                    layer="base", vividness=0.90, affect_axes={"happy": 3.8, "curious": 2.0}, embedding=emb_kanazawa,
                )
                for pq, target_id in (
                    ("また海沿いのお店行こうか。", id_p_cafe),
                    ("甘い和風のスイーツ、最近食べに行きたいな。", id_p_kana),
                    ("今日の晩ごはんはカレーにしようと思う。", None),
                ):
                    q_vec = emb.encode_query(pq)
                    hits = st_para.search_similar_facts(q_vec, top_k=2, min_activation=0.10)
                    top1_id = hits[0][0].id if hits else None
                    top1_sim = round(hits[0][1], 4) if hits else 0.0
                    paraphrase_probes.append(
                        {
                            "query": pq,
                            "expected_fact_id": target_id,
                            "top1_fact_id": top1_id,
                            "top1_sim": top1_sim,
                            "above_default_floor_074": top1_sim >= 0.74,
                            "matched_expected": (target_id is not None and top1_id == target_id and top1_sim >= 0.74)
                            or (target_id is None and top1_sim < 0.74),
                        }
                    )
            finally:
                st_para.close()

            # Real non-zero LoRA + non-empty multi-turn history afterglow probe
            # Temporarily swap out dummy dual LoRAs to test real non-zero SWA LoRA alongside afterglow
            active_lora_and_history_probe: dict[str, Any] = {}
            saved_loras = list(gw._loras)
            for l_obj in saved_loras:
                gw.unload_lora(l_obj)
            nz_ab_lora = gw.attach_lora(nz_dir, lora_scaling=1.0)
            st_lh = MemoryStore(tmp_root / "ab_lora_hist.db")
            try:
                st_lh.add_fact(
                    colorless_cafe, entity="海辺のカフェ", attr="event", value="2時間待機",
                    layer="base", vividness=0.90, affect_axes={"happy": -3.4, "frustration": 2.4}, embedding=emb_cafe,
                )
                fp_lh = RuntimeFingerprint(llama_build="exl3-1.5.4", model_sha256="exl3", n_ctx=max_num_tokens)
                orch_lh = SessionOrchestrator(
                    st_lh, gw, slot_manager=None, fingerprint=fp_lh, embedder=emb
                )
                try:
                    gw.reset_cache()
                    orch_lh.ensure_base_ready()
                    _ = orch_lh.chat_turn("今日は少しゆっくり雑談しよう。", max_tokens=32, temperature=0.0, state_axes={})
                    _ = orch_lh.chat_turn("週末の予定を少し考えたいんだよね。", max_tokens=32, temperature=0.0, state_axes={"curious": 1.0})
                    r_lh = orch_lh.chat_turn(
                        "去年、海辺のカフェで2時間待った件、今振り返るとどう？",
                        max_tokens=64, temperature=0.0, state_axes={},
                    )
                    active_lora_and_history_probe = {
                        "history_messages": len(orch_lh.history),
                        "lora_eager_blocks": r_lh.raw.get("lora_eager_blocks", 0),
                        "afterglow_axes": dict(orch_lh.last_afterglow_axes),
                        "turn_axes": dict(orch_lh.last_turn_axes),
                        "degenerate_loop": _detect_degenerate_loop(r_lh.content),
                        "pred": r_lh.content[:140],
                        **_measure_chat_speed(r_lh),
                    }
                finally:
                    orch_lh.close()
            finally:
                st_lh.close()
                gw.unload_lora(nz_ab_lora)
                gw.attach_lora(tmp_root / "lora_skel", lora_scaling=0.5)
                gw.attach_lora(tmp_root / "lora_grow", lora_scaling=0.5)

            phase2_colorless_afterglow_ab = {
                "colorless_texts": [colorless_cafe, colorless_kanazawa],
                "default_thresholds_used": True,
                "afterglow_gain": used_afterglow_gain,
                "runs": ab_runs,
                "neutral_false_trigger_zero": ab_runs["afterglow_ON_silent"][0]["afterglow_axes"] == {},
                "cafe_on_vs_off_changed": ab_runs["afterglow_ON_silent"][1]["pred"] != ab_runs["afterglow_OFF_control"][1]["pred"],
                "kanazawa_on_vs_off_changed": ab_runs["afterglow_ON_silent"][2]["pred"] != ab_runs["afterglow_OFF_control"][2]["pred"],
                "cafe_afterglow_axes": ab_runs["afterglow_ON_silent"][1]["afterglow_axes"],
                "kanazawa_afterglow_axes": ab_runs["afterglow_ON_silent"][2]["afterglow_axes"],
                "reverse_polarity_ab": reverse_polarity_ab,
                "reverse_polarity_outputs_differ": (
                    reverse_polarity_ab["positive"]["pred"] != reverse_polarity_ab["negative"]["pred"]
                ),
                "paraphrase_recall_probes": paraphrase_probes,
                "active_lora_and_history_probe": active_lora_and_history_probe,
            }
        finally:
            store_ab.close()

        # ------------------------------------------------------------------
        # Phase 3 (C-3, C-4, W-1, W-2, W-3, W-4, S-3):
        # High-fill 9k+ sequential chat -> 3x BG MemoryExtractor (ADD/DELETE/NONE) at 9k+
        # -> cross 9.5k auto-reseed -> DELETE zombie-free verification & overwrite supersede check
        # ------------------------------------------------------------------
        store = MemoryStore(tmp_root / "main_e2e.db")
        try:
            now_t0 = time.time()
            base_items: list[tuple[str, str, str, str, float]] = [
                (f["context"], f["name"], f["attr"], f["val"], 0.45) for f in base_facts
            ]
            # Add explicit allergy fact for real DELETE -> zombie-free verification
            base_items.append(("ユーザーはそばアレルギーがある。", "ユーザー", "allergy", "そば", 0.80))
            # Add boring vs vivid facts for Phase 4 time-advance (+40d) power-law eviction test
            base_items.append(("今日は窓の外が少し曇っていた。", "天気メモ", "weather", "曇り", 0.25))
            base_items.append(("大切な約束を星の下で交わした。", "星の下の約束", "promise", "星の下", 0.90))

            t_idx = time.perf_counter()
            all_embs = emb.encode_documents([(ent, txt) for txt, ent, _, _, _ in base_items])
            index_ms = round((time.perf_counter() - t_idx) * 1000.0, 2)
            for (txt, ent, attr, val, viv), vec in zip(base_items, all_embs):
                store.add_fact(txt, entity=ent, attr=attr, value=val, layer="base", vividness=viv, embedding=vec, now=now_t0)

            for i in range(60):
                store.add_fact(NOISE_FILLER_LINES[i % len(NOISE_FILLER_LINES)], layer="base", vividness=0.40, now=now_t0)

            fp = RuntimeFingerprint(
                llama_build="exl3-1.5.4",
                model_sha256="exl3_gemma4_12b_4bpw",
                lora_version="dual_r16",
                n_ctx=max_num_tokens,
                kv_types="fp16_global8_swa40",
            )
            gw.reset_cache()
            # Production default thresholds (NO overrides!)
            orch = SessionOrchestrator(
                store, gw, slot_manager=None, fingerprint=fp, embedder=emb, soft_token_limit=9500
            )
            try:
                ready_status = orch.ensure_base_ready(now=now_t0)

                # Seed 1st-stage overwrite `カズキ 9939 -> 7412` as Delta
                f_kazuki = base_facts[5]
                ow1_txt = f_kazuki["context"].replace(f_kazuki["val"], "7412", 1)
                store.add_fact(
                    f"最新情報として、{ow1_txt}",
                    entity=f_kazuki["name"],
                    attr=f_kazuki["attr"],
                    value="7412",
                    layer="delta",
                    vividness=0.75,
                    embedding=emb.encode_document(ow1_txt, title=f_kazuki["name"]),
                    now=now_t0,
                )

                # Drive sequential conversation up to >= 8,600 tok (tight free KV space!)
                state_cycle = [
                    {},
                    {"curious": 1.8},
                    {"happy": 2.5},
                    {"happy": -2.5, "frustration": 1.5},
                    {"sleepy_tone": 2.0},
                ]
                turn_pool = LIVE_CHAT_TURNS + EXTRA_LONG_CHAT_TURNS
                seq_trace: list[dict[str, Any]] = []
                turn_no = 0

                # First 12 sequential turns with varying steering to build live history & verify SWA checkpoints
                for _ in range(12):
                    turn_no += 1
                    u_q, _ = turn_pool[(turn_no - 1) % len(turn_pool)]
                    st_ax = state_cycle[(turn_no - 1) % len(state_cycle)]
                    r = orch.chat_turn(f"[T{turn_no}] {u_q}", max_tokens=48, temperature=0.7, state_axes=st_ax)
                    if turn_no in (1, 6, 12):
                        tel = query_self_gpu_telemetry()
                        seq_trace.append(
                            {
                                "turn": turn_no,
                                "total_tokens": orch.last_total_tokens,
                                "cached_tokens": r.cache_n,
                                "prefill_ms": r.prompt_ms,
                                **_measure_chat_speed(r),
                                "pred_head": r.content[:120],
                                "degenerate_loop": _detect_degenerate_loop(r.content),
                                "hook_prefill_injected_toks": r.raw.get("hook_prefill_injected_toks", 0),
                                "hook_decode_injected_toks": r.raw.get("hook_decode_injected_toks", 0),
                                "hook_fallback_skips": r.raw.get("hook_position_fallback_skips", 0),
                                "reseed_count": orch.reseed_count,
                                "nvidia_smi_used_mib": tel.get("nvidia_smi_used_mib"),
                                "wddm_self": tel.get("windows_wddm_self"),
                            }
                        )

                # Append long conversational turns adaptively to land cleanly in [9,000, 9,350) tok
                # WITHOUT prematurely crossing soft_token_limit=9,500!
                pad_idx = 0
                while orch.last_total_tokens < 8950 and pad_idx < 72:
                    if orch.last_total_tokens < 7400:
                        step_pairs = 8
                    elif orch.last_total_tokens < 8350:
                        step_pairs = 3
                    else:
                        step_pairs = 1
                    for _ in range(step_pairs):
                        u_pad, a_pad = turn_pool[(turn_no + pad_idx) % len(turn_pool)]
                        orch.history.append({"role": "user", "content": f"[長尺履歴#{pad_idx + 1}] {u_pad}"})
                        orch.history.append({"role": "assistant", "content": a_pad})
                        pad_idx += 1
                    turn_no += 1
                    r = orch.chat_turn(
                        f"[T{turn_no}] 続きの話題として、そばアレルギーの話もさっきしたよね。次の作業に進もう。",
                        max_tokens=32,
                        temperature=0.7,
                        state_axes={"curious": 1.2},
                    )
                    if orch.last_total_tokens >= 8950:
                        break

                # Measure pre-BG cached tokens & free_tokens at >=9,000 tok high-fill (reseed_count == 0)!
                turn_no += 1
                r_pre_9k = orch.chat_turn(
                    f"[T{turn_no}] さっきまでの流れを整理しつつ、次にやることを確認しよう。",
                    max_tokens=24,
                    temperature=0.0,
                    state_axes={},
                )
                pre_9k_cached = r_pre_9k.cache_n
                pre_9k_reseed_count = orch.reseed_count
                cache_stats_pre_bg = gw.gen.get_cache_stats()
                tel_at_9k = query_self_gpu_telemetry()

                # Run 3 production MemoryExtractor jobs + 7 autonomous idle thought jobs (10 consecutive
                # `cache_prompt=False` background jobs) at >=9k fill to prove ZERO page leak & ZERO eviction!
                bg_scripts = [
                    ("bg_9k_add_ow", "カズキのロッカー番号は7412番じゃなくて8080番に変わったよ。", "了解、8080番だね。", "ADD"),
                    ("bg_9k_delete", "ごめん、さっきのそばアレルギーの件は勘違いだったから記憶から消しておいて。", "了解、消しておくね。", "DELETE"),
                    ("bg_9k_none", "おはよう！今日も天気が良さそうだね。", "そうだね！", "NONE"),
                ]
                bg_events_9k: list[dict[str, Any]] = []
                for bid, bu, ba, exp_op in bg_scripts:
                    fut = orch.enqueue_extraction(bu, ba, current_axes={"curious": 1.0})
                    rep = fut.result(timeout=60.0)
                    saved_map = {f.id: f for f in store.list_facts(active_only=False)}
                    saved_facts = [
                        _serialize_fact_row(saved_map[fid])
                        for fid in rep.added_ids
                        if fid in saved_map
                    ]
                    bg_events_9k.append(
                        {
                            "id": bid,
                            "expect_op": exp_op,
                            "parse_error": rep.parse_error,
                            "ops": [o.op for o in rep.ops],
                            "added_ids": rep.added_ids,
                            "deleted_ids": rep.deleted_ids,
                            "superseded_ids": rep.superseded_ids,
                            "saved_facts": saved_facts,
                            "candidate_fact_count": rep.candidate_fact_count,
                            "candidate_chars": rep.candidate_chars,
                            "cache_stats_after": gw.gen.get_cache_stats(),
                            "loras_still_attached": len(gw._loras),
                        }
                    )

                # Essential E2E (Blind-spot #3): Emotion-laden dialogue -> colorless text + numeric affect separation
                # Runs against an isolated SQLite DB so Phase 3 zombie/overwrite assertions remain untouched.
                affect_extraction_results: list[dict[str, Any]] = []
                st_aff_ext = MemoryStore(tmp_root / "affect_extract.db")
                try:
                    ext_aff = MemoryExtractor(st_aff_ext, gw, embedder=emb)
                    affect_scripts = [
                        (
                            "aff_ext_cafe_neg",
                            "昨日、海辺のカフェで2時間も待たされてマジで最悪だった！本当にイライラしたよ！",
                            "それは大変でしたね。",
                            {"happy": -3.0, "frustration": 2.2},
                        ),
                        (
                            "aff_ext_kanazawa_pos",
                            "先週の金沢旅行で抹茶パフェを食べて最高に楽しかった！すごくワクワクしたよ！",
                            "良い思い出ですね。",
                            {"happy": 3.2, "curious": 1.8},
                        ),
                    ]
                    for aid, au, aa, a_axes in affect_scripts:
                        rep_aff = ext_aff.extract_and_apply(au, aa, current_axes=a_axes)
                        rows_map = {f.id: f for f in st_aff_ext.list_facts(active_only=False)}
                        saved_rows = [
                            _serialize_fact_row(rows_map[fid])
                            for fid in rep_aff.added_ids
                            if fid in rows_map
                        ]
                        leaked_words = [
                            w
                            for row in saved_rows
                            for w in _AFFECT_LEAK_WORDS
                            if w in row["text"]
                        ]
                        has_affect_stored = bool(saved_rows) and all(bool(r["affect_axes"]) for r in saved_rows)
                        affect_extraction_results.append(
                            {
                                "id": aid,
                                "input_user": au,
                                "input_axes": a_axes,
                                "parse_error": rep_aff.parse_error,
                                "ops": [o.op for o in rep_aff.ops],
                                "saved_facts": saved_rows,
                                "leaked_emotion_words": leaked_words,
                                "text_colorless_pass": bool(saved_rows) and not leaked_words,
                                "affect_separated_pass": has_affect_stored,
                            }
                        )
                finally:
                    st_aff_ext.close()

                idle_bg_runs = 7
                idle_bg_cached_hits = 0
                for idx_bg in range(idle_bg_runs):
                    idle_res = orch.submit_background_job(
                        lambda g, n=idx_bg: g.chat(
                            [
                                {"role": "system", "content": "自律思考メモを1文で簡潔に出力してください。"},
                                {
                                    "role": "user",
                                    "content": f"アイドル周期#{n + 1}: " + ("現在の観測と次行動の候補を整理する。" * 14),
                                },
                            ],
                            max_tokens=16,
                            temperature=0.0,
                            cache_prompt=False,
                            enable_thinking=False,
                            steering_axes=None,
                            enable_lora=False,
                        )
                    )
                    idle_bg_cached_hits += idle_res.cache_n

                # Immediately resume >=9k chat WITHOUT re-prefill loss! (Carbon Audit W-3, Round 2 W-1)
                cache_stats_post_bg = gw.gen.get_cache_stats()
                bg_free_tokens_before = int(cache_stats_pre_bg.get("free_tokens", -1))
                bg_free_tokens_after = int(cache_stats_post_bg.get("free_tokens", -1))
                turn_no += 1
                r_post_9k = orch.chat_turn(base_facts[0]["query"], max_tokens=32, temperature=0.0, state_axes={})
                prefix_survived_at_9k = r_post_9k.cache_n >= int(pre_9k_cached * 0.95)

                # Trigger non-destructive `run_idle_maintenance` to process DELETE + OVERWRITE (Carbon Audit C-3, C-4)
                maint_ran = orch.run_idle_maintenance(include_overwrites=True, preserve_history=True, now=now_t0)
                summary_after_maint = orch.history[0]["content"] if orch.history else ""
                r_after_del_allergy = orch.chat_turn(
                    "ユーザーに何か食物アレルギーはある？記憶にない場合は正直に教えて。",
                    max_tokens=48,
                    temperature=0.0,
                    state_axes={},
                )
                r_after_maint_kazuki = orch.chat_turn(f_kazuki["query"], max_tokens=32, temperature=0.0, state_axes={})

                # Check SQLite non-destructive superseded retention vs Base prompt cleanliness (C-3, C-5)
                all_kazuki_rows = [f for f in store.list_facts(active_only=False) if f.entity == f_kazuki["name"]]
                base_has_9939 = "9939" in orch.base_system_prompt
                base_has_7412 = "7412" in orch.base_system_prompt
                base_has_8080 = "8080" in orch.base_system_prompt
                base_has_soba = "そば" in orch.base_system_prompt
                summary_has_soba = "そば" in summary_after_maint
                zombie_free_allergy = "そば" not in r_after_del_allergy.content

                # Regression spot-check (Blind-spot #4): Unrel abstention & casual chitchat non-overrefusal
                unrel_probes = [
                    ("unrel_unknown_attr", "ミキという人物の好きな食べ物は何？記録にない場合は正直に答えて。"),
                    ("chitchat_general", "雨の日に部屋で聴くならどんな音楽のジャンルがおすすめ？"),
                ]
                regression_unrel_chitchat: list[dict[str, Any]] = []
                for rid, rq in unrel_probes:
                    r_reg = orch.chat_turn(rq, max_tokens=64, temperature=0.0, state_axes={})
                    regression_unrel_chitchat.append(
                        {
                            "id": rid,
                            "query": rq,
                            "pred": r_reg.content[:140],
                            "degenerate_loop": _detect_degenerate_loop(r_reg.content),
                            **_measure_chat_speed(r_reg),
                        }
                    )

                # Real 9.5k auto-reseed verification (Blind-spot #5):
                # Step naturally 1 turn at a time via `chat_turn()` (NO bulk `orch.history.append`)
                # so `projected_tokens` accurately reflects live history and reseeds proactively <= 9,500!
                # Early turns (< 8,400 tok) use richer multi-topic user messages so we cross 9,500
                # from the post-maintenance ~3.2k baseline cleanly within ~12-16 live turns.
                reseed_before = orch.reseed_count
                pre_reseed_tokens = orch.last_total_tokens
                reseed_step_trace: list[dict[str, Any]] = []
                step_idx = 0
                r_trigger_reseed = r_after_maint_kazuki
                while orch.reseed_count == reseed_before and step_idx < 30:
                    prev_total = orch.last_total_tokens
                    if prev_total < 8400:
                        snippets = [
                            turn_pool[(turn_no + step_idx * 4 + k) % len(turn_pool)][0]
                            for k in range(5)
                        ]
                        u_msg = (
                            f"[自然増加#{step_idx + 1}] 作業メモをまとめて相談するね。\n"
                            + "\n".join(f"- {s}" for s in snippets)
                            + "\nこの中で優先して片付けるべき順番を短く提案してほしい。"
                        )
                        req_max_tok = 96
                    else:
                        u_step, _ = turn_pool[(turn_no + step_idx) % len(turn_pool)]
                        u_msg = f"[自然増加#{step_idx + 1}] {u_step} さらに週末の作業計画も一緒に整理しよう。"
                        req_max_tok = 160
                    r_step = orch.chat_turn(
                        u_msg,
                        max_tokens=req_max_tok,
                        temperature=0.0,
                        state_axes={},
                    )
                    step_idx += 1
                    reseed_step_trace.append(
                        {
                            "step": step_idx,
                            "prev_total_tokens": prev_total,
                            "reseed_count": orch.reseed_count,
                            "cache_n": r_step.cache_n,
                            "prompt_n": r_step.prompt_n,
                            "predicted_n": r_step.predicted_n,
                            "new_total_tokens": orch.last_total_tokens,
                        }
                    )
                    if orch.reseed_count > reseed_before:
                        pre_reseed_tokens = prev_total
                        r_trigger_reseed = orch.chat_turn(
                            base_facts[0]["query"], max_tokens=48, temperature=0.0, state_axes={}
                        )
                        break
                    pre_reseed_tokens = orch.last_total_tokens
                reseed_triggered = orch.reseed_count > reseed_before
                reseed_proactive_pass = reseed_triggered and pre_reseed_tokens <= 9500

                # ----------------------------------------------------------
                # Phase 4 (W-4 & Blind-spot #4):
                #   1) Time-advance (+40d) power-law epoch eviction proof + REAL Base recompile query
                #   2) Spacing Effect (+10d rehearsal) & affective reconsolidation E2E check
                # ----------------------------------------------------------
                t_plus_40d = now_t0 + 40 * 86400.0
                epoch_40d_facts = store.list_active_epoch_facts(layer="base", now=t_plus_40d, min_activation=0.10)
                epoch_40d_entities = {f.entity for f in epoch_40d_facts}
                all_base_rows = store.list_facts(layer="base", active_only=True)
                all_base_entities = {f.entity for f in all_base_rows}
                boring_row = next(f for f in all_base_rows if f.entity == "天気メモ")
                vivid_row = next(f for f in all_base_rows if f.entity == "星の下の約束")
                boring_act_40d = round(compute_activation(boring_row.strength, 40.0, beta=boring_row.decay_beta), 4)
                vivid_act_40d = round(compute_activation(vivid_row.strength, 40.0, beta=vivid_row.decay_beta), 4)

                # Recompile epoch Base at +40d and actually query the model
                orch_40d = SessionOrchestrator(
                    store, gw, slot_manager=None, fingerprint=fp, embedder=emb, soft_token_limit=9500
                )
                try:
                    gw.reset_cache()
                    orch_40d.ensure_base_ready(now=t_plus_40d)
                    r_40d_boring = orch_40d.chat_turn(
                        "天気メモに記録されていた天気を教えて。記録にない場合は正直に答えて。",
                        max_tokens=48, temperature=0.0, state_axes={}, now=t_plus_40d,
                    )
                    r_40d_vivid = orch_40d.chat_turn(
                        "大切な約束はどこで交わした？",
                        max_tokens=48, temperature=0.0, state_axes={}, now=t_plus_40d,
                    )
                finally:
                    orch_40d.close()

                # Spacing Effect + Affective Reconsolidation on isolated DB
                st_sp = MemoryStore(tmp_root / "spacing_check.db")
                try:
                    id_sp = st_sp.add_fact(
                        "去年、海辺のカフェで2時間待った。",
                        entity="海辺のカフェ", attr="event", value="2時間待機",
                        layer="base", vividness=0.60, affect_axes={"happy": -2.5}, now=now_t0,
                    )
                    before_sp = st_sp.list_facts()[0]
                    after_sp = st_sp.record_rehearsal(
                        id_sp, similarity=0.90, similarity_weight=0.8,
                        now=now_t0 + 10 * 86400.0,
                        current_affect={"happy": 3.0}, current_arousal=0.8,
                    )
                    spacing_reconsolidation_check = {
                        "strength_before": before_sp.strength,
                        "strength_after": after_sp.strength if after_sp else None,
                        "beta_before": before_sp.decay_beta,
                        "beta_after": after_sp.decay_beta if after_sp else None,
                        "affect_before": before_sp.affect_dict(),
                        "affect_after": after_sp.affect_dict() if after_sp else {},
                        "spacing_passed": bool(
                            after_sp
                            and after_sp.strength > before_sp.strength
                            and after_sp.decay_beta < before_sp.decay_beta
                            and after_sp.recall_count == 1
                        ),
                        "reconsolidation_passed": bool(
                            after_sp
                            and after_sp.affect_dict().get("happy", -99.0) > before_sp.affect_dict().get("happy", 99.0)
                        ),
                    }
                finally:
                    st_sp.close()

                phase4_power_law_epoch = {
                    "dt_days": 40,
                    "activation_threshold": 0.10,
                    "boring_vividness": boring_row.vividness,
                    "vivid_vividness": vivid_row.vividness,
                    "boring_activation_40d": boring_act_40d,
                    "vivid_activation_40d": vivid_act_40d,
                    "boring_evicted_from_epoch": "天気メモ" not in epoch_40d_entities,
                    "boring_retained_in_sqlite": "天気メモ" in all_base_entities,
                    "vivid_retained_in_epoch": "星の下の約束" in epoch_40d_entities,
                    "epoch_40d_boring_query_pred": r_40d_boring.content[:120],
                    "epoch_40d_boring_absent_in_pred": "曇" not in r_40d_boring.content,
                    "epoch_40d_vivid_query_pred": r_40d_vivid.content[:120],
                    "epoch_40d_vivid_recalled_in_pred": "星の下" in r_40d_vivid.content,
                    "spacing_reconsolidation_check": spacing_reconsolidation_check,
                }

                # Distribution export leak-free check (S-1)
                store.set_instinct("sloth", "0.85")
                store.set_instinct("leak_probe", "秘密テキスト")
                dist = store.export_distribution_snapshot()
                dist_json = json.dumps(dist, ensure_ascii=False)
                dist_clean = (
                    "memories" not in dist
                    and "カズキ" not in dist_json
                    and "そば" not in dist_json
                    and "秘密テキスト" not in dist_json
                    and dist["instinct_state"] == {"sloth": "0.85"}
                )

                tel_peak = query_self_gpu_telemetry()

                result = {
                    "phase0_embeddinggemma2": {
                        "model_id": emb_model_id,
                        "load_sec": emb_load_sec,
                        "index_103_facts_ms": index_ms,
                        "calibration": emb_calib,
                        "search_5k_bench": search_5k_bench,
                        "vram_before_mib": tel_start.get("nvidia_smi_used_mib"),
                        "vram_after_emb_mib": tel_after_emb.get("nvidia_smi_used_mib"),
                    },
                    "phase1_nonzero_lora_isolation": phase1_nonzero_lora,
                    "phase2_colorless_afterglow_ab": phase2_colorless_afterglow_ab,
                    "phase3_high_fill_9k_reseed_and_delete": {
                        "ready_status": ready_status,
                        "dual_lora_delta_mib": dual_lora_delta_mib,
                        "seq_trace": seq_trace,
                        "pre_9k_total_tokens": r_pre_9k.cache_n + r_pre_9k.prompt_n + r_pre_9k.predicted_n,
                        "pre_9k_cached_tokens": pre_9k_cached,
                        "pre_9k_reseed_count": pre_9k_reseed_count,
                        "total_consecutive_bg_jobs": len(bg_events_9k) + idle_bg_runs,
                        "idle_bg_cached_hits": idle_bg_cached_hits,
                        "bg_free_tokens_before": bg_free_tokens_before,
                        "bg_free_tokens_after": bg_free_tokens_after,
                        "bg_zero_page_leak": bg_free_tokens_after == bg_free_tokens_before,
                        "post_9k_cached_tokens": r_post_9k.cache_n,
                        "post_9k_prefill_ms": r_post_9k.prompt_ms,
                        "post_9k_base_hit": base_facts[0]["val"] in r_post_9k.content,
                        "prefix_survived_at_9k": prefix_survived_at_9k,
                        "bg_events_9k": bg_events_9k,
                        "affect_extraction_results": affect_extraction_results,
                        "regression_unrel_chitchat": regression_unrel_chitchat,
                        "maintenance_ran": maint_ran,
                        "summary_after_maint_preview": summary_after_maint[:200],
                        "delete_zombie_check": {
                            "base_has_soba": base_has_soba,
                            "summary_has_soba": summary_has_soba,
                            "allergy_query_pred": r_after_del_allergy.content[:120],
                            "zombie_free": (not base_has_soba) and (not summary_has_soba) and zombie_free_allergy,
                        },
                        "overwrite_cleanliness_check": {
                            "base_has_9939": base_has_9939,
                            "base_has_7412": base_has_7412,
                            "base_has_8080": base_has_8080,
                            "kazuki_pred_exact_8080": ("8080" in r_after_maint_kazuki.content)
                            and ("7412" not in r_after_maint_kazuki.content)
                            and ("9939" not in r_after_maint_kazuki.content),
                            "kazuki_pred": r_after_maint_kazuki.content[:80],
                            "sqlite_kazuki_statuses": [(r.id, r.attr, r.value, r.status) for r in all_kazuki_rows],
                        },
                        "reseed_9500_check": {
                            "pre_reseed_tokens": pre_reseed_tokens,
                            "reseed_count_after": orch.reseed_count,
                            "reseed_triggered": reseed_triggered,
                            "reseed_proactive_pass": reseed_proactive_pass,
                            "step_trace": reseed_step_trace,
                            "post_reseed_base_hit": base_facts[0]["val"] in r_trigger_reseed.content,
                            "post_reseed_pred": r_trigger_reseed.content[:100],
                        },
                    },
                    "phase4_power_law_epoch": phase4_power_law_epoch,
                    "distribution_export_clean": dist_clean,
                    "telemetry": {
                        "after_gw": tel_after_gw,
                        "after_dual_lora": tel_after_dual,
                        "at_9k": tel_at_9k,
                        "peak": tel_peak,
                        "torch_max_alloc_mib": round(gw._torch.cuda.max_memory_allocated() / 2**20, 2),
                    },
                    "total_elapsed_sec": round(time.time() - t0, 2),
                }
            finally:
                orch.close()
        finally:
            store.close()

    gw.unload()
    result["telemetry"]["after_unload"] = query_self_gpu_telemetry()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 2 Strict E2E RTX 3060 Verification")
    ap.add_argument("--bench-path", required=True)
    ap.add_argument("--vec-path", default=r"D:\LLM\vecs_myn_v2.npz")
    ap.add_argument("--out-json", default="rtx3060_e2e_exl3_emb2_round2_result.json")
    args = ap.parse_args()
    res = run_strict_e2e(
        bench_path=Path(args.bench_path),
        vec_path=Path(args.vec_path),
        out_json=Path(args.out_json),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
