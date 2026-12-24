"""Full-stack RTX 3060 12GB E2E integration verification:
ExLlamaV3Gateway (EXL3 4.0bpw + FP16 12k + 2-stage LoRA + Mode C)
+ EmbeddingGemma 2 (270M text-only CPU, MRL 256-dim)
+ SessionOrchestrator + MemoryStore (V_e / power-law / afterglow) + MemoryExtractor (C-1 filtered).

Directly verifies every Carbon Audit finding on real hardware:
  - Phase 0: EmbeddingGemma 2 CPU load latency, 0 MiB VRAM, Japanese retrieval score calibration.
  - Phase 1: SCOPED_SYS_RULES chronological priority fix on 3 attribute-matched overwrites (`カズキ 9939->7412`).
  - Phase 2: 30-turn sequential live chat with per-turn varying steering `alpha_t`, tracking
             SWA `interval=256` checkpoint VRAM/WDDM growth + interleaved production `MemoryExtractor`
             (100+ fact DB, filtered `<= 1,024 tok`, `enable_lora=False`) verifying ZERO prefix eviction.
  - Phase 3: Silent emotional afterglow (`alpha_affect`) A/B verification (neutral vs sad vs happy recall).
  - Phase 4: Non-destructive `run_idle_maintenance()` preserving ongoing dialogue via `<conversation_summary>`.
  - Phase 5: Clean `unload()` releasing GPU VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mvp.embedding_provider import EmbeddingGemma2Provider, cosine_similarity
from mvp.eval_issue22_exl3_rtx3060 import (
    EXTRA_LONG_CHAT_TURNS,
    query_self_gpu_telemetry,
)
from mvp.exl3_gateway import ExLlamaV3Gateway
from mvp.memory_store import MemoryStore
from mvp.orchestrator import SessionOrchestrator
from mvp.ports import RuntimeFingerprint
from mvp.smoke_test_rtx3060 import LIVE_CHAT_TURNS, NOISE_FILLER_LINES


def _attach_synthetic_dual_lora(gw: ExLlamaV3Gateway, tmp_root: Path, rank: int = 16) -> dict[str, Any]:
    """Attach two zero-output r=16 LoRAs to verify VRAM + `enable_lora=False` stash/restore."""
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

    vram_before = round(gw._torch.cuda.memory_allocated() / 2**20, 2)
    for name in ("lora_skeleton", "lora_growth"):
        ldir = tmp_root / name
        ldir.mkdir(parents=True, exist_ok=True)
        (ldir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": rank * 2, "target_modules": list(target_names)}),
            encoding="utf-8",
        )
        tensors = {}
        for key, in_f, out_f in specs:
            tensors[f"base_model.model.{key}.lora_A.weight"] = gw._torch.zeros((rank, in_f), dtype=gw._torch.float16)
            tensors[f"base_model.model.{key}.lora_B.weight"] = gw._torch.zeros((out_f, rank), dtype=gw._torch.float16)
        save_file(tensors, str(ldir / "adapter_model.safetensors"))
        gw.attach_lora(ldir, lora_scaling=0.5)

    vram_after = round(gw._torch.cuda.memory_allocated() / 2**20, 2)
    return {
        "loaded": len(gw._loras),
        "rank": rank,
        "num_target_linears": len(specs),
        "vram_delta_mib": round(vram_after - vram_before, 2),
    }


def _calibrate_japanese_embedding_scores(emb: EmbeddingGemma2Provider) -> dict[str, Any]:
    """Measure real Japanese relevant vs unrelated cosine score distributions on EmbeddingGemma 2."""
    pairs = [
        ("金沢旅行でお母さん向けに買ったお土産は？", "金沢旅行", "金沢駅のお土産屋で母向けに九谷焼の青い湯呑みを1客買った。"),
        ("海辺のカフェでの約束の話覚えてる？", "海辺のカフェ", "去年、海辺のカフェで約束をすっぽかされてとても悲しかった。"),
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

    return {
        "dim": emb.dim,
        "backend": emb.backend_name,
        "device": emb.device,
        "batch_6_docs_ms": batch_doc_ms,
        "median_query_ms": round(statistics.median(q_times), 2),
        "pos_min": round(min(pos_scores), 4),
        "pos_median": round(statistics.median(pos_scores), 4),
        "pos_max": round(max(pos_scores), 4),
        "neg_min": round(min(neg_scores), 4),
        "neg_median": round(statistics.median(neg_scores), 4),
        "neg_max": round(max(neg_scores), 4),
        "separation_margin_min_pos_vs_max_neg": round(min(pos_scores) - max(neg_scores), 4),
    }


def run_e2e_verification(
    *,
    bench_path: Path,
    vec_path: Path,
    out_json: Path,
    model_repo: str = "LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw",
    emb_model_id: str = "google/embeddinggemma-2",
    emb_dim: int = 256,
    max_num_tokens: int = 12288,
    n_turns: int = 30,
) -> dict[str, Any]:
    t0 = time.time()
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    base_facts = bench["facts"][:100]

    tel_start = query_self_gpu_telemetry()

    # Phase 0: Load EmbeddingGemma 2 on CPU (verify 0 MiB VRAM usage)
    t_emb = time.perf_counter()
    emb = EmbeddingGemma2Provider(emb_model_id, truncate_dim=emb_dim, device="cpu")
    emb_load_sec = round(time.perf_counter() - t_emb, 2)
    tel_after_emb = query_self_gpu_telemetry()
    emb_calib = _calibrate_japanese_embedding_scores(emb)

    # Derive calibrated sim_floor / sim_ceil directly from real Japanese EmbeddingGemma 2 scores
    # Place floor strictly above neg_max (with small buffer) so unrelated chats never trigger false afterglow
    sim_floor = round(min(0.82, max(emb_calib["neg_max"] + 0.03, (emb_calib["neg_max"] + emb_calib["pos_min"]) / 2.0)), 4)
    sim_ceil = round(max(sim_floor + 0.12, emb_calib["pos_max"]), 4)
    rehearsal_thresh = round(min(sim_floor + 0.02, emb_calib["pos_min"]), 4)

    # Load ExLlamaV3Gateway + 2-stage r=16 LoRA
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
        lora_info = _attach_synthetic_dual_lora(gw, Path(tmpd) / "loras", rank=16)
        tel_after_lora = query_self_gpu_telemetry()

        store = MemoryStore(Path(tmpd) / "e2e_myn.db")
        try:
            # Seed 100 Base facts + 2 emotional vivid memories + noise fillers, batch-embedded by EmbeddingGemma 2
            base_items: list[tuple[str, str, str, str, float, dict[str, float]]] = []
            for f in base_facts:
                base_items.append((f["context"], f["name"], f["attr"], f["val"], 0.40, {}))
            base_items.append(
                (
                    "去年、海辺のカフェで約束をすっぽかされてすごく傷ついて悲しかった。",
                    "海辺のカフェ",
                    "episode",
                    "すっぽかし",
                    0.90,
                    {"happy": -3.2, "frustration": 2.2, "sleepy_tone": 2.5},  # sleepy_tone must be stripped!
                )
            )
            base_items.append(
                (
                    "春の金沢旅行で抹茶パフェの金箔を笑いながら食べて最高に楽しかった。",
                    "金沢旅行",
                    "episode",
                    "抹茶パフェ",
                    0.90,
                    {"happy": 3.5, "curious": 1.5},
                )
            )
            t_idx = time.perf_counter()
            all_embs = emb.encode_documents([(ent, txt) for txt, ent, _, _, _, _ in base_items])
            index_102_ms = round((time.perf_counter() - t_idx) * 1000.0, 2)

            for (txt, ent, attr, val, viv, aff), vec in zip(base_items, all_embs):
                store.add_fact(txt, entity=ent, attr=attr, value=val, layer="base", vividness=viv, affect_axes=aff, embedding=vec)

            # Add 60 noise filler lines to reach realistic ~3.5k-4k Base token scale
            for i in range(60):
                store.add_fact(NOISE_FILLER_LINES[i % len(NOISE_FILLER_LINES)], layer="base", vividness=0.35)

            fp = RuntimeFingerprint(
                llama_build="exl3-1.5.4",
                model_sha256="exl3_gemma4_12b_4bpw",
                lora_version="dual_r16",
                n_ctx=max_num_tokens,
                kv_types="fp16_global8_swa40",
            )
            orch = SessionOrchestrator(
                store,
                gw,
                slot_manager=None,  # Resident ExLlamaV3: no disk binary slot needed
                fingerprint=fp,
                embedder=emb,
                soft_token_limit=9500,
                afterglow_sim_floor=sim_floor,
                afterglow_sim_ceil=sim_ceil,
                afterglow_gain=0.80,
                rehearsal_sim_threshold=rehearsal_thresh,
            )
            try:
                ready_status = orch.ensure_base_ready()
                tel_after_base = query_self_gpu_telemetry()

                # ----------------------------------------------------------
                # Phase 1: SCOPED_SYS_RULES chronological priority Overwrite check (3/3 target)
                # ----------------------------------------------------------
                ow_specs = [
                    (base_facts[5], "7412"),        # カズキ pin: 9939 -> 7412
                    (base_facts[45], "特製担々麺"),  # ユキキ food: 海鮮ラザニア -> 特製担々麺
                    (base_facts[85], "ポポ丸改"),    # フユキ pet: わさび子 -> ポポ丸改
                ]
                for f, nv in ow_specs:
                    ow_txt = f["context"].replace(f["val"], nv, 1)
                    ow_emb = emb.encode_document(ow_txt, title=f["name"])
                    store.add_fact(
                        f"最新情報として、{ow_txt}",
                        entity=f["name"],
                        attr=f["attr"],
                        value=nv,
                        layer="delta",
                        vividness=0.75,
                        embedding=ow_emb,
                    )

                ow_results: list[dict[str, Any]] = []
                ow_hits = 0
                for f, nv in ow_specs:
                    r = orch.chat_turn(f["query"], max_tokens=40, temperature=0.0)
                    ok = (nv in r.content) and (f["val"] not in r.content)
                    if ok:
                        ow_hits += 1
                    ow_results.append({"name": f["name"], "expected": nv, "old": f["val"], "ok": ok, "pred": r.content[:90]})

                # ----------------------------------------------------------
                # Phase 3 (before long chat fills history): Silent Emotional Afterglow A/B
                # Same neutral state_axes={} -> different memories trigger different silent steering!
                # ----------------------------------------------------------
                afterglow_probes = [
                    {"id": "ag_neutral", "q": "おはよう！今日は窓の外が気持ちいいね。"},
                    {"id": "ag_sad_cafe", "q": "ねえ、去年の海辺のカフェでの約束のこと、今どう思ってる？一言で。"},
                    {"id": "ag_happy_kanazawa", "q": "春の金沢旅行で抹茶パフェを食べたこと、今思い出すとどんな気分？一言で。"},
                ]
                afterglow_results: list[dict[str, Any]] = []
                for ap in afterglow_probes:
                    # Run on fresh neutral Base context so dialogue text doesn't confound A/B
                    saved_hist = list(orch.history)
                    orch.history = []
                    r = orch.chat_turn(ap["q"], max_tokens=64, temperature=0.0, state_axes={})
                    afterglow_results.append(
                        {
                            "id": ap["id"],
                            "query": ap["q"],
                            "afterglow_axes": dict(orch.last_afterglow_axes),
                            "turn_axes": dict(orch.last_turn_axes),
                            "recalled_ids": list(orch.last_recalled_fact_ids),
                            "pred": r.content[:120],
                            "cached_tokens": r.cache_n,
                            "prefill_ms": r.prompt_ms,
                        }
                    )
                    orch.history = saved_hist

                # ----------------------------------------------------------
                # Phase 2: 30-Turn Sequential Live Chat (varying alpha_t + SWA interval=256 VRAM
                #          + Interleaved production MemoryExtractor on 160+ fact DB!)
                # ----------------------------------------------------------
                state_cycle: list[dict[str, float]] = [
                    {},
                    {"curious": 1.8},
                    {"happy": 2.5},
                    {"happy": -2.5, "frustration": 1.5},
                    {"sleepy_tone": 2.0},
                    {"happy": 1.5, "lonely": 1.2},
                ]
                turn_pool = [u for u, _ in (LIVE_CHAT_TURNS + EXTRA_LONG_CHAT_TURNS)]
                bg_extraction_events: list[dict[str, Any]] = []
                bg_scripts = {
                    10: ("実は来月から札幌の中央区に引っ越すことになったんだ。", "ADD"),
                    20: ("おはよう！今日は風が気持ちいいね。", "NONE"),
                    28: ("カズキのロッカー番号はやっぱり7412番じゃなくて8080番に変わったよ。", "ADD"),
                }

                seq_telemetry: list[dict[str, Any]] = []
                for turn_idx in range(1, n_turns + 1):
                    u_text = f"[T{turn_idx}] {turn_pool[(turn_idx - 1) % len(turn_pool)]}"
                    st_axes = state_cycle[(turn_idx - 1) % len(state_cycle)]
                    r = orch.chat_turn(u_text, max_tokens=48, temperature=0.7, state_axes=st_axes)

                    if turn_idx in bg_scripts:
                        bg_u, expect_op = bg_scripts[turn_idx]
                        pre_cached = r.cache_n
                        fut = orch.enqueue_extraction(bg_u, r.content, current_axes=st_axes)
                        rep = fut.result(timeout=60.0)
                        # Measure next turn cache survival immediately via quick health/cache check
                        bg_extraction_events.append(
                            {
                                "at_turn": turn_idx,
                                "expect_op": expect_op,
                                "parse_error": rep.parse_error,
                                "ops": [o.op for o in rep.ops],
                                "added_ids": rep.added_ids,
                                "deleted_ids": rep.deleted_ids,
                                "candidate_fact_count": rep.candidate_fact_count,
                                "candidate_chars": rep.candidate_chars,
                                "pre_turn_cached_tokens": pre_cached,
                                "cache_stats_after_bg": gw.gen.get_cache_stats(),
                                "loras_still_attached": len(gw._loras),
                            }
                        )

                    if turn_idx in (1, 5, 10, 11, 15, 20, 21, 25, 28, 29, n_turns):
                        tel = query_self_gpu_telemetry()
                        seq_telemetry.append(
                            {
                                "turn": turn_idx,
                                "total_tokens": orch.last_total_tokens,
                                "cached_tokens": r.cache_n,
                                "prompt_n": r.prompt_n,
                                "prefill_ms": r.prompt_ms,
                                "predicted_n": r.predicted_n,
                                "reseed_count": orch.reseed_count,
                                "steering_applied": dict(orch.last_turn_axes),
                                "hook_fallback_skips": r.raw.get("hook_position_fallback_skips", 0),
                                "nvidia_smi_used_mib": tel.get("nvidia_smi_used_mib"),
                                "wddm_self": tel.get("windows_wddm_self"),
                                "pred_head": r.content[:60],
                            }
                        )

                # Verify post-30-turn recall of both Base fact and newly extracted fact ("札幌" / "8080")
                r_post_base = orch.chat_turn(base_facts[0]["query"], max_tokens=32, temperature=0.0)
                r_post_ext = orch.chat_turn("来月から引っ越す予定の場所はどこだっけ？", max_tokens=32, temperature=0.0)
                r_post_ow = orch.chat_turn(base_facts[5]["query"], max_tokens=32, temperature=0.0)

                # ----------------------------------------------------------
                # Phase 4: Non-destructive `run_idle_maintenance()` (Carbon C-4)
                # ----------------------------------------------------------
                hist_len_before_maint = len(orch.history)
                maint_ran = orch.run_idle_maintenance(include_overwrites=True, preserve_history=True)
                hist_after_maint = list(orch.history)
                r_after_maint_ow = orch.chat_turn(base_facts[5]["query"], max_tokens=32, temperature=0.0)
                tel_peak = query_self_gpu_telemetry()

                # Distribution safety check on real populated SQLite DB
                dist = store.export_distribution_snapshot()
                dist_json = json.dumps(dist, ensure_ascii=False)
                dist_leak_free = (
                    "memories" not in dist
                    and "カズキ" not in dist_json
                    and "札幌" not in dist_json
                    and "海辺のカフェ" not in dist_json
                )

                result = {
                    "phase0_embeddinggemma2": {
                        "model_id": emb_model_id,
                        "load_sec": emb_load_sec,
                        "index_102_facts_ms": index_102_ms,
                        "calibration": emb_calib,
                        "derived_thresholds": {
                            "sim_floor": sim_floor,
                            "sim_ceil": sim_ceil,
                            "rehearsal_thresh": rehearsal_thresh,
                        },
                        "vram_before_mib": tel_start.get("nvidia_smi_used_mib"),
                        "vram_after_emb_mib": tel_after_emb.get("nvidia_smi_used_mib"),
                    },
                    "engine": {
                        "ready_status": ready_status,
                        "dual_lora": lora_info,
                        "gateway_health": gw.health(),
                        "telemetry_after_gw": tel_after_gw,
                        "telemetry_after_lora": tel_after_lora,
                        "telemetry_after_base": tel_after_base,
                        "telemetry_peak": tel_peak,
                        "torch_max_alloc_mib": round(gw._torch.cuda.max_memory_allocated() / 2**20, 2),
                    },
                    "phase1_overwrite_with_priority_rule": {
                        "hits": ow_hits,
                        "n": len(ow_specs),
                        "details": ow_results,
                    },
                    "phase2_30turn_sequential": {
                        "n_turns": n_turns,
                        "final_reseed_count": orch.reseed_count,
                        "telemetry_trace": seq_telemetry,
                        "bg_extraction_events": bg_extraction_events,
                        "post_30turn_recall": {
                            "base_0_hit": base_facts[0]["val"] in r_post_base.content,
                            "base_0_pred": r_post_base.content[:80],
                            "extracted_city_hit": "札幌" in r_post_ext.content or "中央" in r_post_ext.content,
                            "extracted_city_pred": r_post_ext.content[:80],
                            "latest_kazuki_pin_hit": ("8080" in r_post_ow.content) or ("7412" in r_post_ow.content),
                            "latest_kazuki_pin_pred": r_post_ow.content[:80],
                        },
                    },
                    "phase3_silent_afterglow": afterglow_results,
                    "phase4_nondestructive_maintenance": {
                        "hist_len_before": hist_len_before_maint,
                        "maintenance_ran": maint_ran,
                        "hist_len_after": len(hist_after_maint),
                        "has_conversation_summary": any("<conversation_summary>" in m["content"] for m in hist_after_maint),
                        "summary_preview": hist_after_maint[0]["content"][:180] if hist_after_maint else "",
                        "post_maint_kazuki_pred": r_after_maint_ow.content[:80],
                        "old_9939_removed_from_base": "9939" not in orch.base_system_prompt,
                    },
                    "distribution_export_leak_free": dist_leak_free,
                    "total_elapsed_sec": round(time.time() - t0, 2),
                }
            finally:
                orch.close()
        finally:
            store.close()

    # Phase 5: Unload model & verify clean VRAM release
    gw.unload()
    result["telemetry_after_unload"] = query_self_gpu_telemetry()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="E2E ExLlamaV3 + EmbeddingGemma 2 + Affect Memory RTX 3060 Test")
    ap.add_argument("--bench-path", required=True)
    ap.add_argument("--vec-path", default=r"D:\LLM\vecs_myn_v2.npz")
    ap.add_argument("--out-json", default="rtx3060_e2e_exl3_emb2_result.json")
    ap.add_argument("--n-turns", type=int, default=30)
    args = ap.parse_args()
    res = run_e2e_verification(
        bench_path=Path(args.bench_path),
        vec_path=Path(args.vec_path),
        out_json=Path(args.out_json),
        n_turns=args.n_turns,
    )
    print(
        json.dumps(
            {
                "elapsed_sec": res["total_elapsed_sec"],
                "emb2_calib": res["phase0_embeddinggemma2"]["calibration"],
                "phase1_ow": {k: v for k, v in res["phase1_overwrite_with_priority_rule"].items() if k != "details"},
                "phase2_post": res["phase2_30turn_sequential"]["post_30turn_recall"],
                "phase2_bg": res["phase2_30turn_sequential"]["bg_extraction_events"],
                "phase3_afterglow": res["phase3_silent_afterglow"],
                "phase4_maint": res["phase4_nondestructive_maintenance"],
                "peak_vram": res["engine"]["telemetry_peak"],
                "after_unload_vram": res["telemetry_after_unload"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
