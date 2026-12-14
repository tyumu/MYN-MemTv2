"""Live benchmark for `MemoryExtractor` (`ADD / DELETE / NONE`) on Gemma 4 12B `llama-server`."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from mvp.extractor import MemoryExtractor
from mvp.llama_client import LlamaServerClient
from mvp.memory_store import MemoryStore


def run_extractor_eval(
    server_url: str,
    *,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    client = LlamaServerClient(server_url)
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(Path(td) / "eval_ext.db")
        try:
            id_drink = store.add_fact(
                "ユーザーの好きな飲み物はコーヒー。",
                entity="ユーザー",
                attr="drink",
                value="コーヒー",
                layer="base",
            )
            id_allergy = store.add_fact(
                "ユーザーはそばアレルギーがある。",
                entity="ユーザー",
                attr="allergy",
                value="そば",
                layer="base",
            )
            id_hobby = store.add_fact(
                "ユーザーは毎週日曜日にランニングをしている。",
                entity="ユーザー",
                attr="hobby",
                value="ランニング",
                layer="base",
            )
            id_old_gym = store.add_fact(
                "ユーザーは駅前フィットネスジムに通っている。",
                entity="ユーザー",
                attr="gym",
                value="駅前フィットネスジム",
                layer="base",
            )
            ext = MemoryExtractor(store, client)

            cases: list[dict[str, Any]] = [
                # 4 x ADD (new facts)
                {
                    "id": "add_01",
                    "kind": "ADD",
                    "user": "実は来月から福岡市の早良区に引っ越すことになったんだ。",
                    "assistant": "引っ越し楽しみだね！",
                    "expect_sub": "早良区",
                },
                {
                    "id": "add_02",
                    "kind": "ADD",
                    "user": "うちで「もち」って名前の白猫を飼い始めたよ。",
                    "assistant": "かわいい名前だね！",
                    "expect_sub": "もち",
                },
                {
                    "id": "add_03",
                    "kind": "ADD",
                    "user": "誕生日は11月23日なんだよね。",
                    "assistant": "覚えておくね！",
                    "expect_sub": "11月23日",
                },
                {
                    "id": "add_04",
                    "kind": "ADD",
                    "user": "愛車はホンダのN-BOXに乗ってるよ。",
                    "assistant": "運転しやすそうだね。",
                    "expect_sub": "N-BOX",
                },
                # 2 x OVERWRITE (ADD new value for existing entity/attr)
                {
                    "id": "ow_01",
                    "kind": "OVERWRITE",
                    "user": "最近コーヒーをやめて、好きな飲み物はほうじ茶に変わったんだ。",
                    "assistant": "ほうじ茶も落ち着くよね。",
                    "expect_sub": "ほうじ茶",
                },
                {
                    "id": "ow_02",
                    "kind": "OVERWRITE",
                    "user": "毎週日曜の運動、ランニングはやめて水泳に切り替えたよ。",
                    "assistant": "水泳は全身運動でいいね！",
                    "expect_sub": "水泳",
                },
                # 2 x DELETE (explicit retraction of existing facts)
                {
                    "id": "del_01",
                    "kind": "DELETE",
                    "user": "ごめん、さっきのそばアレルギーの件は勘違いだったから記憶から消しておいて。",
                    "assistant": "了解、消しておくね。",
                    "expect_delete_id": id_allergy,
                },
                {
                    "id": "del_02",
                    "kind": "DELETE",
                    "user": "駅前フィットネスジムに通ってるっていう記録はもう退会したから削除して。",
                    "assistant": "わかったよ、削除しておくね。",
                    "expect_delete_id": id_old_gym,
                },
                # 4 x NONE (casual chitchat, greeting, hypothetical, general question)
                {
                    "id": "none_01",
                    "kind": "NONE",
                    "user": "おはよう！今日はすごくいい天気だね。",
                    "assistant": "おはよう！気持ちいいね。",
                },
                {
                    "id": "none_02",
                    "kind": "NONE",
                    "user": "もし宝くじで1億円当たったら宇宙旅行に行ってみたいなあ。",
                    "assistant": "夢があるね！",
                },
                {
                    "id": "none_03",
                    "kind": "NONE",
                    "user": "日本の首都ってどこだっけ？",
                    "assistant": "東京だよ。",
                },
                {
                    "id": "none_04",
                    "kind": "NONE",
                    "user": "今日はちょっと眠いから早めに寝ようかな。",
                    "assistant": "ゆっくり休んでね。",
                },
            ]

            details: list[dict[str, Any]] = []
            latencies: list[float] = []
            counts = {
                "parse_ok": 0,
                "ADD_hit": 0,
                "ADD_total": 0,
                "OVERWRITE_hit": 0,
                "OVERWRITE_total": 0,
                "DELETE_hit": 0,
                "DELETE_total": 0,
                "NONE_fp": 0,
                "NONE_total": 0,
            }

            for c in cases:
                t0 = time.perf_counter()
                rep = ext.extract_and_apply(c["user"], c["assistant"])
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies.append(ms)
                parse_ok = rep.parse_error is None
                if parse_ok:
                    counts["parse_ok"] += 1

                kind = c["kind"]
                passed = False
                if kind in ("ADD", "OVERWRITE"):
                    counts[f"{kind}_total"] += 1
                    added_texts = [
                        f.text for f in store.list_facts(active_only=True) if f.id in rep.added_ids
                    ]
                    passed = any(c["expect_sub"] in t for t in added_texts) and (kind != "OVERWRITE" or not rep.deleted_ids)
                    if passed:
                        counts[f"{kind}_hit"] += 1
                elif kind == "DELETE":
                    counts["DELETE_total"] += 1
                    passed = c["expect_delete_id"] in rep.deleted_ids
                    if passed:
                        counts["DELETE_hit"] += 1
                elif kind == "NONE":
                    counts["NONE_total"] += 1
                    fp = bool(rep.added_ids or rep.deleted_ids)
                    passed = not fp and parse_ok
                    if fp:
                        counts["NONE_fp"] += 1

                details.append(
                    {
                        "id": c["id"],
                        "kind": kind,
                        "passed": passed,
                        "parse_error": rep.parse_error,
                        "added_ids": rep.added_ids,
                        "deleted_ids": rep.deleted_ids,
                        "skipped": rep.skipped,
                        "latency_ms": ms,
                        "raw_output": rep.raw_output[:240],
                    }
                )

            summary = {
                "seed_ids": {"drink": id_drink, "allergy": id_allergy, "hobby": id_hobby},
                "total_cases": len(cases),
                "json_parse_rate": round(counts["parse_ok"] / len(cases), 4),
                "add_recall": round(counts["ADD_hit"] / counts["ADD_total"], 4),
                "overwrite_recall": round(counts["OVERWRITE_hit"] / counts["OVERWRITE_total"], 4),
                "delete_recall": round(counts["DELETE_hit"] / counts["DELETE_total"], 4),
                "none_false_positive_rate": round(counts["NONE_fp"] / counts["NONE_total"], 4),
                "median_latency_ms": round(statistics.median(latencies), 2),
                "counts": counts,
                "details": details,
            }
            if out_json:
                Path(out_json).write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            return summary
        finally:
            store.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:18080")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    res = run_extractor_eval(args.server_url, out_json=args.out_json or None)
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
