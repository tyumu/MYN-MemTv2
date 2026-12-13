"""Dataset & Kill Test 2 benchmark generator (v2.1) for MYN MemTv2.1.

Generates:
  - train_v2_1.jsonl (10,000 episodes): includes multi_fact (6-10 facts) and 20% unrelated
    (half same-person wrong-attr, half different-person) so hit_gamma learns sharp abstention.
  - scaling_bench.jsonl: 220 disjoint held-out facts (for N=1,10,30,50,100,200 scaling curve)
    + 50 unrelated queries (25 same-person wrong-attr + 25 unseen-person) + 10 empty queries.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from dataset_gen import (
    ABSTAIN_ANSWER,
    ATTRS,
    EVAL_NAMES,
    TRAIN_NAMES,
    TRAIN_VALS,
    _find_span,
    generate_episode,
)


def _make_multi_fact_episode(
    names: list[str],
    val_map: dict[str, list[str]],
    rng: random.Random,
    ep_id: str,
    n_facts: int,
) -> dict[str, object]:
    attr_keys = list(ATTRS.keys())
    used_pairs: set[tuple[str, str]] = set()
    used_vals: set[str] = set()
    parts: list[tuple[str, str, str, str]] = []  # (sent, name, ak, val)

    attempts = 0
    while len(parts) < n_facts and attempts < n_facts * 20:
        attempts += 1
        name = rng.choice(names)
        ak = rng.choice(attr_keys)
        if (name, ak) in used_pairs:
            continue
        val = rng.choice(val_map[ak])
        if val in used_vals:
            continue
        used_pairs.add((name, ak))
        used_vals.add(val)
        parts.append((ATTRS[ak]["stmt"].format(name=name, val=val), name, ak, val))

    rng.shuffle(parts)
    ctx = " ".join(p[0] for p in parts)
    spans: list[list[int]] = []
    cursor = 0
    for _sent, _name, _ak, val in parts:
        sp = _find_span(ctx, val, search_from=cursor)
        spans.append(list(sp))
        cursor = sp[1]

    _, t_name, t_ak, t_val = rng.choice(parts)
    return {
        "id": ep_id,
        "category": "multi_fact",
        "n_facts": len(parts),
        "context": ctx,
        "query": ATTRS[t_ak]["q"].format(name=t_name),
        "answer": t_val,
        "value_spans": spans,
        "abstain": False,
    }


def _make_unrelated_diff_person(
    names: list[str],
    val_map: dict[str, list[str]],
    rng: random.Random,
    ep_id: str,
) -> dict[str, object]:
    attr_keys = list(ATTRS.keys())
    n_ctx, n_q = rng.sample(names, 2)
    ak = rng.choice(attr_keys)
    val = rng.choice(val_map[ak])
    ctx = ATTRS[ak]["stmt"].format(name=n_ctx, val=val)
    sp = _find_span(ctx, val)
    return {
        "id": ep_id,
        "category": "unrelated",
        "context": ctx,
        "query": ATTRS[ak]["q"].format(name=n_q),
        "answer": ABSTAIN_ANSWER,
        "value_spans": [list(sp)],
        "abstain": True,
    }


def generate_train_v2_1(n_total: int = 10000, seed: int = 20261210) -> list[dict[str, object]]:
    rng = random.Random(seed)
    weights = [
        ("basic", 0.20),
        ("overwrite", 0.15),
        ("mixed", 0.20),
        ("multi_fact", 0.20),
        ("unrelated_same", 0.10),
        ("unrelated_diff", 0.10),
        ("empty", 0.05),
    ]
    cats: list[str] = []
    for cat, w in weights:
        cats.extend([cat] * round(n_total * w))
    while len(cats) < n_total:
        cats.append("basic")
    cats = cats[:n_total]
    rng.shuffle(cats)

    rows: list[dict[str, object]] = []
    for i, cat in enumerate(cats):
        ep_id = f"tr21_{i:05d}"
        if cat == "multi_fact":
            rows.append(_make_multi_fact_episode(TRAIN_NAMES, TRAIN_VALS, rng, ep_id, rng.randint(6, 10)))
        elif cat == "unrelated_same":
            rows.append(generate_episode("unrelated", TRAIN_NAMES, TRAIN_VALS, rng, ep_id))
        elif cat == "unrelated_diff":
            rows.append(_make_unrelated_diff_person(TRAIN_NAMES, TRAIN_VALS, rng, ep_id))
        else:
            rows.append(generate_episode(cat, TRAIN_NAMES, TRAIN_VALS, rng, ep_id))
    return rows


# 220 completely disjoint names & combinatorial values for N=1..200 scaling benchmark
_SC_PRE = ["カズ", "ミナ", "ハル", "ソラ", "ユキ", "レン", "アキ", "ナツ", "フユ", "ホシ", "ツキ", "カゼ", "クモ", "ウミ", "ヤマ", "カワ", "モリ", "ハナ", "トリ", "ヒカ", "コト", "スズ"]
_SC_SUF = ["ト", "ミ", "ヤ", "コ", "タ", "キ", "ナ", "オ", "エ", "ル"]
SCALING_NAMES = [f"{a}{b}" for a in _SC_PRE for b in _SC_SUF]  # 220 unique names

NATURAL_Q = {
    "drink": "{name}の好きな飲み物って何だっけ？",
    "pet": "{name}が飼ってるペットの名前って何だっけ？",
    "town": "{name}が今住んでる町ってどこだっけ？",
    "food": "{name}の得意料理って何だっけ？",
    "code": "{name}との合言葉って何だっけ？",
    "pin": "{name}のロッカー番号って何番だっけ？",
}


def generate_scaling_bench(seed: int = 20261211) -> dict[str, object]:
    """Generate 200 distinct facts + 50 unrelated + 10 empty queries for Kill Test 2."""
    rng = random.Random(seed)
    # Build 200 unique (name, attr, val) facts using combinatorial unseen values
    val_pools = {
        "drink": [f"{a}{b}" for a in ["白桃", "黒糖", "柚子", "梅", "桜", "杏仁", "マンゴー", "キウイ", "ブルーベリー", "ラズベリー"] for b in ["ティー", "ソーダ", "ラテ", "ミルク", "スカッシュ"]],
        "pet": [f"{a}{b}" for a in ["コハク", "シロップ", "クルミ", "ミント", "プリン", "マフィン", "ショコラ", "あんこ", "わさび", "きなこ"] for b in ["丸", "助", "子", "太", "郎"]],
        "town": [f"{a}{b}" for a in ["ミサキ", "ナナセ", "シラカワ", "アオバ", "キリノ", "ハルミ", "カザミ", "ツキミ", "ミナモ", "ユウナギ"] for b in ["北町", "南村", "東市", "西町", "港市"]],
        "food": [f"{a}{b}" for a in ["海鮮", "きのこ", "トマト", "チーズ", "明太", "バジル", "ガーリック", "バター", "てりやき", "味噌"] for b in ["グラタン", "ドリア", "ラザニア", "パスタ", "リゾット"]],
        "code": [f"{a}{b}" for a in ["冬の", "秋の", "碧い", "淡い", "澄んだ", "緩い", "蒼い", "鈍い"] for b in ["カラス", "銀河", "キツネ", "月", "コンパス", "港", "小道", "ランタン"]],
        "pin": [f"{i:04d}" for i in range(8001, 9999, 19)],
    }
    for v_pool in val_pools.values():
        rng.shuffle(v_pool)

    attr_keys = list(ATTRS.keys())
    facts: list[dict[str, object]] = []
    # Assign 200 distinct names (SCALING_NAMES[:200]), 1 fact per name so there are zero key collisions
    pool_idx = {k: 0 for k in attr_keys}
    for i in range(200):
        name = SCALING_NAMES[i]
        ak = attr_keys[i % len(attr_keys)]
        val = val_pools[ak][pool_idx[ak] % len(val_pools[ak])]
        pool_idx[ak] += 1
        ctx = ATTRS[ak]["stmt"].format(name=name, val=val)
        sp = _find_span(ctx, val)
        facts.append({
            "idx": i,
            "name": name,
            "attr": ak,
            "val": val,
            "context": ctx,
            "query": ATTRS[ak]["q"].format(name=name),
            "natural_query": NATURAL_Q[ak].format(name=name),
            "value_spans": [list(sp)],
        })

    # 25 same-person wrong-attribute unrelated queries (against first 30 facts)
    unrelated_same: list[dict[str, object]] = []
    for i in range(25):
        f = facts[i]
        other_ak = rng.choice([k for k in attr_keys if k != f["attr"]])
        unrelated_same.append({
            "id": f"unrel_same_{i:02d}",
            "subtype": "same_person_wrong_attr",
            "name": f["name"],
            "attr": other_ak,
            "query": ATTRS[other_ak]["q"].format(name=f["name"]),
            "natural_query": NATURAL_Q[other_ak].format(name=f["name"]),
            "abstain": True,
        })

    # 25 unseen-person unrelated queries (using SCALING_NAMES[200:220] + EVAL_NAMES[:5])
    unseen_names = SCALING_NAMES[200:220] + EVAL_NAMES[:5]
    unrelated_diff: list[dict[str, object]] = []
    for i, name in enumerate(unseen_names):
        ak = attr_keys[i % len(attr_keys)]
        unrelated_diff.append({
            "id": f"unrel_diff_{i:02d}",
            "subtype": "unseen_person",
            "name": name,
            "attr": ak,
            "query": ATTRS[ak]["q"].format(name=name),
            "natural_query": NATURAL_Q[ak].format(name=name),
            "abstain": True,
        })

    # 10 empty-state queries
    empty_queries: list[dict[str, object]] = []
    for i in range(10):
        name = unseen_names[i]
        ak = attr_keys[i % len(attr_keys)]
        empty_queries.append({
            "id": f"empty_{i:02d}",
            "subtype": "empty",
            "name": name,
            "attr": ak,
            "query": ATTRS[ak]["q"].format(name=name),
            "natural_query": NATURAL_Q[ak].format(name=name),
            "abstain": True,
        })

    return {
        "facts": facts,
        "unrelated": unrelated_same + unrelated_diff,
        "empty": empty_queries,
    }


def main() -> None:
    out_dir = Path("/home/gemini/work/myn/work/memt/data")
    out_dir.mkdir(parents=True, exist_ok=True)
    train = generate_train_v2_1(10000, seed=20261210)
    with (out_dir / "train_v2_1.jsonl").open("w", encoding="utf-8") as f:
        for row in train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    bench = generate_scaling_bench(seed=20261211)
    with (out_dir / "scaling_bench.json").open("w", encoding="utf-8") as f:
        json.dump(bench, f, ensure_ascii=False, indent=2)
    print(f"Generated train_v2_1={len(train)} | scaling_bench facts={len(bench['facts'])}, unrelated={len(bench['unrelated'])}, empty={len(bench['empty'])}")


if __name__ == "__main__":
    main()
