"""High-diversity synthetic Japanese episodic recall dataset generator (v2) for MYN MemT.

Eliminates small-vocab memorization shortcuts by generating hundreds/thousands of unique
combinatorial values (places, drinks, pets, dishes, codes, pins) with zero train/eval overlap.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

TRAIN_NAMES = [
    "アキト", "ハルナ", "ソウスケ", "ミオ", "ケンジ", "ユウカ", "リョウ", "ナツキ",
    "タイチ", "アイリ", "シュン", "カホ", "マコト", "サヤカ", "ユウタ", "モエ",
    "コウヘイ", "チヒロ", "シンジ", "マナ", "トモヤ", "リカ", "カズキ", "エリナ",
    "ヒデキ", "ノゾミ", "ワタル", "アヤカ", "タケル", "ホノカ", "ヨシキ", "ミサキ",
    "ノブ", "コトネ", "イッセイ", "スズ", "ジュン", "カナデ", "アツシ", "フウカ",
    "マサト", "ユリ", "ダイチ", "サキ", "リュウジ", "ヒカリ", "テツヤ", "ナナミ",
]

EVAL_NAMES = [
    "ユキト", "アオイ", "レン", "ミナト", "ソラ", "カエデ", "ハヤト", "ツムギ",
    "リク", "ヒナタ", "タクミ", "サクラ", "コウタ", "メグミ", "ダイキ", "ユイ",
    "ショウタ", "ナオミ", "ケント", "リン",
]

# Combinatorial generators (disjoint prefixes/bases between train and eval)
_T_ADJ = ["赤い", "青い", "白い", "黒い", "銀の", "金の", "古い", "遠い", "静かな", "小さな", "深い", "高い", "甘い", "冷たい", "熱い", "春の", "夏の", "夜の", "朝の", "北の", "南の", "東の", "西の", "霧の"]
_T_NOUN = ["時計", "傘", "風", "星", "鍵", "船", "電車", "丘", "灯台", "海", "雨", "羽", "橋", "森", "塔", "窓", "鏡", "鈴", "笛", "本", "箱", "石", "鳥", "花"]
_E_ADJ = ["冬の", "秋の", "碧い", "淡い", "澄んだ", "緩い", "蒼い", "鈍い"]
_E_NOUN = ["カラス", "銀河", "キツネ", "月", "コンパス", "港", "小道", "ランタン"]

_T_TOWN_A = ["白", "青", "赤", "緑", "松", "竹", "梅", "桜", "川", "山", "海", "森", "野", "原", "星", "月", "風", "雲", "雪", "霧", "光", "音", "高", "新"]
_T_TOWN_B = ["川町", "山村", "浜市", "野町", "丘町", "谷村", "崎町", "島村", "原町", "森市", "沢町", "橋市"]
_E_TOWN = ["ミサキ町", "ナナセ村", "シラカワ町", "アオバ市", "キリノ町", "ハルミ市", "カザミ村", "ツキミ町", "ミナモ市", "ユウナギ町", "ホシノ村", "スズカゼ町"]

_T_DRINK_A = ["抹茶", "ほうじ", "黒豆", "玄米", "ジャスミン", "ウーロン", "ダージリン", "アッサム", "カモミール", "ペパーミント", "ジンジャー", "レモン", "オレンジ", "グレープ", "ピーチ", "ストロベリー", "キャラメル", "バニラ", "ヘーゼルナッツ", "シナモン"]
_T_DRINK_B = ["茶", "ラテ", "ソーダ", "ティー", "ミルク", "エール", "ウォーター", "フラッペ"]
_E_DRINK = ["柚子茶", "アップルティー", "アールグレイ", "ルイボスティー", "クリームソーダ", "エスプレッソ", "チャイラテ", "レモネード", "カフェモカ", "メロンソーダ", "ライムスカッシュ", "ココア"]

_T_PET_A = ["モカ", "キナ", "ソラ", "ルナ", "レオ", "ムギ", "マロ", "ミル", "クロ", "ポン", "ユズ", "タマ", "ココ", "チャ", "フク", "ハナ", "ベル", "リン", "ラテ", "ノア"]
_T_PET_B = ["", "マル", "スケ", "コ", "タ", "チ", "ン", "ミ", "キ"]
_E_PET = ["コハク", "ポチマル", "ハク", "シロップ", "クルミ", "ミント", "ビスケット", "プリン", "マフィン", "ショコラ", "あんこ", "わさび"]

_T_FOOD_A = ["特製", "手作り", "スパイシー", "和風", "洋風", "濃厚", "あっさり", "焼き", "煮込み", "揚げ", "蒸し", "冷製"]
_T_FOOD_B = ["カレー", "パスタ", "うどん", "そば", "ラーメン", "チャーハン", "オムライス", "ハンバーグ", "シチュー", "スープ", "ピラフ", "リゾット", "コロッケ", "天ぷら", "餃子", "肉じゃが", "親子丼", "麻婆豆腐", "お好み焼き", "唐揚げ"]
_E_FOOD = ["クラムチャウダー", "キーマカレー", "ミネストローネ", "グラタン", "ガパオライス", "ドリア", "ラザニア", "ロールキャベツ", "ビビンバ", "タコライス", "ペペロンチーノ", "カルボナーラ"]

TRAIN_VALS = {
    "drink": [a + b for a in _T_DRINK_A for b in _T_DRINK_B],  # 160
    "pet": list(dict.fromkeys([a + b for a in _T_PET_A for b in _T_PET_B]))[:150],
    "town": [a + b for a in _T_TOWN_A for b in _T_TOWN_B],  # 288
    "food": [a + b for a in _T_FOOD_A for b in _T_FOOD_B],  # 240
    "code": [a + b for a in _T_ADJ for b in _T_NOUN],  # 576
    "pin": [f"{i:04d}" for i in range(1000, 8000, 7)],  # 1000
}

EVAL_VALS = {
    "drink": _E_DRINK,
    "pet": _E_PET,
    "town": _E_TOWN,
    "food": _E_FOOD,
    "code": [a + b for a in _E_ADJ for b in _E_NOUN],  # 64
    "pin": [f"{i:04d}" for i in range(8001, 9999, 19)],  # 106
}

ATTRS: dict[str, dict[str, str]] = {
    "drink": {
        "stmt": "{name}の好きな飲み物は{val}だよ。",
        "upd": "あ、そういえば{name}の好きな飲み物、最近は{val}に変わったんだって。",
        "q": "{name}の好きな飲み物って何だっけ？単語だけ短く答えて。",
    },
    "pet": {
        "stmt": "{name}が飼ってるペットの名前は{val}って言うんだ。",
        "upd": "ごめん訂正、{name}のペットの名前は{val}の方だった。",
        "q": "{name}のペットの名前は何だっけ？名前だけ答えて。",
    },
    "town": {
        "stmt": "{name}が住んでる町は{val}だよ。",
        "upd": "そういえば{name}、先月{val}に引っ越したらしいよ。",
        "q": "{name}が今住んでる町はどこだっけ？地名だけ答えて。",
    },
    "food": {
        "stmt": "{name}の得意料理は{val}なんだって。",
        "upd": "今は{name}の得意料理、{val}が一番になったらしい。",
        "q": "{name}の得意料理は何だっけ？料理名だけ答えて。",
    },
    "code": {
        "stmt": "{name}と決めた合言葉は「{val}」ね。",
        "upd": "念のため{name}との合言葉、新しく「{val}」に変えておくよ。",
        "q": "{name}との合言葉は何だっけ？合言葉だけ答えて。",
    },
    "pin": {
        "stmt": "{name}のロッカー番号は{val}番だよ。",
        "upd": "{name}のロッカー番号、変更になって{val}番になったよ。",
        "q": "{name}のロッカー番号は何番だっけ？数字だけ答えて。",
    },
}

ABSTAIN_ANSWER = "覚えてないよ。"


def _find_span(text: str, sub: str, search_from: int = 0) -> tuple[int, int]:
    idx = text.find(sub, search_from)
    assert idx >= 0, f"{sub!r} not found in {text!r}"
    return (idx, idx + len(sub))


def generate_episode(
    category: str,
    names: list[str],
    val_map: dict[str, list[str]],
    rng: random.Random,
    ep_id: str,
) -> dict[str, object]:
    attr_keys = list(ATTRS.keys())
    if category == "empty":
        name = rng.choice(names)
        ak = rng.choice(attr_keys)
        return {
            "id": ep_id,
            "category": "empty",
            "context": "",
            "query": ATTRS[ak]["q"].format(name=name),
            "answer": ABSTAIN_ANSWER,
            "value_spans": [],
            "abstain": True,
        }

    if category == "basic":
        name = rng.choice(names)
        ak = rng.choice(attr_keys)
        val = rng.choice(val_map[ak])
        ctx = ATTRS[ak]["stmt"].format(name=name, val=val)
        span = _find_span(ctx, val)
        return {
            "id": ep_id,
            "category": "basic",
            "context": ctx,
            "query": ATTRS[ak]["q"].format(name=name),
            "answer": val,
            "value_spans": [list(span)],
            "abstain": False,
        }

    if category == "overwrite":
        name = rng.choice(names)
        ak = rng.choice(attr_keys)
        v1, v2 = rng.sample(val_map[ak], 2)
        s1 = ATTRS[ak]["stmt"].format(name=name, val=v1)
        s2 = ATTRS[ak]["upd"].format(name=name, val=v2)
        ctx = f"{s1} {s2}"
        sp1 = _find_span(ctx, v1)
        sp2 = _find_span(ctx, v2, search_from=len(s1))
        return {
            "id": ep_id,
            "category": "overwrite",
            "context": ctx,
            "query": ATTRS[ak]["q"].format(name=name),
            "answer": v2,
            "old_value": v1,
            "value_spans": [list(sp1), list(sp2)],
            "abstain": False,
        }

    if category == "mixed":
        n1, n2 = rng.sample(names, 2)
        ak1, ak2 = rng.sample(attr_keys, 2)
        v1a, v2a = rng.sample(val_map[ak1], 2)
        v1b, v2b = rng.sample(val_map[ak2], 2)
        parts = [
            (ATTRS[ak1]["stmt"].format(name=n1, val=v1a), v1a),
            (ATTRS[ak1]["stmt"].format(name=n2, val=v2a), v2a),
            (ATTRS[ak2]["stmt"].format(name=n1, val=v1b), v1b),
            (ATTRS[ak2]["stmt"].format(name=n2, val=v2b), v2b),
        ]
        rng.shuffle(parts)
        ctx = " ".join(p[0] for p in parts)
        spans = []
        cursor = 0
        for _sent, val in parts:
            sp = _find_span(ctx, val, search_from=cursor)
            spans.append(list(sp))
            cursor = sp[1]
        target_name, target_ak, target_val = rng.choice([
            (n1, ak1, v1a),
            (n2, ak1, v2a),
            (n1, ak2, v1b),
            (n2, ak2, v2b),
        ])
        return {
            "id": ep_id,
            "category": "mixed",
            "context": ctx,
            "query": ATTRS[target_ak]["q"].format(name=target_name),
            "answer": target_val,
            "value_spans": spans,
            "abstain": False,
        }

    if category == "unrelated":
        name = rng.choice(names)
        ak_ctx, ak_q = rng.sample(attr_keys, 2)
        val = rng.choice(val_map[ak_ctx])
        ctx = ATTRS[ak_ctx]["stmt"].format(name=name, val=val)
        sp = _find_span(ctx, val)
        return {
            "id": ep_id,
            "category": "unrelated",
            "context": ctx,
            "query": ATTRS[ak_q]["q"].format(name=name),
            "answer": ABSTAIN_ANSWER,
            "value_spans": [list(sp)],
            "abstain": True,
        }

    raise ValueError(f"Unknown category: {category}")


def generate_split(
    n_total: int,
    split_name: str,
    names: list[str],
    val_map: dict[str, list[str]],
    seed: int,
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    weights = [
        ("basic", 0.35),
        ("overwrite", 0.25),
        ("mixed", 0.25),
        ("unrelated", 0.10),
        ("empty", 0.05),
    ]
    cats: list[str] = []
    for cat, w in weights:
        cats.extend([cat] * round(n_total * w))
    while len(cats) < n_total:
        cats.append("basic")
    cats = cats[:n_total]
    rng.shuffle(cats)
    return [
        generate_episode(cat, names, val_map, rng, f"{split_name}_{i:05d}")
        for i, cat in enumerate(cats)
    ]


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    out_dir = Path("/home/gemini/work/myn/work/memt/data")
    train = generate_split(10000, "train", TRAIN_NAMES, TRAIN_VALS, seed=20261208)
    dev = generate_split(200, "dev", EVAL_NAMES, EVAL_VALS, seed=20261209)
    spot = generate_split(20, "spot", EVAL_NAMES, EVAL_VALS, seed=20261210)
    write_jsonl(out_dir / "train_10k.jsonl", train)
    write_jsonl(out_dir / "dev_200.jsonl", dev)
    write_jsonl(out_dir / "spot_20.jsonl", spot)
    print(f"Generated v2 high-diversity train={len(train)}, dev={len(dev)}, spot={len(spot)}")


if __name__ == "__main__":
    main()
