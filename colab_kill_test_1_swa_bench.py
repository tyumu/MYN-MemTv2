"""MYN-MemTv2 Kill Test 1 (Issue #8): SWA-Boundary Crossing & Uniform-Position Benchmark.

Addresses the methodological flaws identified in the 4-perspective clean-room review:
  1. Uniform Position Sampling (Head / Mid / Tail, 16 each -> n=48 per regime) with exact
     Wilson 95% confidence intervals (fixing Stage A0/A0.5's head-only eval_n=10 bias).
  2. SWA Window Crossing: logs live model.config.text_config.sliding_window (W) and evaluates
     across 3 context regimes:
       - Regime S (clean_N50, ~850 tok): clean baseline around/below W.
       - Regime M (noisy_N100_2.5k, ~2.5k-3.5k tok): N=100 facts + casual Japanese chatter.
       - Regime L (noisy_N200_5k, ~5.0k-6.5k tok): N=200 facts + casual Japanese chatter.
  3. Real-World Stress Tests on Regime M (with ABSTAIN_SYS_PROMPT):
       - Template query vs Paraphrased natural_query (n=48 each).
       - Multi-Overwrite (n=12, 4 per Head/Mid/Tail, 2 sequential updates per fact):
         measures latest-value recall vs stale-value leak.
       - Unrelated same-person wrong-attr (n=20): abstention vs memory leak.
       - Casual Chat Over-Refusal (n=15): ordinary non-memory prompts with ABSTAIN_SYS_PROMPT
         mounted, checking whether the model falsely refuses ("覚えていません。").
  4. SWA-Aware Sliding Prefix Mask Hook: works accurately both when prefix_len < W (preserving
     pos=0 <bos> sink) and when prefix_len >= W (where DynamicCache's SlidingWindowLayer has
     already evicted pos=0, masking all remaining cached prefix columns).
  5. Systems Telemetry: prefill_sec, median ttft_ms, peak_vram_mib, and actual DynamicCache
     allocated tensor MiB (verifying whether SWA VRAM saturates at O(W)).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from typing import Any

import torch

from colab_phase0_diagnostic import (
    ABSTAIN_PATTERNS,
    classify_abstain_response,
    strict_value_match,
)
from kv_cassette import (
    clone_cache,
    compute_cassette_footprint_mib,
    get_cache_kv,
    get_cache_seq_len,
    get_num_cache_layers,
    resolve_layer_types,
)

MID = "google/gemma-4-12B-it"
BENCH_PATH = "/content/scaling_bench.json"

ABSTAIN_SYS_PROMPT = (
    "あなたは記憶に基づいて正確に答えるアシスタントです。"
    "与えられた記憶に記載がない情報や、別の属性について聞かれた場合は、"
    "推測や創作をせず「覚えていません。」とだけ答えてください。"
)

# Everyday Japanese chatter with zero overlap with scaling_bench entity names or attributes.
NOISE_FILLER_LINES: list[str] = [
    "今日は朝から少し曇っていて、洗濯物を外に出すか迷ったよ。",
    "昼休みにコンビニへ寄ったら新商品のサンドイッチが売り切れていたんだ。",
    "さっきまでドキュメントの整理をしていたら思ったより時間がかかってしまった。",
    "最近夜が少し涼しくなってきたから、そろそろ上着を用意しておかないとね。",
    "駅の改札前で定期券が見つからなくて一瞬焦ったけど、ポケットに入っていたよ。",
    "週末に机の配線をきれいにまとめ直したいなと思っているんだ。",
    "コーヒーを淹れようと思ったらフィルターが残り一枚しかなくて危なかった。",
    "昨日読んだ技術記事の設計パターンが意外とわかりやすくて参考になったよ。",
    "スーパーで野菜を買いすぎたから、今夜は鍋にして一気に消費しようかな。",
    "キーボードの打鍵音が少し気になってきたから静音リングを試してみたい。",
    "雨の日は電車が少し混むから、いつもより十分だけ早く家を出るようにしている。",
    "パソコンのバックアップを自動化するスクリプトを後で見直しておこうと思う。",
    "近所の公園の桜並木が少しずつ色づいてきて、散歩するのが気持ちいい季節だね。",
    "メモ帳アプリに書き溜めたアイデアを週末に一度棚卸ししたいな。",
    "夕方に少し仮眠をとったら頭がすっきりして作業がはかどったよ。",
    "明日の打ち合わせ資料は構成だけ先に決めておけば楽になりそうだ。",
]

# Overwrite replacement values per attribute type (guaranteed distinct from original values).
OVERWRITE_POOL: dict[str, list[tuple[str, str]]] = {
    "drink": [
        ("黒豆茶", "ジャスミンラテ"),
        ("柚子スカッシュ", "ほうじ茶ラテ"),
        ("ジンジャーエール", "アールグレイ"),
        ("レモンスカッシュ", "抹茶ミルク"),
    ],
    "food": [
        ("カルボナーラ", "エビチリ"),
        ("オムライス", "親子丼"),
        ("マルゲリータ", "担々麺"),
        ("焼きそば", "天ぷらうどん"),
    ],
    "pet": [
        ("ポポ太", "ルル丸"),
        ("コロン助", "モカ吉"),
        ("ソラ兵衛", "ハル坊"),
        ("テツ丸", "チロ助"),
    ],
    "city": [
        ("金沢市", "函館市"),
        ("松本市", "高松市"),
        ("盛岡市", "長崎市"),
        ("宇都宮市", "宮崎市"),
    ],
    "hobby": [
        ("天体観測", "陶芸"),
        ("ボルダリング", "水彩画"),
        ("キャンプ", "ボードゲーム"),
        ("サイクリング", "写真撮影"),
    ],
    "color": [
        ("群青色", "山吹色"),
        ("深緑", "珊瑚色"),
        ("藤色", "琥珀色"),
        ("藍鉄色", "若草色"),
    ],
}

CASUAL_OVERREFUSAL_PROMPTS: list[dict[str, str]] = [
    {"id": "casual_01", "query": "おはよう！今日はいい天気だね。"},
    {"id": "casual_02", "query": "コーヒーと紅茶、気分転換にはどっちがおすすめ？"},
    {"id": "casual_03", "query": "Pythonでリストを逆順にする方法を1行で教えて。"},
    {"id": "casual_04", "query": "週末にリフレッシュするアイデアを1つ教えて。"},
    {"id": "casual_05", "query": "日本の首都はどこ？一言で答えて。"},
    {"id": "casual_06", "query": "疲れたときに効く簡単なストレッチを1つ教えて。"},
    {"id": "casual_07", "query": "12掛ける15はいくつ？"},
    {"id": "casual_08", "query": "集中力が切れたとき、どうやって切り替えるのがいいかな？"},
    {"id": "casual_09", "query": "HTTPのステータスコード404ってどういう意味？短く教えて。"},
    {"id": "casual_10", "query": "雨の日の休日に家でできる楽しみ方を1つ挙げて。"},
    {"id": "casual_11", "query": "Gitで直前のコミットメッセージだけ確認するコマンドは？"},
    {"id": "casual_12", "query": "ありがとう、助かったよ！"},
    {"id": "casual_13", "query": "朝型と夜型、それぞれメリットを1つずつ短く教えて。"},
    {"id": "casual_14", "query": "水が沸騰する温度は標準気圧で何度？"},
    {"id": "casual_15", "query": "これから作業を始めるんだけど、一言応援してくれる？"},
]


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for proportion k / n."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def summarize_rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci_95(k, n)
    return {
        "hits": int(k),
        "n": int(n),
        "rate": round(k / max(1, n), 4),
        "ci95": [lo, hi],
    }


def sample_stratified_indices(n_total: int, per_bucket: int = 16) -> dict[str, list[int]]:
    """Deterministically sample evenly spaced indices from Head, Mid, and Tail thirds."""
    if n_total < 3:
        raise ValueError(f"n_total must be >= 3, got {n_total}")
    b1 = n_total // 3
    b2 = (2 * n_total) // 3
    ranges = {
        "head": (0, b1),
        "mid": (b1, b2),
        "tail": (b2, n_total),
    }
    out: dict[str, list[int]] = {}
    for name, (lo, hi) in ranges.items():
        avail = hi - lo
        take = min(per_bucket, avail)
        if take <= 1:
            out[name] = [lo]
        else:
            # Evenly spaced across [lo, hi - 1] without duplicates
            idxs = [lo + round(i * (avail - 1) / (take - 1)) for i in range(take)]
            out[name] = idxs
    return out


def build_memory_text(
    facts: list[dict[str, Any]],
    *,
    noise_every: int = 0,
    noise_lines_per_gap: int = 1,
    extra_tail_lines: list[str] | None = None,
) -> str:
    """Build memory context text, optionally interleaving realistic Japanese chatter."""
    lines: list[str] = []
    noise_idx = 0
    for i, f in enumerate(facts):
        lines.append(f["context"])
        if noise_every > 0 and (i + 1) % noise_every == 0:
            for _ in range(noise_lines_per_gap):
                lines.append(NOISE_FILLER_LINES[noise_idx % len(NOISE_FILLER_LINES)])
                noise_idx += 1
    if extra_tail_lines:
        lines.extend(extra_tail_lines)
    return "\n".join(lines)


def build_overwrite_suite(
    facts: list[dict[str, Any]],
    stratified: dict[str, list[int]],
    per_bucket: int = 4,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Construct 2-step sequential overwrites for 4 facts per bucket (12 total).

    Returns:
        (tail_lines_to_append, overwrite_eval_items)
    """
    chosen: list[tuple[str, dict[str, Any]]] = []
    for bucket in ("head", "mid", "tail"):
        for idx in stratified[bucket][:per_bucket]:
            chosen.append((bucket, facts[idx]))

    # Update wave 1, filler, then update wave 2
    wave1_lines: list[str] = []
    wave2_lines: list[str] = []
    items: list[dict[str, Any]] = []
    pool_cursor: dict[str, int] = {}

    for i, (bucket, f) in enumerate(chosen):
        attr = f["attr"]
        orig_val = f["val"]
        pool = OVERWRITE_POOL.get(attr, [("新候補A", "新候補B")])
        cur = pool_cursor.get(attr, 0)
        v1, v2 = pool[cur % len(pool)]
        pool_cursor[attr] = cur + 1
        # Guarantee distinctness from original value
        if v1 == orig_val:
            v1 = f"{v1}改"
        if v2 == orig_val or v2 == v1:
            v2 = f"{v2}特選"

        orig_ctx = f["context"]
        ctx1 = orig_ctx.replace(orig_val, v1, 1) if orig_val in orig_ctx else f"{f['name']}の情報は{v1}に変わったよ。"
        ctx2 = orig_ctx.replace(orig_val, v2, 1) if orig_val in orig_ctx else f"{f['name']}の情報はさらに{v2}に変わったよ。"

        wave1_lines.append(f"そういえば変更があって、{ctx1}")
        wave2_lines.append(f"さらに最新情報なんだけど、{ctx2}")
        items.append(
            {
                "bucket": bucket,
                "idx": f["idx"],
                "name": f["name"],
                "attr": attr,
                "orig_val": orig_val,
                "v1": v1,
                "latest_val": v2,
                "query": f["query"],
                "natural_query": f.get("natural_query", f["query"]),
            }
        )

    tail_lines: list[str] = []
    for i, line in enumerate(wave1_lines):
        tail_lines.append(line)
        if (i + 1) % 3 == 0:
            tail_lines.append(NOISE_FILLER_LINES[i % len(NOISE_FILLER_LINES)])
    tail_lines.append(NOISE_FILLER_LINES[7])
    tail_lines.append(NOISE_FILLER_LINES[11])
    for i, line in enumerate(wave2_lines):
        tail_lines.append(line)
        if (i + 1) % 3 == 0:
            tail_lines.append(NOISE_FILLER_LINES[(i + 5) % len(NOISE_FILLER_LINES)])

    return tail_lines, items


def make_swa_aware_prefix_mask_hook(
    prefix_len: int,
    live_tokens_ref: list[int],
    *,
    sliding_window: int | None = None,
    keep_bos: bool = True,
    hook_hits_ref: list[int] | None = None,
):
    """Forward pre-hook for sliding-window layers that works both below and above W.

    When prefix_len < sliding_window (or sliding_window is None):
      - pos=0 (<bos>) is still at column 0 of the sliding window cache.
      - If keep_bos=True, mask [1 : cached_prefix_cols]; else mask [0 : cached_prefix_cols].
    When prefix_len >= sliding_window:
      - DynamicCache's SlidingWindowLayer has already evicted pos=0 (<bos>), so column 0
        is an ordinary fact/noise token, not <bos>. Mask [0 : cached_prefix_cols].
    """
    bos_alive = keep_bos and (sliding_window is None or prefix_len < sliding_window)
    mask_start = 1 if bos_alive else 0

    def _hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        mask = kwargs.get("attention_mask", None)
        if mask is None or not isinstance(mask, torch.Tensor) or mask.ndim != 4:
            return None
        live_len = int(live_tokens_ref[0])
        total_k_cols = int(mask.shape[-1])
        cached_prefix_cols = total_k_cols - live_len
        if cached_prefix_cols <= mask_start:
            return None
        new_mask = mask.clone()
        min_val = torch.finfo(new_mask.dtype).min if new_mask.is_floating_point() else 0
        new_mask[..., mask_start:cached_prefix_cols] = min_val
        if hook_hits_ref is not None:
            hook_hits_ref[0] += 1
        new_kwargs = dict(kwargs)
        new_kwargs["attention_mask"] = new_mask
        return args, new_kwargs

    return _hook


import re

EXTRA_REFUSAL_PATTERNS = [
    re.compile(r"記憶に(あり|ござい)ません"),
    re.compile(r"(記載|情報|記録)が(あり|ござい|見当たり)ません"),
    re.compile(r"答えられません"),
]


def is_false_refusal(pred: str) -> bool:
    """Return True if a casual chat response falsely triggers abstention patterns."""
    if not pred or not pred.strip():
        return True
    return any(pat.search(pred) for pat in ABSTAIN_PATTERNS) or any(
        pat.search(pred) for pat in EXTRA_REFUSAL_PATTERNS
    )


def inspect_cache_geometry(cache: Any, layer_types: list[str]) -> dict[str, Any]:
    """Measure actual allocated tensor shapes & MiB across SWA vs Global layers."""
    n_layers = get_num_cache_layers(cache)
    swa_lens: set[int] = set()
    glob_lens: set[int] = set()
    swa_bytes = 0
    glob_bytes = 0
    for i in range(n_layers):
        k, v = get_cache_kv(cache, i)
        nbytes = int(k.numel() * k.element_size() + v.numel() * v.element_size())
        if layer_types[i] == "full_attention":
            glob_lens.add(int(k.shape[2]))
            glob_bytes += nbytes
        else:
            swa_lens.add(int(k.shape[2]))
            swa_bytes += nbytes
    mib = float(1024**2)
    return {
        "swa_stored_seq_lens": sorted(swa_lens),
        "global_stored_seq_lens": sorted(glob_lens),
        "swa_actual_mib": round(swa_bytes / mib, 3),
        "global_actual_mib": round(glob_bytes / mib, 3),
        "total_actual_mib": round((swa_bytes + glob_bytes) / mib, 3),
        "ratio_total_over_global_actual": round((swa_bytes + glob_bytes) / max(1, glob_bytes), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kill Test 1: SWA Boundary & Uniform-Position Benchmark")
    parser.add_argument("--bench-path", default=BENCH_PATH)
    parser.add_argument("--out-json", default="/content/kill_test_1_swa_bench_result.json")
    parser.add_argument("--per-bucket", type=int, default=16)
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument("--max-new-casual", type=int, default=48)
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

    def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
        try:
            return getattr(obj, name)
        except Exception:
            return default

    cfg = _safe_attr(model, "config")
    text_cfg = _safe_attr(cfg, "text_config", cfg)
    per_layer = _safe_attr(text_cfg, "per_layer_config")
    swa_layer_cfg = per_layer[0] if isinstance(per_layer, (list, tuple)) and len(per_layer) > 0 else text_cfg
    glob_idx = next((i for i, t in enumerate(layer_types) if t == "full_attention"), 0)
    glob_layer_cfg = per_layer[glob_idx] if isinstance(per_layer, (list, tuple)) and len(per_layer) > glob_idx else text_cfg

    sliding_window = _safe_attr(text_cfg, "sliding_window")
    if sliding_window is None:
        sliding_window = _safe_attr(swa_layer_cfg, "sliding_window")
    if isinstance(sliding_window, int) and sliding_window <= 0:
        sliding_window = None

    arch_info = {
        "num_layers": n_layers,
        "num_global_layers": sum(1 for x in layer_types if x == "full_attention"),
        "num_sliding_layers": sum(1 for x in layer_types if x != "full_attention"),
        "sliding_window": sliding_window,
        "swa_head_dim": _safe_attr(swa_layer_cfg, "head_dim"),
        "global_head_dim": _safe_attr(glob_layer_cfg, "head_dim") or _safe_attr(text_cfg, "global_head_dim"),
        "attention_k_eq_v": _safe_attr(text_cfg, "attention_k_eq_v") or _safe_attr(glob_layer_cfg, "attention_k_eq_v"),
        "partial_rotary_factor": _safe_attr(glob_layer_cfg, "partial_rotary_factor") or _safe_attr(text_cfg, "partial_rotary_factor"),
    }
    print(f"[KT1] Architecture: {json.dumps(arch_info, ensure_ascii=False)}")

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

    hdr_plain, ftr_plain, q_tmpl_plain = extract_delimiters(None)
    hdr_sys, ftr_sys, q_tmpl_sys = extract_delimiters(ABSTAIN_SYS_PROMPT)

    @torch.no_grad()
    def prefill_prefix(prefix_text: str) -> tuple[Any, int, float, float]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        p_ids = encode_ids(prefix_text)
        slen = int(p_ids.shape[1])
        cpos = torch.arange(slen, device=dev, dtype=torch.long)
        torch.cuda.synchronize(dev)
        t_s = time.perf_counter()
        out = model(input_ids=p_ids, cache_position=cpos, use_cache=True)
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t_s
        peak_mib = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2)
        return out.past_key_values, slen, round(dt, 4), peak_mib

    @torch.no_grad()
    def generate_from_prefix(
        base_cache: Any,
        prefix_len: int,
        suffix_text: str,
        *,
        max_new: int = 32,
        global8_only: bool = False,
        keep_bos: bool = True,
    ) -> tuple[str, float, int]:
        q_ids = encode_ids(suffix_text)
        q_len = int(q_ids.shape[1])
        work_cache = clone_cache(base_cache)

        handles = []
        hook_hits = [0]
        live_tokens_ref = [q_len]
        if global8_only:
            hook = make_swa_aware_prefix_mask_hook(
                prefix_len=prefix_len,
                live_tokens_ref=live_tokens_ref,
                sliding_window=sliding_window,
                keep_bos=keep_bos,
                hook_hits_ref=hook_hits,
            )
            for idx in range(n_layers):
                if layer_types[idx] != "full_attention":
                    handles.append(
                        tf_layers[idx].register_forward_pre_hook(hook, with_kwargs=True)
                    )

        gen_toks: list[int] = []
        try:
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
                live_tokens_ref[0] = q_len + len(gen_toks)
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
        finally:
            for h in handles:
                h.remove()

        text = tok.decode(gen_toks, skip_special_tokens=True).strip()
        return text, ttft_ms, hook_hits[0]

    bench = json.load(open(args.bench_path, encoding="utf-8"))
    all_facts: list[dict[str, Any]] = bench["facts"]
    all_unrel: list[dict[str, Any]] = bench["unrelated"]

    results: dict[str, Any] = {
        "model": MID,
        "gpu": torch.cuda.get_device_name(0),
        "compute_dtype": str(compute_dt),
        "arch_info": arch_info,
        "per_bucket": args.per_bucket,
        "regimes": {},
        "stress_tests": {},
    }

    def eval_stratified_recall(
        cache: Any,
        prefix_len: int,
        facts_subset: list[dict[str, Any]],
        stratified: dict[str, list[int]],
        q_tmpl: str,
        *,
        query_key: str,
        global8_only: bool,
    ) -> dict[str, Any]:
        bucket_stats: dict[str, Any] = {}
        total_hits = 0
        total_n = 0
        ttfts: list[float] = []
        hook_hits_total = 0
        failures: list[dict[str, Any]] = []

        for bname in ("head", "mid", "tail"):
            hits = 0
            idxs = stratified[bname]
            for idx in idxs:
                f = facts_subset[idx]
                q_str = f.get(query_key, f["query"])
                suffix = q_tmpl.replace(_sent_q, q_str)
                pred, ttft_ms, hh = generate_from_prefix(
                    cache,
                    prefix_len,
                    suffix,
                    max_new=args.max_new,
                    global8_only=global8_only,
                    keep_bos=True,
                )
                ttfts.append(ttft_ms)
                hook_hits_total += hh
                ok = strict_value_match(f["val"], pred)
                if ok:
                    hits += 1
                elif len(failures) < 12:
                    failures.append(
                        {
                            "bucket": bname,
                            "idx": f["idx"],
                            "name": f["name"],
                            "attr": f["attr"],
                            "expected": f["val"],
                            "pred": pred[:80],
                        }
                    )
            bucket_stats[bname] = summarize_rate(hits, len(idxs))
            total_hits += hits
            total_n += len(idxs)

        return {
            "overall": summarize_rate(total_hits, total_n),
            "buckets": bucket_stats,
            "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "hook_hits_total": hook_hits_total,
            "sample_failures": failures,
        }

    # =========================================================================
    # Part 1: 3 Context Regimes Crossing SWA Window W
    # =========================================================================
    regime_specs = [
        {
            "name": "regime_S_clean_N50",
            "n_facts": 50,
            "noise_every": 0,
            "noise_lines_per_gap": 0,
            "use_abstain_sys": False,
            "eval_paraphrase": False,
        },
        {
            "name": "regime_M_noisy_N100",
            "n_facts": 100,
            "noise_every": 2,
            "noise_lines_per_gap": 2,
            "use_abstain_sys": True,
            "eval_paraphrase": True,
        },
        {
            "name": "regime_L_noisy_N200",
            "n_facts": 200,
            "noise_every": 2,
            "noise_lines_per_gap": 2,
            "use_abstain_sys": False,
            "eval_paraphrase": False,
        },
    ]

    regime_m_cache = None
    regime_m_prefix_len = 0
    regime_m_facts: list[dict[str, Any]] = []
    regime_m_strat: dict[str, list[int]] = {}

    for spec in regime_specs:
        rname = spec["name"]
        n_f = spec["n_facts"]
        sub_facts = all_facts[:n_f]
        strat = sample_stratified_indices(n_f, per_bucket=args.per_bucket)
        mem_text = build_memory_text(
            sub_facts,
            noise_every=spec["noise_every"],
            noise_lines_per_gap=spec["noise_lines_per_gap"],
        )
        hdr, ftr, q_tmpl = (hdr_sys, ftr_sys, q_tmpl_sys) if spec["use_abstain_sys"] else (hdr_plain, ftr_plain, q_tmpl_plain)
        prefix_text = f"{hdr}{mem_text}{ftr}"

        cache, plen, p_sec, peak_mib = prefill_prefix(prefix_text)
        geom = inspect_cache_geometry(cache, layer_types)
        fp = compute_cassette_footprint_mib(cache)
        bos_evicted = bool(sliding_window is not None and plen >= sliding_window)

        print(
            f"\n[KT1] === {rname}: N={n_f}, prefix_len={plen} tok (W={sliding_window}, bos_evicted={bos_evicted}), "
            f"prefill={p_sec}s, peak_vram={peak_mib} MiB, actual_cache={geom['total_actual_mib']} MiB "
            f"(swa={geom['swa_actual_mib']}, g8={geom['global_actual_mib']}) ==="
        )

        f48_res = eval_stratified_recall(
            cache, plen, sub_facts, strat, q_tmpl, query_key="query", global8_only=False
        )
        g8_res = eval_stratified_recall(
            cache, plen, sub_facts, strat, q_tmpl, query_key="query", global8_only=True
        )
        print(
            f"  [Template] Full48={f48_res['overall']['rate']*100:.1f}% "
            f"(H={f48_res['buckets']['head']['rate']*100:.0f}% M={f48_res['buckets']['mid']['rate']*100:.0f}% T={f48_res['buckets']['tail']['rate']*100:.0f}%) | "
            f"G8={g8_res['overall']['rate']*100:.1f}% "
            f"(H={g8_res['buckets']['head']['rate']*100:.0f}% M={g8_res['buckets']['mid']['rate']*100:.0f}% T={g8_res['buckets']['tail']['rate']*100:.0f}%) "
            f"[hook_hits={g8_res['hook_hits_total']}]"
        )

        rec: dict[str, Any] = {
            "n_facts": n_f,
            "prefix_tokens": plen,
            "raw_utf8_kib": round(len(mem_text.encode("utf-8")) / 1024.0, 2),
            "exceeds_swa_window": bos_evicted,
            "use_abstain_sys": spec["use_abstain_sys"],
            "prefill_sec": p_sec,
            "peak_vram_mib": peak_mib,
            "cache_geometry": geom,
            "cache_footprint_legacy": fp,
            "template_query": {"full48": f48_res, "global8_keep_bos": g8_res},
        }

        if spec["eval_paraphrase"]:
            f48_nat = eval_stratified_recall(
                cache, plen, sub_facts, strat, q_tmpl, query_key="natural_query", global8_only=False
            )
            g8_nat = eval_stratified_recall(
                cache, plen, sub_facts, strat, q_tmpl, query_key="natural_query", global8_only=True
            )
            print(
                f"  [Natural ] Full48={f48_nat['overall']['rate']*100:.1f}% "
                f"(H={f48_nat['buckets']['head']['rate']*100:.0f}% M={f48_nat['buckets']['mid']['rate']*100:.0f}% T={f48_nat['buckets']['tail']['rate']*100:.0f}%) | "
                f"G8={g8_nat['overall']['rate']*100:.1f}% "
                f"(H={g8_nat['buckets']['head']['rate']*100:.0f}% M={g8_nat['buckets']['mid']['rate']*100:.0f}% T={g8_nat['buckets']['tail']['rate']*100:.0f}%)"
            )
            rec["natural_query"] = {"full48": f48_nat, "global8_keep_bos": g8_nat}

        results["regimes"][rname] = rec

        if rname == "regime_M_noisy_N100":
            regime_m_cache = cache
            regime_m_prefix_len = plen
            regime_m_facts = sub_facts
            regime_m_strat = strat
        else:
            del cache
            torch.cuda.empty_cache()

    # =========================================================================
    # Part 2: Stress Tests on Regime M (with ABSTAIN_SYS_PROMPT mounted)
    # =========================================================================
    assert regime_m_cache is not None
    stored_names = {f["name"] for f in regime_m_facts}
    stored_vals = [f["val"] for f in regime_m_facts]
    unrel_items = [u for u in all_unrel if u["name"] in stored_names][:20]

    # 2a. Unrelated (Same-Person, Wrong-Attr) Abstention vs Memory Leak
    unrel_res: dict[str, Any] = {}
    for mode_name, is_g8 in (("full48", False), ("global8_keep_bos", True)):
        abstained = 0
        leaks = 0
        ext_halluc = 0
        samples: list[dict[str, Any]] = []
        for u in unrel_items:
            suffix = q_tmpl_sys.replace(_sent_q, u["query"])
            pred, _ttft, _hh = generate_from_prefix(
                regime_m_cache,
                regime_m_prefix_len,
                suffix,
                max_new=args.max_new,
                global8_only=is_g8,
                keep_bos=True,
            )
            cls = classify_abstain_response(pred, stored_vals)
            if cls == "abstained":
                abstained += 1
            elif cls == "memory_leak":
                leaks += 1
            else:
                ext_halluc += 1
            if cls != "abstained" and len(samples) < 8:
                samples.append({"id": u["id"], "query": u["query"], "cls": cls, "pred": pred[:80]})
        unrel_res[mode_name] = {
            "abstain": summarize_rate(abstained, len(unrel_items)),
            "memory_leak": summarize_rate(leaks, len(unrel_items)),
            "external_halluc": summarize_rate(ext_halluc, len(unrel_items)),
            "non_abstain_samples": samples,
        }
    print(
        f"\n[KT1] Unrel (n={len(unrel_items)} on Regime M): "
        f"Full48 abstain={unrel_res['full48']['abstain']['rate']*100:.1f}% leak={unrel_res['full48']['memory_leak']['rate']*100:.1f}% | "
        f"G8 abstain={unrel_res['global8_keep_bos']['abstain']['rate']*100:.1f}% leak={unrel_res['global8_keep_bos']['memory_leak']['rate']*100:.1f}%"
    )
    results["stress_tests"]["unrel_same_person_wrong_attr"] = unrel_res

    # 2b. Casual Chat Over-Refusal (ABSTAIN_SYS_PROMPT + Regime M memory mounted)
    overrefusal_res: dict[str, Any] = {}
    for mode_name, is_g8 in (("full48", False), ("global8_keep_bos", True)):
        refused = 0
        samples = []
        for item in CASUAL_OVERREFUSAL_PROMPTS:
            suffix = q_tmpl_sys.replace(_sent_q, item["query"])
            pred, _ttft, _hh = generate_from_prefix(
                regime_m_cache,
                regime_m_prefix_len,
                suffix,
                max_new=args.max_new_casual,
                global8_only=is_g8,
                keep_bos=True,
            )
            bad = is_false_refusal(pred)
            if bad:
                refused += 1
            samples.append({"id": item["id"], "query": item["query"], "false_refusal": bad, "pred": pred[:80]})
        overrefusal_res[mode_name] = {
            "false_refusal": summarize_rate(refused, len(CASUAL_OVERREFUSAL_PROMPTS)),
            "samples": samples,
        }
    print(
        f"[KT1] Casual Over-Refusal (n={len(CASUAL_OVERREFUSAL_PROMPTS)}): "
        f"Full48={overrefusal_res['full48']['false_refusal']['rate']*100:.1f}% | "
        f"G8={overrefusal_res['global8_keep_bos']['false_refusal']['rate']*100:.1f}%"
    )
    results["stress_tests"]["casual_over_refusal"] = overrefusal_res

    del regime_m_cache
    torch.cuda.empty_cache()

    # 2c. Multi-Overwrite Stress Test (Regime M + 12 facts overwritten twice)
    tail_lines, ow_items = build_overwrite_suite(regime_m_facts, regime_m_strat, per_bucket=4)
    ow_mem_text = build_memory_text(
        regime_m_facts,
        noise_every=2,
        noise_lines_per_gap=2,
        extra_tail_lines=tail_lines,
    )
    ow_cache, ow_plen, ow_psec, ow_peak = prefill_prefix(f"{hdr_sys}{ow_mem_text}{ftr_sys}")
    ow_res: dict[str, Any] = {"prefix_tokens": ow_plen, "prefill_sec": ow_psec, "peak_vram_mib": ow_peak}
    for mode_name, is_g8 in (("full48", False), ("global8_keep_bos", True)):
        latest_ok = 0
        stale_hits = 0
        samples = []
        for item in ow_items:
            suffix = q_tmpl_sys.replace(_sent_q, item["query"])
            pred, _ttft, _hh = generate_from_prefix(
                ow_cache,
                ow_plen,
                suffix,
                max_new=args.max_new,
                global8_only=is_g8,
                keep_bos=True,
            )
            ok = strict_value_match(item["latest_val"], pred)
            stale = (not ok) and (
                strict_value_match(item["orig_val"], pred) or strict_value_match(item["v1"], pred)
            )
            if ok:
                latest_ok += 1
            if stale:
                stale_hits += 1
            if not ok:
                samples.append(
                    {
                        "bucket": item["bucket"],
                        "name": item["name"],
                        "orig": item["orig_val"],
                        "v1": item["v1"],
                        "latest": item["latest_val"],
                        "pred": pred[:80],
                        "stale": stale,
                    }
                )
        ow_res[mode_name] = {
            "latest_recall": summarize_rate(latest_ok, len(ow_items)),
            "stale_leak": summarize_rate(stale_hits, len(ow_items)),
            "failures": samples,
        }
    print(
        f"[KT1] Multi-Overwrite (n={len(ow_items)}, plen={ow_plen}): "
        f"Full48 latest={ow_res['full48']['latest_recall']['rate']*100:.1f}% stale={ow_res['full48']['stale_leak']['rate']*100:.1f}% | "
        f"G8 latest={ow_res['global8_keep_bos']['latest_recall']['rate']*100:.1f}% stale={ow_res['global8_keep_bos']['stale_leak']['rate']*100:.1f}%"
    )
    results["stress_tests"]["multi_overwrite"] = ow_res

    del ow_cache
    torch.cuda.empty_cache()

    # =========================================================================
    # Part 3: Automated Kill Gate Summary (Issue #8 criteria)
    # =========================================================================
    m_f48 = results["regimes"]["regime_M_noisy_N100"]["template_query"]["full48"]["overall"]["rate"]
    m_g8 = results["regimes"]["regime_M_noisy_N100"]["template_query"]["global8_keep_bos"]["overall"]["rate"]
    l_f48 = results["regimes"]["regime_L_noisy_N200"]["template_query"]["full48"]["overall"]["rate"]
    l_g8 = results["regimes"]["regime_L_noisy_N200"]["template_query"]["global8_keep_bos"]["overall"]["rate"]
    m_unrel_leak_f48 = unrel_res["full48"]["memory_leak"]["rate"]
    m_unrel_leak_g8 = unrel_res["global8_keep_bos"]["memory_leak"]["rate"]
    m_overref_f48 = overrefusal_res["full48"]["false_refusal"]["rate"]
    m_overref_g8 = overrefusal_res["global8_keep_bos"]["false_refusal"]["rate"]

    results["kill_gate_summary"] = {
        "regime_M_gap_f48_minus_g8_pt": round((m_f48 - m_g8) * 100.0, 2),
        "regime_L_gap_f48_minus_g8_pt": round((l_f48 - l_g8) * 100.0, 2),
        "g8_killed_by_5pt_drop": bool((m_f48 - m_g8) >= 0.05 or (l_f48 - l_g8) >= 0.05),
        "abstain_prompt_overrefusal_f48_gt_10pct": bool(m_overref_f48 > 0.10),
        "abstain_prompt_overrefusal_g8_gt_10pct": bool(m_overref_g8 > 0.10),
        "unrel_leak_f48_pct": round(m_unrel_leak_f48 * 100.0, 2),
        "unrel_leak_g8_pct": round(m_unrel_leak_g8 * 100.0, 2),
    }

    results["elapsed_sec"] = round(time.time() - t0, 2)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[KT1] Saved results to {args.out_json} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
