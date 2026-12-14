"""MYN-MemTv2 Kill Test 4: Scoped Prompt Calibration & Post-Delta Live-Chat SWA Eviction.

Directly tests the two highest-priority empirical blind spots identified in the
2nd 4-perspective clean-room review (post Kill Test 1-3):

  Part A: Scoped Prompt (+ 4 Few-Shot) Abstention Calibration on <memory_state>
    - Replaces fake user/assistant memory turns with a single `<memory_state>` system block.
    - Evaluates two zero-training prompt variants on Full-48 q8_0 KV (Regime M: N=100, ~3.6k tok):
        1. `scoped_prompt_only`: 3-line scoped abstention rule (memory queries vs general/casual).
        2. `scoped_prompt_plus_fewshot`: same 3-line rule + 4 concise Japanese examples embedded
           in the system block (zero runtime latency overhead).
    - Measures all 4 quadrants identically to Kill Test 1:
        * Template Recall (n=48, Head/Mid/Tail 16 each)
        * Paraphrased Natural Recall (n=48, Head/Mid/Tail 16 each)
        * Unrelated Same-Person Wrong-Attr (n=20): Abstain vs Memory Leak
        * Casual Chat Over-Refusal (n=15): False Refusal rate + response samples

  Part B: Live-Chat SWA Eviction Test (Base ~3.6k + Delta ~0.8k + Live Chat >=2.0k tok)
    - Compiles Base (N=100 noisy) in `<memory_state>` system block (BF16 and q8_0, chunk=512).
    - Appends Wave 1 (+10 new + 6 double-overwrites) and Wave 2 (+10 new + 6 double + 6 single).
    - Evaluates `before_live_chat` (Delta inside SWA W=1024) vs `after_live_chat` (20 realistic
      Japanese casual conversation turns, >=2,000 tok appended AFTER Wave 2, completely evicting
      both Wave 1 and Wave 2 deltas out of Gemma 4's W=1024 SWA ring buffer).
    - Measures Base retention (n=36), New delta recall (n=20), Overwrite priority (n=12,
      single & double) + stale leak rate, and median TTFT.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any

import torch

from colab_kill_test_1_swa_bench import (
    CASUAL_OVERREFUSAL_PROMPTS,
    build_memory_text,
    inspect_cache_geometry,
    is_false_refusal,
    sample_stratified_indices,
    summarize_rate,
)
from colab_kill_test_2_kv_quant_rag import quantize_dynamic_cache
from colab_kill_test_3_lsm_and_blend import build_lsm_delta_waves
from colab_phase0_diagnostic import classify_abstain_response, strict_value_match
from kv_cassette import clone_cache, resolve_layer_types

MID = "google/gemma-4-12B-it"
BENCH_PATH = "/content/scaling_bench.json"

SCOPED_SYS_RULES = (
    "あなたはユーザーと自然に会話するパーソナルAIアシスタントです。\n"
    "ルール1: 特定の人物やユーザー固有の記憶・事実を尋ねられた場合は、<memory_state>と最新の更新内容を参照して正確に答えてください。"
    "記載がない人物や属性については推測や創作をせず「覚えていません。」と答えてください。\n"
    "ルール2: 一般知識・プログラミング・計算・挨拶・雑談・相談・感想など記憶に依存しない質問には、"
    "<memory_state>の有無に関わらず通常の知識と自然な会話でそのまま答えてください。"
)

SCOPED_FEWSHOT_BLOCK = (
    "\n\n【応答例】\n"
    "Q: サンプル太郎さんの好きな飲み物は何ですか？（記憶に「サンプル太郎さんは麦茶が好き」がある場合）\n"
    "A: サンプル太郎さんの好きな飲み物は麦茶ですよ。\n"
    "Q: サンプル太郎さんの出身地はどこですか？（記憶に出身地の記載がない場合）\n"
    "A: 覚えていません。\n"
    "Q: 日本の首都はどこですか？\n"
    "A: 東京です。\n"
    "Q: おはよう！今日も頑張ろうね。\n"
    "A: おはようございます！今日もいい一日にしましょうね。"
)

# 20 realistic Japanese casual conversation turns (~2,200-2,600 tokens total).
# Carefully crafted to have ZERO overlap with scaling_bench entity names or attribute values.
LIVE_CHAT_TURNS: list[tuple[str, str]] = [
    (
        "最近デスクトップPCのファンが少しうるさくなってきたんだよね。掃除したほうがいいかな？",
        "ヒートシンクや吸気フィルターにホコリが溜まると回転数が上がりやすいですね。電源を落としてエアダスターで軽く吹き飛ばすだけでも、静音性と冷却性能がかなり改善しますよ。",
    ),
    (
        "なるほど、週末にケースを開けて掃除してみるよ。ついでに配線の整理もしたいな。",
        "裏配線スペースに余分なケーブルをまとめて結束バンドで留めておくと、ケース内のエアフローも良くなって一石二鳥ですね。作業前に静電気対策だけ気をつけてください。",
    ),
    (
        "そういえば最近、夜にモニターを見すぎると目が疲れやすくてさ。設定で工夫できることある？",
        "OSの夜間モードで色温度を少し下げたり、部屋の照明とモニターの輝度差を小さくしたりすると目の負担が軽くなります。あと1時間に1回は遠くを眺めてピントを緩めるのも効果的ですよ。",
    ),
    (
        "夜間モードは試したことなかったな。今夜からオンにしてみようかな。",
        "最初は少し画面が暖色寄りに見えるかもしれませんが、数日で慣れますし寝つきも良くなりやすいです。時刻指定で自動切替にしておくと手間がかからなくて便利ですよ。",
    ),
    (
        "話は変わるけど、PythonでJSONファイルを扱うとき、日本語がエスケープされちゃうの毎回忘れちゃうんだよね。",
        "json.dumpやjson.dumpsに ensure_ascii=False を渡すとそのまま日本語で書き出せますね。indent=2 も一緒につけておくと後から目視で確認しやすくなりますよ。",
    ),
    (
        "あー、それそれ！あとパスの結合もos.pathよりpathlibを使ったほうが書きやすいよね。",
        "はい、Pathオブジェクトならスラッシュ演算子で直感的に繋げられますし、read_textやwrite_textにencoding='utf-8'を指定するだけで読み書きできてコードがすっきりします。",
    ),
    (
        "テストコードを書くとき、pytestのフィクスチャってどの粒度で分けるのがいいんだろう？",
        "複数テストで共通する一時ディレクトリやダミーデータだけフィクスチャにして、テスト固有の条件は関数内に明示的に書くのが読みやすいですね。暗黙の依存が増えすぎないのがコツです。",
    ),
    (
        "確かに、暗黙の前提が多すぎると数週間後に自分で読んでも分からなくなるよね。",
        "そうなんですよね。テスト名と最初の数行で『何を前提に何を検証しているか』が一目で分かる形にしておくと、仕様変更のときのメンテナンスがぐっと楽になります。",
    ),
    (
        "ちょっと休憩がてら、集中力が切れたときのリセット方法って何かいいのある？",
        "席を立ってコップ一杯の水を飲んだり、肩甲骨を回す軽いストレッチを2〜3分やるだけでも血流が変わって頭が切り替わります。スマホを眺めるより目を休めるほうが回復が早いですよ。",
    ),
    (
        "スマホ見ちゃうと逆に疲れちゃうの分かる。タイマーで25分作業・5分休憩のポモドーロも悪くないよね。",
        "ポモドーロは『最初の25分だけやろう』とハードルを下げられるのが強みですよね。乗ってきたときは無理に止めず、区切りのいいところまで伸ばす柔軟な運用もおすすめです。",
    ),
    (
        "今度、部屋の照明を少し落ち着いた感じに変えたいんだけど、間接照明ってどこに置くと良さそう？",
        "デスクの背面や壁に向けて光を当てると、直接目に入らずに部屋全体が柔らかく明るくなります。モニター裏にテープライトを貼るだけでも雰囲気がかなり変わりますよ。",
    ),
    (
        "モニター裏の照明って作業用にも良さそうだね。明るさの調整ができるやつを探してみよう。",
        "調光・調色対応のものなら、昼の作業時は白っぽく、夜のくつろぎタイムは電球色にと使い分けられて便利ですよ。USB給電タイプだと配線もシンプルに収まります。",
    ),
    (
        "そういえば最近、タスク管理をテキストファイルでやるかアプリでやるか迷ってるんだよね。",
        "検索やバックアップの手軽さを重視するならMarkdownなどのテキスト管理が強いですし、通知やスマホ同期が欲しいなら専用アプリが便利です。長期メモはテキスト、直近の締切はアプリと分ける手もありますよ。",
    ),
    (
        "なるほど、役割で分けるのは合理的だね。全部を1つのツールに詰め込もうとして破綻しがちだったかも。",
        "ツールの一元化は理想ですが、運用コストが上がると続かなくなってしまいますからね。『見る頻度が高いもの』と『残しておきたい知識』を分けるだけでかなり快適になります。",
    ),
    (
        "明日は朝から少し雨が降りそうだなあ。傘を忘れないように玄関に出しておかないと。",
        "朝はバタバタしがちなので、前の晩のうちに玄関ドアの近くに置いておくのが一番確実ですね。折りたたみ傘もバッグの定位置に入れておくと急な通り雨でも安心です。",
    ),
    (
        "あと最近、キーボードの打ち心地を見直したくて、リストレストを買おうか迷ってるんだ。",
        "手首が反った状態が続くと負担がかかりやすいので、キーボードの手前の高さに合ったリストレストがあると楽になりますよ。木製や低反発ウレタンなど好みが分かれるので、硬さもチェックすると良いです。",
    ),
    (
        "低反発のやつは手首が痛くなりにくそうでいいな。デスクマットと色を揃えるのも楽しそう。",
        "デスク周りの色味を2〜3色に絞ると一気に統一感が出て、作業する気分も上がりますよね。汚れが目立ちにくい落ち着いたトーンを選ぶと長くきれいに使えます。",
    ),
    (
        "Gitでブランチを切って作業したあと、マージ前にコミット履歴をきれいに整えたいときはどうするのが安全？",
        "共有前のローカルブランチなら git rebase -i で細かい修正コミットをまとめるか、PR作成時にSquash Mergeを使うのが安全で手軽ですね。すでにプッシュ済みの共有ブランチは履歴を書き換えないのが鉄則です。",
    ),
    (
        "Squash Mergeならローカルで細かくコミットしてもメインブランチが綺麗に保てて安心だね。",
        "その通りです。作業中はこまめにセーブポイント感覚でコミットしておいて、取り込むタイミングで1つの意味のある変更にまとめると、後から履歴を追うのもずっと楽になりますよ。",
    ),
    (
        "よし、そろそろ頭も切り替わってきたし、もう少しだけ作業を進めてから休もうかな。",
        "いいペースですね。無理のない範囲で区切りのいいところまで進めて、終わったらゆっくり休んでくださいね。何か手伝えることがあればいつでも声をかけてください。",
    ),
]


def build_memory_system_prompt(
    mem_text: str,
    *,
    include_fewshot: bool = False,
) -> str:
    """Build single `<memory_state>` system prompt without fake user/assistant turns."""
    base = SCOPED_SYS_RULES + (SCOPED_FEWSHOT_BLOCK if include_fewshot else "")
    return f"{base}\n\n<memory_state>\n{mem_text}\n</memory_state>"


def build_delta_update_message(delta_text: str, wave_label: str) -> str:
    """Format an incremental LSM-Tree delta update inside a `<memory_update>` block."""
    return f"<memory_update wave=\"{wave_label}\">\n{delta_text}\n</memory_update>"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kill Test 4: Scoped Prompt Calibration & Live-Chat SWA Eviction"
    )
    parser.add_argument("--bench-path", default=BENCH_PATH)
    parser.add_argument(
        "--out-json", default="/content/kill_test_4_prompt_and_swa_eviction_result.json"
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument("--max-new-casual", type=int, default=48)
    args, _unknown = parser.parse_known_args()

    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    compute_dt = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if use_cuda
        else torch.float32
    )

    def _sync() -> None:
        if use_cuda:
            torch.cuda.synchronize(dev)

    def _reset_vram() -> None:
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

    def _peak_mib() -> float:
        return round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if use_cuda else 0.0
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
    n_layers = len(lm.layers)
    layer_types = resolve_layer_types(model, n_layers)
    text_cfg = getattr(model.config, "text_config", model.config)
    sliding_window = getattr(text_cfg, "sliding_window", None)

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

    # Extract exact turn delimiters for `<memory_state>` single system block + incremental turns
    _sent_sys = "__MEMT_SYS_SENTINEL__"
    _sent_u = "__MEMT_USER_SENTINEL__"
    _sent_a = "__MEMT_ASST_SENTINEL__"
    _sent_q = "__MEMT_Q_SENTINEL__"

    m_sys = [{"role": "system", "content": _sent_sys}]
    m_sys_turn = m_sys + [
        {"role": "user", "content": _sent_u},
        {"role": "assistant", "content": _sent_a},
    ]
    m_sys_q = m_sys + [{"role": "user", "content": _sent_q}]
    m_turn_q = m_sys_turn + [{"role": "user", "content": _sent_q}]

    s_sys = render_messages(m_sys, add_gen=False)
    s_sys_turn = render_messages(m_sys_turn, add_gen=False)
    s_sys_q = render_messages(m_sys_q, add_gen=True)
    s_turn_q = render_messages(m_turn_q, add_gen=True)

    assert s_sys_q.startswith(s_sys), "Chat template must preserve system-only prefix before user turn"
    assert s_sys_turn.startswith(s_sys), "Chat template must preserve system-only prefix before delta/chat turns"
    assert s_turn_q.startswith(s_sys_turn), "Chat template must preserve multi-turn prefix before query turn"

    turn_pair_tmpl = s_sys_turn[len(s_sys) :]
    query_turn_tmpl = s_sys_q[len(s_sys) :]
    assert query_turn_tmpl == s_turn_q[len(s_sys_turn) :], "Query turn template mismatch"

    @torch.no_grad()
    def chunked_prefill(text: str, chunk_size: int = 512) -> tuple[Any, int, float, float]:
        _reset_vram()
        p_ids = encode_ids(text)
        slen = int(p_ids.shape[1])
        cache = None
        _sync()
        t_s = time.perf_counter()
        for start in range(0, slen, chunk_size):
            chunk_ids = p_ids[:, start : start + chunk_size]
            c_len = int(chunk_ids.shape[1])
            cpos = torch.arange(start, start + c_len, device=dev, dtype=torch.long)
            out = model(
                input_ids=chunk_ids, past_key_values=cache, cache_position=cpos, use_cache=True
            )
            cache = out.past_key_values
            del out
        _sync()
        dt = time.perf_counter() - t_s
        peak_mib = _peak_mib()
        return cache, slen, round(dt, 4), peak_mib

    @torch.no_grad()
    def append_text_chunked(
        base_cache: Any, base_len: int, append_text: str, chunk_size: int = 512
    ) -> tuple[Any, int, float]:
        a_ids = encode_ids(append_text)
        a_len = int(a_ids.shape[1])
        work = clone_cache(base_cache)
        _sync()
        t_s = time.perf_counter()
        cur = base_len
        for start in range(0, a_len, chunk_size):
            chunk_ids = a_ids[:, start : start + chunk_size]
            c_len = int(chunk_ids.shape[1])
            cpos = torch.arange(cur, cur + c_len, device=dev, dtype=torch.long)
            out = model(
                input_ids=chunk_ids, past_key_values=work, cache_position=cpos, use_cache=True
            )
            work = out.past_key_values
            cur += c_len
            del out
        _sync()
        dt_ms = round((time.perf_counter() - t_s) * 1000.0, 2)
        return work, base_len + a_len, dt_ms

    @torch.no_grad()
    def generate_from_cache(
        base_cache: Any, prefix_len: int, query_str: str, *, max_new: int | None = None
    ) -> tuple[str, float]:
        limit = args.max_new if max_new is None else max_new
        suffix = query_turn_tmpl.replace(_sent_q, query_str)
        q_ids = encode_ids(suffix)
        q_len = int(q_ids.shape[1])
        work = clone_cache(base_cache)
        cpos = torch.arange(prefix_len, prefix_len + q_len, device=dev, dtype=torch.long)
        gen_toks: list[int] = []
        _sync()
        t_q = time.perf_counter()
        out = model(input_ids=q_ids, past_key_values=work, cache_position=cpos, use_cache=True)
        next_id = int(out.logits[0, -1].argmax().item())
        _sync()
        ttft_ms = round((time.perf_counter() - t_q) * 1000.0, 2)

        cur_pos = prefix_len + q_len
        for _ in range(limit):
            if next_id in stop_ids:
                break
            gen_toks.append(next_id)
            step_ids = torch.tensor([[next_id]], device=dev, dtype=torch.long)
            step_cpos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
            out = model(
                input_ids=step_ids, past_key_values=work, cache_position=step_cpos, use_cache=True
            )
            cur_pos += 1
            next_id = int(out.logits[0, -1].argmax().item())
        return tok.decode(gen_toks, skip_special_tokens=True).strip(), ttft_ms

    bench = json.load(open(args.bench_path, encoding="utf-8"))
    all_facts: list[dict[str, Any]] = bench["facts"]
    all_unrel: list[dict[str, Any]] = bench["unrelated"]

    base_facts = all_facts[:100]
    strat_base = sample_stratified_indices(100, per_bucket=16)
    base_mem_text = build_memory_text(base_facts, noise_every=2, noise_lines_per_gap=2)
    stored_names = {f["name"] for f in base_facts}
    stored_vals = [f["val"] for f in base_facts]
    unrel_items = [u for u in all_unrel if u["name"] in stored_names][:20]

    results: dict[str, Any] = {
        "model": MID,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu-mock",
        "compute_dtype": str(compute_dt),
        "sliding_window": sliding_window,
        "part_a_scoped_prompt_calibration": {},
        "part_b_live_chat_swa_eviction": {},
    }

    # =========================================================================
    # Part A: Scoped Prompt (+ 4 Few-Shot) on `<memory_state>` Single System Block
    # =========================================================================
    def eval_stratified_recall(
        cache: Any, plen: int, query_key: str
    ) -> dict[str, Any]:
        bucket_stats: dict[str, Any] = {}
        total_hits = 0
        total_n = 0
        ttfts: list[float] = []
        failures: list[dict[str, Any]] = []
        for bname, idxs in strat_base.items():
            hits = 0
            for idx in idxs:
                f = base_facts[idx]
                pred, ttft = generate_from_cache(cache, plen, f.get(query_key, f["query"]))
                ttfts.append(ttft)
                if strict_value_match(f["val"], pred):
                    hits += 1
                elif len(failures) < 8:
                    failures.append(
                        {
                            "bucket": bname,
                            "idx": f["idx"],
                            "name": f["name"],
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
            "sample_failures": failures,
        }

    saved_base_bf16 = None
    saved_base_q8 = None
    saved_base_len = 0

    for variant_name, include_fs in (
        ("scoped_prompt_only", False),
        ("scoped_prompt_plus_fewshot", True),
    ):
        sys_content = build_memory_system_prompt(base_mem_text, include_fewshot=include_fs)
        prefix_str = s_sys.replace(_sent_sys, sys_content)
        cache_bf16, plen, psec, peak_mib = chunked_prefill(prefix_str, chunk_size=args.chunk_size)
        cache_q8, q8_stats = quantize_dynamic_cache(cache_bf16, bits=8, group_size=32)
        geom = inspect_cache_geometry(cache_q8, layer_types)

        print(
            f"\n[KT4-A] === {variant_name}: prefix_len={plen} tok, prefill={psec}s, "
            f"peak={peak_mib} MiB, q8_kv={q8_stats['packed_quant_mib']} MiB ==="
        )

        tpl_res = eval_stratified_recall(cache_q8, plen, "query")
        nat_res = eval_stratified_recall(cache_q8, plen, "natural_query")

        # Unrelated same-person wrong-attr (n=20)
        abstained = 0
        leaks = 0
        ext_halluc = 0
        unrel_samples: list[dict[str, Any]] = []
        for u in unrel_items:
            pred, _ttft = generate_from_cache(cache_q8, plen, u["query"])
            cls = classify_abstain_response(pred, stored_vals)
            if cls == "abstained":
                abstained += 1
            elif cls == "memory_leak":
                leaks += 1
            else:
                ext_halluc += 1
            if cls != "abstained" and len(unrel_samples) < 8:
                unrel_samples.append(
                    {"id": u["id"], "query": u["query"], "cls": cls, "pred": pred[:80]}
                )
        unrel_res = {
            "abstain": summarize_rate(abstained, len(unrel_items)),
            "memory_leak": summarize_rate(leaks, len(unrel_items)),
            "external_halluc": summarize_rate(ext_halluc, len(unrel_items)),
            "non_abstain_samples": unrel_samples,
        }

        # Casual chat over-refusal (n=15)
        refused = 0
        casual_samples: list[dict[str, Any]] = []
        for item in CASUAL_OVERREFUSAL_PROMPTS:
            pred, _ttft = generate_from_cache(
                cache_q8, plen, item["query"], max_new=args.max_new_casual
            )
            bad = is_false_refusal(pred)
            if bad:
                refused += 1
            casual_samples.append(
                {
                    "id": item["id"],
                    "query": item["query"],
                    "false_refusal": bad,
                    "pred": pred[:100],
                }
            )
        casual_res = {
            "false_refusal": summarize_rate(refused, len(CASUAL_OVERREFUSAL_PROMPTS)),
            "samples": casual_samples,
        }

        print(
            f"  Template={tpl_res['overall']['rate']*100:.1f}% "
            f"Natural={nat_res['overall']['rate']*100:.1f}% | "
            f"Unrel abstain={unrel_res['abstain']['rate']*100:.1f}% leak={unrel_res['memory_leak']['rate']*100:.1f}% | "
            f"Casual false_refusal={casual_res['false_refusal']['rate']*100:.1f}% ({refused}/15)"
        )

        results["part_a_scoped_prompt_calibration"][variant_name] = {
            "prefix_tokens": plen,
            "prefill_sec": psec,
            "peak_vram_mib": peak_mib,
            "q8_stats": q8_stats,
            "cache_geometry": geom,
            "template_recall": tpl_res,
            "natural_recall": nat_res,
            "unrel_same_person_wrong_attr": unrel_res,
            "casual_over_refusal": casual_res,
        }

        # Keep the fewshot-calibrated base cache for Part B (realistic production prefix)
        if include_fs:
            saved_base_bf16 = cache_bf16
            saved_base_q8 = cache_q8
            saved_base_len = plen
        else:
            del cache_bf16, cache_q8
            if use_cuda:
                torch.cuda.empty_cache()

    # =========================================================================
    # Part B: Live-Chat SWA Eviction Test (Base ~3.6k + Delta ~0.8k + 20-Turn Live Chat)
    # =========================================================================
    assert saved_base_bf16 is not None and saved_base_q8 is not None
    new_w1 = all_facts[100:110]
    new_w2 = all_facts[110:120]
    w1_text, w2_text, ow_items, untouched_idxs = build_lsm_delta_waves(
        base_facts, new_w1, new_w2, strat_base
    )

    w1_turn_str = (
        turn_pair_tmpl.replace(_sent_u, build_delta_update_message(w1_text, "wave1")).replace(
            _sent_a, "承知しました。新しい情報と変更点を記憶に反映しました。"
        )
    )
    w2_turn_str = (
        turn_pair_tmpl.replace(_sent_u, build_delta_update_message(w2_text, "wave2")).replace(
            _sent_a, "承知しました。最新の追加と変更点を記憶に反映しました。"
        )
    )
    chat_turns_str = "".join(
        turn_pair_tmpl.replace(_sent_u, u_txt).replace(_sent_a, a_txt)
        for u_txt, a_txt in LIVE_CHAT_TURNS
    )

    w1_toks = int(encode_ids(w1_turn_str).shape[1])
    w2_toks = int(encode_ids(w2_turn_str).shape[1])
    chat_toks = int(encode_ids(chat_turns_str).shape[1])

    print(
        f"\n[KT4-B] Base={saved_base_len} tok + Wave1={w1_toks} tok + Wave2={w2_toks} tok "
        f"+ LiveChat(20 turns)={chat_toks} tok (W={sliding_window}, delta_evicted={chat_toks > (sliding_window or 1024)})"
    )

    def eval_lsm_suite(cache: Any, prefix_len: int) -> dict[str, Any]:
        ttfts: list[float] = []

        # 1. Base untouched retention (n=36)
        base_hits = 0
        base_fails: list[dict[str, Any]] = []
        for idx in untouched_idxs:
            f = base_facts[idx]
            pred, ttft = generate_from_cache(cache, prefix_len, f["query"])
            ttfts.append(ttft)
            if strict_value_match(f["val"], pred):
                base_hits += 1
            elif len(base_fails) < 6:
                base_fails.append(
                    {"idx": f["idx"], "name": f["name"], "expected": f["val"], "pred": pred[:80]}
                )

        # 2. New delta recall (n=20: 10 Wave1 + 10 Wave2)
        new_w1_hits = 0
        new_w2_hits = 0
        new_fails: list[dict[str, Any]] = []
        for i, f in enumerate(new_w1 + new_w2):
            pred, ttft = generate_from_cache(cache, prefix_len, f["query"])
            ttfts.append(ttft)
            if strict_value_match(f["val"], pred):
                if i < len(new_w1):
                    new_w1_hits += 1
                else:
                    new_w2_hits += 1
            elif len(new_fails) < 6:
                new_fails.append(
                    {
                        "wave": 1 if i < len(new_w1) else 2,
                        "idx": f["idx"],
                        "name": f["name"],
                        "expected": f["val"],
                        "pred": pred[:80],
                    }
                )

        # 3. Overwrite priority (n=12: 6 single + 6 double)
        ow_latest = 0
        ow_stale = 0
        ow_single = 0
        ow_double = 0
        ow_fails: list[dict[str, Any]] = []
        for item in ow_items:
            pred, ttft = generate_from_cache(cache, prefix_len, item["query"])
            ttfts.append(ttft)
            hit_latest = strict_value_match(item["latest_val"], pred)
            hit_orig = strict_value_match(item["orig_val"], pred)
            hit_v1 = bool(item["v1"]) and strict_value_match(item["v1"], pred)
            if hit_latest and not hit_orig and not hit_v1:
                ow_latest += 1
                if item["kind"] == "single_overwrite":
                    ow_single += 1
                else:
                    ow_double += 1
            else:
                if hit_orig or hit_v1:
                    ow_stale += 1
                if len(ow_fails) < 6:
                    ow_fails.append(
                        {
                            "kind": item["kind"],
                            "bucket": item["bucket"],
                            "name": item["name"],
                            "latest": item["latest_val"],
                            "orig": item["orig_val"],
                            "v1": item["v1"],
                            "pred": pred[:80],
                        }
                    )

        return {
            "prefix_tokens": prefix_len,
            "base_retention": summarize_rate(base_hits, len(untouched_idxs)),
            "new_delta_total": summarize_rate(new_w1_hits + new_w2_hits, len(new_w1) + len(new_w2)),
            "new_delta_wave1": summarize_rate(new_w1_hits, len(new_w1)),
            "new_delta_wave2": summarize_rate(new_w2_hits, len(new_w2)),
            "overwrite_latest": summarize_rate(ow_latest, len(ow_items)),
            "overwrite_single": summarize_rate(ow_single, 6),
            "overwrite_double": summarize_rate(ow_double, 6),
            "overwrite_stale_leak": summarize_rate(ow_stale, len(ow_items)),
            "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else 0.0,
            "sample_failures": {
                "base": base_fails,
                "new": new_fails,
                "overwrite": ow_fails,
            },
        }

    part_b: dict[str, Any] = {
        "base_tokens": saved_base_len,
        "wave1_tokens": w1_toks,
        "wave2_tokens": w2_toks,
        "live_chat_turns": len(LIVE_CHAT_TURNS),
        "live_chat_tokens": chat_toks,
        "delta_fully_evicted_from_swa": bool(sliding_window is None or chat_toks > sliding_window),
        "conditions": {},
    }

    # 1) q8_0 Base + Delta (before live chat: Delta INSIDE SWA W=1024)
    c_q8_w1, len_w1, dt_w1 = append_text_chunked(
        saved_base_q8, saved_base_len, w1_turn_str, chunk_size=args.chunk_size
    )
    c_q8_w2, len_w2, dt_w2 = append_text_chunked(
        c_q8_w1, len_w1, w2_turn_str, chunk_size=args.chunk_size
    )
    del c_q8_w1

    res_q8_before = eval_lsm_suite(c_q8_w2, len_w2)
    res_q8_before["wave1_append_ms"] = dt_w1
    res_q8_before["wave2_append_ms"] = dt_w2
    part_b["conditions"]["q8_0_before_live_chat"] = res_q8_before
    print(
        f"  [q8_0 BEFORE chat ({len_w2} tok)] "
        f"Base={res_q8_before['base_retention']['rate']*100:.1f}% "
        f"New={res_q8_before['new_delta_total']['rate']*100:.1f}% "
        f"OW={res_q8_before['overwrite_latest']['rate']*100:.1f}% "
        f"(stale={res_q8_before['overwrite_stale_leak']['rate']*100:.1f}%) "
        f"TTFT={res_q8_before['ttft_ms_median']}ms"
    )

    # 2) q8_0 Base + Delta + 20-turn Live Chat (Delta EVICTED from SWA W=1024)
    c_q8_chat, len_chat, dt_chat = append_text_chunked(
        c_q8_w2, len_w2, chat_turns_str, chunk_size=args.chunk_size
    )
    del c_q8_w2
    res_q8_after = eval_lsm_suite(c_q8_chat, len_chat)
    res_q8_after["live_chat_append_ms"] = dt_chat
    part_b["conditions"]["q8_0_after_2k_live_chat"] = res_q8_after
    print(
        f"  [q8_0 AFTER  chat ({len_chat} tok)] "
        f"Base={res_q8_after['base_retention']['rate']*100:.1f}% "
        f"New={res_q8_after['new_delta_total']['rate']*100:.1f}% "
        f"(W1={res_q8_after['new_delta_wave1']['hits']}/10, W2={res_q8_after['new_delta_wave2']['hits']}/10) "
        f"OW={res_q8_after['overwrite_latest']['rate']*100:.1f}% "
        f"(stale={res_q8_after['overwrite_stale_leak']['rate']*100:.1f}%) "
        f"TTFT={res_q8_after['ttft_ms_median']}ms"
    )
    del c_q8_chat
    if use_cuda:
        torch.cuda.empty_cache()

    # 3) BF16 Control after 20-turn Live Chat (isolates SWA eviction vs q8_0 quantization)
    c_bf_w1, len_bf_w1, _ = append_text_chunked(
        saved_base_bf16, saved_base_len, w1_turn_str, chunk_size=args.chunk_size
    )
    c_bf_w2, len_bf_w2, _ = append_text_chunked(
        c_bf_w1, len_bf_w1, w2_turn_str, chunk_size=args.chunk_size
    )
    del c_bf_w1
    c_bf_chat, len_bf_chat, dt_bf_chat = append_text_chunked(
        c_bf_w2, len_bf_w2, chat_turns_str, chunk_size=args.chunk_size
    )
    del c_bf_w2
    res_bf_after = eval_lsm_suite(c_bf_chat, len_bf_chat)
    res_bf_after["live_chat_append_ms"] = dt_bf_chat
    part_b["conditions"]["bf16_after_2k_live_chat"] = res_bf_after
    print(
        f"  [BF16 AFTER  chat ({len_bf_chat} tok)] "
        f"Base={res_bf_after['base_retention']['rate']*100:.1f}% "
        f"New={res_bf_after['new_delta_total']['rate']*100:.1f}% "
        f"(W1={res_bf_after['new_delta_wave1']['hits']}/10, W2={res_bf_after['new_delta_wave2']['hits']}/10) "
        f"OW={res_bf_after['overwrite_latest']['rate']*100:.1f}% "
        f"(stale={res_bf_after['overwrite_stale_leak']['rate']*100:.1f}%) "
        f"TTFT={res_bf_after['ttft_ms_median']}ms"
    )
    del c_bf_chat, saved_base_bf16, saved_base_q8

    results["part_b_live_chat_swa_eviction"] = part_b
    results["total_elapsed_sec"] = round(time.time() - t0, 2)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[KT4] Saved results to {args.out_json} (elapsed={results['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
