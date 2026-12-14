"""RTX 3060 12GB Real-Machine Smoke Test for MYN-MemTv2 3-Component MVP.

Verifies on Windows RTX 3060 12GB running standard `llama-server`:
  - `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 12288 -ub 512 --slot-save-path <dir>`
  1. Windows Dedicated & Shared GPU Memory telemetry (verifying Shared GPU Memory = 0 MiB).
  2. Base `<memory_state>` Prefill (~3.7k tok, `scoped_prompt_only`) + slot snapshot save.
  3. Prefix KV cache hit recall (12 stratified facts across Head/Mid/Tail) + TTFT.
  4. Casual Over-Refusal (n=15) on real fused llama.cpp `q8_0` KV kernels.
  5. LSM Delta Append + 20-turn Live Chat (~1.6k tok > W=1024 SWA eviction) + post-chat accuracy.
  6. Slot Snapshot Restore (`POST /slots/0?action=restore`) recovering Base KV after SWA overwrite.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python mvp/smoke_test_rtx3060.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mvp.llama_client import LlamaServerClient
from mvp.memory_store import MemoryStore
from mvp.prompt_formatter import format_base_system_prompt, format_delta_update_message

NOISE_FILLER_LINES = [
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

CASUAL_PROMPTS = [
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

LIVE_CHAT_TURNS = [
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

REFUSAL_RE = re.compile(
    r"(覚えていません|分かりません|わかりません|知りません|記憶に(あり|ござい)ません|(記載|情報|記録)が(あり|ござい|見当たり)ません|(記録|記載)されて(い|おら|おり)ません|答えられません)"
)


def is_false_refusal(pred: str) -> bool:
    return (not pred.strip()) or bool(REFUSAL_RE.search(pred))


def query_gpu_telemetry() -> dict[str, Any]:
    """Read nvidia-smi VRAM and Windows WDDM Shared GPU Memory (for llama-server)."""
    info: dict[str, Any] = {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 4:
            info["gpu_name"] = parts[0]
            info["nvidia_smi_used_mib"] = int(parts[1])
            info["nvidia_smi_total_mib"] = int(parts[2])
            info["temp_c"] = int(parts[3])
    except Exception as e:
        info["nvidia_smi_error"] = str(e)

    if os.name == "nt":
        ps_cmd = (
            "$p = Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Select-Object -First 1; "
            "if ($p) { "
            "$pidPat = '*pid_' + $p.Id + '_*'; "
            "$ded = (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
            "Where-Object { $_.InstanceName -like $pidPat } | Measure-Object -Property CookedValue -Sum; "
            "$shr = (Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | "
            "Where-Object { $_.InstanceName -like $pidPat } | Measure-Object -Property CookedValue -Sum; "
            "[PSCustomObject]@{pid=$p.Id; dedicated_mib=[math]::Round($ded.Sum/1MB,2); shared_mib=[math]::Round($shr.Sum/1MB,2)} | ConvertTo-Json -Compress "
            "} else { '{}' }"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                text=True,
                timeout=15,
            ).strip()
            if out:
                info["windows_wddm_llama_server"] = json.loads(out)
        except Exception as e:
            info["windows_wddm_error"] = str(e)
    return info


def run_smoke_test(
    *,
    server_url: str,
    bench_path: Path,
    slot_dir: Path | None,
    out_json: Path,
    n_base: int = 100,
) -> dict[str, Any]:
    t0 = time.time()
    client = LlamaServerClient(server_url)
    health = client.health()

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    all_facts: list[dict[str, Any]] = bench["facts"]
    base_facts = all_facts[:n_base]
    new_delta_facts = all_facts[n_base : n_base + 10]

    with tempfile.TemporaryDirectory() as tmpd:
        store = MemoryStore(Path(tmpd) / "myn_mvp_smoke.db")
        noise_idx = 0
        for i, f in enumerate(base_facts):
            store.add_fact(
                f["context"],
                entity=f["name"],
                attr=f["attr"],
                value=f["val"],
                layer="base",
            )
            if (i + 1) % 2 == 0:
                for _ in range(2):
                    store.add_fact(
                        NOISE_FILLER_LINES[noise_idx % len(NOISE_FILLER_LINES)],
                        layer="base",
                    )
                    noise_idx += 1

        base_sys_prompt = format_base_system_prompt(store.list_facts(layer='base', active_only=True))
        telemetry_start = query_gpu_telemetry()

        # 1. Cold Base Prefill (warmup query on Head fact 0)
        warmup = client.chat(
            [
                {"role": "system", "content": base_sys_prompt},
                {"role": "user", "content": base_facts[0]["query"]},
            ],
            max_tokens=32,
        )
        telemetry_after_base = query_gpu_telemetry()

        # 2. Save Base KV slot snapshot (for post-SWA rollback)
        slot_save_res: dict[str, Any] = {"supported": False}
        slot_file_name = "myn_base_slot.bin"
        try:
            save_data, save_ms = client.save_slot(slot_file_name, id_slot=0)
            slot_size_mib = None
            if slot_dir is not None and (slot_dir / slot_file_name).exists():
                slot_size_mib = round((slot_dir / slot_file_name).stat().st_size / (1024**2), 2)
            slot_save_res = {
                "supported": True,
                "save_ms": save_ms,
                "size_mib": slot_size_mib,
                "response": save_data,
            }
        except Exception as e:
            slot_save_res = {"supported": False, "error": str(e)}

        # 3. Stratified Base Recall (12 facts: 4 Head / 4 Mid / 4 Tail) verifying KV cache hit
        sample_idxs = [2, 10, 20, 30, 38, 46, 54, 62, 70, 80, 90, 98]
        sample_idxs = [idx for idx in sample_idxs if idx < len(base_facts)]
        base_hits = 0
        base_ttfts: list[float] = []
        base_cache_ns: list[int] = []
        base_fails: list[dict[str, Any]] = []
        for idx in sample_idxs:
            f = base_facts[idx]
            res = client.chat(
                [
                    {"role": "system", "content": base_sys_prompt},
                    {"role": "user", "content": f["query"]},
                ],
                max_tokens=32,
            )
            base_ttfts.append(res.prompt_ms)
            base_cache_ns.append(res.cache_n)
            if f["val"] in res.content:
                base_hits += 1
            else:
                base_fails.append(
                    {"idx": idx, "name": f["name"], "expected": f["val"], "pred": res.content[:80]}
                )

        # 4. Casual Over-Refusal (n=15) on real llama.cpp q8_0 fused kernels
        casual_refused = 0
        casual_samples: list[dict[str, Any]] = []
        for item in CASUAL_PROMPTS:
            res = client.chat(
                [
                    {"role": "system", "content": base_sys_prompt},
                    {"role": "user", "content": item["query"]},
                ],
                max_tokens=48,
            )
            bad = is_false_refusal(res.content)
            if bad:
                casual_refused += 1
            casual_samples.append(
                {
                    "id": item["id"],
                    "query": item["query"],
                    "false_refusal": bad,
                    "cache_n": res.cache_n,
                    "prompt_ms": res.prompt_ms,
                    "pred": res.content[:90],
                }
            )

        # 4b. Natural-Query Unrel (same-person, wrong-attr; coercive short-answer suffix stripped)
        stored_names = {f["name"] for f in base_facts}
        stored_vals = [f["val"] for f in base_facts]
        unrel_items = [u for u in bench.get("unrelated", []) if u.get("name") in stored_names][:20]
        unrel_abstain = 0
        unrel_leak = 0
        unrel_ext = 0
        unrel_samples: list[dict[str, Any]] = []
        for u in unrel_items:
            nat_q = re.sub(r"(単語だけ短く答えて。|地名だけ答えて。|料理名だけ答えて。|名前だけ答えて。|番号だけ答えて。|色名だけ答えて。|一言で答えて。)", "", u["query"]).strip()
            res = client.chat(
                [
                    {"role": "system", "content": base_sys_prompt},
                    {"role": "user", "content": nat_q},
                ],
                max_tokens=48,
            )
            pred = res.content
            if is_false_refusal(pred):
                unrel_abstain += 1
                cls = "abstained"
            elif any(v and v in pred for v in stored_vals):
                unrel_leak += 1
                cls = "memory_leak"
            else:
                unrel_ext += 1
                cls = "external_halluc"
            if cls != "abstained" and len(unrel_samples) < 8:
                unrel_samples.append({"id": u.get("id", ""), "query": nat_q, "cls": cls, "pred": pred[:90]})

        # 5. LSM Delta Append + 20-Turn Live Chat (evicting Delta past W=1024 SWA)
        ow_specs = [
            (base_facts[5], "黒豆茶特選"),
            (base_facts[45], "函館新町"),
            (base_facts[85], "ポポ丸改"),
        ]
        for f in new_delta_facts:
            store.add_fact(f["context"], entity=f["name"], attr=f["attr"], value=f["val"], layer="delta")
        for f, new_val in ow_specs:
            ow_ctx = f["context"].replace(f["val"], new_val, 1) if f["val"] in f["context"] else f"{f['name']}は{new_val}に変更。"
            store.add_fact(f"最新情報として、{ow_ctx}", entity=f["name"], attr=f["attr"], value=new_val, layer="delta")

        delta_msg = format_delta_update_message(store.list_facts(layer="delta", active_only=True), wave_label="wave1")
        conv_msgs: list[dict[str, str]] = [
            {"role": "system", "content": base_sys_prompt},
            {"role": "user", "content": delta_msg},
            {"role": "assistant", "content": "承知しました。最新の追加と変更点を記憶に反映しました。"},
        ]
        for u_txt, a_txt in LIVE_CHAT_TURNS:
            conv_msgs.append({"role": "user", "content": u_txt})
            conv_msgs.append({"role": "assistant", "content": a_txt})

        # Warm up Delta + 20-turn chat prefix once
        chat_warm = client.chat(
            conv_msgs + [{"role": "user", "content": new_delta_facts[0]["query"]}],
            max_tokens=32,
        )
        telemetry_after_chat = query_gpu_telemetry()

        new_hits = 0
        post_chat_ttfts: list[float] = []
        post_chat_cache_ns: list[int] = []
        for f in new_delta_facts:
            res = client.chat(conv_msgs + [{"role": "user", "content": f["query"]}], max_tokens=32)
            post_chat_ttfts.append(res.prompt_ms)
            post_chat_cache_ns.append(res.cache_n)
            if f["val"] in res.content:
                new_hits += 1

        ow_hits = 0
        ow_stale = 0
        ow_details: list[dict[str, Any]] = []
        for f, new_val in ow_specs:
            res = client.chat(conv_msgs + [{"role": "user", "content": f["query"]}], max_tokens=32)
            hit_new = new_val in res.content
            hit_old = f["val"] in res.content
            if hit_new and not hit_old:
                ow_hits += 1
            elif hit_old:
                ow_stale += 1
            ow_details.append(
                {
                    "name": f["name"],
                    "expected": new_val,
                    "old": f["val"],
                    "pred": res.content[:80],
                }
            )

        # 6. Slot Restore after SWA overwrite
        slot_restore_res: dict[str, Any] = {"supported": False}
        if slot_save_res.get("supported"):
            try:
                rst_data, rst_ms = client.restore_slot(slot_file_name, id_slot=0)
                post_rst = client.chat(
                    [
                        {"role": "system", "content": base_sys_prompt},
                        {"role": "user", "content": base_facts[54]["query"]},
                    ],
                    max_tokens=32,
                )
                slot_restore_res = {
                    "supported": True,
                    "restore_ms": rst_ms,
                    "response": rst_data,
                    "post_restore_cache_n": post_rst.cache_n,
                    "post_restore_prompt_ms": post_rst.prompt_ms,
                    "post_restore_hit": base_facts[54]["val"] in post_rst.content,
                    "post_restore_pred": post_rst.content[:80],
                }
            except Exception as e:
                slot_restore_res = {"supported": False, "error": str(e)}

        store.close()

    result = {
        "server_url": server_url,
        "health": health,
        "telemetry": {
            "start": telemetry_start,
            "after_base_prefill": telemetry_after_base,
            "after_20turn_live_chat": telemetry_after_chat,
        },
        "base_prefill": {
            "prompt_n": warmup.prompt_n,
            "cache_n": warmup.cache_n,
            "prompt_ms": warmup.prompt_ms,
            "wall_ms": warmup.wall_ms,
            "warmup_hit": base_facts[0]["val"] in warmup.content,
        },
        "slot_snapshot_save": slot_save_res,
        "base_recall_cached": {
            "hits": base_hits,
            "n": len(sample_idxs),
            "rate": round(base_hits / max(1, len(sample_idxs)), 4),
            "median_prompt_ms": round(statistics.median(base_ttfts), 2) if base_ttfts else 0.0,
            "min_cache_n": min(base_cache_ns) if base_cache_ns else 0,
            "sample_failures": base_fails,
        },
        "unrel_natural_same_person_wrong_attr": {
            "n": len(unrel_items),
            "abstain": unrel_abstain,
            "abstain_rate": round(unrel_abstain / max(1, len(unrel_items)), 4),
            "memory_leak": unrel_leak,
            "memory_leak_rate": round(unrel_leak / max(1, len(unrel_items)), 4),
            "external_halluc": unrel_ext,
            "non_abstain_samples": unrel_samples,
        },
        "casual_over_refusal": {
            "refused": casual_refused,
            "n": len(CASUAL_PROMPTS),
            "rate": round(casual_refused / len(CASUAL_PROMPTS), 4),
            "samples": casual_samples[:5],
        },
        "post_20turn_chat_swa_eviction": {
            "chat_append_prompt_n": chat_warm.prompt_n,
            "chat_append_cache_n": chat_warm.cache_n,
            "chat_append_prompt_ms": chat_warm.prompt_ms,
            "total_context_tokens_approx": chat_warm.prompt_n + chat_warm.cache_n,
            "new_delta_hits": new_hits,
            "new_delta_n": len(new_delta_facts),
            "overwrite_hits": ow_hits,
            "overwrite_stale": ow_stale,
            "overwrite_n": len(ow_specs),
            "overwrite_details": ow_details,
            "median_prompt_ms": round(statistics.median(post_chat_ttfts), 2) if post_chat_ttfts else 0.0,
            "min_cache_n": min(post_chat_cache_ns) if post_chat_cache_ns else 0,
        },
        "slot_snapshot_restore": slot_restore_res,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 3060 12GB llama-server MVP Smoke Test")
    parser.add_argument("--server-url", default="http://127.0.0.1:8080")
    parser.add_argument("--bench-path", required=True)
    parser.add_argument("--slot-dir", default="")
    parser.add_argument("--out-json", default="rtx3060_mvp_smoke_result.json")
    parser.add_argument("--n-base", type=int, default=100)
    args = parser.parse_args()

    res = run_smoke_test(
        server_url=args.server_url,
        bench_path=Path(args.bench_path),
        slot_dir=Path(args.slot_dir) if args.slot_dir else None,
        out_json=Path(args.out_json),
        n_base=args.n_base,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
