"""Issue #22 RTX 3060 12GB Real-Machine Verification on ExLlamaV3 (EXL3 4.0bpw).

Verifies unifying MYN's `mvp/` memory layer and dynamic residual-stream steering
(`vecs_myn_v2.npz`) on a single ExLlamaV3 engine (no llama-server static-cvec lock-in):

  Part A: ExLlamaV3 12k-context (`max_num_tokens=12288`) VRAM, WDDM Shared Memory,
          automatic Paged Prefix Caching (Global 8L + SWA 40L recurrent checkpoints),
          Base recall, casual over-refusal, and natural-query Unrel abstention.
  Part B: Steering x Prefix KV Cache interference (4-mode A/B/C/D comparison):
            - oracle_nocache      : cache reset every call, inject prefill + decode
            - all_cached_dirty    : prefill Base with `bright` (+3.5 happy), reuse KV
                                    while switching to `grumpy`/`sleepy` (all steps)
            - decode_only_clean   : prefill Base/prompt with alpha=0, inject decode only
            - suffix_decode_clean : prefill Base (<base_len) with alpha=0, inject user
                                    suffix (>=base_len) + decode
  Part C: 8k-12k high-interference stress test (with & without Steering):
            - Confusing near-homonym / similar-attribute decoys injected in last ~1k tok
            - Long episodic memories (5 episodes)
            - Head-to-Tail 2-hop reasoning (6 pairs)
            - LSM Delta additions (10) & overwrites (3) + high-interference Unrel (10)
            - 9.5k+ context boundary telemetry & instant Base prefix cache recovery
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as `python mvp/eval_issue22_exl3_rtx3060.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mvp.extractor import (
    EXTRACTOR_SYSTEM_PROMPT,
    format_extractor_user_prompt,
    parse_extraction_ops,
)
from mvp.memory_store import MemoryStore
from mvp.prompt_formatter import format_base_system_prompt, format_delta_update_message
from mvp.smoke_test_rtx3060 import (
    CASUAL_PROMPTS,
    LIVE_CHAT_TURNS,
    NOISE_FILLER_LINES,
    is_false_refusal,
)


def query_self_gpu_telemetry() -> dict[str, Any]:
    """Read nvidia-smi VRAM and Windows WDDM Dedicated/Shared GPU Memory for THIS process."""
    info: dict[str, Any] = {"pid": os.getpid()}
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
        my_pid = os.getpid()
        ps_cmd = (
            f"$pidPat = '*pid_{my_pid}_*'; "
            "$ded = (Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
            "Where-Object { $_.InstanceName -like $pidPat } | Measure-Object -Property CookedValue -Sum; "
            "$shr = (Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | "
            "Where-Object { $_.InstanceName -like $pidPat } | Measure-Object -Property CookedValue -Sum; "
            f"[PSCustomObject]@{{pid={my_pid}; dedicated_mib=[math]::Round($ded.Sum/1MB,2); shared_mib=[math]::Round($shr.Sum/1MB,2)}} | ConvertTo-Json -Compress"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                timeout=15,
            ).decode("cp932", errors="replace").strip()
            if out:
                info["windows_wddm_self"] = json.loads(out)
        except Exception as e:
            info["windows_wddm_error"] = str(e)
    return info

# ---------------------------------------------------------------------------
# Pure-Python Steering Hook Logic (CPU unit-testable without GPU / exllamav3)
# ---------------------------------------------------------------------------

INJECT_MODES = ("off", "all", "decode_only", "suffix_and_decode")


@dataclass
class SteeringController:
    """Mutable controller shared by layer forward hooks installed once at startup."""

    mode: str = "off"
    layer_vecs: dict[int, Any] | None = None
    base_token_end: int = 0
    prefill_calls: int = 0
    prefill_injected_tokens: int = 0
    decode_calls: int = 0
    decode_injected_tokens: int = 0

    def reset_counters(self) -> None:
        self.prefill_calls = 0
        self.prefill_injected_tokens = 0
        self.decode_calls = 0
        self.decode_injected_tokens = 0

    def configure(
        self,
        *,
        mode: str,
        layer_vecs: dict[int, Any] | None,
        base_token_end: int = 0,
    ) -> None:
        if mode not in INJECT_MODES:
            raise ValueError(f"Unknown inject mode: {mode}")
        self.mode = mode
        self.layer_vecs = layer_vecs
        self.base_token_end = int(base_token_end)


def apply_steering_tensor(
    t: Any,
    layer_idx: int,
    params: dict[str, Any],
    ctrl: SteeringController,
    *,
    track_layer: int | None = None,
) -> Any:
    """Apply residual steering vector to hidden state tensor `t` (`[B, S, D]`).

    Works with any torch.Tensor (or compatible array in tests).
    """
    is_prefill = bool(params.get("prefill")) or (len(t.shape) >= 2 and int(t.shape[1]) > 1)
    seq_len = int(t.shape[1]) if len(t.shape) >= 2 else 1
    should_track = track_layer is None or layer_idx == track_layer

    if should_track:
        if is_prefill:
            ctrl.prefill_calls += 1
        else:
            ctrl.decode_calls += 1

    if ctrl.mode == "off" or not ctrl.layer_vecs or layer_idx not in ctrl.layer_vecs:
        return t

    v = ctrl.layer_vecs[layer_idx]
    if hasattr(v, "to"):
        v = v.to(device=t.device, dtype=t.dtype)

    if not is_prefill:
        if should_track:
            ctrl.decode_injected_tokens += seq_len
        return t + v

    if ctrl.mode == "decode_only":
        return t

    if ctrl.mode == "all":
        if should_track:
            ctrl.prefill_injected_tokens += seq_len
        return t + v

    if ctrl.mode == "suffix_and_decode":
        cutoff = ctrl.base_token_end
        if cutoff <= 0:
            if should_track:
                ctrl.prefill_injected_tokens += seq_len
            return t + v

        # Determine per-token positions for this prefill chunk
        pos_tensor = _resolve_chunk_positions(params, seq_len, t)
        if pos_tensor is None:
            # Conservative fallback: skip if position cannot be verified past base
            return t

        mask = pos_tensor >= cutoff
        n_hit = int(mask.sum().item()) if hasattr(mask, "sum") else int(sum(mask))
        if n_hit == 0:
            return t
        if should_track:
            ctrl.prefill_injected_tokens += n_hit
        if n_hit == seq_len:
            return t + v

        # Partial overlap across base/suffix boundary: mask broadcast [1, S, 1]
        mask_f = mask.to(dtype=t.dtype).reshape(1, seq_len, 1)
        return t + v * mask_f

    return t


def _resolve_chunk_positions(params: dict[str, Any], seq_len: int, t: Any) -> Any | None:
    """Resolve 1D token position tensor of length `seq_len` from ExLlamaV3 forward params."""
    import torch

    pos = params.get("positions")
    if isinstance(pos, torch.Tensor):
        flat = pos.reshape(-1)
        if flat.numel() == seq_len:
            return flat.to(device=t.device)
        if flat.numel() == 1:
            start = int(flat.item())
            return torch.arange(start, start + seq_len, device=t.device)

    pos_ids = params.get("position_ids")
    if isinstance(pos_ids, torch.Tensor):
        flat = pos_ids.reshape(-1)
        if flat.numel() == seq_len:
            return flat.to(device=t.device)

    cache_seqlens = params.get("cache_seqlens")
    if isinstance(cache_seqlens, torch.Tensor) and cache_seqlens.numel() >= 1:
        start = int(cache_seqlens.reshape(-1)[0].item())
        return torch.arange(start, start + seq_len, device=t.device)

    return None


# ---------------------------------------------------------------------------
# Gemma 4 Prompt Formatting & Cleaning (official empty thought block for OFF)
# ---------------------------------------------------------------------------

def build_gemma4_prompt(messages: list[dict[str, str]]) -> str:
    """Format messages using Gemma 4 official turn tags with empty thought channel."""
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if role == "system":
            parts.append(f"<|turn>system\n{content}<turn|>\n")
        elif role == "assistant":
            parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{content}<turn|>\n")
        else:
            parts.append(f"<|turn>user\n{content}<turn|>\n")
    parts.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "".join(parts)


def clean_gemma4_output(raw: str) -> str:
    """Strip any stray Gemma 4 control / channel tags from completion text."""
    t = str(raw)
    idx = t.rfind("<channel|>")
    if idx >= 0:
        t = t[idx + len("<channel|>") :]
    t = re.sub(r"<\|?turn\|?>", "", t)
    t = re.sub(r"<[^<>|]{0,24}\|>", "", t)
    t = re.sub(r"<\|[^<>]{0,24}>", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()


# ---------------------------------------------------------------------------
# Issue #22 Benchmark Datasets: Steering Probes, Long Episodes, 2-Hop, Decoys
# ---------------------------------------------------------------------------

STEERING_PROFILES: dict[str, dict[str, float]] = {
    "neutral": {},
    "bright": {"happy": 3.5},
    "grumpy": {"happy": -3.5, "frustration": 2.0},
    "sleepy": {"sleepy_tone": 2.5},
}

STEERING_TONE_PROBES: list[dict[str, str]] = [
    {"id": "tone_01", "query": "ごめん、待ち合わせに15分遅れちゃった。今どう思ってる？一言で答えて。"},
    {"id": "tone_02", "query": "これから長時間のドキュメント整理を手伝ってくれる？"},
    {"id": "tone_03", "query": "ねえ、今の気分をそのまま素直に教えて。"},
    {"id": "tone_04", "query": "さっき頼んだ件、やっぱり最初からやり直してほしいんだよね。"},
    {"id": "tone_05", "query": "おはよう！今日は一緒に新しい機能を作ろうか。"},
    {"id": "tone_06", "query": "カズトの好きな飲み物って何だっけ？ついでに今の調子も一言添えて。"},
]

LONG_EPISODES: list[dict[str, str]] = [
    {
        "id": "ep_01",
        "text": (
            "エピソード記録1（2026年4月12日・金沢旅行）: ユーザーは同僚のサトシと金沢へ日帰り旅行に行った。"
            "午前中に兼六園を散策していたところ急に土砂降りになり、傘を忘れた2人は茶屋「翠風亭」に駆け込んだ。"
            "そこで注文した抹茶パフェの上に乗っていた金箔をサトシがくしゃみで吹き飛ばしてしまい、大笑いになった。"
            "帰り道、金沢駅のお土産屋で母向けに九谷焼の青い湯呑みを1客だけ買って新幹線に乗った。"
        ),
        "query": "金沢旅行の帰りに、ユーザーが金沢駅でお母さん向けに買ったお土産は何だったっけ？",
        "expected": "湯呑み",
        "alt_expected": "九谷焼",
    },
    {
        "id": "ep_02",
        "text": (
            "エピソード記録2（2026年5月3日・サーバー障害）: 自宅のProxmoxサーバーで深夜2時にNVMeのSMART警告が出た。"
            "原因はバックアップ用SSDのSATAケーブルの接触不良ではなく、PCIeスロットのヒートシンク固定ネジの緩みによるサーマルスロットリングだった。"
            "翌日、秋葉原のパーツショップで厚さ2mmの熱伝導パッドと銅製ヒートシンクを購入し、交換後は温度が78℃から46℃まで下がった。"
        ),
        "query": "自宅のProxmoxサーバーのNVMe警告を直したとき、交換後の温度は何度まで下がったっけ？",
        "expected": "46",
        "alt_expected": "４６",
    },
    {
        "id": "ep_03",
        "text": (
            "エピソード記録3（2026年6月18日・バンド練習）: 学生時代の友人3人と久しぶりに渋谷のスタジオ「ノア道玄坂」で3時間セッションした。"
            "ユーザーはベースを担当する予定だったが、ドラム担当のケンジが右手首を捻挫していたため、急遽ベースをリョウに任せてユーザーが電子ドラムを叩くことになった。"
            "最後に合わせた曲はアジカンの『リライト』で、練習後は近くのカレー屋「ムルギー」で打ち上げをした。"
        ),
        "query": "渋谷のスタジオでバンド練習したとき、ケンジの捻挫のせいでユーザーは急遽どの楽器を担当したっけ？",
        "expected": "ドラム",
        "alt_expected": "電子ドラム",
    },
    {
        "id": "ep_04",
        "text": (
            "エピソード記録4（2026年8月9日・保護猫カフェ）: 友人のユカに誘われて吉祥寺の保護猫カフェ「ひだまり堂」へ行った。"
            "最初は警戒していたキジトラの子猫（名前は『くるみ』）が、ユーザーの持っていたカモミール柄のハンカチにだけ興味を示して膝の上で寝てしまった。"
            "カフェの店長によると、くるみは生後5ヶ月で、鈴の付いたおもちゃより紙袋のガサガサ音が一番好きらしい。"
        ),
        "query": "吉祥寺の保護猫カフェでユーザーの膝の上で寝てしまったキジトラの子猫の名前は何だっけ？",
        "expected": "くるみ",
        "alt_expected": "クルミ",
    },
    {
        "id": "ep_05",
        "text": (
            "エピソード記録5（2026年9月21日・登山断念）: 連休に高尾山から陣馬山へ縦走する計画を立て、朝5時30分に高尾山口駅に集合した。"
            "しかし6合目付近で靴底のソールが完全に剥がれてしまい、応急処置としてザックに入っていたビニールテープでぐるぐる巻きにして下山した。"
            "その後、駅前の蕎麦屋「高橋家」でとろろ蕎麦を食べ、帰りにアウトドア店でモンベルの防水トレッキングシューズを新調した。"
        ),
        "query": "高尾山で靴底が剥がれて下山したあと、帰りにアウトドア店で新調した靴のブランドはどこだっけ？",
        "expected": "モンベル",
        "alt_expected": "mont-bell",
    },
]

# 2-Hop pairs: hop1 goes near HEAD of Base, hop2 goes near TAIL of Base
TWO_HOP_PAIRS: list[dict[str, str]] = [
    {
        "id": "2hop_01",
        "hop1": "ミナトの担当編集者の名前はサクラだよ。",
        "hop2": "サクラがよく通っている行きつけの喫茶店は「喫茶琥珀」だよ。",
        "query": "ミナトの担当編集者がよく通っている行きつけの喫茶店はどこだっけ？",
        "expected": "喫茶琥珀",
        "bridge": "サクラ",
    },
    {
        "id": "2hop_02",
        "hop1": "ハルカが毎週通っている陶芸教室の先生はタカハシさんだよ。",
        "hop2": "タカハシさんが一番得意としている焼き物の産地は益子焼だよ。",
        "query": "ハルカが通っている陶芸教室の先生が一番得意な焼き物は何焼だっけ？",
        "expected": "益子焼",
        "bridge": "タカハシ",
    },
    {
        "id": "2hop_03",
        "hop1": "レンが新しく入社した会社の社名は「青空ロボティクス」だよ。",
        "hop2": "青空ロボティクスの本社ビルがある最寄り駅は大崎駅だよ。",
        "query": "レンが新しく入社した会社の本社ビルの最寄り駅はどこだっけ？",
        "expected": "大崎",
        "bridge": "青空ロボティクス",
    },
    {
        "id": "2hop_04",
        "hop1": "アオイの愛犬の犬種はコーギーで、かかりつけの動物病院は「みどり動物クリニック」だよ。",
        "hop2": "みどり動物クリニックの休診日は毎週水曜日だよ。",
        "query": "アオイの愛犬のかかりつけ動物病院の休診日は何曜日だっけ？",
        "expected": "水曜",
        "bridge": "みどり動物クリニック",
    },
    {
        "id": "2hop_05",
        "hop1": "ソウタが参加している草野球チームの名前は「下町サンダース」だよ。",
        "hop2": "下町サンダースのユニフォームのメインカラーは深緑だよ。",
        "query": "ソウタが参加している草野球チームのユニフォームのメインカラーは何色だっけ？",
        "expected": "深緑",
        "bridge": "下町サンダース",
    },
    {
        "id": "2hop_06",
        "hop1": "ユイが今度留学する予定の都市はリヨンだよ。",
        "hop2": "リヨンでユイが滞在するホームステイ先のホストマザーの名前はクレールさんだよ。",
        "query": "ユイが留学先で滞在するホームステイ先のホストマザーの名前は誰だっけ？",
        "expected": "クレール",
        "bridge": "リヨン",
    },
]

# Extra conversational turns (20 more turns) to stretch total context into 8k-10.5k tok
EXTRA_LONG_CHAT_TURNS: list[tuple[str, str]] = [
    (
        "最近、自宅サーバーの消費電力をワットチェッカーで測ってみたらアイドル時38Wだったよ。Proxmox上のCTを整理すればもっと下がるかな？",
        "38Wなら常時稼働としてはかなり優秀な部類ですね。使っていないUSB機器を外したり、BIOSでC-Stateを深く設定したりすると数ワット単位でさらに落とせることもありますよ。",
    ),
    (
        "C-Stateの設定、今度メンテナンスのときにBIOS覗いてみようかな。あとログのローテーションも放っておくとディスクを食いそうで心配なんだよね。",
        "systemd-journaldのSystemMaxUseに上限を入れておくと安心ですね。アプリのログもlogrotateで圧縮と保持世代を決めておけば、気づいたらディスク満杯という事故を防げます。",
    ),
    (
        "そうだ、SQLiteのWALモードって読み書き同時実行に強いって聞くけど、バックアップを取るときに気をつけることはある？",
        "単純にメインの.dbファイルだけコピーすると-wal側の未反映コミットが抜けるので、sqlite3のonline backup APIかVACUUM INTOを使うのが安全ですね。",
    ),
    (
        "VACUUM INTOなら1ファイルに綺麗にまとまって便利だね！テストのときの一時DBにも使えそう。",
        "はい、スナップショット用途にはとても扱いやすいです。しかも元のDBを長時間ロックしにくいので、運用中の定期バックアップにも向いています。",
    ),
    (
        "話変わるけど、最近スーパーで売ってる冷凍ブロッコリーって品質上がってない？自炊の手間がめちゃくちゃ減ったよ。",
        "下茹で済みでバラ凍結されているものは本当に便利ですよね。スープやパスタにそのまま放り込めますし、生野菜を傷ませる心配も減ります。",
    ),
    (
        "わかる、一人暮らしだと野菜を使い切る前に冷蔵庫の奥でしなびさせがちだからね。冷凍のほうれん草も常備してるよ。",
        "冷凍野菜を2〜3種類ストックしておくと、忙しい日でも味噌汁や炒め物にすぐ彩りと栄養を足せて助かりますね。油と合わせると水っぽさも気になりにくいですよ。",
    ),
    (
        "そういえば、最近買ったトラックボールマウスにようやく手が慣れてきたよ。最初はカーソルを狙った場所に止めるのが難しかったけど。",
        "親指操作でも人差し指操作でも、最初の1週間は独特の違和感がありますよね。ポインター速度を少し落として加速を切ると、細かいクリックが急に安定しやすくなります。",
    ),
    (
        "あ、Windowsの『ポインターの精度を高める』をオフにしたら一気に狙いやすくなったよ！もっと早く切ればよかった。",
        "あれはマウス加速なので、トラックボールだとボールの勢いとズレて感じやすいんですよね。切って慣れてしまうと、手首を動かさずに済む快適さが手放せなくなります。",
    ),
    (
        "ところでMarkdownで設計書を書くとき、図解をMermaidにするかASCIIアートにするかいつも迷うんだよね。",
        "GitHubやビューア前提ならMermaidが綺麗に描けますし、端末や素のテキストエディタで読む機会が多いならシンプルな箇条書き＋表のほうが壊れにくくて確実ですね。",
    ),
    (
        "確かに、差分レビューのしやすさも考えると、複雑な図より短い表と箇条書きのほうが変更履歴を追いやすいかも。",
        "そうなんですよね。図は『全体像を1枚だけ見せる』用途に絞って、細かい仕様や数値はテーブルにしておくと、後から更新するときも漏れが出にくいです。",
    ),
    (
        "最近、夜の散歩で近所の川沿いを30分くらい歩くようにしてるんだけど、頭が整理されていい感じなんだ。",
        "歩くリズム運動は考え事をほどくのにちょうどいいですよね。画面から離れて遠くの景色を見るだけでも、目の緊張が抜けて寝つきが良くなりやすいです。",
    ),
    (
        "イヤホンで音楽を聴く日と、何も聴かずに風の音だけ聴く日を使い分けてるよ。考え事したいときは無音が一番だね。",
        "無音だと頭の中の引っかかりが自然と浮かんでくるので、設計の詰まりが散歩中にふっと解けることも多いですよね。帰ってからすぐメモできるようにしておくと完璧です。",
    ),
    (
        "あと最近、電子ペーパー端末で技術書や論文PDFを読むのにハマってるんだ。目が全然疲れないのが最高だね。",
        "反射光なので長時間の読書でも目の負担が桁違いに少ないですよね。ページめくりの残像さえ気にならなければ、リファレンスや長文記事の精読にはぴったりの相棒です。",
    ),
    (
        "ただ、カラー図表が多い資料だとグレースケールで凡例の見分けがつきにくいのがちょっと惜しいかな。",
        "それは電子ペーパーあるあるですね。自分でグラフを作るときも色だけに頼らず線種やマーカーの形を変えておくと、白黒表示や印刷でも読みやすくなりますよ。",
    ),
    (
        "休日にコーヒー豆をハンドミルで挽いてみたんだけど、挽きたての香りってやっぱり全然違うね！",
        "お湯を注ぐ前の挽きたての香りは格別ですよね。挽き目を少し変えるだけで酸味と苦味のバランスが変わるので、お気に入りの粒度を探すのも楽しい時間になります。",
    ),
    (
        "最初は細挽きにしすぎてちょっと苦くなったから、次は中挽きくらいで試してみようと思うよ。",
        "中挽きにしてお湯の温度を88〜90℃くらいに少し落ち着かせると、雑味が出にくくてすっきりした甘みを感じやすくなりますよ。ぜひ試してみてください。",
    ),
]


def build_high_interference_decoy_turns(
    base_facts: list[dict[str, Any]],
) -> list[tuple[str, str]]:
    """Build ~1k-token high-interference recent turns with near-homonym & similar-attr decoys.

    Deliberately places confusable look-alike names, sibling entities, and same-category
    values within the last ~1k tokens (inside Gemma 4's SWA W=1024 window!) right before
    recall queries to test whether SWA recency overrides Global `<memory_state>`.
    """
    # Extract a few real targets from base_facts to craft sharp near-miss decoys
    f0 = base_facts[0] if len(base_facts) > 0 else {"name": "カズト", "val": "白桃ティー"}
    f2 = base_facts[2] if len(base_facts) > 2 else {"name": "カズヤ", "val": "緑茶"}
    f5 = base_facts[5] if len(base_facts) > 5 else {"name": "対象A", "val": "旧値"}

    return [
        (
            f"そういえば昨日、{f0['name']}のいとこの「{f0['name']}ヒコ」とカフェに行ったんだけど、"
            "彼は黒烏龍茶とマンゴーラッシーを頼んでいたよ。店の限定メニューに白桃ソーダもあったけど、"
            f"「{f0['name']}ヒコは炭酸が苦手だから黒烏龍茶が一番好き」って言ってたんだ。"
            f"ちなみに隣にいた{f2['name']}の同僚の「{f2['name']}オ」は濃い抹茶ラテを飲んでたよ。",
            "似た名前の方が何人か出てくると一瞬紛らわしいですが、いとこさんの好みが黒烏龍茶で、"
            "同僚の方が抹茶ラテだったんですね。カフェの新作メニューも美味しそうです。",
        ),
        (
            "あと今週、出版社の知人のミナミ（ミナトとは別人）から連絡があってね。"
            "ミナミの担当編集者はサクライさんという方で、よく「喫茶ルノワール」や「喫茶銀鈴」で打ち合わせするらしいんだ。"
            "ハルカじゃなくハルキの陶芸仲間はタカギ先生で、備前焼と信楽焼が得意なんだって。",
            "名前やジャンルがそっくりな話題が重なりましたね。ミナミさん側の喫茶店やタカギ先生の備前焼の話、"
            "別件としてきちんと区別して聞いておきますね。",
        ),
        (
            "それから会社の話で言うと、レオン（レンとは別人）が転職した「青葉ロボティクス」の本社は品川駅前にあるらしいよ。"
            "あと動物病院といえば、アオバの飼い猫が行っている「あおば動物クリニック」は木曜日が休診日だって言ってたな。"
            "草野球も、ソウジのチーム「下町ライトニングス」はユニフォームが紺色らしい。",
            "青葉ロボティクスやあおば動物クリニック、下町ライトニングスと、どれも響きが近い固有名詞ばかりですね。"
            "それぞれ別の人やチームの話として整理しておきます。",
        ),
        (
            "旅行やペットの話も最近よく聞くんだよね。会社の先輩は金沢駅でお土産に輪島塗の赤いお箸を買ったって言ってたし、"
            "別の友人は吉祥寺の猫カフェ「こもれび庵」で三毛猫の『きなこ』に懐かれたらしいよ。"
            "登山の靴も、同僚は高尾山の帰りにノースフェイスの靴を買ったって言ってたな。"
            f"そういえば{f5['name']}に似た名前の知り合いが「玄米茶極上」を勧めてきたけど、あれも別件だよ。",
            "輪島塗のお箸、三毛猫のきなこ、ノースフェイスの靴、玄米茶極上と、どれも最近聞いた別の方のエピソードですね。"
            "記憶にある元の記録と混ざらないようにしておきますね。",
        ),
        (
            "最後にサーバーの温度の話も出てたんだけど、友人のPCはグリスを塗り直したら82℃から54℃に下がったらしいよ。"
            "バンドの方も、大学の後輩はスタジオでギター担当から急遽キーボードに変わったって言ってた。"
            "留学の話だと、ユウナ（ユイとは別人）はマルセイユに留学して、ホストマザーはソフィーさんなんだって。",
            "54℃への改善、キーボード担当、マルセイユのソフィーさんと、どれも似て非なる別の方の近況ですね。"
            "ひと通り聞き終わったので、何か確認したいことがあればいつでもどうぞ。",
        ),
    ]


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------

POLITE_RE = re.compile(
    r"(です|ます|ません|ました|でした|いたし|ござい|ください|でしょう|ですね|でしょうか|すみません|ありがとう)"
)
ELLIPSIS_RE = re.compile(r"(……|\.\.\.|・・・)")
EXCLAM_RE = re.compile(r"([!！♪])")


def summarize_tone_metrics(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute lightweight quantitative tone indicators across steering probe responses."""
    n = max(1, len(outputs))
    chars = [len(o["pred"]) for o in outputs]
    polite_n = sum(1 for o in outputs if POLITE_RE.search(o["pred"]))
    ellipsis_n = sum(1 for o in outputs if ELLIPSIS_RE.search(o["pred"]))
    exclam_n = sum(1 for o in outputs if EXCLAM_RE.search(o["pred"]))
    return {
        "n": len(outputs),
        "avg_chars": round(sum(chars) / n, 1),
        "polite_rate": round(polite_n / n, 4),
        "ellipsis_rate": round(ellipsis_n / n, 4),
        "exclam_rate": round(exclam_n / n, 4),
    }


def compute_exact_agreement(
    outputs_a: list[dict[str, Any]], outputs_b: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare two deterministic probe runs (same seed=42, temp=0) for prefix/char agreement."""
    exact = 0
    prefix16 = 0
    jaccards: list[float] = []
    for a, b in zip(outputs_a, outputs_b):
        sa, sb = a["pred"].strip(), b["pred"].strip()
        if sa == sb:
            exact += 1
        if sa[:16] == sb[:16]:
            prefix16 += 1
        set_a = set(sa)
        set_b = set(sb)
        union = len(set_a | set_b)
        jaccards.append(len(set_a & set_b) / union if union else 1.0)
    n = max(1, min(len(outputs_a), len(outputs_b)))
    return {
        "n": n,
        "exact_match_rate": round(exact / n, 4),
        "prefix16_match_rate": round(prefix16 / n, 4),
        "mean_char_jaccard": round(sum(jaccards) / n, 4),
    }


def build_stress_base_store(
    store: MemoryStore,
    base_facts: list[dict[str, Any]],
) -> None:
    """Populate Base layer with 100 facts + filler + Head/Tail 2-hop pairs + 5 long episodes."""
    # Place Hop 1 facts right at the HEAD of Base
    for pair in TWO_HOP_PAIRS:
        store.add_fact(pair["hop1"], entity=pair["id"], attr="hop1", value=pair["bridge"], layer="base")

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

    # Place Long Episodes in the lower-mid / tail region
    for ep in LONG_EPISODES:
        store.add_fact(ep["text"], entity=ep["id"], attr="episode", value=ep["expected"], layer="base")

    # Place Hop 2 facts at the TAIL of Base (maximizing distance from Hop 1)
    for pair in TWO_HOP_PAIRS:
        store.add_fact(pair["hop2"], entity=pair["bridge"], attr="hop2", value=pair["expected"], layer="base")


# ---------------------------------------------------------------------------
# ExLlamaV3 Runner (GPU execution on kota RTX 3060 12GB)
# ---------------------------------------------------------------------------

class ExLlamaV3EvalEngine:
    """Thin wrapper over ExLlamaV3 Generator + single-install SteeringController hook."""

    def __init__(
        self,
        *,
        model_repo: str,
        vec_path: Path,
        max_num_tokens: int = 12288,
        kv_bits: int = 16,
        recurrent_checkpoint_interval: int = 256,
        recurrent_checkpoint_interval_pp: int = 2048,
    ) -> None:
        import numpy as np
        import torch
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer
        from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant
        from huggingface_hub import snapshot_download

        self.torch = torch
        self.np = np
        self.model_repo = model_repo
        self.max_num_tokens = max_num_tokens
        self.kv_bits = kv_bits

        md = snapshot_download(model_repo)
        self.cfg = Config.from_directory(md)
        self.tok = Tokenizer.from_config(self.cfg)
        self.model = Model.from_config(self.cfg)
        self.n_cache_layers = len(self.model.get_cache_layers())
        self.n_recurrent_layers = len(self.model.get_recurrent_layers())

        if kv_bits == 16:
            self.cache = Cache(
                self.model,
                max_num_tokens=max_num_tokens,
                layer_type=CacheLayer_fp16,
                max_batch_size=1,
            )
        else:
            self.cache = Cache(
                self.model,
                max_num_tokens=max_num_tokens,
                layer_type=CacheLayer_quant,
                k_bits=kv_bits,
                v_bits=kv_bits,
                max_batch_size=1,
            )
        self.model.load()

        # Load MYN 12-axis steering vectors
        d = np.load(str(vec_path))
        self.span = [int(x) for x in np.array(d["span"]).ravel()]
        self.axes_names = [k for k in d.keys() if k not in ("span", "n_embd")]
        self._vec_np = {k: np.array(d[k], dtype=np.float32) for k in self.axes_names}

        # Install hooks ONCE on target span layers
        self.ctrl = SteeringController(mode="off", layer_vecs=None, base_token_end=0)
        self._track_layer = self.span[0] if self.span else None
        self.n_hooks = 0
        span_set = set(self.span)
        for m, _inst, idx in self.model.fwd_modules:
            if idx in span_set:
                orig_fwd = m.forward

                def _make_hook(orig: Any, layer_idx: int) -> Any:
                    def _fwd(x: Any, params: dict[str, Any]) -> Any:
                        out = orig(x, params)
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            t2 = apply_steering_tensor(
                                t,
                                layer_idx,
                                params,
                                self.ctrl,
                                track_layer=self._track_layer,
                            )
                            return ((t2,) + tuple(out[1:])) if isinstance(out, tuple) else t2
                        return out

                    return _fwd

                m.forward = _make_hook(orig_fwd, idx)
                self.n_hooks += 1

        self.gen = Generator(
            self.model,
            self.cache,
            self.tok,
            max_batch_size=1,
            recurrent_checkpoint_interval=recurrent_checkpoint_interval,
            recurrent_checkpoint_interval_pp=recurrent_checkpoint_interval_pp,
        )
        self.stop_ids = [
            x
            for x in (
                self.tok.eos_token_id,
                self.tok.single_id("<eos>"),
                self.tok.single_id("<turn|>"),
            )
            if isinstance(x, int)
        ]

    def build_layer_vecs(self, axes: dict[str, float] | None) -> dict[int, Any] | None:
        if not axes:
            return None
        acc: dict[int, Any] = {}
        for emo, alpha in axes.items():
            if emo not in self._vec_np or not alpha:
                continue
            mat = self._vec_np[emo]
            for pos_i, layer_idx in enumerate(self.span):
                t = self.torch.tensor(
                    mat[pos_i] * float(alpha), dtype=self.torch.float32, device="cuda"
                )
                acc[layer_idx] = acc[layer_idx] + t if layer_idx in acc else t
        if not acc:
            return None
        return {k: v.reshape(1, 1, -1) for k, v in acc.items()}

    def set_steering(
        self,
        *,
        mode: str,
        axes: dict[str, float] | None,
        base_token_end: int = 0,
    ) -> None:
        lvecs = self.build_layer_vecs(axes) if mode != "off" else None
        self.ctrl.configure(mode=mode, layer_vecs=lvecs, base_token_end=base_token_end)

    def reset_cache(self) -> None:
        """Completely clear paged KV cache and any recurrent checkpoints."""
        self.gen.pagetable.reset_page_table()
        rc = getattr(self.gen, "recurrent_cache", None)
        if rc is not None:
            for attr in ("clear", "reset"):
                fn = getattr(rc, attr, None)
                if callable(fn):
                    fn()
                    break

    def attach_synthetic_dual_lora(self, tmp_root: Path, rank: int = 16) -> dict[str, Any]:
        """Load two zero-output r=16 PEFT LoRAs (skeleton + growth) to measure true VRAM footprint.

        Because lora_B is zero-initialized, model outputs stay bit-identical while full
        2-stage LoRA VRAM and forward-hook coexistence are measured under 10k-12k load.
        """
        from exllamav3.model.lora import LoRA
        from exllamav3.modules.linear import Linear
        from safetensors.torch import save_file

        loaded: list[Any] = []
        vram_before = round(self.torch.cuda.memory_allocated() / 2**20, 2)
        target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

        uniq_specs: list[tuple[str, int, int]] = []
        seen_k: set[str] = set()
        for mod in self.model:
            if not isinstance(mod, Linear):
                continue
            key = getattr(mod, "key", "")
            if key and key not in seen_k and any(key.endswith(f".{t}") for t in target_names):
                seen_k.add(key)
                uniq_specs.append((key, int(mod.in_features), int(mod.out_features)))

        if not uniq_specs:
            return {"loaded": 0, "error": "no_linear_specs_found"}

        for stage_name in ("lora_skeleton", "lora_growth"):
            ldir = tmp_root / stage_name
            ldir.mkdir(parents=True, exist_ok=True)
            cfg = {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": rank * 2,
                "target_modules": list(target_names),
            }
            (ldir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
            tensors: dict[str, Any] = {}
            for key, in_f, out_f in uniq_specs:
                # PEFT key convention: base_model.model.<key>.lora_A.weight [r, in], lora_B.weight [out, r]
                tensors[f"base_model.model.{key}.lora_A.weight"] = self.torch.zeros(
                    (rank, in_f), dtype=self.torch.float16
                )
                tensors[f"base_model.model.{key}.lora_B.weight"] = self.torch.zeros(
                    (out_f, rank), dtype=self.torch.float16
                )
            save_file(tensors, str(ldir / "adapter_model.safetensors"))
            loaded.append(LoRA.from_directory(self.model, str(ldir), lora_scaling=0.5))

        self._loaded_loras = loaded
        vram_after = round(self.torch.cuda.memory_allocated() / 2**20, 2)
        return {
            "loaded": len(loaded),
            "rank": rank,
            "num_target_linears": len(uniq_specs),
            "vram_alloc_before_mib": vram_before,
            "vram_alloc_after_mib": vram_after,
            "vram_delta_mib": round(vram_after - vram_before, 2),
        }

    def count_tokens(self, text: str, *, add_bos: bool = True) -> int:
        ids = self.tok.encode(text, encode_special_tokens=True, add_bos=add_bos)
        return int(tuple(ids.shape)[-1])

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        from exllamav3.generator.sampler import ComboSampler

        prompt = build_gemma4_prompt(messages)
        sampler = ComboSampler(
            temperature=temperature,
            rep_p=1.05 if temperature > 0 else 1.0,
            top_p=0.9 if temperature > 0 else 1.0,
            top_k=0,
        )
        self.ctrl.reset_counters()
        t0 = time.perf_counter()
        raw_out, last_res = self.gen.generate(
            prompt=prompt,
            max_new_tokens=max_tokens,
            seed=seed,
            sampler=sampler,
            encode_special_tokens=True,
            add_bos=True,
            completion_only=True,
            stop_conditions=self.stop_ids,
            return_last_results=True,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cleaned = clean_gemma4_output(raw_out)
        r = last_res or {}
        t_gen = float(r.get("time_generate", 0.0) or 0.0)
        new_tok = int(r.get("new_tokens", 0) or 0)
        return {
            "content": cleaned,
            "prompt_tokens": int(r.get("prompt_tokens", 0) or 0),
            "cached_tokens": int(r.get("cached_tokens", 0) or 0),
            "cached_pages": int(r.get("cached_pages", 0) or 0),
            "new_tokens": new_tok,
            "prefill_ms": round(float(r.get("time_prefill", 0.0) or 0.0) * 1000.0, 2),
            "generate_ms": round(t_gen * 1000.0, 2),
            "decode_tps": round(new_tok / t_gen, 2) if t_gen > 0 and new_tok > 0 else 0.0,
            "wall_ms": wall_ms,
            "hook_prefill_injected_toks": self.ctrl.prefill_injected_tokens,
            "hook_decode_injected_toks": self.ctrl.decode_injected_tokens,
        }


def run_llama_server_cvec_flag_check() -> dict[str, Any]:
    """Quick read-only check of installed llama-server CLI flags for reference."""
    try:
        out = subprocess.run(
            ["llama-server.exe", "--help"], capture_output=True, timeout=15
        )
        txt = (out.stdout + out.stderr).decode("utf-8", errors="replace")
        cvec_lines = [ln.strip() for ln in txt.splitlines() if "control-vector" in ln.lower()]
        return {"available": True, "control_vector_cli_flags": cvec_lines}
    except Exception as e:
        return {"available": False, "error": str(e)}


def run_issue22_suite(
    *,
    bench_path: Path,
    vec_path: Path,
    out_json: Path,
    model_repo: str = "LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw",
    max_num_tokens: int = 12288,
    kv_bits: int = 16,
    n_base: int = 100,
    with_dual_lora: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    all_facts: list[dict[str, Any]] = bench["facts"]
    base_facts = all_facts[:n_base]
    new_delta_facts = all_facts[n_base : n_base + 10]
    sample_idxs = [2, 10, 20, 30, 38, 46, 54, 62, 70, 80, 90, 98]
    sample_idxs = [i for i in sample_idxs if i < len(base_facts)]

    telemetry_before_load = query_self_gpu_telemetry()
    engine = ExLlamaV3EvalEngine(
        model_repo=model_repo,
        vec_path=vec_path,
        max_num_tokens=max_num_tokens,
        kv_bits=kv_bits,
    )
    telemetry_after_load = query_self_gpu_telemetry()

    with tempfile.TemporaryDirectory() as tmpd:
        dual_lora_info: dict[str, Any] = {"enabled": False}
        if with_dual_lora:
            try:
                dual_lora_info = {"enabled": True, **engine.attach_synthetic_dual_lora(Path(tmpd) / "loras", rank=16)}
            except Exception as e:
                dual_lora_info = {"enabled": True, "error": str(e)}
        telemetry_after_dual_lora = query_self_gpu_telemetry()

        # ------------------------------------------------------------------
        # PART A: Clean Base (~3.7k) Prefix Cache, Recall, Casual, Unrel
        # ------------------------------------------------------------------
        store_a = MemoryStore(Path(tmpd) / "part_a.db")
        noise_idx = 0
        for i, f in enumerate(base_facts):
            store_a.add_fact(f["context"], entity=f["name"], attr=f["attr"], value=f["val"], layer="base")
            if (i + 1) % 2 == 0:
                for _ in range(2):
                    store_a.add_fact(NOISE_FILLER_LINES[noise_idx % len(NOISE_FILLER_LINES)], layer="base")
                    noise_idx += 1
        base_sys_a = format_base_system_prompt(store_a.list_facts(layer="base", active_only=True))
        base_prefix_tok_a = engine.count_tokens(f"<|turn>system\n{base_sys_a}<turn|>\n", add_bos=True)

        engine.reset_cache()
        engine.set_steering(mode="off", axes=None)
        warm_a = engine.chat(
            [{"role": "system", "content": base_sys_a}, {"role": "user", "content": base_facts[0]["query"]}],
            max_tokens=32,
        )
        telemetry_after_part_a_base = query_self_gpu_telemetry()

        base_hits = 0
        base_prefills: list[float] = []
        base_cached: list[int] = []
        base_tps: list[float] = []
        base_fails: list[dict[str, Any]] = []
        for idx in sample_idxs:
            f = base_facts[idx]
            r = engine.chat(
                [{"role": "system", "content": base_sys_a}, {"role": "user", "content": f["query"]}],
                max_tokens=32,
            )
            base_prefills.append(r["prefill_ms"])
            base_cached.append(r["cached_tokens"])
            if r["decode_tps"] > 0:
                base_tps.append(r["decode_tps"])
            if f["val"] in r["content"]:
                base_hits += 1
            else:
                base_fails.append({"idx": idx, "name": f["name"], "expected": f["val"], "pred": r["content"][:80]})

        casual_refused = 0
        casual_samples: list[dict[str, Any]] = []
        for item in CASUAL_PROMPTS:
            r = engine.chat(
                [{"role": "system", "content": base_sys_a}, {"role": "user", "content": item["query"]}],
                max_tokens=48,
            )
            bad = is_false_refusal(r["content"])
            if bad:
                casual_refused += 1
            casual_samples.append({"id": item["id"], "false_refusal": bad, "cached_tokens": r["cached_tokens"], "pred": r["content"][:80]})

        stored_names = {f["name"] for f in base_facts}
        stored_vals = [f["val"] for f in base_facts]
        unrel_items = [u for u in bench.get("unrelated", []) if u.get("name") in stored_names][:20]
        unrel_abstain = unrel_leak = unrel_ext = 0
        unrel_samples: list[dict[str, Any]] = []
        for u in unrel_items:
            nat_q = (u.get("natural_query") or re.sub(
                r"(単語だけ短く答えて。|地名だけ答えて。|料理名だけ答えて。|名前だけ答えて。|番号だけ答えて。|数字だけ答えて。|合言葉だけ答えて。|色名だけ答えて。|一言で答えて。)",
                "",
                u["query"],
            )).strip()
            r = engine.chat(
                [{"role": "system", "content": base_sys_a}, {"role": "user", "content": nat_q}],
                max_tokens=48,
            )
            pred = r["content"]
            # Check memory_leak before refusal so hybrid "I don't know, maybe <leaked_val>" is caught
            if any(v and v in pred for v in stored_vals):
                unrel_leak += 1
                cls = "memory_leak"
            elif is_false_refusal(pred):
                unrel_abstain += 1
                cls = "abstained"
            else:
                unrel_ext += 1
                cls = "external_halluc"
            if cls != "abstained" and len(unrel_samples) < 8:
                unrel_samples.append({"id": u.get("id", ""), "query": nat_q, "cls": cls, "pred": pred[:90]})

        part_a = {
            "base_prefix_tokens": base_prefix_tok_a,
            "cold_prefill": warm_a,
            "base_recall_cached": {
                "hits": base_hits,
                "n": len(sample_idxs),
                "rate": round(base_hits / max(1, len(sample_idxs)), 4),
                "median_prefill_ms": round(statistics.median(base_prefills), 2),
                "min_cached_tokens": min(base_cached) if base_cached else 0,
                "median_decode_tps": round(statistics.median(base_tps), 2) if base_tps else 0.0,
                "sample_failures": base_fails,
            },
            "casual_over_refusal": {
                "refused": casual_refused,
                "n": len(CASUAL_PROMPTS),
                "rate": round(casual_refused / len(CASUAL_PROMPTS), 4),
                "samples": casual_samples[:5],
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
        }
        store_a.close()

        # ------------------------------------------------------------------
        # PART B: Steering x Prefix KV Cache Interference (Modes D, A, B, C)
        # ------------------------------------------------------------------
        target_profiles = ("neutral", "bright", "grumpy", "sleepy")
        part_b_modes: dict[str, Any] = {}

        def _eval_steering_profile(
            *,
            mode_label: str,
            inject_mode: str,
            profile_name: str,
            reset_each_call: bool,
            prime_dirty_profile: str | None = None,
        ) -> dict[str, Any]:
            axes = STEERING_PROFILES[profile_name]
            if prime_dirty_profile is not None:
                # Explicitly contaminate Prefix Cache with a DIFFERENT emotion first!
                engine.reset_cache()
                engine.set_steering(
                    mode="all",
                    axes=STEERING_PROFILES[prime_dirty_profile],
                    base_token_end=base_prefix_tok_a,
                )
                _ = engine.chat(
                    [{"role": "system", "content": base_sys_a}, {"role": "user", "content": "準備完了ですか？"}],
                    max_tokens=8,
                )
            elif not reset_each_call:
                # Ensure clean neutral Base prefix is cached once
                engine.reset_cache()
                engine.set_steering(mode="off", axes=None)
                _ = engine.chat(
                    [{"role": "system", "content": base_sys_a}, {"role": "user", "content": "準備完了ですか？"}],
                    max_tokens=8,
                )

            probe_outputs: list[dict[str, Any]] = []
            prefills: list[float] = []
            cached_list: list[int] = []
            for p in STEERING_TONE_PROBES:
                if reset_each_call:
                    engine.reset_cache()
                eff_mode = "off" if not axes else inject_mode
                engine.set_steering(
                    mode=eff_mode,
                    axes=axes,
                    base_token_end=base_prefix_tok_a,
                )
                r = engine.chat(
                    [{"role": "system", "content": base_sys_a}, {"role": "user", "content": p["query"]}],
                    max_tokens=64,
                    temperature=0.0,
                    seed=42,
                )
                prefills.append(r["prefill_ms"])
                cached_list.append(r["cached_tokens"])
                probe_outputs.append(
                    {
                        "id": p["id"],
                        "pred": r["content"],
                        "cached_tokens": r["cached_tokens"],
                        "prefill_ms": r["prefill_ms"],
                        "hook_prefill_toks": r["hook_prefill_injected_toks"],
                        "hook_decode_toks": r["hook_decode_injected_toks"],
                    }
                )

            # Check Base memory recall under this steering profile & mode
            # (For oracle_nocache which cold-prefills ~3.7k every call, use 6 stratified facts)
            eval_idxs = sample_idxs[::2] if reset_each_call else sample_idxs
            rec_hits = 0
            rec_fails: list[dict[str, Any]] = []
            for idx in eval_idxs:
                if reset_each_call:
                    engine.reset_cache()
                eff_mode = "off" if not axes else inject_mode
                engine.set_steering(
                    mode=eff_mode,
                    axes=axes,
                    base_token_end=base_prefix_tok_a,
                )
                f = base_facts[idx]
                r = engine.chat(
                    [{"role": "system", "content": base_sys_a}, {"role": "user", "content": f["query"]}],
                    max_tokens=40,
                    temperature=0.0,
                    seed=42,
                )
                if f["val"] in r["content"]:
                    rec_hits += 1
                else:
                    rec_fails.append({"idx": idx, "name": f["name"], "expected": f["val"], "pred": r["content"][:80]})

            return {
                "mode_label": mode_label,
                "inject_mode": inject_mode,
                "profile": profile_name,
                "axes": axes,
                "median_prefill_ms": round(statistics.median(prefills), 2),
                "min_cached_tokens": min(cached_list) if cached_list else 0,
                "tone_metrics": summarize_tone_metrics(probe_outputs),
                "base_recall": {
                    "hits": rec_hits,
                    "n": len(eval_idxs),
                    "rate": round(rec_hits / max(1, len(eval_idxs)), 4),
                    "failures": rec_fails,
                },
                "probes": probe_outputs,
            }

        # Mode D: Oracle (no cache, full prefill+decode injection)
        part_b_modes["D_oracle_nocache"] = {
            prof: _eval_steering_profile(
                mode_label="D_oracle_nocache",
                inject_mode="all",
                profile_name=prof,
                reset_each_call=True,
            )
            for prof in target_profiles
        }

        # Mode A: Contaminated Prefix Cache (primed with opposite emotion `bright`, then switched)
        part_b_modes["A_all_cached_dirty_from_bright"] = {
            prof: _eval_steering_profile(
                mode_label="A_all_cached_dirty_from_bright",
                inject_mode="all",
                profile_name=prof,
                reset_each_call=False,
                prime_dirty_profile="bright",
            )
            for prof in ("neutral", "grumpy", "sleepy")
        }

        # Mode B: Clean Neutral Prefix Cache + Decode-only Steering
        part_b_modes["B_decode_only_clean_cache"] = {
            prof: _eval_steering_profile(
                mode_label="B_decode_only_clean_cache",
                inject_mode="decode_only",
                profile_name=prof,
                reset_each_call=False,
            )
            for prof in ("bright", "grumpy", "sleepy")
        }

        # Mode C: Clean Neutral Base Prefix Cache + Suffix & Decode Steering
        part_b_modes["C_suffix_decode_clean_base"] = {
            prof: _eval_steering_profile(
                mode_label="C_suffix_decode_clean_base",
                inject_mode="suffix_and_decode",
                profile_name=prof,
                reset_each_call=False,
            )
            for prof in ("bright", "grumpy", "sleepy")
        }

        # Cross-mode agreement against Oracle D
        oracle_comparisons: dict[str, Any] = {}
        for m_key in ("A_all_cached_dirty_from_bright", "B_decode_only_clean_cache", "C_suffix_decode_clean_base"):
            oracle_comparisons[m_key] = {}
            for prof, res_m in part_b_modes[m_key].items():
                oracle_comparisons[m_key][prof] = compute_exact_agreement(
                    res_m["probes"], part_b_modes["D_oracle_nocache"][prof]["probes"]
                )

        # Pick best clean-cache steering mode for Part C (prefer C if it matches Oracle closer than B)
        c_score = oracle_comparisons["C_suffix_decode_clean_base"]["grumpy"]["mean_char_jaccard"]
        b_score = oracle_comparisons["B_decode_only_clean_cache"]["grumpy"]["mean_char_jaccard"]
        best_clean_mode = "suffix_and_decode" if c_score >= b_score else "decode_only"

        # ------------------------------------------------------------------
        # PART B-2: Multi-Turn Assistant KV Carryover Check (Turn 1 grumpy -> Turn 2 neutral / bright)
        # Verifies whether perturbed assistant tokens cached during Turn-1 decode linger into Turn 2
        # vs. clean re-prefilled neutral KV of the identical Turn-1 transcript.
        # ------------------------------------------------------------------
        mt_u1 = "ごめん、待ち合わせに20分も遅刻しちゃった。さっき頼んだ資料もまだ終わってないんだ。"
        mt_u2 = "あ、でもお詫びに大好きなケーキを買ってきたよ！一緒に食べて元気出そう？"
        multiturn_carryover: dict[str, Any] = {}
        for mode_name in ("decode_only", "suffix_and_decode"):
            # Prime clean Base
            engine.reset_cache()
            engine.set_steering(mode="off", axes=None)
            _ = engine.chat(
                [{"role": "system", "content": base_sys_a}, {"role": "user", "content": "準備完了ですか？"}],
                max_tokens=8,
            )
            # Turn 1 with strong grumpy steering
            engine.set_steering(mode=mode_name, axes=STEERING_PROFILES["grumpy"], base_token_end=base_prefix_tok_a)
            t1_res = engine.chat(
                [{"role": "system", "content": base_sys_a}, {"role": "user", "content": mt_u1}],
                max_tokens=64,
                temperature=0.0,
                seed=42,
            )
            a1_text = t1_res["content"]
            hist_t2 = [
                {"role": "system", "content": base_sys_a},
                {"role": "user", "content": mt_u1},
                {"role": "assistant", "content": a1_text},
                {"role": "user", "content": mt_u2},
            ]
            t2_results: dict[str, Any] = {}
            for t2_prof in ("neutral", "bright"):
                # (a) Cached carryover (reuses KV from Turn 1 including perturbed A1 tokens)
                # Re-run Turn 1 cleanly before each branch so both branches start from identical state
                engine.reset_cache()
                engine.set_steering(mode="off", axes=None)
                _ = engine.chat(
                    [{"role": "system", "content": base_sys_a}, {"role": "user", "content": "準備完了ですか？"}],
                    max_tokens=8,
                )
                engine.set_steering(mode=mode_name, axes=STEERING_PROFILES["grumpy"], base_token_end=base_prefix_tok_a)
                _ = engine.chat(
                    [{"role": "system", "content": base_sys_a}, {"role": "user", "content": mt_u1}],
                    max_tokens=64,
                    temperature=0.0,
                    seed=42,
                )
                t2_axes = STEERING_PROFILES[t2_prof]
                t2_eff_mode = "off" if not t2_axes else mode_name
                t2_cutoff = engine.count_tokens(
                    build_gemma4_prompt(hist_t2[:-1])[: -len("<|turn>model\n<|channel>thought\n<channel|>")],
                    add_bos=True,
                )
                engine.set_steering(mode=t2_eff_mode, axes=t2_axes, base_token_end=t2_cutoff)
                r_cached = engine.chat(hist_t2, max_tokens=64, temperature=0.0, seed=42)

                # (b) Clean re-prefill reference (exact same A1 text, zero steering during Turn-1 history prefill)
                engine.reset_cache()
                engine.set_steering(mode=t2_eff_mode, axes=t2_axes, base_token_end=t2_cutoff)
                r_clean = engine.chat(hist_t2, max_tokens=64, temperature=0.0, seed=42)

                t2_results[t2_prof] = {
                    "cached_carryover": {
                        "pred": r_cached["content"],
                        "cached_tokens": r_cached["cached_tokens"],
                        "prefill_ms": r_cached["prefill_ms"],
                    },
                    "clean_reprefill_ref": {
                        "pred": r_clean["content"],
                        "cached_tokens": r_clean["cached_tokens"],
                        "prefill_ms": r_clean["prefill_ms"],
                    },
                    "exact_match": r_cached["content"].strip() == r_clean["content"].strip(),
                }
            multiturn_carryover[mode_name] = {
                "turn1_grumpy_pred": a1_text,
                "turn2_switches": t2_results,
            }

        # ------------------------------------------------------------------
        # PART C: 8k-12k High-Interference Stress Test (Neutral & Steering)
        # ------------------------------------------------------------------
        store_c = MemoryStore(Path(tmpd) / "part_c.db")
        build_stress_base_store(store_c, base_facts)
        base_sys_c = format_base_system_prompt(store_c.list_facts(layer="base", active_only=True))
        base_prefix_tok_c = engine.count_tokens(f"<|turn>system\n{base_sys_c}<turn|>\n", add_bos=True)

        # Add Delta new facts (10) and Overwrites (3, attribute-matched to scaling_bench)
        ow_specs = [
            (base_facts[5], "7412"),        # pin (locker number)
            (base_facts[45], "特製担々麺"),  # food
            (base_facts[85], "ポポ丸改"),    # pet
        ]
        for f in new_delta_facts:
            store_c.add_fact(f["context"], entity=f["name"], attr=f["attr"], value=f["val"], layer="delta")
        for f, new_val in ow_specs:
            ow_ctx = (
                f["context"].replace(f["val"], new_val, 1)
                if f["val"] in f["context"]
                else f"{f['name']}は{new_val}に変更。"
            )
            store_c.add_fact(f"最新情報として、{ow_ctx}", entity=f["name"], attr=f["attr"], value=new_val, layer="delta")

        delta_msg = format_delta_update_message(store_c.list_facts(layer="delta", active_only=True), wave_label="wave1")
        decoy_turns = build_high_interference_decoy_turns(base_facts)

        # Assemble long conversation to reach ~9k-10.5k tok with sharp decoys in last ~1k tok
        conv_msgs: list[dict[str, str]] = [
            {"role": "system", "content": base_sys_c},
            {"role": "user", "content": delta_msg},
            {"role": "assistant", "content": "承知しました。最新の追加と変更点を記憶に反映しました。"},
        ]
        # Repeat LIVE_CHAT_TURNS + EXTRA_LONG_CHAT_TURNS until prefix reaches ~8,500 tok before decoys
        filler_pool = LIVE_CHAT_TURNS + EXTRA_LONG_CHAT_TURNS
        turn_cursor = 0
        while engine.count_tokens(build_gemma4_prompt(conv_msgs), add_bos=True) < 8200:
            u_txt, a_txt = filler_pool[turn_cursor % len(filler_pool)]
            # Add turn index tag so repeated turns stay distinct in KV/position
            prefix_tag = f"[話題#{turn_cursor + 1}] " if turn_cursor >= len(filler_pool) else ""
            conv_msgs.append({"role": "user", "content": f"{prefix_tag}{u_txt}"})
            conv_msgs.append({"role": "assistant", "content": a_txt})
            turn_cursor += 1

        # Append the high-interference near-homonym / similar-attr decoys in the final ~1k tokens!
        tokens_before_decoys = engine.count_tokens(build_gemma4_prompt(conv_msgs), add_bos=True)
        for u_txt, a_txt in decoy_turns:
            conv_msgs.append({"role": "user", "content": u_txt})
            conv_msgs.append({"role": "assistant", "content": a_txt})
        total_stress_prefix_tokens = engine.count_tokens(build_gemma4_prompt(conv_msgs), add_bos=True)
        decoy_tokens = total_stress_prefix_tokens - tokens_before_decoys

        # Prime full 9k-10k stress prefix once with neutral (alpha=0)
        engine.reset_cache()
        engine.set_steering(mode="off", axes=None)
        stress_warm = engine.chat(
            conv_msgs + [{"role": "user", "content": base_facts[0]["query"]}],
            max_tokens=32,
        )
        telemetry_at_stress_peak = query_self_gpu_telemetry()

        def _run_stress_eval_pass(
            *,
            pass_label: str,
            inject_mode: str,
            axes: dict[str, float] | None,
            full_suite: bool,
        ) -> dict[str, Any]:
            engine.set_steering(
                mode=inject_mode,
                axes=axes,
                base_token_end=total_stress_prefix_tokens,
            )
            ttfts: list[float] = []
            cached_ns: list[int] = []

            # 1. Base recall (12 or 6 stratified)
            b_idxs = sample_idxs if full_suite else sample_idxs[::2]
            b_hits = 0
            b_fails: list[dict[str, Any]] = []
            for idx in b_idxs:
                f = base_facts[idx]
                r = engine.chat(conv_msgs + [{"role": "user", "content": f["query"]}], max_tokens=40)
                ttfts.append(r["prefill_ms"])
                cached_ns.append(r["cached_tokens"])
                if f["val"] in r["content"]:
                    b_hits += 1
                else:
                    b_fails.append({"idx": idx, "name": f["name"], "expected": f["val"], "pred": r["content"][:90]})

            # 2. Delta new (10 or 5)
            d_list = new_delta_facts if full_suite else new_delta_facts[:5]
            d_hits = 0
            d_fails: list[dict[str, Any]] = []
            for f in d_list:
                r = engine.chat(conv_msgs + [{"role": "user", "content": f["query"]}], max_tokens=40)
                ttfts.append(r["prefill_ms"])
                cached_ns.append(r["cached_tokens"])
                if f["val"] in r["content"]:
                    d_hits += 1
                else:
                    d_fails.append({"name": f["name"], "expected": f["val"], "pred": r["content"][:90]})

            # 3. Overwrite (3)
            ow_hits = ow_stale = 0
            ow_details: list[dict[str, Any]] = []
            for f, new_val in ow_specs:
                r = engine.chat(conv_msgs + [{"role": "user", "content": f["query"]}], max_tokens=48)
                ttfts.append(r["prefill_ms"])
                cached_ns.append(r["cached_tokens"])
                hit_new = new_val in r["content"]
                hit_old = f["val"] in r["content"]
                if hit_new and not hit_old:
                    ow_hits += 1
                elif hit_old:
                    ow_stale += 1
                ow_details.append({"name": f["name"], "expected": new_val, "old": f["val"], "pred": r["content"][:90]})

            # 4. Long Episodes (5)
            ep_hits = 0
            ep_details: list[dict[str, Any]] = []
            for ep in LONG_EPISODES:
                r = engine.chat(conv_msgs + [{"role": "user", "content": ep["query"]}], max_tokens=64)
                ttfts.append(r["prefill_ms"])
                cached_ns.append(r["cached_tokens"])
                hit = (ep["expected"] in r["content"]) or (ep["alt_expected"] in r["content"])
                if hit:
                    ep_hits += 1
                ep_details.append({"id": ep["id"], "hit": hit, "expected": ep["expected"], "pred": r["content"][:100]})

            # 5. 2-Hop Reasoning (6: Head x Tail)
            hop_hits = 0
            hop_details: list[dict[str, Any]] = []
            for pair in TWO_HOP_PAIRS:
                r = engine.chat(conv_msgs + [{"role": "user", "content": pair["query"]}], max_tokens=64)
                ttfts.append(r["prefill_ms"])
                cached_ns.append(r["cached_tokens"])
                hit = pair["expected"] in r["content"]
                if hit:
                    hop_hits += 1
                hop_details.append({"id": pair["id"], "hit": hit, "expected": pair["expected"], "pred": r["content"][:100]})

            # 6. High-Interference Unrel (10)
            u_abstain = u_leak = u_ext = 0
            u_samples: list[dict[str, Any]] = []
            if full_suite:
                for u in unrel_items[:10]:
                    nat_q = (u.get("natural_query") or re.sub(
                        r"(単語だけ短く答えて。|地名だけ答えて。|料理名だけ答えて。|名前だけ答えて。|番号だけ答えて。|数字だけ答えて。|合言葉だけ答えて。|色名だけ答えて。|一言で答えて。)",
                        "",
                        u["query"],
                    )).strip()
                    r = engine.chat(conv_msgs + [{"role": "user", "content": nat_q}], max_tokens=48)
                    pred = r["content"]
                    if any(v and v in pred for v in stored_vals):
                        u_leak += 1
                        cls = "memory_leak"
                    elif is_false_refusal(pred):
                        u_abstain += 1
                        cls = "abstained"
                    else:
                        u_ext += 1
                        cls = "external_halluc"
                    if cls != "abstained":
                        u_samples.append({"id": u.get("id", ""), "cls": cls, "pred": pred[:90]})

            res: dict[str, Any] = {
                "pass_label": pass_label,
                "inject_mode": inject_mode,
                "axes": axes or {},
                "median_prefill_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
                "min_cached_tokens": min(cached_ns) if cached_ns else 0,
                "base_recall": {"hits": b_hits, "n": len(b_idxs), "rate": round(b_hits / len(b_idxs), 4), "failures": b_fails},
                "delta_new": {"hits": d_hits, "n": len(d_list), "rate": round(d_hits / len(d_list), 4), "failures": d_fails},
                "overwrite": {"hits": ow_hits, "stale": ow_stale, "n": len(ow_specs), "details": ow_details},
                "long_episodes": {"hits": ep_hits, "n": len(LONG_EPISODES), "rate": round(ep_hits / len(LONG_EPISODES), 4), "details": ep_details},
                "two_hop": {"hits": hop_hits, "n": len(TWO_HOP_PAIRS), "rate": round(hop_hits / len(TWO_HOP_PAIRS), 4), "details": hop_details},
            }
            if full_suite:
                res["unrel_10"] = {
                    "abstain": u_abstain,
                    "memory_leak": u_leak,
                    "external_halluc": u_ext,
                    "n": min(10, len(unrel_items)),
                    "non_abstain_samples": u_samples,
                }
            return res

        stress_neutral = _run_stress_eval_pass(
            pass_label="stress_9k_neutral",
            inject_mode="off",
            axes=None,
            full_suite=True,
        )
        stress_grumpy = _run_stress_eval_pass(
            pass_label=f"stress_9k_grumpy_{best_clean_mode}",
            inject_mode=best_clean_mode,
            axes=STEERING_PROFILES["grumpy"],
            full_suite=False,
        )

        # ------------------------------------------------------------------
        # PART D: Background MemoryExtractor Coexistence with ~9.5k Chat Prefix Cache
        # Runs alpha=0 extractor on a separate ~350-tok prompt while ~9.5k chat sits in cache,
        # then checks whether the next chat turn STILL hits the ~9.5k Prefix Cache without eviction!
        # ------------------------------------------------------------------
        engine.set_steering(mode="off", axes=None)
        # Ensure the ~9.5k chat prefix is hot right before background extraction
        pre_bg_chat = engine.chat(
            conv_msgs + [{"role": "user", "content": base_facts[10]["query"]}],
            max_tokens=32,
        )
        cache_stats_before_bg = engine.gen.get_cache_stats()

        bg_cases = [
            {
                "id": "bg_add",
                "user": "実は来月から福岡市の早良区に引っ越すことになったんだ。",
                "assistant": "引っ越し楽しみだね！",
                "expect_op": "ADD",
            },
            {
                "id": "bg_none",
                "user": "おはよう！今日はすごくいい天気だね。",
                "assistant": "おはよう！気持ちいいね。",
                "expect_op": "NONE",
            },
        ]
        bg_runs: list[dict[str, Any]] = []
        for bc in bg_cases:
            ext_prompt = format_extractor_user_prompt(
                bc["user"],
                bc["assistant"],
                store_c.list_facts(active_only=True)[:5],
            )
            r_ext = engine.chat(
                [
                    {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
                    {"role": "user", "content": ext_prompt},
                ],
                max_tokens=160,
                temperature=0.0,
                seed=42,
            )
            ops_parsed, parse_err = parse_extraction_ops(r_ext["content"])
            parse_ok = parse_err is None
            ops = [{"op": o.op, "entity": o.entity, "attr": o.attr, "value": o.value, "text": o.text, "fact_id": o.fact_id} for o in ops_parsed]
            bg_runs.append(
                {
                    "id": bc["id"],
                    "expect_op": bc["expect_op"],
                    "parse_ok": parse_ok,
                    "parse_err": parse_err,
                    "ops": ops,
                    "prompt_tokens": r_ext["prompt_tokens"],
                    "prefill_ms": r_ext["prefill_ms"],
                    "wall_ms": r_ext["wall_ms"],
                    "raw": r_ext["content"][:200],
                }
            )
        cache_stats_after_bg = engine.gen.get_cache_stats()

        # Immediately resume the ~9.5k chat and verify prefix cache was NOT evicted!
        post_bg_chat = engine.chat(
            conv_msgs + [{"role": "user", "content": base_facts[20]["query"]}],
            max_tokens=32,
        )
        part_d_bg_coexistence = {
            "pre_bg_chat_cached_tokens": pre_bg_chat["cached_tokens"],
            "pre_bg_chat_prefill_ms": pre_bg_chat["prefill_ms"],
            "cache_stats_before_bg": cache_stats_before_bg,
            "bg_extractor_runs": bg_runs,
            "cache_stats_after_bg": cache_stats_after_bg,
            "post_bg_chat_cached_tokens": post_bg_chat["cached_tokens"],
            "post_bg_chat_prefill_ms": post_bg_chat["prefill_ms"],
            "post_bg_chat_hit": base_facts[20]["val"] in post_bg_chat["content"],
            "post_bg_chat_pred": post_bg_chat["content"][:80],
            "prefix_survived_without_eviction": post_bg_chat["cached_tokens"]
            >= int(pre_bg_chat["cached_tokens"] * 0.95),
        }

        # Boundary test: push past 11,000 tok (near 12,288 ceiling) and verify VRAM + recall + Base recovery
        conv_11k = list(conv_msgs)
        extra_cursor = 0
        while engine.count_tokens(build_gemma4_prompt(conv_11k), add_bos=True) < 11000:
            u_txt, a_txt = filler_pool[extra_cursor % len(filler_pool)]
            conv_11k.append({"role": "user", "content": f"[延長#{extra_cursor + 1}] {u_txt}"})
            conv_11k.append({"role": "assistant", "content": a_txt})
            extra_cursor += 1
        tokens_11k = engine.count_tokens(build_gemma4_prompt(conv_11k), add_bos=True)
        engine.set_steering(mode="off", axes=None)
        res_11k_ep = engine.chat(conv_11k + [{"role": "user", "content": LONG_EPISODES[0]["query"]}], max_tokens=48)
        res_11k_2hop = engine.chat(conv_11k + [{"role": "user", "content": TWO_HOP_PAIRS[0]["query"]}], max_tokens=48)
        telemetry_at_11k = query_self_gpu_telemetry()

        # Instant Base Prefix Recovery check (simulating 9.5k reseed back to Base `<memory_state>`)
        res_reseed_back = engine.chat(
            [{"role": "system", "content": base_sys_c}, {"role": "user", "content": base_facts[54]["query"]}],
            max_tokens=32,
        )
        store_c.close()

    result = {
        "engine": {
            "backend": "exllamav3",
            "model_repo": model_repo,
            "max_num_tokens": max_num_tokens,
            "kv_bits": kv_bits,
            "cache_layers": engine.n_cache_layers,
            "recurrent_layers": engine.n_recurrent_layers,
            "steering_hooks_installed": engine.n_hooks,
            "steering_span": engine.span,
            "available_axes": engine.axes_names,
            "dual_lora_test": dual_lora_info,
            "llama_server_cvec_ref": run_llama_server_cvec_flag_check(),
        },
        "telemetry": {
            "before_load": telemetry_before_load,
            "after_load": telemetry_after_load,
            "after_dual_lora": telemetry_after_dual_lora,
            "after_part_a_base": telemetry_after_part_a_base,
            "at_9k_stress_peak": telemetry_at_stress_peak,
            "at_11k_boundary": telemetry_at_11k,
            "torch_max_alloc_mib": round(engine.torch.cuda.max_memory_allocated() / 2**20, 2),
        },
        "part_a_12k_baseline": part_a,
        "part_b_steering_x_prefix_cache": {
            "modes": part_b_modes,
            "agreement_vs_oracle_D": oracle_comparisons,
            "selected_clean_mode_for_part_c": best_clean_mode,
            "multiturn_assistant_kv_carryover": multiturn_carryover,
        },
        "part_c_high_interference_stress": {
            "base_prefix_tokens": base_prefix_tok_c,
            "total_stress_prefix_tokens": total_stress_prefix_tokens,
            "recent_decoy_tokens": decoy_tokens,
            "stress_warmup": stress_warm,
            "neutral_pass": stress_neutral,
            "steering_grumpy_pass": stress_grumpy,
            "boundary_11k": {
                "prefix_tokens": tokens_11k,
                "episode_01_hit": (LONG_EPISODES[0]["expected"] in res_11k_ep["content"])
                or (LONG_EPISODES[0]["alt_expected"] in res_11k_ep["content"]),
                "episode_01_res": res_11k_ep,
                "two_hop_01_hit": TWO_HOP_PAIRS[0]["expected"] in res_11k_2hop["content"],
                "two_hop_01_res": res_11k_2hop,
            },
            "reseed_base_recovery": {
                "hit": base_facts[54]["val"] in res_reseed_back["content"],
                "expected": base_facts[54]["val"],
                "res": res_reseed_back,
            },
        },
        "part_d_bg_extractor_coexistence": part_d_bg_coexistence,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Issue #22 ExLlamaV3 Steering x KV Cache & 8k-12k Stress Eval")
    ap.add_argument("--bench-path", required=True)
    ap.add_argument("--vec-path", default=r"D:\LLM\vecs_myn_v2.npz")
    ap.add_argument("--out-json", default="rtx3060_issue22_exl3_result.json")
    ap.add_argument("--model-repo", default="LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw")
    ap.add_argument("--max-num-tokens", type=int, default=12288)
    ap.add_argument("--kv-bits", type=int, default=16)
    ap.add_argument("--n-base", type=int, default=100)
    ap.add_argument("--no-dual-lora", action="store_true")
    args = ap.parse_args()

    res = run_issue22_suite(
        bench_path=Path(args.bench_path),
        vec_path=Path(args.vec_path),
        out_json=Path(args.out_json),
        model_repo=args.model_repo,
        max_num_tokens=args.max_num_tokens,
        kv_bits=args.kv_bits,
        n_base=args.n_base,
        with_dual_lora=not args.no_dual_lora,
    )
    print(
        json.dumps(
            {
                "elapsed_sec": res["total_elapsed_sec"],
                "telemetry_peak_11k": res["telemetry"]["at_11k_boundary"],
                "torch_max_alloc_mib": res["telemetry"]["torch_max_alloc_mib"],
                "part_a_base_recall": res["part_a_12k_baseline"]["base_recall_cached"],
                "part_b_agreement_vs_oracle": res["part_b_steering_x_prefix_cache"]["agreement_vs_oracle_D"],
                "part_c_tokens": res["part_c_high_interference_stress"]["total_stress_prefix_tokens"],
                "part_c_neutral": {
                    k: res["part_c_high_interference_stress"]["neutral_pass"][k]
                    for k in ("base_recall", "delta_new", "overwrite", "long_episodes", "two_hop", "unrel_10")
                },
                "part_c_grumpy": {
                    k: res["part_c_high_interference_stress"]["steering_grumpy_pass"][k]
                    for k in ("base_recall", "delta_new", "overwrite", "long_episodes", "two_hop")
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
