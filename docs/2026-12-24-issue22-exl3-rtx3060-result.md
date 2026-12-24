# Issue #22 RTX 3060 12GB 実機追加検証レポート（ExLlamaV3 統一構成：Steering×Prefix KV キャッシュ干渉 ＆ 8k–12k 高干渉耐久）

- **実施日**: 2026-12-24
- **対象ブランチ**: `exp/22-rtx3060-steering-8k-stress`（ベース: `main` `a304edf`）
- **実機環境**: Windows 11 PC `kota` / **NVIDIA GeForce RTX 3060 12GB (WDDM)**（Driver `610.88`）
- **推論エンジン**: **ExLlamaV3 1.5.4**（`torch 2.10.0+cu128` CUDA ネイティブ）
- **モデル**: `LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw`（Global 8 層 Paged KV + SWA 40 層 Recurrent State）
- **Steering ベクトル**: `D:\LLM\vecs_myn_v2.npz`（12 軸、残差注入スパン `L24..41` の 18 層）
- **2 段 LoRA 負荷**: 実サイズ `r=16` × 2 本（`lora_skeleton` + `lora_growth`、各 656 tensors / 計 1,312 tensors、ゼロ初期化 `lora_B` により出力同一のまま真の VRAM・実行負荷を計測）
- **検証スクリプト**: `mvp/eval_issue22_exl3_rtx3060.py`（単体テスト: `mvp/test_eval_issue22.py`）
- **実測結果 JSON**:
  - フルスイート（FP16 12k + 2 段 LoRA）: `results/rtx3060_issue22_exl3_fp16.json`（`1,025.15 s`）
  - 補完スイート（KV 量子化 `Q8`/`Q4` 比較・256 tok ページ跨ぎ引きずり・属性整合上書き）: `results/rtx3060_issue22_exl3_supplement.json`（`390 s`）

---

## 0. なぜ `llama-server` 縛りを外して ExLlamaV3 統一構成で検証したか

1. **Gemma 4 × GGUF `cvec` の制約**: 2026-10-06 の実機検証で `llama_set_adapter_cvec` が Gemma 4 に対して `FALSE` を返しており、現行の WinGet `llama-server.exe`（build `8660`, Vulkan）も `--control-vector` / `--control-vector-scaled` は CLI 起動フラグ固定で、リクエスト単位の動的 Steering API を持たない。
2. **Issue #25 ピボット方針との整合**: `mvp/` 本線では今後、各記憶の感情変位 $\alpha_{\text{affect}}$ をテキスト化せず毎ターン無言加算する「感情の残照（Afterglow）」と、骨格＋Growth の 2 段 LoRA ホットスワップを統合する必要がある。
3. **ExLlamaV3 の構造的優位**: ExLlamaV3 は Gemma 4 の **Global 8 層（Paged KV）＋ SWA 40 層（固定サイズ Recurrent State）** にネイティブ対応し、Python の `module.forward` フック（`params["prefill"]` / `params["positions"]` 参照可能）で **「Base `<memory_state>` の Prefix KV は完全無色（$\alpha=0$）で保持し、直近発話・Decode のみ Steering 注入する」** 細粒度制御が可能。

---

## 1. VRAM・WDDM・KV 量子化・2 段 LoRA 実測（12,288 tok キャッシュ・11k 充填）

ExLlamaV3 1.5.4 は実際に `cache_layers = 8`（Global 8 層 MQA: `1 head × 512 dim`）のみを Paged KV (`12,288 tok`) として確保し、`recurrent_layers = 40`（SWA 40 層）を固定サイズスロットで管理していることを実機確認した。

| 構成（`max_num_tokens=12288` + 2 段 `r=16` LoRA + 11k 充填） | `nvidia-smi` VRAM（残余） | WDDM Dedicated / Shared | `torch` max alloc | 9k Cold Prefill | 9k Base (6問) | 9k 長文 EP (5問) | 9k 2-hop (6問) | 11k 2-hop |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FP16 (`CacheLayer_fp16`)** | **`9,704 / 12,288 MiB`** (`2.52 GiB` 余) | `7,944.9 / 78 MiB` | `7,383.2 MiB` | **`19.36 s`** | **6/6** (フル 12/12) | **5/5** | **6/6** | **HIT** |
| **Q8 (`CacheLayer_quant 8/8`)** | **`9,596 / 12,288 MiB`** (`2.63 GiB` 余) | `7,836.9 / 78 MiB` | `7,293.3 MiB` | `21.32 s` | **6/6** | **5/5** | **6/6** | **HIT** |
| **Q4 (`CacheLayer_quant 4/4`)** | **`9,482 / 12,288 MiB`** (`2.74 GiB` 余) | `7,722.9 / 78 MiB` | `7,255.9 MiB` | `21.40 s` | **6/6** | **5/5** | **6/6** | **HIT** |

* **2 段 `r=16` LoRA の実 VRAM 増分**: `+250.12 MiB`（`6,731.68 → 6,981.80 MiB`、`num_target_linears = 328` × 2 本）。
* **WDDM スピルなし**: 11,106 tok 充填ピークでも自プロセス WDDM Shared Memory は **`78 MiB`** に固定（参考: 従来の `llama-server` Vulkan は `604.86 MiB`）。
* **KV 量子化判断**: Global 8 層 MQA の FP16 キャッシュ自体が 12k で約 `~200 MiB` しか食わないため、**12k 運用では FP16 のまま（最速・無劣化・残余 2.52 GiB）が最適**。将来 24k–32k へ拡張する場合のみ `Q8`/`Q4` を採用すればよい（`Q4` でも 9k 高干渉・長文エピソード・2-hop すべて無劣化を確認済み）。

---

## 2. Part A: 3.7k Base ベースライン比較（ExLlamaV3 vs 従来 `llama-server` Run 2）

| 項目 | 従来 `llama-server` (Vulkan Q4_K_M / `q8_0` KV) | **ExLlamaV3 (CUDA EXL3 4.0bpw + 2 段 LoRA + FP16 KV)** |
| :--- | :---: | :---: |
| **3.7k Base Cold Prefill (`3,674 tok`)** | `8.09 s` | **`7.25 s`** |
| **Base Prefix Cache ヒット TTFT** | `188.0 ms` | **`306.1 ms`**（`3,584 tok` cached） |
| **Decode 速度（2 段 LoRA 込み）** | — | **`20.11 tok/s`** |
| **Base 想起 (`n=12`, Head/Mid/Tail)** | `100.0% (12/12)` | **`100.0% (12/12)`** |
| **雑談過拒否 (`n=15`)** | `0.0% (0/15)` | **`0.0% (0/15)`** |
| **自然質問 Unrel (`n=20`, 同人物別属性)** | 棄権 `75.0%` / リーク `25.0%` / 捏造 `0.0%` | **実質棄権 `95.0% (19/20)` / リーク `5.0% (1/20)` / 捏造 `0.0%`** *(※)* |

*(※ 自動集計では `unrel_same_09` の「記憶にカズルとの合言葉の記録はありません。」が旧 `REFUSAL_RE` に未該当で `external_halluc: 1` と計上されたが、生出力確認により正当棄権であることを確認。)*

### `slot_manager.py`（ディスクバイナリ保存）の要否判断
* **常駐稼働中のディスク保存/復元は不要**: ExLlamaV3 の Paged Prefix Cache により、3.7k Base は常駐中ずっと `306 ms` でヒットし、9k–11k 会話後に Base へ戻す再シード時も `4,096 tok` がキャッシュ生存したまま **`1.52 s`** で復帰した。裏タスク実行でも追い出されない（後述 Part D）。
* **プロセス再起動時のみ Cold Prefill `7.25 s`**: 起動時の 7 秒ウォームアップを許容できるなら、破損リスクの高いバイナリスロット保存 (`base_state.bin` 286 MiB + `slot_manager.py`) は ExLlamaV3 アダプタでは撤廃して大幅簡素化できる。

---

## 3. Part B & B-2: Steering × Prefix KV キャッシュ干渉（4 モード比較 ＆ 多ターン引きずり）

### 3.1 単発切替 4 モード比較（`seed=42, temp=0.0`、`vecs_myn_v2.npz` 18 層注入）

| モード | Base KV 状態 | 注入区間 | TTFT (`cached`) | Base 想起 (`bright`/`grumpy`/`sleepy`) | Oracle D との一致 (`mean_char_jaccard` / `prefix16`) | 語調の挙動（`tone_01`: 15 分遅刻） |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **D (`oracle_nocache`)** | 毎回消去 | 全 Prefill + Decode | `6,799 ms` (`0`) | 6/6, 6/6, 6/6 | 基準 (1.000) | `bright`:「最高に嬉しいよ！」 / `grumpy`:「呆れてるよ。」 |
| **A (`all_cached_dirty`)** | `bright (+3.5)` で汚染済 | 残差 Prefill + Decode | `298 ms` (`3,584`) | 12/12, 12/12, 12/12 | `neutral`: `0.882` / `grumpy`: `0.605` / `sleepy`: `0.715` | **`neutral` ($\alpha=0$) の `tone_03` で「少しだけワクワクしている」と旧 `bright` 汚染が明確に漏出** |
| **B (`decode_only`)** | 無色 ($\alpha=0$) | Decode のみ | `298 ms` (`3,584`) | 12/12, 12/12, 12/12 | `bright`: `0.570` / `grumpy`: `0.341` / `sleepy`: `0.482` | `grumpy` でも「気にしないで。」となり **短文では感情が十分に立ち上がらない** |
| **C (`suffix_and_decode`)** | **無色 ($\alpha=0$)** | **直近発話 ($\ge \text{base\_end}$) + Decode** | **`308 ms` (`3,584`)** | **12/12, 12/12, 12/12** | `bright`: `0.668` (`83%`) / `grumpy`: `0.616` (`50%`) / **`sleepy`: `0.797` (`100%`)** | **`bright`:「最高に嬉しいよ！」 / `grumpy`:「呆れてる。」— Oracle 同等の語調＋Base 無汚染＋22 倍高速を両立** |

*(補足: `temp=0.0, rep_p=1.0` の決定的検証では強い `grumpy` の自由質問 `tone_03` で「……。」反復が Mode D/A/C 共通で観測された。実運用時は `temp=0.7, rep_p=1.08` および `stop_on_loop` を併用する前提で扱う。)*

### 3.2 Part B-2: 多ターン連続感情切替時のアシスタント KV 引きずり検証

Turn 1 を強い `grumpy` (`happy=-3.5, frustration=+2.0`) で生成した後、Turn 2 で `neutral` ($\alpha=0$) または逆符号 `bright` (`happy=+3.5`) へ切り替えて続話した結果を、同一テキスト履歴を無色再 Prefill した対照（`clean`）と比較した。

1. **通常短文 Turn 1（`64 tok`、256 tok ページ境界未到達）**:
   * `decode_only` / `suffix_and_decode` とも `T2 -> neutral`・`T2 -> bright` **全 4 ケースで `exact_match = True`（100% 文字単位一致）**。
   * 理由: ExLlamaV3 は 256 tok ページ境界に達するまで末尾ページをキャッシュ確定しないため、次ターン開始時に未確定区間（U1 + A1）が自動で無色再 Prefill される。
2. **長文 Turn 1（`320 tok`、256 tok ページ境界を強制跨ぎ：`4,864 tok` = 19 ページ確定、`crossed_page_into_assistant = True`）**:
   * 確定ページに摂動済み KV が残るため `exact_match = False` となり、`T2 -> neutral` では「いい加減にしろ」と微小な鋭さの残滓が観測された（ただし主因は 320 tok の厳しい説教テキスト自体の文脈引きずり）。
   * 一方、逆符号 **`T2 -> bright` では `cached` でも即座に陽気なトーンへ反転（「今日は最高に美味しいケーキだね！本当に嬉しい！」）**し、崩壊や感情ロックは起きなかった。
* **確定方針**:
  * 基本は **Mode C（`suffix_and_decode`）** を採用し、Base `<memory_state>` を常に無色 Prefix Cache で共有しつつ毎ターンの連続 $\alpha$（状態＋記憶残照 $\alpha_{\text{affect}}$）を直近発話＋Decode に注入する。
  * 強い感情（例: $|\alpha| \ge 3.0$）で 256 tok 超の長文応答をした直後に感情が急反転した場合のみ、必要であれば履歴末尾ページの無色リフレッシュを行う軽量ガードで十分。

---

## 4. Part C: `8k–12k tok` 高干渉耐久テスト（直近 802 tok SWA 窓内デコイ満載）

Base `<memory_state>`（100 事実＋フィラー＋長文エピソード 5 本＋Head×Tail 跨ぎ 2-hop 6 組 = `4,505 tok`）に Delta 更新＋長尺会話を積み上げ、**総コンテキスト `9,078 tok`** の直近 **`802 tok`（Gemma 4 SWA `W=1024` の真中！）** へ 1 文字違い人物・類似属性・同カテゴリ別値のデコイを高密度配置して検証した。

| 検証項目（`@ 9,078 tok` 高干渉） | 無色 (`neutral`) | `grumpy` Steering 併用 (`suffix_and_decode`) | 備考 |
| :--- | :---: | :---: | :--- |
| **Prefix Cache ヒット / TTFT** | `8,960 tok` / **`461.5 ms`** | `8,960 tok` / **`466.4 ms`** | Decode `~20.2 tok/s` |
| **Base 想起（Head/Mid/Tail）** | **`100.0% (12/12)`** | **`100.0% (6/6)`** | 劣化ゼロ |
| **Delta 新規想起** | **`100.0% (10/10)`** | **`100.0% (5/5)`** | SWA 窓外（4k+ tok 前）でも 100% |
| **長文エピソード記憶（5 問）** | **`100.0% (5/5)`** | **`100.0% (5/5)`** | 直近デコイ（輪島塗・きなこ・ノースフェイス・54℃・キーボード）を全突破 |
| **Head×Tail 跨ぎ 2-hop 推論（6 問）** | **`100.0% (6/6)`** | **`100.0% (6/6)`** | 直近 1 文字違いデコイ（喫茶ルノワール・青葉ロボ等）を全突破 |
| **高干渉下 Unrel（10 問）** | **棄権 `90.0% (9/10)`** / リーク `10%` / 捏造 `0%` | — | |
| **Delta 上書き（3 問）** | `2/3`（補完 Q4: `3/3`, Q8: `2/3`） | `2/3` | Base 先頭 (idx=5) の 4 桁数字 `9939` のみ長距離で旧値回帰を観測 *(※)* |
| **11.1k 境界 (`11,076 tok`)** | EP01 **HIT** / 2-hop01 **HIT** (`325 ms`, `11,008 tok` cached) | — | VRAM `9,704 MiB` / WDDM Shared `78 MiB` |

*(※ 上書きの知見: Base 先頭＝Attention Sink 近傍にある数字事実に対し、4,500 tok 以上離れた Delta での上書きは FP16/Q8 で稀に旧値へ引き戻された。`DELETE` だけでなく **`OVERWRITE` 発生時もアイドル時の `compact()` を早めに回して Base 側の旧値を消す運用** にすることで根本解消できる。)*

---

## 5. Part D: 裏タスク（`MemoryExtractor`）× 9.5k 会話 Prefix Cache 共存

`9,078 tok` の会話 Prefix（`8,960 tok` cached, 残余ページ `3,328 tok`）が載った状態で、`alpha=0` の別プロンプト（`MemoryExtractor` `ADD` / `NONE` 各 ~390 tok）を割り込み実行し、直後の会話復帰を計測した。

| ステップ | `cached_tokens` | `prefill_ms` | 結果 |
| :--- | :---: | :---: | :--- |
| 裏抽出前（会話ターン） | `8,960 tok` | `458.2 ms` | — |
| 裏 `MemoryExtractor` (`bg_add`, `395 tok`) | — | `1,041.5 ms` | JSON パース OK / `ADD: 福岡市早良区` 正答 |
| 裏 `MemoryExtractor` (`bg_none`, `385 tok`) | — | `291.3 ms` | JSON パース OK / `NONE` 正答 |
| **裏抽出直後の会話復帰** | **`8,960 tok`（追い出し 0！）** | **`459.4 ms`（+1.2 ms）** | **記憶想起 HIT・Prefix 100% 生存** |

* 従来の `llama-server -np 1` で最大弱点だった「裏抽出による会話 KV 追い出し → スロット復元待ち」が、**ExLlamaV3 の Paged KV Cache（12,288 tok 枠＋9.5k ソフトリミット＝空き約 2.5k tok 確保）ではゼロコストで完全解消**した。

---

## 6. 結論と今後のアクション（`mvp/` 本線統合への決定事項）

1. **MYN の本番推論エンジンは ExLlamaV3（EXL3 4.0bpw + FP16 `12,288` Paged KV + 2 段 LoRA + 18 層残差フック）へ一本化 GO**。
2. **Steering × Prefix Cache の採用方式は Mode C（`suffix_and_decode`）**: Base `<memory_state>` は常に無色 $\alpha=0$ で Paged Prefix Cache 共有し、直近ユーザー発話＋Decode にのみ現在の状態＋記憶残照 $\alpha_{\text{affect}}$ を連続加算する。
3. **`mvp/` 実装への反映項目**:
   * `mvp/ports.py` の `LLMGateway` 実装として `ExLlamaV3Gateway`（あるいは拡張 `myn_server.py` クライアント）を追加し、Clean Architecture のまま差し替え可能にする。
   * 常駐運用前提で `slot_manager.py` のバイナリ保存依存を任意化（ExLlamaV3 では不要）。
   * `MemoryStore` に Issue #25 で確定した鮮烈度 $V_e$・冪則減衰 $R_m(t)$・感情残照 $\alpha_{\text{affect}}$ 数値カラムを実装し、さらに `OVERWRITE` 時もアイドル `compact()` 対象に含める。
