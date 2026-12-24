# ExLlamaV3 ＋ EmbeddingGemma 2 ＋ SQLite 鮮烈度・感情残照 E2E 実機検証レポート（Round 2 厳格検証版）

- **実施日**: 2026-12-25
- **対象ブランチ**: `feat/mvp-exl3-embeddinggemma2-affect-memory`（ベース: `main` `8595e53`）
- **対応 Issue**: `#27`, `#28`, `#29`, `#30`（Carbon High Audit Round 1 全 5 Critical / 7 Warning / 4 Suggestion 解消＋ExLlamaV3 1.5.4 Decode LoRA バイパス修正）
- **実機環境**: Windows 11 PC `kota` / **NVIDIA GeForce RTX 3060 12GB (WDDM)**（Driver `610.88`, `D:\LLM\venv-exl3` Python 3.11 / `torch 2.10.0+cu128` / `exllamav3 1.5.4`）
- **推論スタック**:
  - **LLM**: `mvp/exl3_gateway.py::ExLlamaV3Gateway`（ExLlamaV3 1.5.4 / `LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw` / FP16 `12,288` Paged KV Global 8L + SWA 40L / 2 段 `r=16` LoRA / 18 層残差フック Mode C `suffix_and_decode`）
  - **埋め込み**: `mvp/embedding_provider.py::EmbeddingGemma2Provider`（`google/embeddinggemma-2` 270M テキスト専用 CPU `float32` / MRL `256` 次元 / pure `transformers 5.27.1` バックエンド）
  - **記憶・制御**: `mvp/memory_store.py` + `mvp/affect_engine.py` + `mvp/extractor.py` + `mvp/orchestrator.py`（本番フルスタック）
- **検証スクリプト**: `mvp/eval_e2e_exl3_emb2_rtx3060.py`（ローカル単体＋並行ストレステスト **22/22 PASS**、`kota` 実機 torch 有効テスト **21/21 PASS**）
- **一次結果 JSON**: `results/rtx3060_e2e_exl3_emb2_result.json`（総実行時間 **`223.68 s`**）

---

## 0. Round 2 で発見・修正した重大事項（ExLlamaV3 1.5.4 Decode LoRA バイパス）

Round 1 監査 C-1 の要請に従い「ゼロ重み LoRA」を廃止して**非ゼロ重み LoRA** でトグル検証を実施した結果、ExLlamaV3 1.5.4 の上流実装における重大な落とし穴を実機で特定した。

* **原因**: ExLlamaV3 1.5.4 では `GatedMLP.bc` (`ext.BC_GatedMLP`)・`GatedMLP.multi_gu`・`Attention.bc_attn_step`（CUDA Graph キャプチャ）・`Attention.multi_qkv`/`multi_qg`/`multi_kv` が Decode（`q_len=1`）および短 Prefill（`<= 16〜32 tok`）で `Linear.forward()` を迂回するため、LoRA をロードしても **Decode ステップで `Linear.apply_lora()` が 0 回しか呼ばれない** 状態になっていた（`trace={'prefill': 325, 'decode': 0}`）。
* **修正 (`mvp/exl3_gateway.py`)**:
  1. `_capture_fast_paths()` / `_sync_lora_fast_paths_locked()` を追加し、**実際に LoRA テンソルを保持するブロックのみ** fast-path を解除して `Linear.forward()` → `apply_lora()` を確実に通過させる。
  2. `_loras_disabled()`（裏抽出・要約の `enable_lora=False`）および全 LoRA `unload_lora()` 時は fast-path を 100% 自動復元する。
  3. `attach_lora()` / `unload_lora()` および `cache_prompt=True` での LoRA ON/OFF 切替時に Paged KV + recurrent cache を自動無効化し、クロス重み空間の KV 汚染を遮断する。
  4. `unload()` 時に退避済み fast-path・フック・`gen`/`cache`/`model` 参照を全解放し、同一プロセス内で GPU VRAM を完全返却する（`7,836.91 → 368.86 MiB`）。

---

## 1. Phase 0: EmbeddingGemma 2（270M テキスト専用 CPU / MRL 256d）＋ 5,000 件検索ベンチ

| 指標 | 実測値 | 評価 |
| :--- | :--- | :---: |
| **ロード時間（pure `transformers`, 警告ゼロ）** | **`10.51 s`**（`sentence-transformers` 二重ロード回避） | PASS |
| **VRAM 増分（ロード前後）** | `1,691 → 1,691 MiB`（**+0 MiB**） | PASS |
| **1 クエリ CPU エンコード中央値** | **`101.21 ms`**（103 件バッチ `4.59 s`） | PASS |
| **日本語正解ペア コサイン類似度 (`n=6`)** | `min=0.8035` / `median=0.8462` | PASS |
| **日本語無関係ペア コサイン類似度 (`n=30`)** | `max=0.6550`（分離マージン **`+0.1485`**） | PASS |
| **Doc-to-Doc 無関係ベースライン** | `median=0.6122` / `max=0.6786` | 校正済 |
| **本番デフォルト閾値（オーバーライドなし）** | `query_sim_floor=0.74`, `query_sim_ceil=0.90`, `rehearsal=0.76`, `doc_floor=0.72`, `doc_ceil=0.94` | PASS |
| **5,000 件 256d ベクトル検索（`kota` 実測）** | **ウォーム中央値 `4.90 ms`**（min `4.40 ms` / max `5.72 ms`、コールドキャッシュ構築 `74.24 ms`） | **PASS (`< 10 ms`)** |

---

## 2. Phase 1: 非ゼロ LoRA Decode 適用・トグル完全復元・KV 空間隔離（Issue #27 / C-1）

上位 8 層 `self_attn.o_proj` に決定論的非ゼロ重み（`r=16, alpha=32, nonzero_scale=0.025`）を持つ実サイズ 328-Linear LoRA をロードし、同一プロンプト・`temperature=0.0` で検証。

| ステップ | `Linear.apply_lora` 実測 (`prefill` / `decode`) | 実測出力 | 判定 |
| :--- | :---: | :--- | :---: |
| Base（LoRA 未装着） | `0 / 0` | `「カフェで読書や好きな音楽を聴きながら、ゆっくりと過ごすこと」をおすすめします。` | 基準 |
| 非ゼロ LoRA ON #1 (`eager_blocks=56`) | **`325 / 4032`** | `「カフェで読書やコーヒーを楽しみながら、のんびりと過ごすこと」をおすすめします。` | **流暢に変化** |
| LoRA OFF (`enable_lora=False, cache_prompt=False`) | **`0 / 0`** | `「カフェで読書や好きな音楽を聴きながら、ゆっくりと過ごすこと」をおすすめします。` | **Base 完全一致** |
| 非ゼロ LoRA ON #2 | **`325 / 4032`** | `「カフェで読書やコーヒーを楽しみながら、のんびりと過ごすこと」をおすすめします。` | **ON #1 完全一致** |
| `unload_lora()` 後 (`eager_blocks=0`) | `0 / 0` | `「カフェで読書や好きな音楽を聴きながら、ゆっくりと過ごすこと」をおすすめします。` | **Base 完全一致** |

* `cache_cleared_on_attach=True`, `decode_lora_applied=True`, `off_zero_lora_calls=True`, `lora_on_differs_from_base=True`, `lora_off_exact_matches_base=True`, `lora_on_recovers_exact=True`, `unload_recovers_base_exact=True`（**全項目 PASS**）。

---

## 3. Phase 2: 完全無色記憶テキストによる静かな感情残照 A/B（Issue #28, #30 / C-2, W-4）

**本番デフォルト閾値のまま（オーバーライドゼロ）**、感情語を一切含まない 100% 無色の記憶テキスト 2 件（`「去年、海辺のカフェで2時間待った。」` / `「春に金沢駅で抹茶パフェを食べた。」`）に対し、同一の中立状態 `state_axes={}` で **残照 OFF（対照群） vs 残照 ON（無言注入群）** を A/B 比較した。

| プローブ | 対照群（Afterglow OFF / `injected=0`） | 実験群（Afterglow ON / 無言注入） | 注入軸・トークン数 |
| :--- | :--- | :--- | :--- |
| 中立雑談（朝の天気） | `おはようございます！窓の外の景色が良いと、それだけで気持ちが晴れますね。穏やかな一日になりそうです。` | 同一出力（誤発火ゼロ） | `{}`（`0 / 0 tok`） |
| 海辺のカフェ（無色記憶） | `「あんなに待った甲斐があったのか、今でも微妙な気持ちです。」` | **`「あんなに待たされるとは思わなかったよ。」`** | `happy=-2.2053, frustration=+1.5567`（`36 / 13 tok`） |
| 金沢駅抹茶パフェ（無色記憶） | `幸せな思い出です。` | **`最高に幸せな気分です！`** | `happy=+2.1264, curious=+1.1192`（`36 / 8 tok`） |

* 生理軸 `sleepy_tone` は永続化時に完全除外され、プロンプト本文に感情ラベル・演技指示を一切書かずに残差ストリーム注入のみで語調が変化した（`neutral_false_trigger_zero=True`, `cafe_on_vs_off_changed=True`, `kanazawa_on_vs_off_changed=True`）。

---

## 4. Phase 3: 2 段 LoRA ＋ 8.4k〜10.1k 高充填裏抽出共存 ＋ `DELETE` ゾンビ排除 ＋ 9.5k 自動リシード（Issue #28, #29, #30）

163 件の Base 記憶（100 事実＋アレルギー＋ノイズ 60 行）＋ 2 段 `r=16` LoRA（VRAM 増分 `+250.12 MiB`）で会話コンテキストを高充填し、以下を連続検証した。

* **高充填 Prefix 生存 × 裏 `MemoryExtractor` 3 連発 (`8,405 tok`)**:
  * 割り込み前 `pre_9k_cached_tokens = 8,192` → 裏で `ADD`（カズキ `7412 → 8080` 上書き・候補 12 件 `584 chars`）・`DELETE`（そばアレルギー撤回・候補 12 件 `715 chars`）・`NONE`（雑談・候補 12 件 `667 chars`）をすべて `enable_lora=False, steering_axes=None` で連続実行 → 直後ターンの **`post_9k_cached_tokens = 8,192`（追い出しゼロ）**・`post_9k_prefill_ms = 1,027.1 ms`・Base 先頭記憶 `白桃ティー` 正答（`prefix_survived_at_9k=True`, `post_9k_base_hit=True`）。
* **`DELETE` ゾンビ記憶ゼロ検証 (`run_idle_maintenance`)**:
  * 削除済み「そばアレルギー」は Base からも `<conversation_summary>` からも完全排除（`base_has_soba=False`, `summary_has_soba=False`）。
  * メンテ直後の質問「食物アレルギーはある？」に対し `「ユーザーの食物アレルギーに関する情報は、記憶に記録されていません。」` と回答（`zombie_free=True`）。
* **上書きクリーンネス＆非破壊 `superseded` 履歴保全**:
  * メンテ後 Base は `9939` 不在・`7412` 不在・`8080` のみ存在し、カズキ質問に **`"8080"`** を単独正答（`kazuki_pred_exact_8080=True`）。
  * SQLite 上は `[(6, 'pin', '9939', 'superseded'), (164, 'pin', '7412', 'superseded'), (165, 'pin', '8080', 'active')]` と履歴が非破壊で保全された。
* **9.5k 自動リシード（`soft_token_limit=9500`）**:
  * `pre_reseed_tokens = 10,100` で自動リシード発火（`reseed_count_after=1`, `reseed_triggered=True`）。リシード直後の Base 先頭質問に **`"白桃ティー"`** をゴースト思考漏れゼロで正答（`post_reseed_base_hit=True`）。

---

## 5. Phase 4: ＋40 日ベキ減衰エポック退避・配布安全・VRAM テレメトリ

* **＋40 日ベキ減衰 (`compute_activation`)**: 退屈な低鮮烈度記憶（`v=0.10`）はエポックから自然退避しつつ SQLite 原本は永久保持され、高鮮烈度記憶（`v=0.95`）はエポック内に残留（`boring_evicted_from_epoch=True`, `boring_retained_in_sqlite=True`, `vivid_retained_in_epoch=True`）。
* **「○○式ゆかり」配布安全 (`export_distribution_snapshot`)**: `memories`・個人名・アレルギー情報・ホワイトリスト外本能キー（`leak_probe`）は一切混入せず、ホワイトリスト内数値キー（`{"sloth": "0.85"}`）のみ出力（`distribution_export_clean=True`）。
* **RTX 3060 12GB VRAM テレメトリ（WDDM スピル完全ゼロ）**:

| 計測時点 | `nvidia-smi` 使用量 | WDDM Dedicated (self) | WDDM Shared (self) | GPU 温度 |
| :--- | :---: | :---: | :---: | :---: |
| ExLlamaV3 ロード直後 | `8,832 / 12,288 MiB` | `7,140.90 MiB` | `76 MiB` | `50℃` |
| 2 段 `r=16` LoRA ロード後 | `9,102 / 12,288 MiB` | `7,410.90 MiB` | `78 MiB` | `52℃` |
| 8.4k〜10.1k 高充填ピーク | **`9,528 / 12,288 MiB`** | `7,836.91 MiB` | **`78 MiB`** | `63℃` |
| `gw.unload()` 実行後 | **`2,060 / 12,288 MiB`** | **`368.86 MiB`** | `78 MiB` | `57℃` |

---

## 6. `kota` 検証環境への追加導入物（掃除・保持判断用メモ）

本検証のため `kota` (`D:\LLM\venv-exl3` / `D:\LLM\hf_cache`) に以下を追加導入した（`torch 2.10.0+cu128` および `exllamav3 1.5.4` は無改変で維持）。不要な場合は下記コマンドで削除可能。

* Python パッケージ（`D:\LLM\venv-exl3`）: `transformers==5.27.1`, `sentence-transformers==6.3.0`（および依存パッケージ）
* HuggingFace モデルキャッシュ（`D:\LLM\hf_cache`）: `google/embeddinggemma-2`（約 1.5 GB）
* 任意削除コマンド例（不要時のみ）:
  ```powershell
  D:\LLM\venv-exl3\Scripts\pip.exe uninstall -y sentence-transformers transformers
  Remove-Item -Recurse -Force D:\LLM\hf_cache\hub\models--google--embeddinggemma-2
  ```
