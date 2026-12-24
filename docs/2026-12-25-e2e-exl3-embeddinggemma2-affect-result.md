# ExLlamaV3 ＋ EmbeddingGemma 2 ＋ SQLite 鮮烈度・感情残照 E2E 実機検証レポート（Round 4 最終厳格検証版）

- **実施日**: 2026-12-25
- **対象ブランチ**: `feat/mvp-exl3-embeddinggemma2-affect-memory`（ベース: `main` `8595e53`）
- **対応 Issue**: `#27`, `#28`, `#29`, `#30`（Round 1 監査全 16 件）＋ `#31`, `#32`（Round 2 監査全 9 件）＋ `#33`（Round 3 監査 1 Warning / 3 Suggestions 全解消）
- **実機環境**: Windows 11 PC `kota` / **NVIDIA GeForce RTX 3060 12GB (WDDM)**（Driver `610.88`, `D:\LLM\venv-exl3` Python 3.11 / `torch 2.10.0+cu128` / `exllamav3 1.5.4`）
- **推論スタック**:
  - **LLM**: `mvp/exl3_gateway.py::ExLlamaV3Gateway`（ExLlamaV3 1.5.4 / `LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw` / FP16 `12,288` Paged KV Global 8L + SWA 40L / 2 段 `r=16` LoRA / 18 層残差フック Mode C `suffix_and_decode`）
  - **埋め込み**: `mvp/embedding_provider.py::EmbeddingGemma2Provider`（`google/embeddinggemma-2` 270M テキスト専用 CPU `float32` / MRL `256` 次元 / pure `transformers 5.27.1` バックエンド）
  - **記憶・制御**: `mvp/memory_store.py` + `mvp/affect_engine.py` + `mvp/extractor.py` + `mvp/orchestrator.py`（本番フルスタック）
- **検証スクリプト**: `mvp/eval_e2e_exl3_emb2_rtx3060.py`（ローカル・`kota` 双方で単体＋並行ストレステスト **22/22 PASS**）
- **一次結果 JSON**: `results/rtx3060_e2e_exl3_emb2_result.json`（総実行時間 **`291.55 s`**）

---

## 0. 実機検証・監査ループで発見・解消した ExLlamaV3 1.5.4 重大課題（Issues #27, #31, #33）

1. **ExLlamaV3 1.5.4 全 96 ブロック（MLP + Global Attention + SWA SlidingAttention）Decode LoRA バイパス修正**:
   * ExLlamaV3 1.5.4 の Gemma 4 12B では、48 層 `GatedMLP`（`bc` / `multi_gu`）・8 層 Global `Attention`（`bc_attn_step` / `multi_qkv` / `multi_qg` / `multi_kv`）に加え、別クラス `exllamav3.modules.sliding_attn.SlidingAttention` 40 層（`bc_swa_step` / `multi_qkv` / `multi_qg` / `multi_kv`）が Decode（`q_len=1`）および短 Prefill（`<= 16〜32 tok`）で `Linear.forward()` → `Linear.apply_lora()` をバイパスしていた。
   * `mvp/exl3_gateway.py` の `_capture_fast_paths()` / `_sync_lora_fast_paths_locked()` で 3 クラス全 96 ブロックを捕捉し、LoRA テンソルを保持するブロックのみ fast-path を解除、`_loras_disabled()`（`enable_lora=False`）および `unload_lora()` 時に自動復元する仕組みを実装した。
2. **`cache_prompt=False` の `PageTable` 完全隔離＆即座解放 (`_ephemeral_uncached_pages`, Issue #33)**:
   * `cache_prompt=False` 実行時のみ `PageTable.allocate_pages` をラップして既存キャッシュヒットを 0 に遮断すると同時に、上流 `Job.hash_completed_page` と `Job.maybe_stash_recurrent` を一時 no-op 化して既存 LoRA-ON ページの同 `phash` 上書き破壊を物理的に防止し、終了時に新規確保ページをオブジェクト参照で直接 `cp.clear()` ＋ `recurrent_cache.prune_stranded()` により即時返却する。
3. **`unload()` での GPU VRAM 完全解放**:
   * フック復元・退避 fast-path クリア・`gen`/`cache`/`model` 参照解放により、同一プロセス内で WDDM Dedicated を `7,774.91 → 360.86 MiB` まで返却する。

---

## 1. Phase 0: EmbeddingGemma 2（270M テキスト専用 CPU / MRL 256d）＋ 5,000 件検索ベンチ

| 指標 | 実測値（一次 JSON 準拠） | 評価 |
| :--- | :--- | :---: |
| **ロード時間（pure `transformers`, 警告ゼロ）** | **`10.37 s`** | PASS |
| **VRAM 増分（ロード前後）** | `1,691 → 1,691 MiB`（**+0 MiB**） | PASS |
| **1 クエリ CPU エンコード中央値** | **`91.47 ms`**（6 件バッチ `288.08 ms`, 103 件バッチ `4,758.54 ms`） | PASS |
| **日本語正解ペア コサイン類似度 (`n=6`)** | `min=0.8035` / `median=0.8462` | PASS |
| **日本語無関係ペア コサイン類似度 (`n=30`)** | `max=0.6550`（分離マージン **`+0.1485`**） | PASS |
| **Doc-to-Doc 無関係ベースライン** | `median=0.6122` / `max=0.6786` | 校正済 |
| **本番デフォルト閾値（オーバーライドなし）** | `query_sim_floor=0.74`, `query_sim_ceil=0.90`, `rehearsal=0.76`, `doc_floor=0.72`, `doc_ceil=0.94` | PASS |
| **5,000 件 256d ベクトル検索（`search_5k_bench`）** | **ウォーム中央値 `5.20 ms`**（min `4.43 ms` / max `6.11 ms`、コールド `27.62 ms`、`top1_match=True`） | **PASS (`< 10 ms`)** |

---

## 2. Phase 1: SWA 層限定 非ゼロ LoRA Decode 全 328 Linear 適用 ＆ `584 tok` 往復クロス LoRA 隔離（Issues #27, #31, #33）

Global Attention 層（`5, 11, 17, 23, 29, 35, 41, 47`）を**意図的に除外**し、SWA `SlidingAttention` 8 層（`36, 38, 39, 40, 42, 43, 44, 46`）の `o_proj` のみに非ゼロ重み（`r=16, alpha=32, nonzero_scale=0.025`）を配置した実サイズ 328-Linear LoRA をロードして検証。

| ステップ | `eager_blocks` | `Linear.apply_lora` (`prefill` / `decode`) | 実測出力 | 判定 |
| :--- | :---: | :---: | :--- | :---: |
| Base（LoRA 未装着） | `0` | `0 / 0` | `「カフェで読書や好きな音楽を聴きながら、ゆっくりと過ごすこと」をおすすめします。` | 基準 |
| SWA 限定非ゼロ LoRA ON #1 | **`96`** | **`325 / 12464`**（`38 step × 328 Linear`） | `「自然のある場所での散策」をおすすめします。\n\n公園や近くの自然に触れながら歩くことで、五感が刺激され、リラックス効果が高まります。` | **SWA Decode で流暢に変化** |
| LoRA OFF (`enable_lora=False, cache_prompt=False`) | `0` | **`0 / 0`** | `「カフェで読書や好きな音楽を聴きながら、ゆっくりと過ごすこと」をおすすめします。` | **Base 完全一致** |
| SWA 限定非ゼロ LoRA ON #2 | **`96`** | **`325 / 12464`** | ON #1 と一字一句完全一致 | **完全再現** |
| `unload_lora()` 後 | **`0`** | `0 / 0` | Base と一字一句完全一致 | **完全復元** |

* **`>= 256 tok` 長プロンプト (`prompt_tokens=584`) 往復クロス LoRA 隔離 (`long_prefix_cross_lora_isolation`)**:
  1. `r_long_on` (`enable_lora=True, cache_prompt=True`) で LoRA-ON ページ `512 tok` をキャッシュ（`long_on_differs_from_base=True`）。
  2. 同一 `584 tok` プロンプトで `r_long_off` (`enable_lora=False, cache_prompt=False`) を実行 → `long_off_cached_tokens=0`, `long_off_matches_base=True`, `free_tokens: 11,776 → 11,776`（**`zero_page_leak=True`**）。
  3. 直後に同一 `584 tok` プロンプトで `r_long_on_after_off` (`enable_lora=True, cache_prompt=True`) を再実行 → **`long_on_after_off_cached_tokens=512`**（元の LoRA-ON ページ無傷保存、`long_on_after_off_preserved_prefix=True`）・**`long_on_after_off_matches_long_on=True`**（キメラ KV 汚染ゼロ）。
* `all_96_blocks_eager=True`, `decode_all_328_linears_per_step=True`, `off_zero_lora_calls=True`, `cache_cleared_on_attach=True`（**全項目 PASS**）。

---

## 3. Phase 2: 完全無色記憶テキストによる静かな感情残照 A/B（Issues #28, #30）

**`SessionOrchestrator` の本番デフォルト設定のまま（閾値・`afterglow_gain=0.85` 含めオーバーライド完全ゼロ）**、感情語を一切含まない 100% 無色の記憶テキスト 2 件に対し、同一の中立状態 `state_axes={}` で **残照 OFF（対照群） vs 残照 ON（無言注入群）** を A/B 比較した。

| プローブ | 対照群（Afterglow OFF / `injected=0`） | 実験群（Afterglow ON / 無言注入） | 注入軸・トークン数 |
| :--- | :--- | :--- | :--- |
| 中立雑談（朝の天気） | `おはようございます！窓の外の景色が良いと、それだけで気持ちが晴れますね。穏やかな一日になりそうです。` | 同一出力（誤発火ゼロ） | `{}`（`0 / 0 tok`） |
| 海辺のカフェ（`去年、海辺のカフェで2時間待った。`） | `「あんなに待った甲斐があったのか、今でも微妙な気持ちです。」` | **`「あんなに待たされるとは思わなかったよ。」`** | `happy=-2.2053, frustration=+1.5567`（`36 / 13 tok`） |
| 金沢駅抹茶パフェ（`春に金沢駅で抹茶パフェを食べた。`） | `幸せな思い出です。` | **`最高に幸せな気分です！`** | `happy=+2.1264, curious=+1.1192`（`36 / 8 tok`） |

* 生理軸 `sleepy_tone` は永続化時に完全除外され、プロンプト本文に感情ラベル・演技指示を一切書かずに残差ストリーム注入のみで語調が変化した（`default_thresholds_used=True`, `neutral_false_trigger_zero=True`, `cafe_on_vs_off_changed=True`, `kanazawa_on_vs_off_changed=True`）。

---

## 4. Phase 3: `9,010 tok` 高充填 × 10 回連続裏タスク（ページリーク 0）＋ `DELETE` ゾンビ排除 ＋ 9.5k 自動リシード（Issues #28–#33）

163 件の Base 記憶＋ 2 段 `r=16` LoRA（VRAM 増分 `+250.12 MiB`）で会話コンテキストを **`9,010 tok`**（`pre_9k_reseed_count=0`, `pre_9k_cached_tokens=8,704`）まで充填し、以下を連続検証した。

* **10 回連続の裏タスク (`cache_prompt=False, enable_lora=False`) 共存とゼロページリーク**:
  * 本番 `MemoryExtractor` 3 回（`ADD` カズキ `7412 → 8080` 上書き・候補 12 件 `584 chars`、`DELETE` そばアレルギー撤回・候補 12 件 `715 chars`、`NONE` 雑談・候補 12 件 `667 chars`）＋アイドル自律思考 7 回＝**計 10 回連続**の裏タスクを実行（`idle_bg_cached_hits=0`）。
  * 前後の空きページ: **`bg_free_tokens_before=3,328 → bg_free_tokens_after=3,328`（`bg_zero_page_leak=True`）**。
  * 直後会話ターン: **`post_9k_cached_tokens=8,960`**（会話 Prefix 退避ゼロ）、`post_9k_prefill_ms=456.41 ms`、Base 先頭記憶 `白桃ティー` 正答（`prefix_survived_at_9k=True`, `post_9k_base_hit=True`）。
* **`DELETE` ゾンビ記憶ゼロ検証 (`run_idle_maintenance`)**:
  * 削除済み「そばアレルギー」は Base からも `<conversation_summary>` からも完全排除（`base_has_soba=False`, `summary_has_soba=False`）。
  * メンテ直後の質問に対し `「ユーザーに食物アレルギーがあるかという情報は、現在の記憶には記録されていません。」` と回答（厳格判定 `"そば" not in pred` で `zombie_free=True`）。
* **上書きクリーンネス＆非破壊 `superseded` 履歴保全**:
  * メンテ後 Base は `9939` 不在・`7412` 不在・`8080` のみ存在し、カズキ質問に **`"8080"`** を単独正答（`kazuki_pred_exact_8080=True`）。
  * SQLite 上は `[(6, 'pin', '9939', 'superseded'), (164, 'pin', '7412', 'superseded'), (165, 'pin', '8080', 'active')]` と履歴が非破壊で保全された。
* **9.5k 自動リシード（`soft_token_limit=9500`）**:
  * `pre_reseed_tokens = 10,095` で自動リシード発火（`reseed_count_after=1`, `reseed_triggered=True`）。リシード直後の Base 先頭質問に **`"白桃ティー"`** をゴースト思考漏れゼロで正答（`post_reseed_base_hit=True`）。

---

## 5. Phase 4: ＋40 日ベキ減衰エポック退避・配布安全・VRAM テレメトリ

* **＋40 日ベキ減衰 (`compute_activation`, `activation_threshold=0.10`)**:
  * 低鮮烈度記憶（`天気メモ`, `vividness=0.25`）: `+40d` 活性度 **`0.0861`**（`< 0.10`）→ エポックから自然退避しつつ SQLite 原本は永久保持（`boring_evicted_from_epoch=True`, `boring_retained_in_sqlite=True`）。
  * 高鮮烈度記憶（`星の下の約束`, `vividness=0.90`）: `+40d` 活性度 **`0.3101`**（`>= 0.10`）→ エポック内に残留（`vivid_retained_in_epoch=True`）。
* **「○○式ゆかり」配布安全 (`export_distribution_snapshot`)**: `memories`・個人名・アレルギー情報・ホワイトリスト外本能キー（`leak_probe`）・非有限数値（`inf`/`-inf`）・半角/全角 NFKC 正規化後の電話／郵便番号／ハイフンなし携帯 PII を完全遮断（`distribution_export_clean=True`）。
* **RTX 3060 12GB VRAM テレメトリ（WDDM スピル完全ゼロ、`torch_max_alloc_mib=7,393.77 MiB`）**:

| 計測時点 | `nvidia-smi` 使用量 | WDDM Dedicated (self) | WDDM Shared (self) | GPU 温度 |
| :--- | :---: | :---: | :---: | :---: |
| ExLlamaV3 ロード直後 | `8,810 / 12,288 MiB` | `7,118.90 MiB` | `76 MiB` | `63℃` |
| 2 段 `r=16` LoRA ロード後 | `9,104 / 12,288 MiB` | `7,412.90 MiB` | `78 MiB` | `60℃` |
| 9k 高充填時 (`9,010 tok`) | `9,458 / 12,288 MiB` | `7,766.91 MiB` | `78 MiB` | `61℃` |
| 高充填ピーク | **`9,466 / 12,288 MiB`** | `7,774.91 MiB` | **`78 MiB`** | `62℃` |
| `gw.unload()` 実行後 | **`2,052 / 12,288 MiB`** | **`360.86 MiB`** | `78 MiB` | `56℃` |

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
