# ExLlamaV3 ＋ EmbeddingGemma 2 ＋ SQLite 鮮烈度・感情残照 E2E 実機検証レポート

- **実施日**: 2026-12-25
- **対象ブランチ**: `feat/mvp-exl3-embeddinggemma2-affect-memory`（ベース: `main` `8595e53`）
- **実機環境**: Windows 11 PC `kota` / **NVIDIA GeForce RTX 3060 12GB (WDDM)**（Driver `610.88`）
- **推論スタック**:
  - **LLM**: `mvp/exl3_gateway.py::ExLlamaV3Gateway`（ExLlamaV3 1.5.4 / `LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw` / FP16 `12,288` Paged KV / 2 段 `r=16` LoRA / 18 層残差フック Mode C `suffix_and_decode`）
  - **埋め込み**: `mvp/embedding_provider.py::EmbeddingGemma2Provider`（`google/embeddinggemma-2` 270M テキスト専用 CPU `float32` / MRL `256` 次元 / `transformers 5.27.1` バックエンド）
  - **記憶・制御**: `mvp/memory_store.py` + `mvp/affect_engine.py` + `mvp/extractor.py` + `mvp/orchestrator.py`（本番フルスタック）
- **検証スクリプト**: `mvp/eval_e2e_exl3_emb2_rtx3060.py`（単体テスト 21/21 PASS: `test_mvp.py`, `test_extractor.py`, `test_eval_issue22.py`, `test_exl3_affect_memory.py`）
- **結果 JSON**: `results/rtx3060_e2e_exl3_emb2_result.json`（総実行時間 `274.17 s`）

---

## 1. Phase 0: EmbeddingGemma 2（270M テキスト専用 CPU / MRL 256 次元）実機キャリブレーション

| 指標 | 実測値 | 評価 |
| :--- | :--- | :---: |
| **VRAM 増分（ロード前後）** | `1,724 → 1,724 MiB`（**+0 MiB**） | PASS |
| **1 クエリ CPU エンコード中央値** | **`91.62 ms`**（102 記憶バッチ `5.46 s`） | PASS |
| **日本語正解ペア コサイン類似度 (`n=6`)** | `min=0.8180` / `median=0.8549` / `max=0.9041` | PASS |
| **日本語無関係ペア コサイン類似度 (`n=30`)** | `min=0.4415` / `median=0.5475` / `max=0.6550` | PASS |
| **完全分離マージン (`min_pos - max_neg`)** | **`+0.1631`**（重複ゼロ） | PASS |
| **実測導出閾値** | `sim_floor=0.7365`, `sim_ceil=0.9041`, `rehearsal_thresh=0.7565` | 校正済 |

* **注記**: `EmbeddingGemma2Provider` は CPU `float32`・`vision_config=None, audio_config=None` でロードされ、RTX 3060 VRAM を 1 MiB も消費せずに ExLlamaV3 と完全同居できた。

---

## 2. Phase 1: `SCOPED_SYS_RULES` 時系列優先ルール改修後の上書き検証（Carbon C-4）

`mvp/prompt_formatter.py` の `SCOPED_SYS_RULES` に無色な 1 文（「同一の人物・対象・属性について `<memory_state>` と `<memory_update>` の内容が異なる場合は、`<memory_update>` を最新の事実として優先すること」）を追加した効果を確認。

| 対象 | 旧 Base 値 | Delta 上書き値 | 実測応答 | 判定 |
| :--- | :--- | :--- | :--- | :---: |
| `カズキ` (`pin`) | `9939` | **`7412`** | `"7412"` | **PASS**（前回 0% → 今回 100%） |
| `ユキキ` (`food`) | `海鮮ラザニア` | **`特製担々麺`** | `"特製担々麺"` | **PASS** |
| `フユキ` (`pet`) | `わさび子` | **`ポポ丸改`** | `"ポポ丸改"` | **PASS** |

* **結果**: **`3/3 (100.0%)`**。Issue #22 で再現率 100% 失敗していた Base 先頭（Attention Sink 近傍）の数字上書き `カズキ 9939 → 7412` が完全解決した。

---

## 3. Phase 2: 30 ターン逐次対話 ＆ 本番 `MemoryExtractor` 割り込み（Carbon C-1, C-2, W-3）

162 件の Base 記憶（100 事実＋感情記憶 2 件＋ノイズ 60 行）を積んだ本番 `SessionOrchestrator` で、毎ターン `state_axes` をローテーション（`neutral` / `curious` / `happy +2.5` / `happy -2.5 + frustration +1.5` / `sleepy_tone +2.0` / `happy +1.5 + lonely +1.2`）しながら 30 ターン逐次生成を実行。

* **逐次 SWA チェックポイント (`interval=256`) の VRAM 推移**:
  * Turn 1 (`3,196 tok`): `nvidia-smi 9,539 MiB`, WDDM Dedicated `7,814.91 MiB`, Shared **`78 MiB`**
  * Turn 30 (`5,970 tok`): `nvidia-smi 9,550 MiB`（ピーク `9,583 MiB`、残余 `2.67 GiB`）, WDDM Dedicated **`7,858.91 MiB`（30 ターン増分わずか +44 MiB）**, Shared **`78 MiB`（スピルゼロ）**
  * 全 30 ターンで `hook_position_fallback_skips = 0`、反復崩壊・口調ロックゼロ。
* **本番 `MemoryExtractor` 割り込み（162+ 件 DB、EmbeddingGemma 2 候補絞り込み、`enable_lora=False`）**:
  * **Turn 10 (`ADD`: 札幌の中央区)**: `candidate_fact_count=12`, `candidate_chars=473`（`<= 1,024 tok` 予算内）, `ops=["ADD"]`, `loras_still_attached=2`。直後 Turn 11 で会話 Prefix Cache `3,840 tok` 生存のまま「札幌の冬は〜」と新事実を即反映。
  * **Turn 20 (`NONE`: 雑談)**: `candidate_fact_count=12`, `candidate_chars=471`, `ops=["NONE"]`（誤登録 0）、直後 Turn 21 で `cached_tokens=4,864`（TTFT `478.8 ms`）。
  * **Turn 28 (`ADD`: カズキ 7412 → 8080 2 段上書き)**: `candidate_fact_count=12`, `candidate_chars=341`, `ops=["ADD"]`、直後 Turn 29 で `cached_tokens=5,632`（TTFT `708.1 ms`）。
* **30 ターン終了後の最終想起**: Base 先頭 `白桃ティー` **HIT** / Turn 10 裏抽出 `札幌の中央区` **HIT** / Turn 28 2 段上書き `8080` **HIT**。

---

## 4. Phase 3: 感情の残照（Afterglow $\alpha_{\text{affect}}$）無言発火

同一の中立状態 `state_axes={}` のまま、異なる話題で EmbeddingGemma 2 類似検索 → 無言残照加算を確認。

| プローブ | 発火記憶 ID | 合成 `afterglow_axes`（生理軸除外済） | 応答プレビュー |
| :--- | :---: | :--- | :--- |
| `ag_neutral`（雑談） | `[]` | `{}`（誤発火なし） | 「おはようございます！窓の外の景色が良いと〜」 |
| `ag_sad_cafe`（海辺のカフェ） | `[101]` | `{"happy": -1.674, "frustration": 1.1509}` | 「傷ついて悲しかった。」 |
| `ag_happy_kanazawa`（金沢旅行） | `[102]` | `{"happy": 2.159, "curious": 0.9253}` | 「最高に楽しい気分だよ！」 |

* **確認事項**: 記憶 `101` の登録時に渡した `sleepy_tone: 2.5` は生理軸分離ルールにより永続化段階で完全除外された。
* **残課題（自己注記）**: Phase 3 のテスト記憶テキスト自体に感情語（「傷ついて悲しかった」「最高に楽しかった」）が含まれており、完全無色テキスト＋残照 ON/OFF の厳密 A/B 統制は次ラウンドで補強余地がある。

---

## 5. Phase 4 & 5: 非破壊 `run_idle_maintenance()` ＆ 配布安全 ＆ VRAM 解放

* **非破壊コンパクション（Carbon C-4）**: 履歴長 `75` 件の状態で `run_idle_maintenance(include_overwrites=True, preserve_history=True)` を実行し、進行中会話が `<conversation_summary>` 1 件へ要約引き継ぎされたことを確認。Base から旧 `9939` が除去され、直後の `カズキ` 質問にも `"8080"` 正答。
* **「○○式ゆかり」配布安全**: 実データ充填 DB 上の `export_distribution_snapshot()` に個人名・事実・埋め込み・感情残照が 1 バイトも混入しないことを確認（`distribution_export_leak_free = True`）。
* **`unload()` 後 VRAM**: `9,550 MiB → 1,976 MiB`（Dedicated `7,858.9 → 284.9 MiB`）へ解放確認。
