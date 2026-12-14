# MYN-MemTv2 Path A 第2回クリーンルーム4視点再考察レポート（Kill Test 1〜3 完了後）

- **作成日**: 2026-12-14
- **対象構成**: `google/gemma-4-12B-it`（`sliding_window=1024`, 40 SWA + 8 Global 層）＋ Text DB SSOT ＋ Full-48 `q8_0` Prefix KV（`chunk=512`）＋ LSM-Tree デルタ追記 ＋ 棄権校正（LoRA/DPO 案）
- **レビュー手法**: 本チャットの議論経過を遮断し、Kill Test 1〜3 の一次実測データと運用前提（Windows RTX 3060 12GB、定期 Growth LoRA、自然な雑談・CRUD）のみを独立4視点のサブエージェントに提示して再評価。

## 1. 4視点の総括

| 視点 | 現状案への判定 | 最大の指摘 |
| :--- | :--- | :--- |
| **推論システム工学** | 条件付き可（実機未検証） | Windows DWM+CUDA 占有後の実質 VRAM 枠は `10.5–11.2 GiB`。超過時は WDDM が Shared GPU Memory へ無言スピルして 10–30 倍低速化。単一 GPU での裏コンパクション不可。実会話 >1024 tok で SWA リングバッファが Base/Delta 末尾を不可逆上書きするため RAM スナップショット復元が必須。 |
| **エージェント・LoRA 運用** | DPO 方針に強い警告 | 棄権 DPO と定期 Growth LoRA は勾配が衝突（エントロピー抑制 vs 拡張）し、口調平坦化・忘却を招く。`user/assistant` 偽ターン形式は相槌ボット化を招く。`DELETE` は追記 LSM のシロクマ効果で失敗するため即時/アイドル時全量再 Prefill が必要。 |
| **評価・ベンチマーク懐疑派** | 一部未証明 | Kill Test 2 の Text RAG `8.3%` は DB 更新なしの藁人形。静的想起は RAG も `100%`、TTFT 差 50ms は人間知覚外。実会話 2k–4k tok 後ろ付け（SWA 押し出し）、語彙不一致/マルチホップ推論、長文エピソードが未検証。 |
| **ミニマリスト反論者** | 過剰実装の危険 | 確定構成は `llama-server`（`llama.cpp`）標準機能（`-fa on -ctk q8_0 -ctv q8_0 -ub 512 --lora` + `cache_prompt: true`）＋ SQLite 1 ファイル＋薄いオーケストレータで 0 行再現でき、カスタム PyTorch KV/LSM コードは丸ごと不要。 |

## 2. 確定した判断と軌道修正

### 盤石な結論（覆らない事項）
- **Global-8-Only の完全廃止**（SWA 境界外で `6.2–8.3%` へ崩壊）
- **Zero-Train 独立 KV 連結（細粒度・粗粒度 CacheBlend 含む）の完全廃止**（Oracle `100%` に対し `73–76%` に留まりレイテンシも悪化）

### 軌道修正（即座に検証・適用する事項）
1. **DPO 構築前に「スコープ限定プロンプト＋Few-shot 4 例」を検証（Kill Test 4 Part A）**: 10 分で過拒否・未登録漏洩が収まるか判定し、不要なら DPO を回避する。
2. **偽ターン形式を廃止し `<memory_state>` 単一システムブロックへ統一**: 口調汚染を防ぐ。
3. **実会話 2k tok 後ろ付けによる SWA 押し出し検証（Kill Test 4 Part B）**: `Base 3.6k + Delta 0.8k + 20 ターン雑談 (2k+ tok)` でデルタが `W=1024` 外へ押し出された後の上書き優先度・新規想起を測定する。
4. **`DELETE` は追記ではなく全量再 Prefill、コンパクションは Stop-the-World 方式へ切替**。
5. **実装フェーズではカスタム KV コードを捨て、RTX 3060 12GB 実機 `llama-server` 3 要素 MVP へ直行する**。
