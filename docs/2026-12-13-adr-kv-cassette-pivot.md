# ADR-001: 路線 A（Native `DynamicCache` KV 結合カセット）への転換と段階的検証計画

- **日付**: 2026-12-13
- **ステータス**: Accepted（Issue #5 アクティブ路線）
- **関連**: Issue #1（クローズ）, Issues #2–#4（`on-hold`）, Issue #5（`active`）, `docs/2026-12-13-memtv2-3-phase0-diagnostic.md`

## 1. 背景と決定の根拠（Phase 0 実測値）

`google/gemma-4-12B-it`（4-bit NF4, Global 8 Full-Attention 層 `[5, 11, 17, 23, 29, 35, 41, 47]`）上での RLS-MoH 検証および Phase 0 診断プローブ（`results/phase0_diagnostic_result.json`）により、以下が確定した。

1. **RLS-MoH のボトルネックは構造的（再学習・設計変更が必須）**:
   - 書き込み時キーでの復元は **`Oracle-K NN = 100%`** と完全正常だが、推論クエリとの幾何的ズレ（`r_self / r_other_max = 0.875–0.931 < 1.0`）と `k_eq_v=True` の共線性（`cos(K,V) = 0.833–0.958`）により生成精度が伸びない。
   - 生の `max_lev` は格納件数 $N$ (`dof`) に完全交絡しており、`AUROC = 0.0` で棄権ゲートとして機能しない。
   - 解決には `k_eq_v=False`＋非対称 Key/Value 写像＋多事実対照学習＋占有数正規化レバレッジの 3 点同時改修が必要で、実用到達までの学習コスト・検証リスクが高い。
2. **Gemma 4 の正規 Attention 自体は `N=10` で 100%**:
   - Probe 5A（Base Oracle Prompt）は **`N=10` 厳格一致 100%**。
   - 一方 Probe 5C（Zero-Training Global-8 NoPE KV Softmax の**外部加算残差 `h + alpha * attn`**）は **`0%`**。
   - また過去の Layer Check（`2026-12-08`）で、長距離想起は **Global 8 層の KV のみで 20/20 (100%) 成立**することが確認済み。
3. **ベースモデル固有の棄権課題**:
   - `Empty (N=0)` では `G=1 / G=4 / Base` 全てで `external_hallucination = 80%, abstained = 20%` が完全一致。
   - 棄権指示なしの `Base Oracle Unrel10` では同人物・別属性の質問に対して **`memory_leak = 90%`**。

## 2. 決定事項（路線 A アーキテクチャ）

外部加算残差や固定長行列圧縮ではなく、**Gemma 4 12B のネイティブ `past_key_values`（`DynamicCache` / `HybridCache`）に記憶カセットの KV テンソルを正規 Softmax 分母内で結合する着脱式 KV カセット方式**へ移行する。

### 設計上のコア仮説
- **Global-8 限定カセット vs 全48層カセットの比較**:
  - Gemma 4 12B は 48 層のうち 40 層が Sliding-Window（局所 Attention）、8 層のみが Global Full-Attention。
  - Global 8 層のみ KV カセットを保持・注入できれば、10事実（約 205 トークン）あたり **約 3.2 MiB（fp16）/ 約 1.6 MiB（int8）** と極めて軽量にディスク保存・着脱が可能。
  - ただし RoPE 位置整合（Position-ID シフト・Pre-RoPE 保存→装着時 RoPE 適用）と Sliding-Window 層の挙動差を実測で検証する必要がある。
- **2段 LoRA（MYN growth 更新）との両立**:
  - Global 8 層を凍結レーンとして維持（またはカセット単位で再エンコード）すれば、人格 LoRA 更新による座標系ドリフトを回避できる。

## 3. 段階的検証計画（`exp/5-native-kv-cassette`）

### Stage A0: Zero-Training Native KV カセット成立性 & RoPE 整合検証（最優先・学習なし）
- Gemma 4 12B の実キャッシュ構造（`HybridCache` / `DynamicCache` の層別形状・`head_dim`・`num_kv_heads`・RoPE 適用位置）を正確に確認する。
- 以下の 3 方式を同一ベンチマーク（`N=1, 10, 30, 50` + `spot_20`、厳格一致）で比較する：
  1. **Full-48 Prefix KV Cassette**: 記憶テキストを事前エンコードして全 48 層の KV を保存し、質問時に `past_key_values` として連結（RoPE 位置オフセット付き）。
  2. **Global-8 Only Native KV Cassette**: Global 8 層のみ事前 KV を連結し、Sliding-Window 40 層は質問のみ処理（Pre-RoPE 保存→装着時 RoPE 回転を含む）。
  3. **Multi-Cassette Concatenation (`K` 枚の独立エンコード結合)**: 事実を個別/トピック別に独立エンコードした複数カセットを RoPE 位置を詰めて連結した際の精度劣化（Position Shift / Cross-Cassette 干渉）を測定する。
- **Go/No-Go 基準**: `N=10` で **90% 以上**、`N=30` で **80% 以上**、かつ独立カセット連結でも精度が大きく崩れないこと。

### Stage A1: 棄権制御 & 記憶漏洩抑制（Empty / Unrelated 対策）
- 明示的な棄権システムプロンプト＋検索スコア閾値ゲート（Embedding / 類似度によるカセット装着判定）により、`Empty0` の 80% 幻覚と `Unrel10` の 90% 同人物漏洩を抑制する。
- **目標**: `Empty0` / `Unrel30` の棄権率 **85% 以上**、記憶漏洩 **5% 以下**。

### Stage A2: カセット永続化・着脱・上書き更新（Overwrite）
- `.safetensors` 形式でのカセット保存・ロード、複数カセット動的合成、事実上書き（旧カセット差し替え vs 新規追記の優先順位）を検証する。
