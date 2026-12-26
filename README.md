# MYN-MemTv2

> [!IMPORTANT]
> **開発一本化のお知らせ（2026-12-26）**:
> 本リポジトリ（`mvp/`）で実機検証・ハードニング（PR #34 / #35）まで完了した記憶・感情残照・ExLlamaV3 基盤は、MYN 本体リポジトリ **`tyumu/MYN`**（Private）のクリーンアーキテクチャ構成（`ports/`・`core/`・`adapters/`・`application/`）へ移植・一本化しました。
> 今後の本体開発（ホメオスタシス・自律思考ループ・チャネル統合等）は `tyumu/MYN` 側で行い、**本リポジトリは記憶アーキテクチャ R&D および RTX 3060 実機検証ログのアーカイブ**として保持します。

Gemma 4 12B (`google/gemma-4-12B-it`) へ着脱可能な外部長期記憶機構を組み込み・検証するための実験リポジトリです。
自律思考 AI エージェントプロジェクト **MYN (MyuralYukariNetwork)** における長期記憶研究・開発の一環として管理しています。

## 背景と現在の方針（2026-12-13 更新）

- 当初は MemT-1.0（arXiv:2610.26825）を参考に、Gemma 4 12B の Global Full-Attention 8層（`[5, 11, 17, 23, 29, 35, 41, 47]`）へ固定サイズ状態行列 $S$（Delta Rule / RLS-MoH）を並列接続するアプローチ（v1〜v2.3）を検証してきました。
- **Phase 0 診断プローブ（2026-12-13）** の結果、RLS の記憶保持自体は正常（`Oracle-K NN = 100%`）である一方、読出し時の Key–Query 幾何的不整合（`r_self / r_other_max < 1.0`）と `k_eq_v=True` 共線性・生レバレッジの $N$ 交絡（`AUROC = 0.0`）がボトルネックであることが確定しました。
- あわせて Zero-Training Upper Bound 検証で、Gemma 4 12B の正規 Attention は `N=10` で **100%** を達成する一方、RoPE なしの外部加算 KV 残差注入は **0%** に留まることも実証されました。
- これを受け、現在は **路線 A（Issue #5）: Native `DynamicCache` KV 結合による着脱式記憶カセット** を本命として設計・検証を進めています（詳細は `docs/2026-12-13-adr-kv-cassette-pivot.md` を参照）。

## 実験の推移

| バージョン | 日付 | 構成・変更点 | `spot-20` | $N$ スケーリング | 主な所見 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Layer Check** | 2026-12-08 | KV 遮断テスト（学習なし） | 20/20 (Global 8層のみ) | — | 長距離想起は Global 8層のみで 100% 成立 |
| **v1 Smoke** | 2026-12-08 | ランダム初期化 63M + o_proj 0初期化 | 0/20 (0%) | — | 勾配死滅・語彙12語の丸暗記で失敗 |
| **v2 Smoke** | 2026-12-08 | バックボーン Q/K/V + LoRA差分 (10.1M, 4.0 MiB) | **14/20 (70%)** | — | basic 7/7・overwrite 4/5 成立。unrelated/empty で知ったかぶり |
| **v2.1 KT2** | 2026-12-10 | 棄権ゲート `hit_gamma` 追加 | 12/20 (60%) | $N \ge 10$: 0% | empty 崩壊は解消。受動減衰 `alpha` 累積消滅と Q/K 異方性を特定 |
| **v2.2 KT2** | 2026-12-11 | 純粋 Delta Rule (`alpha=1.0`) + 中心化 + 直交化損失 | 12/20 (60%) | $N=1$: 100%, $N=10$: 0% | 単一ヘッド $512 \times 512$ で支配固有ベクトルへ収束し崩壊 |
| **v2.3 Step 1 / 1b** | 2026-12-13 | RLS (`G=1`) + Cholesky 厳密更新 + Hard Gate | 12/20 (60%) | $N=1$: 100%, $N \ge 10$: 0% | `erank(S)` は健全に成長するが `N=10` 崩壊は解消せず |
| **v2.3 Step 2** | 2026-12-13 | RLS-MoH (`G=4` スロット + ルーティング) | 12/20 (60%) | $N=1$: 100%, $N \ge 10$: 0% | `H_write=1.37/1.386` で均等分散するも生成正解率は伸びず |
| **Phase 0 診断** | 2026-12-13 | 5種のゼロ再学習診断プローブ (`L4`, `975.5s`) | 厳格評価で再計測 | `Oracle-K`: 100% / `Real-Q`: 10%→50% | RLS 格納は正常・読出し Q/K ズレと `AUROC=0.0` を特定。路線 A へ転換 |

詳細は `docs/` 以下の各レポートを参照してください。

## ディレクトリ構成

- `memt_*_block.py` — 各バージョンの MemT / RLS-MoH ブロック実装
- `colab_*.py` — Colab GPU での層チェック・学習・Kill Test 2・診断プローブ実行スクリプト
- `dataset_gen*.py` / `eval_metrics.py` / `test_*.py` — 合成データ生成・評価指標・ユニットテスト
- `data/` — 軽量評価ベンチマーク（`spot_20.jsonl`, `dev_200.jsonl`, `scaling_bench.json`）※訓練用 JSONL は `dataset_gen*.py` で生成
- `results/` — 各実験の実測結果 JSON
- `docs/` — 実験レポート・設計方針・ADR（Architecture Decision Record）
- `scripts/` — 実行用シェルスクリプト

## ブランチ・Issue 運用ルール

- **課題管理**：構造改善・実験仮説は GitHub Issues で管理する（現在アクティブ：**Issue #5**、RLS-MoH 系 #2〜#4 は `on-hold` として保持）。
- **実験ブランチ**：`main` は検証済みベースラインを保ち、新しい仮説・実験ごとに `exp/<issue番号>-<短い内容>`（現在：`exp/5-native-kv-cassette`）を切って PR 経由で `main` に記録する。
- **巨大ファイル**：学習済みチェックポイント（`*.pt`, `*.safetensors`）、訓練用大規模 JSONL、実行ログ（`*.log`）は Git にコミットしない。
