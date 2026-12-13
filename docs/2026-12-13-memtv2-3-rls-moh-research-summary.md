# 2026-12-13 | 設計 | MemTv2.3（v2.3-RLS-MoH）Deep Research 要約・実装仕様とアブレーション計画

## 1. 根本原因の再特定（なぜ単純なマルチヘッド化だけでは解決しないか）
- Gemma 4 12B Global 8層（`H_q=16, H_kv=1, D=512, attention_k_eq_v=True`）における **$N=10$ 崩壊** と **$N=30$ での `gate_fpr=100%`** は、ヘッド数 $G=1$ の単純な容量不足だけでは説明できない。
- **一次 Delta Rule の構造的限界**：日本語類似構文のキー列が形成する強い異方性円錐（ペアワイズ cos 類似度 0.73–0.83; [Ethayarajh, 2019](https://arxiv.org/abs/1909.00512)）に対して一次勾配則（Pure Delta Rule）で書き込むと、書き込みのたびに共通円錐部分空間が直近事実 $v_N$ で上書きされ、仮想ヘッドを $G=4 \sim 8$ に増やしても 1ヘッドあたり実質 1事実（合計 $G$ 事実）しか保持できない。固定の `k_center` や `L_ortho` が効かなかったのも、異方性が単一平均ではなく約 10次元の文脈依存構文部分空間に張られているため。
- **棄権破綻の原因**：`attention_k_eq_v=True`（[Gemma Team, 2026](https://arxiv.org/abs/2607.02770); [Bainsla, 2026](https://arxiv.org/abs/2611.23035)）由来でバリュー空間にも共通平均成分が残るため、記憶更新を改善しても従来の `raw_energy` / `cos_frob` や一次正規化 $z_g^\top q$ では無関係クエリ $q_{\text{ood}}$ に対して出力ノルムが大きく出て誤発火する。

## 2. 最有力アーキテクチャ：`v2.3-RLS-MoH`（5要素の統合）
凍結 4-bit NF4 バックボーン・単一 GPU・200〜1,500 ステップの少データ自己蒸留制約に適合する構成（Global 8層合計 **11.55M パラメータ [+1.48M]**、動的状態サイズ **32.00 MiB fp16** [$S$ 16 MiB + $A$ 16 MiB、対称上三角保存時 24.02 MiB]）：

1. **Block-Woodbury 逐次最小二乗法（RLS / Exact Preconditioned DeltaNet）**（[Pandey & Singh, 2026](https://arxiv.org/abs/2605.11196); [Tumma et al., 2026](https://arxiv.org/abs/2604.21100); [von Oswald et al., 2025](https://arxiv.org/abs/2506.05233)）
   - 各スロット $g \in \{1,\dots,4\}$ に状態行列 $S_g$ と逆正則化キーグラム行列 $A_g = (\lambda I + K_g^\top W_g K_g)^{-1}$（$\lambda=0.1$）を並走保持し、ターン終端にチャンク長 $C=64$ の FP32 Cholesky 解で厳密更新する。
   - 追加の勾配学習ゼロのまま、回転した全異方性主成分の固有値をオンライン白色化できる（対角近似 Diag-PDN は回転した主成分間の結合干渉を消せず $N=30$ で崩壊するため不適）。
2. **非対称直交 LoRA（AsymmetricOrthoLoRA / Tiny-SPRI）**（[Shan et al., 2026](https://arxiv.org/abs/2606.16456); [Ji, 2026](https://arxiv.org/abs/2605.03252); [Zhu et al., 2024](https://arxiv.org/abs/2402.16842)）
   - No-Go だった `k_center` / `q_center` を撤廃。共有ダウン射影 $A$ ＋ 互いに完全直交する $G=4$ 個のアップ射影 $B_g$（QR 分解、$B_i B_j^\top = 0$）を、単位正規化済み `k_nope` に $\rho_k=0.01$、RMS 整合済み `v_nat` に $\rho_v=0.02$ で加算し、Step 0 出力を壊さずに Step 1 から対称性を破り `k=v` 共線性も解除する。
3. **STE スパース書き込みゲート ＋ DoF 均衡化 / ALF ルータ**（[Bengio et al., 2013](https://arxiv.org/abs/1308.3432); [Wang et al., 2024](https://arxiv.org/abs/2408.15664); [Du et al., 2025](https://arxiv.org/abs/2502.13685)）
   - 非重要語（助詞・句読点）の書き込みによる有効自由度 $\mathrm{DoF}_g = D - \lambda \operatorname{tr}(A_g)$ の浪費を防ぐため、`write_bias_init=-4.0`・閾値 `0.05` 未満を厳密ゼロ化する STE スパースゲートを導入。
   - 書き込みスロット選択はターン/スパン一貫 Top-1 とし、学習時は DeepSeek ALF 非勾配バイアス（$\gamma=0.05$、ゼロ中心化）＋ DoF ペナルティ（$\alpha=2.0$）＋ Switch Load-Balancing（$c_B=0.01$）＋ Z-Loss（$c_z=0.001$）＋ $L_1$ スパース損失（$c_{\text{sp}}=0.005$）でルータ崩壊を防止。
   - 推論時は「空スロット優先シード → 全スロット充填後かつ絶対レバレッジ $> 0.88$ かつ DoF 補正 Top1–Top2 ギャップ $> 0.10$ のときのみ Mahalanobis Overwrite、それ以外は最小 DoF スロットへ新規格納」で円錐吸引崩壊を防止。
4. **全記憶ヘッド横断読み出し（Cross-Head Readout）**（[Wu et al., ICLR 2025](https://arxiv.org/abs/2404.15574)）
   - 長距離コピーを担う Retrieval Head は全ヘッドの約 5% に疎に局在するため、GQA 固定割り当て（`m = 16 // G`）を完全廃止。全 16 Qヘッドが全 4スロットを横断参照し、Exact Ridge Leverage $h_{h,g} = 1 - \lambda q_h^\top A_g q_h$ の温度付き Softmax で統合する（1トークン・デコード計算量増は 0.268 GFLOPs ＝ 12B 全体の約 1.1%）。
5. **非空スロット限定 DoF 補正レバレッジマージン棄権 ＋ G1 ヘッド単位出力ゲート**（[Qiu et al., NeurIPS 2025](https://arxiv.org/abs/2505.06708)）
   - $A_g$ から追加行列ゼロで算出する非空スロット限定 6幾何特徴（`max_lev`, `max_exc`, `margin_mean`, `margin_top2`, `neg_entropy`, `frac_pop`）を `hit_mlp`（6→16→1）へ通し、共通円錐成分を代数的に相殺。さらに G1 ヘッド単位シグモイド出力ゲート（初期バイアス `-2.0`）を掛けて通常 Attention 出力と凸結合する。
   - 棄権損失には「4〜16件蓄積済みの状態に対する同ドメイン日本語未登録エンティティ負例（Hard Negative 50%）」が必須。

## 3. 候補 3案の比較

| 項目 | 案A（推奨）：`v2.3-RLS-MoH` | 案B（一次軽量）：`v2.3-MoM-ORF` | 案C（非推奨）：`v2.3-MoS-GDN2` |
| :--- | :--- | :--- | :--- |
| ルーティング | ハイブリッド（Top-1 DoF書込＋全ヘッド横断Leverage読出） | ハイブリッド（Top-1/2疎書込＋MERLIN二次モーメント読出） | 読み出し側 MoS（全スロット密書込＋Dense Router） |
| 状態サイズ (fp16) | **32.00 MiB**（$G=4$, $S+A$） | 32.51 MiB（$G=8$, $S+\mu,\Sigma$） | 16.00 MiB（$G=4$, $S$ のみ） |
| 追加パラメータ | **+1.48M**（計 11.55M） | +3.67M（計 13.73M） | +6.34M（計 16.41M） |
| 少データ時の評価 | **最有力**（オンライン厳密白色化＋レバレッジ棄権） | 言い換え時に ORF が正例類似度も潰す（$N=30$ 33%, FPR 高止まり） | 34B トークン前提のため少ステップで全スロット同質化 |

## 4. 実装前のコードレビュー注意点
1. **STE スパースゲートの Dead Gate 修正**：`w_sparse = w_hard + (w_soft - w_soft.detach()) * mask` は Step 0（`w_soft ≈ 0.009 < 0.05`）で `mask=0` となり勾配が死ぬため、`* mask` を外して `w_hard + (w_soft - w_soft.detach())` に修正し、かつ `aux_info` に `eta_logits` を返して Write-Gate BCE を接続する。
2. **既存ラッパー互換**：`Gemma4MemTv23Manager`（Global 8層管理・`save_states`/`load_states`）を現行 v2.2 と揃えて既存の評価パイプライン（`spot-20`, `scaling_bench.json`）を流用する。

## 5. 実験ブランチ（`exp/1-multihead-routing`）アブレーション計画

| Step | 構成 | ステップ数 | Go 判定基準 |
| :--- | :--- | :---: | :--- |
| **Step 1** | `G=1` のまま **Block-Woodbury RLS ＋ STE スパースゲート**のみ | 200 | $N=1$ 100%、**$N=10 \ge 60\%$**、直近引きずり $<20\%$、Cholesky エラー 0 |
| **Step 2** | **G=4 仮想マルチヘッド（直交LoRA）＋DoF/ALFルータ＋全ヘッド横断読出**（対照 Step 2b: GQA固定） | 200 | 書込エントロピー $\bar{H}_{\text{write}} \ge 0.85$（死滅スロット 0）、**$N=30 \ge 50\%$**（GQA固定比 +20pt）、`k_lora` 類似度 $<0.50$ |
| **Step 3** | **6特徴 `hit_mlp` ＋ G1 出力ゲート ＋ 同ドメイン日本語 Hard Negative 50%** | 400 | $N=30$ 無関係 50件で `gate_fpr` **$\le 10\%$**、`abstain_rate` **$\ge 85\%$**、`AUROC` $\ge 0.92$、$N=10$ 劣化 $\le 5\text{pt}$ |
| **Step 4** | **1,200〜1,500 steps 本学習**（混在＋言い換え上書き＋Hard Negative） | 1,200–1,500 | `spot-20` $\ge 75\%$（basic 7/7）、$N=10 \ge 85\%$、$N=30 \ge 70\%$、$N=50 \ge 55\%$、`gate_fpr` $\le 5\%$、`abstain_rate` $\ge 90\%$、$\Delta_{\text{swap}} > +2.0$ |

## 6. 主要一次ソース
- Variational Linear Attention (Pandey & Singh, 2026): https://arxiv.org/abs/2605.11196
- Preconditioned DeltaNet (Tumma et al., 2026): https://arxiv.org/abs/2604.21100
- MesaNet (von Oswald et al., 2025/2026): https://arxiv.org/abs/2506.05233
- SPRI (Shan et al., 2026): https://arxiv.org/abs/2606.16456
- Ortho-Hydra (Ji, 2026): https://arxiv.org/abs/2605.03252
- Retrieval Heads (Wu et al., ICLR 2025): https://arxiv.org/abs/2404.15574
- Gated Attention G1 (Qiu et al., NeurIPS 2025): https://arxiv.org/abs/2505.06708
- MoM (Du et al., 2025): https://arxiv.org/abs/2502.13685 / SSE (Pan et al., ICLR 2026): https://arxiv.org/abs/2507.16577
- MemT-1.0 (Li et al., 2026): https://arxiv.org/abs/2610.26825
- Gemma 4 Technical Report (2026): https://arxiv.org/abs/2607.02770 / K=V Cache (Bainsla, 2026): https://arxiv.org/abs/2611.23035

