# MemTv2.3-RLS-MoH Step 1（Run 1）実測結果と原因診断

- **実施日**：2026-12-13
- **ブランチ / コミット**：`exp/1-multihead-routing`（`3b2d8b9`）
- **モデル / 環境**：`google/gemma-4-12B-it`（4-bit NF4, Global 8層 `[5, 11, 17, 23, 29, 35, 41, 47]`）、Google Colab NVIDIA L4（22.0 GB VRAM）、実行時間 `1,444.9 s`（約 24 分）
- **構成**：`G=1`（`num_slots=1`）、`10,091,816 params`、`8.0 MiB` fp16 state、Block-Woodbury RLS（$\lambda=0.1$）、STE スパース書き込みゲート（`write_bias_init=-4.0`, `write_cut_thr=0.05`, `c_sparse=5e-3`）、200 steps（GA=4）
- **結果 JSON**：`results/memt_v2_3_step1_result.json`

## 1. 実測結果サマリー（Go/No-Go 判定：**No-Go — 書き込みゲート完全不発**）

| 指標 | Step 1 Run 1 実測 | Step 1 Go 基準 | 判定 |
| :--- | :---: | :---: | :---: |
| `spot-20` 総合 | **0/20 (0.0%)** | 参考（v2.2: 60%） | × |
| Scaling $N=1$ | **0/1 (0.0%)** | 100% | × |
| Scaling $N=10$ | **0/10 (0.0%)** | $\ge 60\%$ | × |
| Scaling $N=30, 50, 100, 200$ | **0/20 (0.0%)** | — | × |
| `delta_swap`（Step 50〜200） | **+0.0000** | $> 0$ | × |
| `w_act`（書き込み発火率） | **0.0%**（全 200 steps） | $> 0\%$ | × |
| `erank` / `dof`（全 $N$） | **0.0 / 0.0** | $> 0$ | × |
| Cholesky エラー数 | **0** | 0 | ○ |

### 学習推移（抜粋）
- `wg`（Write-Gate BCE 損失）：Step 25 `3.710` → Step 50 `0.959` → Step 100 `0.284` → Step 200 `0.187`（**正常収束**）
- `lm`：`4.882` → `5.559`（記憶読出が常に 0 のため変化なし）
- `aux`（`c_sparse * w_soft.mean()`）：Step 25〜200 まで一貫して **`0.0000`**
- `w_act`：Step 25〜200 まで一貫して **`0.0%`**

## 2. 根本原因の診断（二次 Dead Gate：`proj_beta` 崩壊）

ログから原因は明確に特定できた：

1. **Step 0 で記憶が完全に切り離されていた**：`write_bias_init=-4.0`（$\eta \approx 0.018$）かつ `proj_beta.bias=0.0`（$\beta = 0.5$）により、初期 $w_{\text{soft}} = \eta \beta \approx 0.009 < 0.05$ となり $w_{\text{sparse}} = 0$・$\mathrm{DoF} = 0$。すると読出側の `pop_mask = (dof > 0.25)` が `False`（`non_empty = 0`）になり、`lm_loss` / `distill_loss` の勾配が記憶行列 $S$ にも $\beta$ にも一切届かなかった。
2. **教師なしの `proj_beta` が `c_sparse` でゼロへ押し潰された**：
   - `proj_eta` は Write-Gate BCE（`wg`: `3.710 → 0.187`）で直接引き上げられた一方、`proj_beta` には BCE 教師がなく、**唯一流れた勾配が `loss_sparse = c_sparse * (eta * beta).mean()` だけ**だった。
   - その結果、$\eta$ が立ち上がる前に `proj_beta` が負領域（$\beta \to 0$）へ完全に潰され、以降は $\eta \approx 0.9$ になっても $w_{\text{soft}} = \eta \beta < 0.05$ のまま 200 steps 終了まで一度も閾値を超えられなかった（`w_act = 0.0%`, `aux = 0.0000`）。

## 3. 次ステップ（Step 1b）の修正方針

RLS アルゴリズム自体はまだ一度も書き込まれておらず未検証の状態。以下の 3 点のみ修正して Step 1b を再走する：

1. **`proj_eta` / `proj_beta` の初期バイアスを v2.2 実績値へ戻す**：`write_bias_init = -2.0`（$\eta \approx 0.12$）、`beta_bias_init = +1.0`（$\beta \approx 0.73$）とし、初期 $w_{\text{soft}} \approx 0.088 \ge 0.05$ で Step 1 から確実に書き込み・$\mathrm{DoF} > 0.25$・`lm_loss` 勾配開通を成立させる。
2. **`loss_sparse` を `proj_beta` に掛けない（`eta.mean()` のみ、または `c_sparse = 0.0`）**：非重要トークンの $\eta \to 0$ 抑制は既に Write-Gate BCE（`wg`）が担っているため、`c_sparse` による $\beta$ 崩壊を根絶する。
3. **学習ログに `eta_max` / `beta_mean` / `w_soft_max` を追加**：次回以降はゲート内部の値を 25 step ごとに即座に視認できるようにする。

