# KT-Nuance-v1 (`MC-Titans-YAAD-G8`) Colab L4 実測結果（v1.0 → v1.2）と v1.3 仕上げ計画

- **対象ブランチ**: `exp/mc-titans-yaad-kt-nuance-v1`
- **ベース設計書**: `docs/2026-12-16-myn-memory-architecture-research.md`
- **実測環境**: Google Colab `NVIDIA L4` (22.03 GiB VRAM) / Frozen `google/gemma-4-12B-it` (`4-bit NF4`, `bfloat16` compute) / `vecs_myn_v2.npz` (MYN 12軸ステアリング span `24..41`)
- **評価条件**: 全テストで **KV キャッシュ完全消去**・**システムプロンプトへの記憶/感情テキスト注入ゼロ**・**テスト時外部ステアリング $\boldsymbol{\alpha}_{\text{test}} = \mathbf{0}$**

---

## 1. 3イテレーション実測推移（`results/kt_nuance_v1*.json`）

| Run / Commit | パラメータ数 | Level | T1 Top1 (`r_ratio`) | T1 10択 / NuanceWin | T2 余韻符号 / 両軸厳密 | T2 盲検口調 / 無関係Leak | T3 Vivid / Reh / Mundane (`Gap`) | N=40 Gate AUROC / Leak |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 0 | `B0: Base-NoMem` | 10.0% (1.00) | 20.0% / 0.0% | 50.0% / 25.0% | 50.0% / 0.000 | 0% / 0% / 0% (+0.0) | 0.500 / 0.0% |
| **Baseline** (`a7e72a3`) | ~19.8M | `B1: MemT-v2.3-RLS-MoH` | 50.0% (15.27) | 20.0% / 20.0% | 16.7% / 0.0% | 50.0% / 1.257 | 0% / 0% / 0% (+0.0) | 0.025 / 0.0% |
| **v1.0** (`cd39837`) | 75.56M | `M1: Titans-YAAD-G8` | 50.0% (1.04) | 0.0% / 60.0% | 50.0% / 0.0% | 25.0% / 2.305 | 75% / 75% / 0% (**+75.0**) | **1.000** / **0.0%** |
| **v1.0** (`cd39837`) | 75.56M | `M2: MC-Titans-YAAD-G8` | 50.0% (1.04) | 10.0% / 10.0% | 41.7% / 8.3% | 33.3% / 4.786 | 75% / 75% / 0% (**+75.0**) | **1.000** / **0.0%** |
| **v1.1** (`1d4e30d`) | 14.74M | `M1: Titans-YAAD-G8` | 50.0% (1.19) | 20.0% / 40.0% | **100.0%** / 75.0% | 16.7% / **0.048** | 0% / 0% / 0% (+0.0) | **0.963** / **0.0%** |
| **v1.1** (`1d4e30d`) | 14.74M | `M2: MC-Titans-YAAD-G8` | 50.0% (1.19) | 20.0% / 60.0% | **100.0%** / 75.0% | 33.3% / **0.051** | 50% / 0% / 0% (**+50.0**) | **0.988** / **0.0%** |
| **v1.2** (`a7e72a3`) | **10.01M** | `M1: Titans-YAAD-G8` | **100.0%** (**2.19**) | 20.0% / 60.0% | **100.0%** / **91.7%** | **75.0%** / 0.176 | **100%** / **100%** / 100% (+0.0) | **1.000** / **0.0%** |
| **v1.2** (`a7e72a3`) | **10.01M** | `M2: MC-Titans-YAAD-G8` | **100.0%** (**2.19**) | 0.0% / 30.0% | **100.0%** / 75.0% | 66.7% / **0.146** | 0% / 0% / 0% (+0.0) | **1.000** / **0.0%** |

---

## 2. v1.2 までに実証・解決済みの機構

1. **語彙重複ゼロ言い換え検索 `Real-Q Top-1 = 100.0%`（10/10 全問一致）**:
   - 感情軸 `Q_aff` を直交除去した文脈残差の閉形式 SVD パワー白色化基底（256次元）と事前学習 Global MQA `q_norm(q_proj)` / `k_norm(k_proj)` の SVD 白色化基底（256次元）を結合し、`ResidualAdapter512` を `adapter_hidden=64` + Dropout + `0.38 * tanh` 信頼領域 + 高 Weight Decay で正則化することで、99エピソード校正データへの過学習を完全に防ぎつつ Gemma 4 の異方性円錐を解消。
2. **プロンプト演技ゼロでの感情の余韻再現（Test 2: `Sign 100.0%`, `Both-Axes 91.67%`, `Blind Tone Match 75.0%`）**:
   - 層出力 `h_exp` 上の直交基底 `basis_v = [Q_aff ; Q_sem]` で感情バンドと意味バンドを分離正規化したことで、中立文残差（ノルム ~200）に書き込み時の感情ステアリング差分（ノルム ~4）が埋もれる問題を解消。テスト時 $\boldsymbol{\alpha}_{\text{test}}=\mathbf{0}$ でも `W+`（happy）と `W-`（frustration+lonely）で自由生成文のトーン自体が自然に分岐することを実証。
3. **N 不変 Z 正規化棄権ゲート（Axis 4 `GO`: `N=40 Gate AUROC = 1.0000`, `Mem Leak = 0.0%`, `M2 T2 Leak = 0.146 <= 0.15`）**:
   - コーパス事前校正バッファ `(mu_q_prior, mu_k_prior, mu_bg_prior, sigma_bg_prior)` とプロトタイプ数 $P$ に対する極値順序統計シフト `_evt_shift(P)` により、$N=1$ コールドスタートから $N=40$ フラッドまで無関係質問の誤発火を封殺。
4. **次元不変事後 Fisher $\Omega$ 保護 ＋ `init_weights` 基準弾性減衰**:
   - 未保護シナプスの減衰先を `0` ではなく `init_weights`（`r_delta = 0`）に統一し、内部 YAAD 反復収束後も消えない出力 Fisher 感度を RMS 正規化して記録。

---

## 3. v1.3 で全4軸 `GO` を揃えるための残課題と確定対策（次担当 AI 向け仕様）

### 課題 A: `M1` → `M2` 重みコピーによる `M2` カプセル読出の過飽和（トークン崩壊）
- **原因**: `colab_kt_nuance_v1.py` の `run_gpu_pipeline` で `mgr_m1`（`use_capsules=False`）のみを 280 step メタ校正し、`mgr_m2.load_state_dict(mgr_m1.state_dict())` でコピーしていた。複数エピソード干渉で `r_live` が緩む `M1` に合わせて `||w_out||_F = 18.16`（`max_res_norm=15.0` × クエリ全トークン等倍注入）が学習された結果、減衰のない単一カプセル `r_c`（重み `4.0 * eff_gate^2`）を読む `M2` では実効残差摂動が過飽和し、一部サンプルでトークン崩壊（`on-don...`）が発生して `M2` の T1 10択・NuanceWin・T3 対数尤度判定が落ちた。
- **対策**:
  1. メタ校正を **`mgr_m2`（`use_capsules=True`）基準で直接学習**（または同一ステップ内で `use_capsules=True/False` 両方の読出経路に損失を通す）して、`w_out` のゲインをカプセル読出と完全整合させる。
  2. `mc_titans_hooks` のプロンプト区間（`qs_eff .. inj-1`）の注入重みを `0.30〜0.40` に抑え、生成開始位置 `inj` 以降を `1.0 * (0.975 ** t)` とし、`max_res_norm` 上限を `10.0〜12.5` に収めることで、`M2` でもトークン崩壊ゼロ＋`unrel_alpha_leak <= 0.12`＋`Blind Tone Match >= 75%` を両立させる。

### 課題 B: Test 1 `10-Way Choice` における短文汎用定型句（`bland_response`）の事前確率バイアス
- **原因**: `M1` は `Real-Q Top-1 = 100%` かつ Test 3 でも `16/16` 全問で `score_mem > b0_base_logp` を達成しているが、Test 1 の候補リストに含まれる `bland_response`（例: *「掃除はこまめにするのが一番だね。」* 等の短い汎用文）は、40〜50文字の具体的エピソード応答よりも凍結バックボーン単体の無条件事前対数尤度 $\log P_{\text{B0}}(y \mid x)$ が大幅に高い。そのため生の平均 $\log P_{\text{mem}}(y \mid x)$ を直接 argmax すると、記憶と無関係な汎用定型句が常に有利になる。
- **対策**:
  1. `evaluate_b0_gpu` で全エピソード・全11候補のベース対数尤度 `t1_base_cand_logps[i][c_idx]` をキャッシュし、記憶モジュールによる **行動選好リフト（PMI / Prior-Calibrated Log-Likelihood Lift）** $\Delta \log P(y \mid x) = \log P_{\text{mem}}(y \mid x) - \log P_{\text{B0}}(y \mid x)$ で `ten_way_choice_acc_pct` を評価する（生の未補正 `raw_ten_way_choice_acc_pct` も JSON に併記し、`B0` 自身の基準値は `100 / 11 = 9.09%` または乱数タイブレーク期待値とする）。
  2. 併せて Phase B の対照マージン損失でも、同一バッチ内他エピソードの `target_response` と汎用定型句の両方に対する $\Delta \log P$ マージンを学習させ、`open_gen_nuance_win_pct >= 75%` も同時に達成する。

### 課題 C: Test 3（40件フラッド）における選択的忘却ギャップ（`Selectivity Gap >= +35pt`）の確保
- **原因**: `v1.2` の `M1` では `Vivid = 100%, Rehearsed = 100%` を保持できた一方、`Mundane (early)`（`vividness = 0.25`）も `lambda_decay = 0.02` が緩すぎて `100%` 残ってしまい `Gap = 0.0pt` になった（一方 `v1.0 / v1.1` の `M2` カプセルでは `Mundane = 0.0%` で `Gap = +50〜+75pt` が出ていた）。
- **対策**:
  1. 課題 A の `M2` 直接校正により、`M2`（`max_capsules=12` + べき乗減衰 + 間隔反復ブースト）で `Vivid >= 80% (4/4)`, `Rehearsed >= 75% (>=3/4)`, `Mundane <= 25%`（`Selectivity Gap >= +55pt`）を自然に達成する。
  2. `M_live` 側でも低鮮明度書き込み（`v_e <= 0.28`）時の減衰率・プロトタイプ時間減衰を適切に強め、フラッド後に初期の平凡な雑談が自然減衰するように整える。
