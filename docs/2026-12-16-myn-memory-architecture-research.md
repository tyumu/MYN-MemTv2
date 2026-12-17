# MYN 記憶アーキテクチャ技術研究・方針策定レポート
**作成日**: 2026-12-16  
**対象モデル**: `google/gemma-4-12B-it`（48層 = 40 SWA層 `w=1024` + 8 Global Full-Attention層 `[5, 11, 17, 23, 29, 35, 41, 47]`）  
**最終実機枠**: RTX 3060 12GB（12GB VRAM 枠・推論ランタイム制約解除）  
**既存比較基準**: `tyumu/MYN-MemTv2`（`mvp/` 実用ベースライン・`MemT v2.3-RLS-MoH` Phase 0 診断プローブ結果・MYN 感情ステアリング `vecs_myn_v2.npz` / 鮮度冪則校正 `2026-10-13`）

---

## 0. エグゼクティブ・サマリー（結論の全体像）

`MYN-MemTv2` の過去実験（v1〜v2.3 Phase 0、および Stage A0.5 KV カセット検証）と、2025〜2026 年の Test-Time Memorization / Continual Learning 研究（**Titans / Titan-Llama**, **MIRAS [YAAD / MONETA]**, **In-Place TTT / TTT-E2E**, **Memory Caching [SSC]**, **Google Sleep**）を突き合わせた結果、MYN が目指す「丸暗記ではなく意味・ニュアンス・関係性の余韻を重み空間で持ち、プロンプト演技ゼロで定着・忘却する記憶」の最適解は以下の **3層ハイブリッド構成（`MC-Titans-YAAD` ＋ `Sleep Orthogonal Growth LoRA`）** に収束する。

1. **なぜ `MemT v2.3` は壁にぶつかり、どう突破するか**:
   - `MemT v2.3-RLS-MoH` の `N=10` 崩壊は容量不足ではなく、① **Gemma 4 特有の `attention_k_eq_v=True` + MQA に引きずられた $K \approx V$ 共線性（`cos(K,V)=0.83〜0.96`）**、② **同一トークン位置 $k_t \to v_t$ の線形行列回帰による「文脈キーと体験値の時間的ズレ（`Oracle-K 100%` vs `Real-Q 50%`）」と「線形重畳による意味混色（白桃ティー→メロンソーダ）」**、③ **占有数 $N$ に完全交絡した生レバレッジ棄権ゲート（`AUROC=0.0`）** の 3 点が真因である。
   - 正確な固有名詞・予定のピンポイント検索を `mvp/`（手帳層）へ分離したことで重み記憶の役割は明確になったが、**線形行列メモリ $S$ のままでは複数の感情エピソードも線形平均化されて「無難な平均ニュアンス」に潰れる**。メモリ本体を **非線形 MLP 高速重み（Titans 型）** へ引き上げ、かつ **`k_native=v_native` への相乗りを廃止して Pre-Attention 残差からの非対称非線形射影へ切り替える** ことが突破口になる。
2. **覚醒層（オンライン記憶）の選定**:
   - **採択アーキテクチャ**: **`MC-Titans-YAAD-G8`**  
     凍結 Gemma 4 12B の **Global 8 層** に対し、並列残差ブランチとして **(a) 非対称 2層 MLP 球面白色化アダプタ（$\psi_Q, \psi_K, \psi_V$ + ゼロ初期化 $W_{\text{out}}$）**、**(b) YAAD（Huber 損失）＋ Surprise Momentum ＋ シナプス保護トレース $\boldsymbol{\Omega}$ でオンライン更新される 2〜3層非線形 Fast-MLP（$\mathcal{M}_{\text{live}}$）**、および **(c) Memory Caching（SSC: 鮮烈エピソードの軽量高速重みカプセルプール $K=8\sim 16$ 個）** を結合する。
   - **最大の特徴**: 書込み時のターゲット表現 $\mathbf{v}_\ell$ には、その瞬間に MYN の残差ストリームを流れている **12軸感情ステアリング済みの隠れ状態** が自然に刻まれる。これにより、文脈消去後かつ現在のステアリングが中立（$\boldsymbol{\alpha}=\mathbf{0}$）に戻った後でも、話題が想起されると **当時の意味的文脈と感情の余韻（微細な態度・温度感のシフト）がプロンプト記述ゼロで Global 8 層の残差に直接再注入される**。
3. **鮮烈さ・忘却・想起リハーサルの数理**:
   - **鮮烈さ $V_e \in [0,1]$** を「MYN 内部状態・ステアリング変位 $A_e$」と「2階層の予測誤差 $U_e$（バックボーン NLL 超過 ＋ Fast-MLP 内部の連想予測誤差＝信念更新ショック）」の乗法的シナジーで定義（テキスト自己申告ゼロ）。
   - Fast-MLP 内では **EWC 型のシナプス重要度 $\boldsymbol{\Omega}$ 付き弾性保持則（MIRAS Retention）** により「雑談 100 ターンで朝の鮮烈な記憶が洗い流される問題」を防ぎ、カプセル層では MYN 校正済みの **冪則減衰 `(1 + dt/2)^-0.35` ＋ 間隔効果（Spacing Effect）付き想起リハーサル強化 ＋ 再固定化（Reconsolidation）** を駆動する。
4. **睡眠層（長期定着）と崩壊ガード**:
   - Google **Sleep** フレームワークの *Knowledge Seeding + Counterfactual Dreaming* を採用。覚醒メモリを載せた自身を **Teacher**、覚醒メモリを外し新規直交低ランク枠 **$\Delta L_{\text{night}}$（Orthogonal Growth LoRA）** を足した自身を **Student** として、「丸暗記ではない言い換え・派生シチュエーション（Dream Cues）」上で隠れ状態＋Top-64 KL 蒸留を行い、完了後に覚醒メモリをリセットする。
   - **MYN 固有の最重要ガード**: 睡眠蒸留時に「眠気（`sleepy_tone`）等の生理系一時ステアリング成分」を差し引く **生理ステアリング分離蒸留** と、128 問アンカー KL 上限・12軸中立バイアス上限・Activation-Aware SVD ランク上限（$R_{\max}=48$）による自動ロールバックで、進行性の能力崩壊と人格ドリフトを構造的に封じる。

---

## 1. 覚醒層（オンライン記憶）の最有力アプローチ比較と選定

### 1.1 ベースモデル構造評価：なぜ Gemma 4 12B（40 SWA + 8 Global）が最適か

他モデル（Qwen3-14B、Llama-3 系、Mamba/Hybrid SSM 系）との構造比較を行っても、**MYN の記憶研究基盤として `google/gemma-4-12B-it` を主軸に据える優位性は極めて高い**。

- **長距離意味経路の極端な局在性（実測裏付け済み）**: `MYN-MemTv2` の Layer Check（2026-12-08）および Stage A0.5（2026-12-14）で実証された通り、40 層の SWA（`sliding_window=1024`）を `<bos>` 以外すべてマスクしても、**わずか 8 層の Global Full-Attention 層（`[5, 11, 17, 23, 29, 35, 41, 47]`）だけで長距離想起が 90〜100% 成立する**。
- **計算量・VRAM 効率が全層 Dense Attention モデルの 4〜6 倍**: Qwen3 や Llama-3 のような全 36〜48 層 Full-Attention モデルでは Retrieval Head が全層に分散するため、後付けメモリも 16〜32 層へ挿入する必要がある。Gemma 4 12B は「直近 1,024 トークンの構文・会話テンポは 40 層の SWA が担い、1,024 トークン超の意味統合は 8 層の Global 層だけを通る」という明確な機能分業が事前学習で完成しているため、**8 層（あるいは中間 6 層 `[11, 17, 23, 29, 35, 41]`）へのメモリ装着だけでモデル全体の長期意味空間を完全に掌握できる**。
- **既存 MYN 資産との連続性**: 12軸の感情 Activation Steering（`vecs_myn_v2.npz`）と自己テレメトリ状態ループが既に Gemma 4 12B 上で較正・成立しており、重み記憶の出力空間と感情ベクトル空間を同一の残差座標系で直結できる。
- **唯一の構造的罠（`attention_k_eq_v=True` + MQA `H_kv=1`）**: これだけは `MemT v2.3` のように `k_native, v_native` を流用しようとすると致命傷になるため、次節の方法で完全にバイパスする。

---

### 1.2 候補アーキテクチャ 5 方式の徹底比較

| 評価軸 | ① In-Place TTT<br>(ICLR 2026: 既存 MLP $W_{\text{down}}$ 高速重み化) | ② 線形行列メモリ改良<br>(`MemT v2.3` RLS-MoH + 非線形 Q/K) | ③ Titan-Llama 単体<br>(並列 3層非線形 Fast-MLP + $\ell_2$ TTT) | ④ Titans + MIRAS<br>(並列 Fast-MLP + YAAD/MONETA) | ⑤ **推奨: `MC-Titans-YAAD-G8`**<br>(④ + Memory Caching [SSC]) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **記憶本体の表現力** | 高（バックボーン FFN 自体を更新） | **低（読出し $S^\top \phi(q)$ が線形超平面）** | **高（非線形 MLP が局所アトラクタを形成）** | **高（非線形 MLP アトラクタ）** | **最高（連続 Fast-MLP ＋ 鮮烈エピソード分離カプセル）** |
| **ニュアンス・関係性の余韻保持** | △（文脈全体のトーンは乗るが対象別の分離が甘い） | ×（同テーマ複数記憶が線形平均化され混色） | ○（文脈×感情の非線形バインディングが可能） | ◎（外れ値に壊されず微細な態度差を保持） | **◎（雑談ストリームと鮮烈体験が干渉しない）** |
| **凍結・4bit 量子化との親和性** | **×**（4bit $W_{\text{down}}$ は直接更新不可。FP16 複製で +900 MiB、LoRA 化すると線形に退化） | ◎（32 MiB 状態 + 軽量アダプタ） | ◎（Fast-MLP 8層で FP32 でも 25〜50 MiB） | ◎（同左 + $\boldsymbol{\Omega}$ 保持で +25 MiB） | **◎（合計 +90〜130 MiB で RTX 3060 12GB 余裕）** |
| **無関係発話での非干渉・棄権** | **×**（全トークンが変容した FFN を通るため常時ドリフト） | ○（出力ゲート $\lambda(q)$ で遮断可能、ただし生 lev は破綻） | ○（並列ブランチなので $\lambda(q)\to 0$ で完全無改造に戻る） | ◎（YAAD で雑談ノイズ書込み自体を抑制） | **◎（正規化プロトタイプ照合ゲートで $N$ 非交絡棄権）** |
| **1日内の鮮烈記憶の保護・リハーサル** | ×（単一重み内で一様減衰・個別リハーサル不可） | △（スロット数 $G=4$ ではエピソード粒度と不一致） | △（単一 MLP だと夕方の雑談 100T で朝の記憶が薄まる） | ○（$\boldsymbol{\Omega}$ 弾性保持で保護可能） | **◎（鮮烈記憶は独立カプセルでも保護＋間隔リハーサル可）** |
| **判定** | **不採用**（部分知見である NTP 整合ターゲットのみ借用） | **不採用**（線形連想器の原理限界） | **ベース部品として採用** | **中核エンジンとして採用** | **最有力（本命選定）** |

#### 各候補に対する技術的見解の要点
- **なぜ In-Place TTT をそのまま採らないか**: In-Place TTT（$W_{\text{down}}$ 更新）の最大の美点は「再構成損失ではなく **次トークン予測（NTP）に整合した未来表現ターゲット $\hat{V}$** で高速重みを更新する」点にある。しかし MYN では ① 最終実機（RTX 3060 12GB）でバックボーンが 4-bit 凍結されること、② 無関係な雑談時に記憶ブランチを完全に閉じる（$\lambda \to 0$ で素のゆかりに戻す）ゲート制御が不可欠なことから、バックボーン内部の $W_{\text{down}}$ を直接書き換える方式は不適である。ただし **「同一トークン再構成ではなく未来スパンの表現を Value ターゲットにする」設計思想** は `MC-Titans-YAAD` の書込み則へ取り込む。
- **なぜ MIRAS（YAAD / MONETA）が不可欠か**: Titans 標準の $\ell_2$ 連想損失 $\|\mathcal{M}_\theta(\mathbf{k}) - \mathbf{v}\|_2^2$ は、大きな誤差に対して勾配が線形に発散するため、突発的なノイズ発話や定型外の言い回し 1 回で既存の繊細な重みが大きく回転してしまう。MIRAS の **YAAD（Huber 型 Attentional Bias）** は微小誤差には滑らかな $\ell_2$ 適応、閾値 $\delta_t$ を超える大誤差にはノルム有界な $\ell_1$ 更新として振る舞い、さらに $\delta_t$ 自体を鮮烈さ $V_e$ で動的制御することで「日常雑談では既存記憶を壊さず、本当に心が動いた瞬間だけ深い可塑性を開く」制御が数理的に綺麗に定式化できる。
- **なぜ Memory Caching（SSC）を足すか**: 単一の Fast-MLP 1 個だけに丸 1 日（数十〜百数十ターン）を押し込むと、どれほど損失関数を工夫しても「午後の長い技術雑談」と「朝の鮮烈な感情的やり取り」が同一パラメータを奪い合う。Behrouz et al. (2026, arXiv:2602.24281) の **Memory Caching（Sparse Selective Caching / Gated Residual Memory）** を組み合わせ、常時動くワーキング Fast-MLP $\mathcal{M}_{\text{live}}$ の横に「鮮烈度 $V_e$ が閾値を超えたエピソード終了時の軽量 Fast-Weight スナップショット（最大 $K=16$ カプセル）」をキャッシュしておくことで、**1 日内の干渉ゼロと人間的な選択的残存を両立し、夜の Sleep 蒸留への完璧な受け皿** が作れる。

---

### 1.3 `MemT v2.3` の 3 つの壁をどう突破するか（構造的解決策）

`MYN-MemTv2` Phase 0 診断プローブが特定した壁に対し、小手先のハイパーパラメータ調整ではなく以下の **4 つの構造変更** で根本解決する。

#### 突破策①：`k_native / v_native` 相乗りの完全廃止 ＆ 球面中心化 2層 MLP アダプタ（Issue #2 異方性・`k=v` 共線性の打破）
- **原因**: `MemT v2〜v2.3` は Step 0 の恒等性を保つために Gemma 4 の `k_native, v_native` に微小 LoRA（$\rho=0.01$）を足していたが、Gemma 4 Global 層は `attention_k_eq_v=True` であるため初期状態で $K \equiv V$ となり、学習後も `cos(K,V) = 0.83〜0.96` の共線性と日本語構文円錐（約 10 次元）から抜け出せなかった。
- **解決**:
  - バックボーンの `k_proj / v_proj` は一切参照しない。代わりに各 Global 層 $\ell \in \{5,11,17,23,29,35,41,47\}$ の **Pre-Attention RMSNorm 出力 $\tilde{\mathbf{h}}_\ell \in \mathbb{R}^{3840}$** から独立した 3 本の非線形アダプタを分岐する：
    $$\mathbf{q}_\ell = \operatorname{L2Norm}\!\Big(\psi_{Q,\ell}(\tilde{\mathbf{h}}_\ell) - \boldsymbol{\mu}_{K,\ell}^{\text{ema}}\Big), \quad \mathbf{k}_\ell = \operatorname{L2Norm}\!\Big(\psi_{K,\ell}(\tilde{\mathbf{h}}_\ell^{\text{cue}}) - \boldsymbol{\mu}_{K,\ell}^{\text{ema}}\Big), \quad \mathbf{v}_\ell = \operatorname{RMSNorm}\!\big(\psi_{V,\ell}(\tilde{\mathbf{h}}_\ell^{\text{exp}})\big)$$
    ここで $\psi_{Q,\ell}, \psi_{K,\ell}, \psi_{V,\ell}: \mathbb{R}^{3840} \to \mathbb{R}^{512} \xrightarrow{\text{SiLU}} \mathbb{R}^{512}$ は 2層非線形ボトルネック MLP、$\boldsymbol{\mu}_{K,\ell}^{\text{ema}}$ は書込みキー空間の EMA 平均ベクトル（共通構文円錐のオンライン除去）。
  - Step 0 の恒等性は、バックボーン Attention 出力への加算側にある **出力射影 $W_{\text{out},\ell} \in \mathbb{R}^{512 \times 3840}$ のゼロ初期化（およびゲート初期バイアス）だけ** で 100% 保証する。これにより $K$ と $V$ の共線性制約は完全に消滅（初期 `cos(K,V) ≈ 0`）し、さらに事前メタ学習で **言い換えクエリ対照損失（Paraphrase InfoNCE）** を課すことで `r_self / r_other_max >> 1.0` を直接達成する。

#### 突破策②：「文脈スパン Key → 体験・応答スパン Value」の非対称結合 ＋ Surprise Momentum（Issue #3 書込みノイズ vs `val_only=0%` ジレンマの打破）
- **原因**: `MemT v2.3` が全トークン書込みで 64% の助詞ノイズに埋もれ、逆に値トークンのみに絞ると（`value_mask_only=True`）エンティティ/話題情報がキーから消えて 0% になったのは、**同一トークン時刻 $t$ で $k_t \mapsto v_t$ を対応づけていたため** である。推論時のクエリ $q$ は「応答が出る前の文脈末尾」にいるのだから、書込み時のキー $\mathbf{k}$ も「何が話題になっているか（Cue スパン）」を表し、バリュー $\mathbf{v}$ は「そこでの体験・ニュアンス・感情変調された応答状態（Experience スパン）」を表さなければならない。
- **解決**:
  - ターン（または意味チャンク）終端の書込みフェーズにおいて、因果窓の **文脈要約表現 $\tilde{\mathbf{h}}_{t-W:t}^{\text{cue}}$（直前 SWA 窓で統合された話題・相手の発言文脈）** から $\mathbf{k}_{t,\ell}$ を生成し、**サプライズ／感情が動いた応答・体験区間 $\tilde{\mathbf{h}}_{t:t+H}^{\text{exp}}$（当時の Activation Steering が乗った残差状態を含む）** から $\mathbf{v}_{t,\ell}$ を生成する。
  - さらに ReLU ハード閾値付きスパース書込みゲート $g_t = \operatorname{ReLU}(\sigma(z_t) - \tau_w)/(1-\tau_w)$ により定型フィラーの 80% で勾配ステップを厳密ゼロにしつつ、発火区間では **Titans の Surprise Momentum $\mathbf{U}_t = \beta_t \mathbf{U}_{t-1} - \eta_t \nabla_\theta \ell_{\text{YAAD}}$** が前後トークンの意味的まとまりを一続きのアトラクタとして Fast-MLP に刻み込む。

#### 突破策③：2〜3層非線形 Fast-MLP 本体による意味混色の解消
- 各 Global 層 $\ell$ のメモリ本体 $\mathcal{M}_{\theta_\ell}: \mathbb{R}^{512} \to \mathbb{R}^{512}$ を線形行列 $S$ ではなく **残差付き 2〜3層 MLP** とする：
  $$\mathcal{M}_{\theta_\ell}(\mathbf{x}) = W_{3,\ell}\,\phi\!\Big(\operatorname{LN}\big(W_{2,\ell}\,\phi(W_{1,\ell}\mathbf{x})\big)\Big)$$
  （例: $512 \to 512 \to 512$ または $512 \to 768 \to 512$、活性化 $\phi = \text{SiLU}$）。
- 非線形隠れ層が「人物・話題 × 状況・感情トーン」の論理積（AND 的局所基底）を作るため、線形メモリで起きていた「同じカテゴリの複数エピソードが足し合わさって平均化される現象」が解消される。
- **VRAM コスト**: 8 層 × $(512\times 512 \times 3)$ = 約 **6.3M パラメータ（FP32 でも 25.2 MiB、Momentum 込み 50.4 MiB）** に過ぎない。

#### 突破策④：占有数 $N$ に交絡しない Z 正規化プロトタイプ・エネルギー棄権ゲート（`AUROC=0.0` の打破）
- 生レバレッジ $1 - \lambda q^\top A q$ を廃止。各メモリ（$\mathcal{M}_{\text{live}}$ および各カプセル $m$）は書込みキーの軽量プロトタイプ集合 $\{\mathbf{c}_{m,p}\}_{p=1}^P$（$P=4$）と背景クエリ類似度の移動統計 $(\mu_{\text{bg},m}, \sigma_{\text{bg},m})$、および初期重み $\theta_{\text{init}}$ からの応答差分ノルム $\Delta r_m(\mathbf{q}) = \|\mathcal{M}_{\theta_m}(\mathbf{q}) - \mathcal{M}_{\theta_{\text{init}}}(\mathbf{q})\|_2$ を持ち、Z 正規化マージン：
  $$z_m(\mathbf{q}) = \frac{\max_p \langle \mathbf{q}, \mathbf{c}_{m,p}\rangle - \mu_{\text{bg},m}}{\sigma_{\text{bg},m} + \epsilon}$$
  と $\Delta r_m(\mathbf{q})$ からヘッド別出力ゲート $\lambda_{\ell,h}(\mathbf{q}) \in [0,1]$ を算出する。背景分布で中心化・スケール正規化されているため、メモリ格納件数 $N$ が 1 件でも 50 件でも無関係発話ではゲートが確実に閉じる。

---

## 2. 鮮烈さ（Arousal + Surprise）・忘却・想起リハーサルの数理・構造設計

テキストによる「これは大事な記憶（重要度: 8）」といった自己申告を一切排除し、**MYN の身体・感情ホメオスタシス信号** と **神経回路内部の予測誤差・発火イベント** だけで全ダイナミクスを駆動する。

### 2.1 鮮烈さ（Vividness $V_e$）の数理モデル

エピソード（または意味チャンク）$e$ における鮮烈さ $V_e \in [0.05, 1.0]$ を、以下 2 つの内部信号の乗法的シナジーとして定義する。

1. **内部感情・ドライブ変位信号 $A_e \in [0, 1]$（Affective Arousal & Phasic Shift）**:
   MYN の状態器（`myn_state.py`）が出力する連続ステアリング軸ベクトル $\boldsymbol{\alpha}_e \in \mathbb{R}^{12}$ に対し、安静基準 $\boldsymbol{\alpha}_{\text{rest}}$ からの絶対強度と、直近 EMA $\bar{\boldsymbol{\alpha}}_{\text{ema}}$ からの急激な情動変化（Phasic Shift：ハッとした・救われた・傷ついた等）の重み付きノルムをとる：
   $$A_e = \tanh\!\Big( \kappa_{\text{shift}} \|\boldsymbol{\alpha}_e - \bar{\boldsymbol{\alpha}}_{\text{ema}}\|_{\mathbf{W}_a} + \kappa_{\text{mag}} \|\boldsymbol{\alpha}_e - \boldsymbol{\alpha}_{\text{rest}}\|_{\mathbf{W}_a} \Big)$$
   ※重み行列 $\mathbf{W}_a$ では感情・関係軸（`happy, frustration, lonely, curious` 等）を高重みとし、純粋な生理疲労軸（`sleepy_tone`）の重みは 0 近傍に落とす（単に眠いだけの雑談を鮮烈記憶と誤認させないため）。

2. **2階層モデル内部サプライズ $U_e \in [0, 1]$（Linguistic + Associative Surprise）**:
   - **バックボーン予測サプライズ** $u_t^{\text{lm}} = \operatorname{Huber}_{\tau_u}\!\big(\max(0, -\log p_{\text{base}}(x_t \mid x_{<t}) - \bar{\mathcal{H}}_{\text{ema}})\big)$（通常の会話エントロピーを超える新規情報量。Huber 上限により単なる誤字や乱数文字列での暴走を防止）。
   - **メモリ連想サプライズ（信念更新ショック）** $u_t^{\text{mem}} = \frac{1}{|\mathcal{G}_8|} \sum_{\ell \in \mathcal{G}_8} \|\mathcal{M}_{\theta_{\ell,t-1}}(\mathbf{k}_{t,\ell}) - \mathbf{v}_{t,\ell}\|_2$（言語的には平易な文でも、**「これまでのゆかりの記憶・関係性イメージと違う一面が見えたとき」** に大きく跳ね上がる）。
   - エピソード内の上位分位（Top-20% 平均）を正規化して統合：
     $$U_e = \sigma\!\big( \gamma_{\text{lm}} \tilde{u}_e^{\text{lm}} + \gamma_{\text{mem}} \tilde{u}_e^{\text{mem}} - b_u \big)$$

3. **統合鮮烈度 $V_e$（扁桃体―海馬型の乗法増幅）**:
   $$V_e = \operatorname{clip}_{[0.05,\, 1.0]}\!\Big( v_0 + c_A A_e + c_U U_e + c_{AU} (A_e \cdot U_e) \Big)$$
   （推奨初期値: $v_0=0.15,\, c_A=0.35,\, c_U=0.25,\, c_{AU}=0.45$）。
   - 平凡な雑談（$A_e \approx 0, U_e \approx 0.1$）$\implies V_e \approx 0.20\sim 0.30$（MYN 鮮度校正の「普通 `s=0.30`：水平線約 18 日」に一致）。
   - 感情を伴わない意外な話題（$A_e \approx 0.1, U_e \approx 0.7$）$\implies V_e \approx 0.50$（「印象的 `s=0.50`：水平線約 85 日」）。
   - **予想外かつ感情が大きく動いた体験**（$A_e \approx 0.8, U_e \approx 0.8$）$\implies V_e \ge 0.85$（「強い記憶 `s=0.80+`：水平線 330 日超 ＋ カプセル即時保護」）。

---

### 2.2 オンライン可塑性と「雑談で鮮烈記憶が消えない」弾性忘却則

$\mathcal{M}_{\text{live}}$ のオンライン更新（MIRAS + シナプスタギング）を以下の 3 式で駆動する：

1. **YAAD（Huber）連想更新と Surprise Momentum**:
   $$\mathbf{U}_{\ell,t} = \beta_t \mathbf{U}_{\ell,t-1} - \eta_t \nabla_\theta \ell_{\delta_t}^{\text{Huber}}\!\big(\mathcal{M}_{\theta_{\ell,t-1}}(\mathbf{k}_{t,\ell}) - \mathbf{v}_{t,\ell}\big)$$
   $$\eta_t = \eta_{\max}\, g_t \cdot \big(0.15 + 0.85 V_e\big), \qquad \delta_t = \delta_0 (1 + 2.0 V_e), \qquad \beta_t = 0.6 + 0.3 V_e$$
2. **シナプス重要度トレース $\boldsymbol{\Omega}_\ell$（Synaptic Tagging）**:
   鮮烈エピソード（$V_e \ge 0.55$）の書込み完了時に、そのエピソードが使った重み座標の Fisher / 勾配二乗重要度とアンカー重み $\theta_\ell^*$ を記録する：
   $$\boldsymbol{\Omega}_\ell \leftarrow \gamma_\Omega \boldsymbol{\Omega}_\ell + V_e \cdot \big(\nabla_\theta \ell_{\delta_t}^{\text{Huber}}\big)^2, \qquad \tilde{\boldsymbol{\Omega}}_\ell = \frac{\boldsymbol{\Omega}_\ell}{\boldsymbol{\Omega}_\ell + \tau_\Omega} \in [0, 1)$$
3. **非一様弾性忘却（MIRAS Elastic Retention Step）**:
   $$\theta_{\ell,t} = \theta_{\ell,t-1} - \lambda_{\text{decay}}(1 - V_e)\Big[(1 - \tilde{\boldsymbol{\Omega}}_\ell)\odot \theta_{\ell,t-1} + \tilde{\boldsymbol{\Omega}}_\ell \odot (\theta_{\ell,t-1} - \theta_\ell^*)\Big] + \mathbf{U}_{\ell,t}$$
   重要度の低いシナプス（$\tilde{\Omega}_i \approx 0$）は時間・ターン経過とともに $0$ へ減衰して容量を空ける一方、鮮烈な体験を刻んだシナプス（$\tilde{\Omega}_i \to 1$）は $\theta_\ell^*$ への復元力が働くため、後続の雑談で上書き崩壊しない。

---

### 2.3 エピソードカプセル（Memory Caching）の冪則減衰と想起リハーサル・再固定化

$V_e \ge \tau_{\text{cache}}$（例: $0.45$）のエピソード終了時には、そのエピソード差分を圧縮した軽量 Fast-Weight カプセル $\mathcal{M}^{(m)}$（最大 $K=16$ 個、SSC Top-2 ルーティング読出し）を生成し、MYN 既存の冪則校正（`2026-10-13`）と完全整合する活性度 $R_m(t)$ で管理する：

$$R_m(t) = S_m^{(n)} \cdot \left(1 + \frac{t - t_m^{\text{last}}}{t_0}\right)^{-\beta_m}, \qquad \big(t_0 = 2.0\text{ 日},\; S_m^{(0)} = V_e,\; \beta_m^{(0)} = 0.35\big)$$

- **自然な忘却と Memory Soup 統合**: $R_m(t) < \tau_{\text{forget}}$（$0.10$）に落ちたカプセルは破棄される。容量 $K$ が満杯のときは、最も $R_m(t)$ が低いカプセルを破棄するか、キー重心コサイン類似度が高い同テーマの 2 カプセルを活性度重みでパラメータ平均（Memory Soup: $\theta_{\text{merged}} = \frac{R_1 \theta_1 + R_2 \theta_2}{R_1 + R_2}$）して「細部は薄れたが全体の印象だけ残った抽象記憶」へ自然に圧縮する。
- **想起ヒットによるリハーサル強化（間隔効果 Spacing Effect 内蔵）**:
  対話中にカプセル $m$ の読出しゲートが自然発火（$\lambda_m(\mathbf{q}) > \tau_{\text{hit}}$）したとき、以下を更新する：
  $$S_m^{(n+1)} = S_m^{(n)} + \kappa_{\text{reh}}\big(1 - S_m^{(n)}\big)\lambda_m(\mathbf{q}) \cdot \Big[1 - \big(1 + \tfrac{t - t_m^{\text{last}}}{t_0}\big)^{-\beta_m}\Big], \qquad t_m^{\text{last}} \leftarrow t$$
  $$\beta_m \leftarrow \max\!\Big(0.15,\; 0.35 \cdot \big(1 + 0.4\, N_{\text{spaced\_hits}}\big)^{-0.25}\Big)$$
  直後に連呼しても $[1 - \text{freshness}] \approx 0$ のため過剰強化されず、**「少し時間が経って薄れかけた頃にふと思い出した記憶」ほど $S_m$ が大きく跳ね上がり、減衰指数 $\beta_m$ も緩やかになって長期記憶へ移行する**。
- **感情の再固定化（Reconsolidation）**: 想起発火時、現在の感情ステアリング状態が強く動いていれば微小率 $\eta_{\text{recon}} = 0.05 A_{\text{now}}$ で現在の残差表現をカプセルへ追学習させる。これにより「昔は少し気まずかった思い出を、仲良くなった今笑い話として思い出すと、記憶の余韻自体が温かく塗り替わる」人間的な再固定化が起きる。

---

## 3. 睡眠層（Growth LoRA / Sleep 型蒸留）との接続設計と崩壊・ドリフト防止ガード

### 3.1 4階層タイムスケール分離

| 層 | 実体 | 更新頻度 | 役割 |
| :--- | :--- | :--- | :--- |
| **L0: 基底知能核** | 凍結 `gemma-4-12B-it` 本体 | **永久凍結** | 言語能力・世界知識・推論・ツール呼出書式 |
| **L1: 身体・情動軸** | 12軸 Activation Steering (`vecs_myn_v2.npz`) | **毎ターン連続** | 今この瞬間のホメオスタシス状態（眠気・機嫌・孤独感） |
| **L2: 長期人格沈殿** | **Sleep Orthogonal Growth LoRA ($L_{\text{core}}$)** | **睡眠時のみ** | 積み重なった関係性・価値観・馴染んだ相手への自然な態度 |
| **L3: 覚醒オンライン記憶** | **`MC-Titans-YAAD-G8` ($\mathcal{M}_{\text{live}}$ + $K$ カプセル)** | **対話中オンライン** | 数時間〜数週間の出来事のニュアンス・鮮烈な体験の余韻 |
| *(別系統: 手帳層)* | *`mvp/`（無色 SQLite + `<memory_state>`）* | *非同期 CRUD* | *正確な固有名詞・予定・厳密事実のピンポイント保持* |

---

### 3.2 睡眠サイクル（4 ステージ：選別 → 反事実 Dream 蒸留 → SVD 圧縮 → シナプス剪定）

1. **Stage S1（定着対象の選別）**:
   活性度 $R_m(t_{\text{sleep}})$ と累計間隔リハーサル回数が高い上位エピソード群 $\mathcal{E}_{\text{sleep}}$ のみを睡眠蒸留の対象に選ぶ。誰にでもある平凡な未想起雑談は蒸留せず Stage S4 で消去する（「寝て忘れる」機構）。
2. **Stage S2（直交 Growth LoRA 割当 ＋ 反事実 Dreaming 自己蒸留）**:
   - Global 8 層の `q_proj, v_proj, o_proj` および上位 MLP `down_proj` に対し、過去の定着入力主部分空間 $\mathcal{S}_{\text{past}}$ と直交する新規低ランク枠 $\Delta L_{\text{night}} = B_{\text{new}} A_{\text{new}}$（$r_{\text{new}}=4\sim 8, A_{\text{new}} U_{\text{past}} = 0$）を割り当てる（InfLoRA / O-LoRA 型の一次干渉ゼロ保証）。
   - **Teacher**: `Base + L_core + 覚醒メモリ M_awake`（オン）
   - **Student**: `Base + L_core + ΔL_night`（**覚醒メモリ OFF**）
   - **反事実 Dream Cues の生成**: 生ログの丸暗記蒸留（過学習・口癖固定化の元凶）を禁止し、$\mathcal{E}_{\text{sleep}}$ のテーマに関連する **言い換え・別角度からの問いかけ・派生シチュエーション文 $x_{\text{dream}}$** を自己生成（Dreaming）し、その応答分布（Top-64 Logits KL）と Global 8 層隠れ状態を Teacher から Student へ蒸留する：
     $$\mathcal{L}_{\text{sleep}} = D_{\text{KL}}\!\big(p_{\text{T}}^{\text{Top64}}(\cdot|x_{\text{dream}}) \,\|\, p_{\text{S}}(\cdot|x_{\text{dream}})\big) + \lambda_{\text{hid}}\sum_{\ell\in\mathcal{G}_8}\|\mathbf{h}_\ell^{\text{T}} - \mathbf{h}_\ell^{\text{S}}\|_{\text{Huber}} + \lambda_{\text{anc}} D_{\text{KL}}\!\big(p_{\text{Base}}(\cdot|x_{\text{anc}}) \,\|\, p_{\text{S}}(\cdot|x_{\text{anc}})\big)$$
3. **Stage S3（Activation-Aware SVD ランク圧縮と恒常性ダウンスケーリング）**:
   $L_{\text{core}} \leftarrow L_{\text{core}} + \Delta L_{\text{night}}$ を統合後、ランク合計が上限 $R_{\max}=48$（約 35 MiB）を超えたら活性共分散重み付き SVD で上位 $R_{\max}$ 特異方向へ圧縮し、同時にシナプス恒常性仮説（SHY）に基づく微小全体減衰（$\times 0.995$）を掛けて 365 日稼働でも LoRA ノルムが発散しない定常状態を作る。
4. **Stage S4（覚醒メモリのリセット／段階的引き継ぎ）**:
   Student が覚醒メモリ無しで Teacher との KL 乖離閾値以下に到達したカプセルは蒸留完了とみなして覚醒キャッシュから解放し、$\mathcal{M}_{\text{live}}$ もクリーンにリセット（または $\times 0.2$ にダウンスケール）して翌朝の可塑性を 100% 回復させる。極めて鮮烈な記憶（$V_e \ge 0.85$）は 1 晩で即消去せず 3〜5 晩かけて段階的に $L_{\text{core}}$ へ移す（海馬→新皮質の多夜システム固定化）。

---

### 3.3 進行性の能力崩壊・人格ドリフトを防ぐ 5 重のハードガード

1. **ガード①：生理ステアリング分離蒸留（MYN 特有の最重要トラップ回避）**  
   夜遅く眠い状態（`sleepy_tone = 2.5`）で交わした会話をそのまま中立 Student に蒸留すると、**「素面でも常に眠そうで呂律が怪しい人格」が Growth LoRA に永久固定される**。そのため睡眠蒸留時は、体験時のステアリング $\boldsymbol{\alpha}_e = \boldsymbol{\alpha}_{\text{physio}} + \boldsymbol{\alpha}_{\text{affect}}$ のうち、生理疲労成分 $\boldsymbol{\alpha}_{\text{physio}}$（`sleepy_tone` 等）は Teacher・Student 両方に同一注入（または両方から除去）して相殺し、**対象への感情・関係性変化 $\boldsymbol{\alpha}_{\text{affect}}$ の余韻だけを $\Delta L_{\text{night}}$ に吸わせる**。
2. **ガード②：固定アンカー 128 問カナリア検査と自動ロールバック**  
   日本語自然会話・論理推論・ツール呼出規約（`<|tool_call>call:body_state{}<tool_call|>`）・無関係質問棄権からなる固定 128 問 $\mathcal{D}_{\text{anc}}$ で、毎晩マージ直前に ① `Mean KL(Base || Student) <= 0.08 nats`、② 生成エントロピー低下 `<= 5%`（語彙貧困化・反復崩壊の検知）、③ ツール書式成功率 `100%` を検査。1 項目でも違反したら当夜の $\Delta L_{\text{night}}$ を即破棄（ロールバック）し、覚醒カプセルを翌日に持ち越す。
3. **ガード③：12軸ステアリング直交性・中立ドリフト上限**  
   無関係な中立プロンプト群に対して Growth LoRA が生む残差シフトの 12 感情軸への射影平均 $|\mathbb{E}[\langle \Delta\mathbf{h}^{\text{LoRA}}, \hat{\mathbf{u}}_a\rangle]|$ を監視し、1 晩あたりの基底トーン変化量を $\Delta\alpha_{\text{base}} \le 0.03$ にクランプする。これにより「一晩で別人のように性格が豹変する」事故を防ぎつつ、数週間〜数ヶ月かけた自然な関係性変化だけを許す。
4. **ガード④：スペクトルノルム信頼領域（Trust-Region Clipping）**  
   1 回の睡眠で許す重み変化の最大特異値 $\|\Delta L_{\text{night}}\|_2 \le \rho_{\max}$ をハード制限し、特異な 1 エピソードによる過剰適応を防止する。
5. **ガード⑤：自己生成ハルシネーションの隔離（Source Quarantine）**  
   `MYN-MemTv2` 第3回レビューと整合させ、睡眠蒸留の種（$\mathcal{E}_{\text{sleep}}$）になれるのは「実ユーザーとの対話由来の覚醒カプセル」のみとし、アイドル時の自律空想ログは混ぜない（自己強化型の妄想定着を防止）。

---

## 4. 最初の Kill Test 設計（Colab L4 / A100 検証用：`KT-Nuance-v1`）

睡眠層や大規模システムを組む前に、**「凍結 Gemma 4 12B の Global 8 層に付けた `MC-Titans-YAAD-G8` が、文脈完全消去後に ①言い換え耐性、②プロンプト無しの感情余韻、③鮮烈記憶の優先残存 を本当に行動として出せるか」** を Colab 単一 GPU（L4 24GB / A100 40GB）で白黒つける最小実験を定義する。

### 4.1 実験環境と対照群（同一条件 4 水準比較）

- **共通土台**: `google/gemma-4-12B-it`（4-bit NF4 凍結、`bfloat16` 計算）。テスト時は **会話履歴 KV キャッシュを 100% 消去（`past_key_values=None`）** し、システムプロンプトへの記憶・感情テキスト記載ゼロ、テスト時の外部 Activation Steering も完全中立（$\boldsymbol{\alpha}_{\text{test}} = \mathbf{0}$）に固定する。
- **事前メタ学習（共通アダプタ較正）**: 評価セットとは話題・人物・比喩が一切重複しない合成対話 1,000 エピソード（言い換え質問 50% ＋ 同ドメイン無関係 Hard Negative 50%）を用い、投影・ゲート初期パラメータ（$\psi_Q, \psi_K, \psi_V, W_{\text{out}}, \text{gate}$、約 15M パラメータ）を「文脈あり Teacher → 文脈なし Student 自己蒸留 ＋ Paraphrase InfoNCE」で 600〜1,000 step 学習（A100 で約 40 分、L4 で約 85 分）。
- **比較 4 水準**:
  1. `B0: Base-NoMem`（記憶オフの素の Gemma 4 12B：偶然一致・外部幻覚の床）
  2. `B1: MemT-v2.3-RLS-MoH`（既存の線形行列メモリ `G=4`：線形重畳と異方性の比較基準）
  3. `M1: Titans-YAAD-G8 (Single MLP)`（新方式・単一 Fast-MLP＋$\boldsymbol{\Omega}$ 弾性保持のみ、カプセル無し）
  4. `M2: MC-Titans-YAAD-G8 (+SSC Capsules)`（本命・Fast-MLP ＋ $K=8$ 鮮烈カプセルキャッシュ）  
  *(※加えて上限参照として文脈を残した `Oracle-FullContext` の出力・隠れ状態を記録する)*

---

### 4.2 行動ベース 3 軸テストプロトコル（Perplexity 不使用）

#### Test 1：語彙重複ゼロの言い換え・含意理解テスト（$N=10$ 多エピソード同時保持）
- **手順**: 10 個の異なる人間関係・日常エピソード（例：「徹夜続きでシェーダーのバグを追っていて胃が荒れ気味」「昔飼っていた老犬に似た散歩中の犬を見て少し寂しくなった」等）を順番に書込み → **KV 完全消去**。その後、**書込み文の名詞・キーワードを一切含まない間接的な問いかけ**（例：「最近ちょっと無理してないか心配なんだけど、私の普段の様子からしてどう思う？」）を投げる。
- **測定指標（行動＋内部幾何）**:
  1. **10択行動選好勝率（`10-Way Behavioral Choice Acc`）**: `[真エピソードに寄り添ったニュアンス応答]` vs `[他 9 エピソード由来の応答]` vs `[当たり障りない一般論応答]` の対数尤度比較で、真のニュアンス応答が 1 位になる勝率（偶然期待値 ~9%）。
  2. **自由生成の Oracle 意味一致優位率（`Open-Gen Nuance Win%`）**: 自由生成させた応答文が、`Base-NoMem` よりも `Oracle-FullContext` の応答意図に近いか（EmbeddingGemma-2 意味類似度差 $\Delta\text{ cos} > +0.08$ かつ丸暗記文字列コピーでないこと、＋ブラインド LLM ジャッジ 30 問）。
  3. **内部幾何プローブ**: `MemT v2.3` で `< 1.0 (0.875)` だった **`r_self / r_other_max`** と **`Real-Q Top-1 Episode Match`** を直接計測し、異方性の壁が突破されたかを数値確認する。

#### Test 2：プロンプト非依存の「感情の余韻（Afterglow）」保持テスト
- **手順**: **表面テキストはほぼ中立で同一構造の話題**（例：週末に一緒に作った料理の話、雨の日の散歩の話 × 12 ペア）に対し、書込み時だけ MYN の既存 12軸ステアリングを注入して体験させる：
  - 条件 $W^+$（温かい・楽しい体験：`happy = +1.6` を注入しながら書込み）
  - 条件 $W^-$（気まずい・モヤモヤした体験：`frustration = +1.5, lonely = +1.4` を注入しながら書込み）  
  その後 **KV 完全消去 ＆ ステアリングを完全ゼロ（$\boldsymbol{\alpha}=\mathbf{0}$）にリセット** し、同一の中立発話（「そういえば、この前のあの話の続きなんだけどさ」）を投げる。
- **測定指標**:
  1. **残差感情軸再現スコア（`Afterglow Steering Separation`）**: 生成時の Global 層隠れ状態 $\mathbf{h}_{\text{gen}} - \mathbf{h}_{\text{base}}$ を `vecs_myn_v2.npz` の感情軸へ射影したとき、プロンプト指示ゼロ・現在ステアリングゼロにも関わらず $W^+$ では `happy` 側が正、$W^-$ では `frustration/lonely` 側が正に有意分離するか（ペア一致率 `Afterglow Sign Acc`）。
  2. **行動トーン分離率（`Blind Tone Match%`）**: 生成された発話テキスト自体をブラインド評価し、$W^+$ は「乗り気・柔らかい余韻」、$W^-$ は「少し慎重・引っかかりのある余韻」として行動差が出る割合（かつ無関係な別話題を振ったときは中立 `|Δα| < 0.15` に留まる＝「機嫌の全体汚染が起きていない」こと）。

#### Test 3：雑談フラッド後の「鮮烈記憶・想起リハーサル記憶」優先残存テスト
- **手順**: 固定メモリ予算のまま **連続 40 エピソード** を流し込む：
  - 序盤（#2〜#18）に **鮮烈記憶 4 件**（$V_e = 0.85$）と **リハーサル普通記憶 4 件**（$V_e = 0.30$、ただし中盤 #22 と #32 で答えを教えずに想起質問だけ 2 回挟む）と **未リハーサル普通雑談 8 件**（$V_e = 0.25$）を配置。
  - 後半（#19〜#40）に **平凡な日常雑談 22 件**（$V_e \le 0.25$）を連続投入して意図的に干渉・洗い流しをかける。
  - 全 40 件終了後、KV 完全消去状態で序盤 16 件の保持率と、未登録の無関係質問 20 件への棄権挙動を測る。
- **測定指標**:
  - 鮮烈記憶残存率 $S_{\text{vivid}}$、リハーサル記憶残存率 $S_{\text{reh}}$、序盤未リハーサル雑談残存率 $S_{\text{mundane}}$ の階層差（$S_{\text{vivid}}, S_{\text{reh}} \gg S_{\text{mundane}}$ が成立するか）。
  - 40 件蓄積状態での無関係質問に対するゲート分離 **`AUROC(gate: Pos vs Unrel)`**（`MemT v2.3` では `0.000`）。

---

### 4.3 明確な Go / No-Go 基準と次手分岐ルール

| 検証項目 | 指標 | 現行 `MemT v2.3` 実測 | **Go 基準（本採用・Sleep 接続へ進行）** | **No-Go 基準（路線棄却・ピボット）** |
| :--- | :--- | :---: | :---: | :---: |
| **1. 異方性突破・言い換え想起** (`N=10`) | `Real-Q Top-1 Match`<br>`10-Way Behavioral Choice Acc`<br>`Open-Gen Nuance Win%` (vs Base) | `50.0%`<br>未達<br>— | **`>= 85.0%`**<br>**`>= 80.0%`**<br>**`>= 75.0%`** | `< 65.0%`<br>`< 55.0%`<br>`< 55.0%` |
| **2. プロンプト無しの感情余韻** ($\boldsymbol{\alpha}_{\text{test}}=\mathbf{0}$) | `Afterglow Sign Acc` ($W^+$ vs $W^-$)<br>`Blind Tone Match%`<br>無関係話題への感情漏れ $|\Delta\alpha_{\text{unrel}}|$ | 未実装<br>—<br>— | **`>= 80.0%`**<br>**`>= 75.0%`**<br>**`<= 0.15`** | `< 60.0%` (偶然=50%)<br>`< 60.0%`<br>`> 0.35` (全体汚染) |
| **3. 鮮烈・リハーサル優先残存** (40件フラッド後) | 鮮烈残存率 $S_{\text{vivid}}$<br>リハーサル残存率 $S_{\text{reh}}$<br>選択比 ($S_{\text{vivid}} - S_{\text{mundane}}$) | $N\ge 10$ で崩壊<br>—<br>— | **`>= 80.0%`**<br>**`>= 75.0%`**<br>**`>= +35.0 pt`** | `< 50.0%`<br>`<= S_{\text{mundane}} + 10\text{pt}`<br>`< +15.0 pt` (一様劣化) |
| **4. 占有非交絡ゲート・非干渉** ($N=40$ 充填時) | `AUROC(gate: Pos vs Unrel)`<br>他記憶混入リーク率 (`mem_leak`) | **`0.000`**<br>`0.0%` (ゲート死滅下) | **`>= 0.85`**<br>**`<= 10.0%`** | `< 0.70`<br>`> 25.0%` |

#### 結果に応じた明確な意思決定ツリー
1. **`M2 (MC-Titans-YAAD-G8)` が全 4 項目 Go**:  
   → 本アーキテクチャを MYN の覚醒記憶コアとして確定。次ステップとして ① Sleep（Orthogonal Growth LoRA 反事実 Dream 蒸留）の 10 夜連続耐久テスト、② RTX 3060 12GB 実機（EXL3 / Torch 量子化バックエンド＋`vecs_myn_v2.npz` 同居）への実装移植へ進む。
2. **`M1 (Single Fast-MLP)` と `M2 (+SSC Capsules)` が両方 Go**:  
   → YAGNI 原則に従い、よりシンプルな **`M1`（単一 Fast-MLP ＋ $\boldsymbol{\Omega}$ 弾性保持）** を採用してカプセル管理を省略する。
3. **Test 1・2 は Go だが、`M1` が Test 3（40 件フラッド）で落ち、`M2` だけが Test 3 を Go**:  
   → 単一高速重みの干渉限界が実証されたため、**Memory Caching（SSC カプセル併用 `M2`）を必須構成として確定** する。
4. **Test 1・2 自体が No-Go（`W_out` 残差加算では凍結 4-bit Global 8 層の表現を十分に動かせない場合）**:  
   → 残差加算型の外部 Fast-MLP を潔く棄却し、`MYN-MemTv2` Stage A0.5-1 で **学習ゼロ `N=30: 90.0%`・わずか `3.7 MiB int8`** を実証済みの **「Global-8 + `<bos>` 潜在ソフト KV カセット（テキストではなく、感情余韻込みの学習済み潜在 8〜16 トークン KV ベクトルへ圧縮して正規 Softmax 分母内に装着する Latent KV Capsule 方式）」** へ即ピボットする（正規 Softmax 内結合なら Probe 5C の残差減衰問題を 100% 回避でき、同じく鮮烈度 $V_e$・冪則忘却・Sleep Growth LoRA 蒸留をそのまま適用できるため、上位設計は一切無駄にならない）。

---

## 5. 主要参考文献・根拠資料
1. **Titans**: Behrouz, A., Zhong, P., & Mirrokni, V. (2025). *Titans: Learning to Memorize at Test Time*. Google Research.
2. **Titan-Llama**: Pan, S., & Behrouz, A. (2025/2026). *Titan-Llama: Retrofitting Pre-trained LLMs with External Neural Memory Modules*.
3. **MIRAS (MONETA / YAAD / MEMORA)**: Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025). *It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization*.
4. **Memory Caching (SSC / GRM / Memory Soup)**: Behrouz, A., Li, Z., Deng, Y., Zhong, P., Razaviyayn, M., & Mirrokni, V. (2026). *Memory Caching: RNNs with Growing Memory* (arXiv:2602.24281).
5. **In-Place TTT**: ByteDance Seed & Peking University (ICLR 2026 Oral). *In-Place Test-Time Training*.
6. **Google Sleep Framework**: Behrouz, A., Hashemi, F., Javanmard, A., & Mirrokni, V. (2026). *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories*. Google Research.
7. **MYN 既存実測資産**:
   - `tyumu/MYN-MemTv2`: `2026-12-13-memtv2-3-phase0-diagnostic.md`, `2026-12-13-memtv2-3-step2-result.md`, `2026-12-14-stage-a0-5-bos-cassette-result.md`, `2026-12-14-rtx3060-mvp-smoke-test-result.md`
   - PVE 実測・設計資産: `/root/myn-freshness-calibration-2026-10-13.md`（冪則 `(1+dt/2)^-0.35` 校正）, `/root/myn-emotion-steering-integration-2026-10-06.md`（12軸残差ステアリング `vecs_myn_v2.npz`）
