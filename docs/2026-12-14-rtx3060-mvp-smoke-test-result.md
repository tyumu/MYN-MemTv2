# Windows RTX 3060 12GB 実機 `llama-server` 3要素 MVP スモークテスト結果

- **実行日**: 2026-12-14
- **実機環境**: Windows PC `kota` / **NVIDIA GeForce RTX 3060 12GB (WDDM)**（Driver `610.88`, CUDA `13.3`）
- **推論サーバ**: 標準 `llama-server.exe`（WinGet `ggml.llamacpp` build `8660`, Vulkan バックエンド）
- **モデル**: `D:\LLM\gemma-4-12b-it-Q4_K_M.gguf`（`6,791.9 MB`）
- **起動フラグ**:
  ```
  llama-server.exe -m D:\LLM\gemma-4-12b-it-Q4_K_M.gguf --host 127.0.0.1 --port 18080 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 12288 -ub 512 -np 1 --slot-save-path <slots_dir>
  ```
- **総所要時間**: `76.98s`（サーバ起動 `21.2s`、テスト終了後プロセス停止・VRAM 解放 `835 / 12,288 MiB` 確認済み）
- **結果 JSON**: `results/rtx3060_mvp_smoke_result.json`

## 1. 実測結果サマリー

| 検証項目 | 実測値 | 判定 |
| :--- | :--- | :---: |
| **RTX 3060 VRAM (`nvidia-smi`)** | `8,499 MiB`（起動直後）→ **`8,553 MiB / 12,288 MiB`**（5.6k tok 会話後、残余 **3.65 GiB**） | PASS |
| **Windows WDDM Dedicated / Shared** | Dedicated `7,719.6 MiB` / Shared `599.86 → 604.86 MiB`（`+5.0 MiB`、**WDDM スピルゼロ**） | PASS |
| **初回 Base Prefill (`3,748 tok`)** | `25.68 s`（Vulkan ビルド；起動時・夜間コンパクション時のみ） | PASS（CUDA ビルドでさらに短縮可） |
| **スロット保存 (`/slots/0?action=save`)** | **`1,406 ms`** / `286.21 MiB`（`3,751 tok`） | PASS |
| **Base キャッシュヒット想起 (`n=12`)** | **`100.0% (12/12)`**, `min_cache_n = 3,718`, **TTFT 中央値 `188.19 ms`** | PASS |
| **雑談過拒否 (`n=15`, `q8_0` 実カーネル)** | **`0.0% (0/15)`**（記憶内の桜並木エピソードを自然に雑談へ統合） | PASS |
| **Delta + 実会話 20T 後 (`5,604 tok`, SWA 窓外)** | 新規 **`100.0% (10/10)`**, 上書き **`100.0% (3/3)`**（陳腐化 `0%`）, **TTFT `191.41 ms`** | PASS |
| **スロット復元 (`/slots/0?action=restore`)** | **`247.9 ms`** で Base KV 完全復元 → 直後 `cache_n = 3,718`, `TTFT 213.1 ms`, 想起 HIT | PASS |

## 2. 重要な技術的発見
1. **カスタム PyTorch KV 基盤なしで完全成立**: 標準 `llama-server`（`-fa on -ctk q8_0 -ctv q8_0 -c 12288 -ub 512 -np 1`＋`cache_prompt: true`）＋ SQLite 1 ファイル（`mvp/memory_store.py`）＋薄いクライアント（`mvp/llama_client.py`）だけで、Colab 実験（Kill Test 1〜4）の成果をそのまま RTX 3060 12GB 実機で再現できた。
2. **SWA リングバッファ上書き問題の完全解決**: 20 ターンの実会話で SWA 窓（`W=1024`）が上書きされた後でも、`POST /slots/0?action=restore` が **わずか `248 ms`（0.25 秒）** で `286 MiB` の Base KV を復元し、25 秒の再 Prefill を回避できることを実証した。
3. **VRAM 余裕度**: 5.6k tok 時点でも `8.55 GiB / 12.29 GiB`（残余 `3.65 GiB`）と十分な余裕があり、将来的な Growth LoRA（`~0.3 GiB`）や 7k–10k tok への拡張も WDDM スピルなしで収容できる見通しが立った。
4. **最適化余地**: 今回使用した WinGet 版 `llama-server` は Vulkan バックエンドだったため初回 3.7k Prefill が `25.7s` かかったが、CUDA 版 `llama.cpp` バイナリへ差し替えれば起動・コンパクション時の Prefill もさらに 2〜3 倍高速化できる。
