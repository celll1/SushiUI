# Anima Global-KV 学習の速度欠陥と本体ホールド

作成 2026年12月11日。run185 を `global_kv_v1` に移行した step 524462 以降、分割更新が stagewise 時代より大幅に遅くなった原因の特定と修正、および結合モジュールだけを学習する本体ホールド（`anima_global_kv_hold_steps`）の追加をまとめる。関連: [設計書](../guides/ANIMA_PARTITION_GLOBAL_KV_DESIGN.md)、[Step 1 監査](ANIMA_GLOBAL_KV_STEP1_20261207.md)、[Step 2 監査](ANIMA_GLOBAL_KV_STEP2_20261208.md)。

## 1. 「Global-KV の方が速い」の確認

- 設計書の「stagewise より高速」は 4096² **生成**（16 タイル、126.0 秒 対 131.0 秒）の結果である。
- **学習**の Step 1 probe は Global-KV が約 9–10% 遅く（2048² b4: 9.374 → 10.181 秒、4096² b1: 10.602 → 11.671 秒）、VRAM のみ少なかった。
- 本番 run185 の分割更新（CFG ペアなし、中央値）は stagewise 時代の 2.5–3.5 倍だった。

| 形状 | stagewise | Global-KV（修正前） |
|---|---:|---:|
| 2 分割 b1 <6k tokens | 1.51 s | 4.60 s |
| 2 分割 b1 ≥14k tokens | 2.66 s | 4.64 s |
| 4 分割 b1 ≥14k tokens | 3.90 s | 10.25 s |
| 2 分割 b4 <10k tokens | 5.31 s | 6.89 s |

Global-KV 側だけ、トークン数にほぼ依らずタイル1枚あたり約2秒の固定費が乗っていた。

## 2. 原因: cuDNN の形状ごとの実行時コンパイル

hybrid UNet の局所補正 `LocalCorrection`（`backend/core/rewiring/hybrid_modules.py`）の depthwise 3×3 conv（2048 ch、groups=2048）は、`HybridExecution.grid()` と LayerNorm 後の `movedim` が作る channels-last ストライドの入力を受ける。この組み合わせで cuDNN 9 は新しい形状のたびに NVRTC でカーネルを実行時コンパイルする。

- 本番設定の隔離 run（probe run 186、run185 step 552912 を読み取り専用で resume）の py-spy ネイティブスタック: autograd スレッドの約 10%、主スレッドの約 6% が `cudnn::backend::ExecutionPlan::finalize_internal` → `EngineInterface::compile` → NVRTC。呼び出し元は `LocalCorrection.forward`（forward・checkpoint 再計算・backward）。同期間の GPU 使用率サンプルの 42% が 10% 未満。
- 単体計測（入力 bf16、autocast、fwd+bwd、新形状 20 個の合計）:

| conv | channels-last ビュー | NCHW 連続 |
|---|---:|---:|
| depthwise 2048ch 3×3 | 7448 ms（最大 402 ms） | 137 ms |
| 1×1 2048→64 / 64→2048 / 2048→256 / 256→2048 | 88–177 ms | 127–172 ms |
| 3×3 256ch / 64ch | 70–92 ms | 82–88 ms |

同じ形状の2回目以降はどちらも同等（20 形状で 66 ms 対 70 ms）。
- Global-KV は全 28 ブロックと結合モジュールをタイル形状で実行し、分割比が 0.35–0.65 の乱数なのでほぼ毎ステップ新形状になる。stagewise は中間 16 ブロックを全画面形状（バケット数に限られる）で実行するため影響が小さかった。
- Step 1 probe は毎反復同じ正方形タイルを使ったため、コンパイルが warmup の1回で済み、この欠陥が見えなかった。

**修正**: depthwise conv の入力を `.contiguous()`（NCHW）にする（1 行）。conv アルゴリズムが変わるため出力はビット一致しない（浮動小数点誤差の範囲）。推論も同じ経路を通る。

## 3. 修正後の計測

### 3.1 同一形状列での比較

実重み（step 552912）・FP32 owner / BF16 autocast・全ブロック checkpoint・`fused_norm`・オフロードなし。本番相当のバケット形状を2分割した 14 形状（b1–b4、4k–16k tokens）を同じ乱数列で、腕ごとに別プロセスで実行。

| 腕 | 合計 | 中央値 | ピーク |
|---|---:|---:|---:|
| Global-KV 修正前 | 65.1 s | 4.69 s | 24.98 GiB |
| Global-KV 修正後 | 32.0 s | 2.25 s | 24.98 GiB |
| stagewise 修正前 | 48.1 s | 3.21 s | 21.09 GiB |
| stagewise 修正後 | 29.4 s | 2.19 s | 21.09 GiB |
| Global-KV 修正後・checkpoint 12 ブロック | 28.9 s | 1.98 s | 32.45 GiB |

修正後の Global-KV は stagewise 比 +8.7%（Step 1 の約 9% と一致）。形状別では小さい b1 キャンバスで 1.2–1.9 倍、大きいキャンバスやバッチ付きで同等以下。

### 3.2 本番経路

probe run 186（本番設定、`dit_partition_profile` 有効、py-spy なし）の分割更新:

| 形状 | 修正前（本番中央値） | 修正後 |
|---|---:|---:|
| 2 分割 b1 6–9k tokens | 4.6–4.7 s | 1.36–1.99 s |
| 2 分割 b1 ~15k tokens | 4.64 s | 2.69–3.48 s |
| 4 分割 b1 16k tokens | 10.25 s | 3.00–3.55 s |
| 2 分割 b3 15k tokens | 10.30 s | 7.41–7.67 s |
| 2 分割 b4 15k tokens | 12.36 s | 10.01–10.20 s |

グローバルパスは 1 ステップあたり 0.12–0.29 s。

## 4. VRAM の構造

同じ測定条件で、1 ステップを区間ごとに測った確保量（重み 8 GiB、FP32 勾配 8 GiB）:

| 区間 | Global-KV b1 156×104 | stagewise b1 156×104 |
|---|---:|---:|
| 1 枚目 forward 後 | 11.24 GiB | 11.79 GiB（prefix+middle） |
| 1 枚目 backward 後 | 16.20 GiB（全勾配確保） | 13.47 GiB（suffix 分のみ） |
| ステップ内ピーク | 22.05 GiB（2 枚目 forward） | 18.29 GiB（middle backward） |

- Global-KV は各タイルが全ブロックに触れるため、1 枚目の backward で全勾配が確保され、2 枚目の forward がその上に乗る。stagewise は中間・prefix の勾配を最後にまとめて作るので、2 分割・2K 程度では stagewise の方がピークが低い。タイル数が多く大きいキャンバスでは、stagewise の保持活性がキャンバスに比例して増え、Global-KV が逆転する（Step 1: 2048² 4 タイル b4、4096² 16 タイル）。
- 本番で Global-KV の CPU オフロード率が低かったのは、活性化ディスパッチャの stagewise 用予約見積もりが大きいことによる。
- **最大タイルを先に処理**: 勾配が確保される前に最大のタイルを処理するよう、Global-KV の入力グループを入力トークン数の降順に並べる（crop decode loss の選択タイルは従来どおり最後）。大きい方が後になる分割で、ピークが b1 23.04 → 22.05 GiB、b4 25.61 → 24.97 GiB になった。
- checkpoint するブロックを 12 に減らすと 9.7% 速くなるが、ピークは +7.5 GiB。既定値は変えない。

## 5. 本体ホールド（`anima_global_kv_hold_steps`）

結合層のゲートが閉じたまま本体が分割更新を受けると、各タイルが全画面キャプションのまま独立した切り抜きとして学習される。run185 では step 550k 以降のサンプルに、プロンプトに反して胴体だけを切り抜いた構図が seed をまたいで出た（8 seed 中 2）。ホールドの仕様は[設計書 4.1](../guides/ANIMA_PARTITION_GLOBAL_KV_DESIGN.md) に記載した。要点:

- ホールド中の分割更新は `anima_global_kv` 以外の `requires_grad` を forward/backward の間だけ外す。本体の勾配は `None` のままで optimizer は本体に触れない。全画面混合の更新は本体を学習する。
- 時計は結合層の optimizer age。arm 時の age を `*_state.json` に保存し、再開後に optimizer state を読み込んだ直後に arm する。arm で結合層 LR の収束を再開する（`optimizer_warmup_steps` のランプ付き）。LR ラムダは `Optimizer.load_state_dict` が差し替えた後の param group を参照する。
- ホールド中は重み勾配を確保しないため、活性化ディスパッチャの workload 署名に `global_kv_hold` を加えて別に較正し、予約量も結合層の勾配分だけにする。
- 記録: `anima_global_kv_hold`、σ 格子 10 点上の平均 `|tanh(gate)|`（`anima_global_kv_anchor_gate` / `anima_global_kv_kv_gate`）。step 552912 の値は anchor 0.019、KV 0.125。
- `num_optimizer_groups > 0`・テキストエンコーダ学習とは併用不可（設定時に拒否）。ホールドを 0 に戻すと、optimizer state の位置合わせ復元で戻った保存済みのキーを消し、従来の収束に戻る。

### 5.1 本番経路での確認

probe run 186（本番設定、`anima_global_kv_hold_steps = 12`）で、run A（step 552912 から開始、ホールド中に停止）→ run B（run A の checkpoint から再開）を実行した。

- arm 時の結合層 optimizer age は 14228 で、`*_state.json` に `{"origin": 14228}` が保存され、run B で引き継がれた。分割更新 12 回（run A で 1 回、run B で 11 回）の間ホールドし、13 回目から本体の更新に戻った。
- ホールド中の分割更新: `anima_mlp_updated_count` なし（本体の行列は更新されない）、勾配ノルム 0.003–0.026（結合層のみ）、ピーク 15.9–19.9 GiB。ホールド後の分割更新は MLP 32 行列を更新し、ピーク 26.9–35.6 GiB。全画面混合の更新はホールド中も本体を更新した。
- 結合層 LR は 7.0e-7 から分割更新ごとに約 2.8% ずつ増えた（200 回で収束倍率 1/250 からピークへ戻る幾何ランプ）。
- ホールドの開始・終了をまたいで `anima_fusion_disabled_kernels = 0`。

## 6. 検証

- バックエンド: 変更モジュールの `py_compile` と実 import。`anima_global_kv_test.py`（ホールドの勾配分離・arm と LR 再開・検証を追加）、stagewise 契約、partition runtime / experiments / plan / checkpoint、hybrid 系を含む 17 ファイル 253 件合格。LR スケジュール・活性化ディスパッチ系 914 件中 907 件合格。失敗 7 件は state harness の既存欠損で、未変更の HEAD でも同じ 7 件が失敗する。
- フロントエンド: `npm run verify -- --build`（型検査 0 診断、隔離ビルド成功）、`npm run test:contracts` 154/154、`openapi.yaml` 構文。
- 独立監査（読み取り専用）の指摘を反映: ホールドなしでは workload 署名を変えない、`num_optimizer_groups` との併用拒否、ホールド 0 での保存キー除去、説明文の統一。
- 生データ・スクリプト・プロファイルは `local/anima-gkv-speed-20261211/` に置き、追跡しない。
