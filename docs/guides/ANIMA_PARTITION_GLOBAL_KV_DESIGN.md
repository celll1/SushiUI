# Anima 完全タイル分割＋低解像度グローバルパス連動・分離KV 設計書

作成 2026年12月7日。対象構成は Anima（`6F16C6F+CNN256` ほか native codec 構成を含む全28ブロック DiT、FP32 owner / BF16 compute、gradient checkpointing）。

## 1. 背景と動機

[2026-12-07 全体文脈監査](../audits/ANIMA_PARTITION_GLOBAL_CONTEXT_20261207.md) および本設計に先立つ Step 0 ゼロショット検証により、既存2方式の限界が確定した。

| 方式 | 2048² (4分割) 構図 | 4096² (16分割) 構図 | 4K 学習 VRAM 則 | 主な限界 |
|---|---|---|---|---|
| 旧全段タイル＋`global_adapter` | 破綻（4/4で4構図に分裂） | 破綻 | $O(\text{tile})$ | 入力層への1回加算・テキスト/時刻なし・ゼロ初期化×極小LR |
| 現行段別分割（`stagewise_v1`） | 成立（4/4で単一構図） | **破綻**（middle が `128×128` 格子で RoPE 外挿崩壊） | **$O(B \cdot N_{\text{full}})$** | 全解像度 FP32 カット＋全解像度 `CNN256` により 4K で重い CPU offload が不可避。中間16層に MLP 制約（半径 0.005）＋盲目 fine 12層の補償負荷が集中 |

### Step 0 ゼロショット検証の主要発見

本番チェックポイント（step 524462、学習なし・重み変更なし）を用い、同一プロンプト（`rating:general` 合成2種）・同一 seed で 2048×2048（4タイル）および 4096×4096（16タイル）を比較した（証跡は追跡外の `local/anima-global-kv-20261207/` に保持）。

1. **4096² で `stagewise_v1` は構造的に崩壊する**:
   4096²・16タイル（24 steps）で `stagewise_h0` は 131.0 秒・ピーク 12.45 GiB を要し、middle 段（`128×128` coarse tokens、RoPE 範囲 `0..256`）が学習解像度外へ外挿して人物と建築物が融合する破綻を起こした。
2. **「分離 KV 参照だけ（ゼロショット）」では4タイルを1構図に統合できない**:
   全段タイル実行でグローバルパス（`32×32` または `48×48`）の KV を `concat` / `blend` しても、各タイル自身の残差ストリーム（`x + CrossAttn(text) + MLP`）が上書きされないため、4象限が各々独立した被写体を描いた。
3. **「空間整列した低周波特徴アンカリング」を加えると、ゼロショットでも 2K・4K とも単一構図へ統合される**:
   固定解像度（`64×64` パッチ＝1024² 相当）のグローバルパスの中間特徴から各タイル領域を双線形サンプリングし、低周波成分をアンカリング（$X_{\text{tile}} \leftarrow X_{\text{tile}} + \beta (G_{\text{tile}} - \text{low}(X_{\text{tile}}))$）すると、**学習ゼロ・完全タイル完結**のまま 2048²（4タイル、ピーク **8.40 GiB**）と 4096²（16タイル、126.0 秒・ピーク **8.47 GiB** — `stagewise_v1` より高速かつ 4.0 GiB 省VRAM）の双方で単一構図が成立した。
   一方、未学習のまま $\beta = 1.0$ で直接置換すると $\sigma_{\text{global}} \neq \sigma$ の帯域差と双線形拡大に由来する格子模様が残る。これを解消し高精細と構図整合を両立するため、Step 1 で**学習可能な二経路結合モジュール（`AnimaGlobalKVCoupling`）**を導入する。

## 2. 設計目標と容量要件

1. **VRAM の真の $O(\text{tile}) + O(1)$ 化**:
   各タイルは blocks 0–27 および `CNN256` をタイル単位で完走して即座に `.backward()`・グラフ解放する。グローバルパスは解像度によらず固定トークン上限で実行するため、4096²・batch 4 でも CPU offload なしで収まる。
2. **4K 級での RoPE 外挿回避**:
   グローバルパスは常に Anima の得意解像度（`48×48`〜`64×64` パッチ＝768²〜1024² 相当）で動作するため、キャンバスが 4K/8K になっても全体構図が外挿崩壊しない。
3. **中間層容量圧迫の解消**:
   グローバルパス・タイル側ともに **全28層（2B パラメータ全体）** を使用する。非分割経路（全画面学習・全画面生成）は結合モジュールを一切通らないため、既存の全画面品質との重み干渉がない。
4. **既存 run からの無破壊移行**:
   結合モジュールはステップ 0 で厳密に恒等出力（ゼロ初期化ゲート）となり、既存の重みと全 942 個の名前付き optimizer state をそのまま復元できる。一方でステップ 1 から非ゼロ勾配が流れ、専用の高学習率グループで速やかに立ち上がる。

## 3. アーキテクチャ仕様（`global_kv_v1`）

### 3.1 SNR 整合ダウンサンプリングとグローバルパス

任意の入力 latent $x_t \in \mathbb{R}^{B \times C \times 1 \times 2H \times 2W}$、時刻 $\sigma \in [0, 1]^B$ に対し、グローバル格子 $(H_g, W_g)$ を次の規則で決める。

- アスペクト比を保ち $H_g W_g \le M_{\max}$（`anima_global_kv_max_tokens`、既定 `2304`＝`48×48`）を満たし、`6F16C6F` の 2×2 整列要件に従い $H_g, W_g$ を最小 4 以上の偶数へ丸める。
- $x_t$ を 2D 面積補間（`F.interpolate(..., size=(2*H_g, 2*W_g), mode="area")`）で縮小する。1次元ボックスフィルタの重み $w$ から厳密な雑音標準偏差倍率 $\rho = \rho_H \rho_W$（整数倍率 $k \times k$ 時は厳密に $1/k$）を求め、次式で正規化する：
  $$s = (1 - \sigma) + \sigma \rho, \qquad x_{\text{global}} = \frac{\text{area}(x_t)}{s}, \qquad \sigma_{\text{global}} = \frac{\sigma \rho}{s}$$
  これにより $\sigma = 1$ では厳密に単位分散ガウス雑音（かつ各タイル雑音の低周波成分と位相一致）、$\sigma = 0$ では厳密な縮小クリーン画像、全 $\sigma \in [0, 1]$ で Flow Matching の分布と一致する。
- グローバルパスは Anima 本体（全28層）を用いて **`torch.no_grad()`（v1 既定）** で 1 回だけ実行し、代表ブロックの中間出力（Anchor 用）と self-attention の RoPE 適用前 `(k_raw, v_raw)`（KV 用）を捕捉する。
  - **CFG 隔離**: 学習時の CFG pair 拡張（`B + pairs` 行）や生成時の pos/neg 分岐では、条件行・無条件行それぞれが自身のグローバルパスを持ち、無条件タイルへ条件テキストがリークしないことを保証する。
  - **Style / Control との整合**: キャプチャ中は `_style_ctx` を一時無効化する。LLLite 等の空間制御は全画面 box `(0, 0, H, W)` としてグローバルパスにも適用する。

### 3.2 二経路結合モジュール（`AnimaGlobalKVCoupling`）

`Anima` のサブモジュール `model.anima_global_kv` として保持する。対象ブロックは固定デフォルトとする（メタデータ宣言に記録）。

- **Anchor 対象ブロック（6層）**: `anchor_blocks = (3, 6, 11, 16, 21, 24)`（fine 入口・middle 全域・fine 出口を横断し、`CNN256` 細部ブロックにも空間アンカーを直接供給）
- **KV 対象ブロック（9層）**: `kv_blocks = (6, 8, 10, 12, 14, 16, 18, 20, 21)`（標準 self-attention を持つ coarse 中間層全域に配置し、`6F16C6F+CNN256` 上で全9層が確実に稼働）

#### 経路 1: 時刻条件付き・デュアルストリーム空間アンカー（`SpatialGlobalAnchor`）
ブロック $l \in \text{anchor\_blocks}$ の出力 $X_{\text{tile}} \in \mathbb{R}^{B \times 1 \times h_t \times w_t \times D}$ と時刻埋め込み $e = \text{emb}_{B,T,D}$ に対し、グローバル出力 $G^{(l)} \in \mathbb{R}^{B \times D \times H_{gb} \times W_{gb}}$ からタイル領域 `box` をサブピクセル双線形サンプリングして $G_{\text{tile}}$ を得る。

タイル側の対応低周波成分 $\text{low}(X_{\text{tile}})$（グローバル格子密度へ area 縮小後に双線形復元）と $G_{\text{tile}}$ を別個の RMSNorm＋1×1 射影で統合し、時刻 $e$ からの FiLM 変調（scale/shift）と 3×3 空間畳み込みを通すとともに、時刻条件付きダイレクトゲート $\beta_l(e) = \beta_l + W_{\text{direct}}\,\text{SiLU}(W_{\text{time}}\,\text{SiLU}(e))$ で差分 $\Delta = G_{\text{tile}} - \text{low}(X_{\text{tile}})$ を残差加算する：
$$h = \text{Conv}_{1\times 1}^{g}(\text{RMSNorm}_g(G_{\text{tile}})) + \text{Conv}_{1\times 1}^{l}(\text{RMSNorm}_l(\text{low}(X_{\text{tile}})))$$
$$Y_{\text{tile}} = X_{\text{tile}} + \tanh(\beta_l(e)) \odot \Delta + \text{Conv}_{1\times 1}^{\text{up}}\!\left(\text{SiLU}\!\left(\text{Conv}_{3\times 3}\!\left(h \odot (1 + s(e)) + b(e)\right)\right)\right)$$
- $\beta_l$・$W_{\text{direct}}$・FiLM 出力・`Conv_up` 重みはすべて `0` 初期化。
- **ステップ 0**: 厳密に $Y_{\text{tile}} = X_{\text{tile}}$（恒等保存）。
- **ステップ 1**: $\Delta \neq 0$ かつ $\text{SiLU}(e) \neq 0$ であるため $\beta_l$・$W_{\text{direct}}$・`Conv_up` に即座に非ゼロ勾配が流れ、高 $\sigma$（構図形成）で開き低 $\sigma$（細部精錬）で閉じる時刻選択的ゲーティングにより勾配相殺を防ぎつつ、デュアルストリーム＋FiLM が $\sigma_{\text{global}} \leftrightarrow \sigma$ の分布ずれと双線形格子を吸収する。

#### 経路 2: 時刻条件付き・全画面 RoPE 分離 Global KV Attention（`DecoupledGlobalKV`）
ブロック $l \in \text{kv\_blocks}$ の `self_attn` 内部で、タイル側 self-attention 計算直後に、既存の `q`（`q_norm` 済み・タイル実座標 RoPE 済み）をそのまま流用する。

- グローバルパスで捕捉した RoPE 適用前の `(k_raw, v_raw)` および `g_hidden` に対し、低ランク残差補正（`RMSNorm(g_hidden) → Linear(D, r) → Linear(r, D)`、出力ゼロ初期化）を加えた `k_g, v_g` を作る。
- `k_g` に **全画面連続プール座標 RoPE**（$y_g = (i + 0.5)(H / H_{gb}) - 0.5$）を適用する。タイル `q` の実座標との差 $p_{\text{tile}} - p_{\text{global}}$ が平行移動不変でなくなるため、各タイルトークンはキャンバス全体における自分の位置と遠方オブジェクトの相対配置を直接参照できる。
- マスク不要の純粋な FlashAttention を 1 回実行し、ヘッド別の時刻条件付きゲート $\gamma_l(e) = \gamma_l + W_{\text{kv\_time}}\,\text{SiLU}(e) \in \mathbb{R}^{B \times N_{\text{heads}}}$（`0` 初期化）で加算してから既存の `output_proj` へ渡す：
  $$\text{attn\_out} = \text{Attn}(q, k_{\text{tile}}, v_{\text{tile}}) + \tanh(\gamma_l(e)) \odot \text{Attn}(q, k_g, v_g)$$
- **ステップ 0**: $\tanh(0) = 0$ で厳密に恒等保存。
- **ステップ 1**: 既存の学習済み `k_proj, v_proj` により $\text{Attn}(q, k_g, v_g) \neq 0$ であるため、$\gamma_l$ と $W_{\text{kv\_time}}$ の双方に即座に非ゼロ勾配が立つ。
- `training_pointwise.py` の `fused_norm` / `fused_residual` には hook や wrapper を一切挟まないため、既存の融合カーネルと Dynamo キャッシュをそのまま維持する。

#### パラメータ規模と最適化設定
`rank = 64`（既定）時：
- Anchor 6層: 約 3.43M パラメータ
- KV 9層: 約 5.03M パラメータ
- 合計: **8,460,432 パラメータ（FP32 32.3 MiB、モデル全体の約 0.4%）**
- `AnimaFullParameterAdapter.arch_param_groups()` に専用グループ `"anima_global_kv"` を追加し、`lr = unet_lr * anima_global_kv_lr_factor`（既定 `100.0`、`unet_lr = 7e-7` なら `7e-5`）で学習する。

### 3.3 Gradient Checkpointing との整合
`Block.forward()` の `torch.utils.checkpoint(..., use_reentrant=False)`（`standard` / `cpu_offload` / `async_cpu_offload`）で再計算時にもテンソルと勾配が正しく接続されるよう、グローバル特徴（Anchor 用テンソル、KV 用 `(g_hidden, k_raw, v_raw, g_rope)`）は `ContextVar` に隠さず **`Block.forward` の明示引数**（または非勾配定数テンソル＋明示モジュール呼び出し）として渡す。

## 4. 設定・API・チェックポイント契約

`backend/api/param_defaults.py` を単一正本とし、`openapi.yaml`・`backend/api/routes.py`・`backend/core/training/training_config.py`・フロントエンドを同期する。

| キー | 既定値 | 範囲・型 | 意味 |
|---|---:|---|---|
| `anima_partition_execution` | `"local"` | `"local" \| "stagewise" \| "global_kv"` | Anima 分割実行方式の選択 |
| `anima_global_kv_rank` | `64` | int `[16, 512]` | Anchor / KV 結合層の低ランク幅 |
| `anima_global_kv_max_tokens` | `2304` | int `[256, 4096]` | グローバルパスの最大パッチトークン数（例: `48×48`） |
| `anima_global_kv_lr_factor` | `100.0` | float `(0, 10000]` | `unet_lr` に対する結合層初期学習率倍率 |
| `anima_global_kv_lr_decay_steps` | `4000` | int `[0, 1000000]` | 結合層自身の分割更新回数（optimizer state の `step`）に応じて、対数コサインで近傍メイン成分（`attn_mlp`）の LR へ自動収束させる更新数。`0` で自動収束オフ |
| `anima_global_kv_hold_steps` | `0` | int `[0, 1000000]` | 本体ホールドの分割更新数。下記 4.1 参照。`0` でオフ |

### 4.1 本体ホールド（`anima_global_kv_hold_steps`）

結合層のゲートが閉じたまま本体が分割更新を受けると、各タイルは全画面キャプションのまま独立した切り抜き画像として学習される（run185 step 524462 以降、切り抜き構図のサンプルを観測）。ホールド中の分割更新では本体を更新しない。

- ホールド中の分割更新では `anima_global_kv` 以外のモデル全パラメータの `requires_grad` を forward/backward の間だけ外す。本体の勾配は `None` のままで optimizer は本体を更新しない（運動量・weight decay も進まない）。全画面混合の更新は従来どおり本体を学習する。テキストエンコーダ学習・`num_optimizer_groups > 0` とは併用不可。ホールド終了直後の本体の更新は、ホールド前の Adam モーメントから再開する。
- Global-KV の分割更新は、ホールドの有無に関わらず入力の大きいタイルから処理する（重み勾配の確保前に最大のタイルを処理し、ピークを下げる）。
- 時計は結合層の optimizer age。ホールド初回の arm 時の age を `origin` として学習 state（`*_state.json` の `anima_global_kv_hold`）に保存し、`age - origin < anima_global_kv_hold_steps` の間ホールドする。再開時は保存済み `origin` を使い、値を変えればホールドの終点だけが動く。optimizer state が失われて age が `origin` を下回った場合は現在の age で arm し直す。
- arm 時に結合層 LR の収束を `origin` から再開する（ピーク倍率から `anima_global_kv_lr_decay_steps` で `attn_mlp` へ収束）。直前の LR から `optimizer_warmup_steps` 回の分割更新で幾何的にランプする。
- 分割更新ごとに `anima_global_kv_hold`（0/1）と、σ 格子 10 点上の平均 `|tanh(gate)|`（`anima_global_kv_anchor_gate` / `anima_global_kv_kv_gate`）を記録する。

- **チェックポイント宣言**: メタデータキー `sushi.anima.partition_global_kv` に JSON（`schema_version: 1`, `algorithm: "global_kv_v1"`, `rank`, `max_tokens`, `anchor_blocks`, `kv_blocks`, `hidden_dim`, `num_heads`）を保存する。
- **復元と互換性**:
  - `load_anima_dit()` が `sushi.anima.partition_global_kv` を検出したら `model.anima_global_kv` を自動構築し、欠損・余剰・非有限値を厳格検査する。
  - 生成時の `AnimaPartitionExecutor` は `model.anima_global_kv` が存在すれば `global_kv_v1` 経路で自動実行する（旧 `anima_partition_global_adapter` や `_anima_stagewise` より優先し、旧重みの読み書き互換は維持する）。
  - 学習時の `dit_partition_mode = "tile_budget"` および `anima_partition_full_frame_mix_probability` は `anima_partition_execution in ("stagewise", "global_kv")` の両方で利用可能とする。
  - `global_kv` の checkpoint から `anima_partition_execution = "stagewise"` で再開すると、結合モジュールをモデルから外し、以降の checkpoint は stagewise として保存する（結合層の重みは最後の `global_kv` checkpoint に残る）。実験契約は `global_kv_v1 → stagewise_v1` を許可し、本体の named optimizer state はそのまま復元される。
  - `global_kv` は halo 0 を既定とするが、タイル完結型のため任意の偶数 halo（例：生成時の halo 4〜8）とも矛盾なく動作する。

## 5. 検証ゲート（Step 1）

1. **CPU 単体・契約検証**:
   - ゼロ初期化時の非分割・旧ローカル出力との厳密一致。
   - ステップ 1 での `beta_l`・`gamma_l`・AnchorNet・KV LoRA 全パラメータの有限・非ゼロ勾配。
   - `gradient_checkpointing`（`standard` / `cpu_offload` / `async_cpu_offload`）と非 checkpointing の勾配一致。
   - CFG 条件行／無条件行の非リーク検証（条件テキストを変更しても無条件タイル出力がビット同一）。
   - 任意縦横比（正方形・縦長・横長）の SNR 整合縮小と全画面 RoPE の幾何整合。
   - チェックポイント保存・再読み込みラウンドトリップ、既存名前付き optimizer state の無破壊復元＋新規 `anima_global_kv` グループ独立 LR。
   - `py_compile`＋CUDA スタブ実 import、`openapi.yaml` 整合、フロントエンド `npm run verify -- --build`。
2. **隔離 GPU 検証（本番 run185 には一切触れない）**:
   - 実重み（step 524462 コピー）での **2048²（batch 4、4タイル）および 4096²（batch 1 / batch 4、16タイル）の速度・ピーク VRAM・CPU offload ゼロ・`fused_norm` フォールバックゼロ**の実測比較（対 Stagewise）。
   - 隔離短期学習プローブ（数百更新）による有限更新・ゲート開度推移・2K/4K 生成の構図および格子模様解消の確認。
