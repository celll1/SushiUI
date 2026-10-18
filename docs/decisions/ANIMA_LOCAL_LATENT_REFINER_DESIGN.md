# 局所latent精緻化枝: Animaへの適用例

状態: **experimental実装済み、2026-10-16**。CPU回帰・実checkpoint GPU数値検証を通過。
品質受入P4とownerのfrontend build/type-checkは未了。
[architecture・codec非依存の共通設計](LOCAL_LATENT_REFINER_DESIGN.md)が規範を所有する。
本書の数値や接続位置は一例で、他architectureやcodec pairの制約ではない。
検証条件は[実装記録](../audits/LOCAL_LATENT_REFINER_IMPLEMENTATION.md)を参照する。

## 1. 例の寸法と動機

根拠は[Anima設定](../../backend/core/models/anima/config.py)、
[patch/head/block](../../backend/core/models/anima/anima_models.py)、
[full passthrough](../../backend/core/models/components/latent_adapter.py)。
1472×896画像、元16ch/8xからtarget64ch/16x、patch 2の場合:

| 量 | 元Anima | 現在のswap |
|---|---:|---:|
| 外部latent格子 | 184×112×16 | 92×56×64 |
| 外部latent総要素数 | 329,728 | 329,728 |
| 本体画像token数 N | 5,152 | 1,288 |
| 本体幅 D / block数 | 2048 / 28 | 2048 / 28 |
| 一層の主画像hidden要素数 ND | 10,551,296 | 2,637,824 |
| 内部latent IO | 16ch | 旧表現用16ch＋target用64ch＝80ch |

総hidden要素数は1/4だが、パラメータ数や画質上限が1/4という意味ではない。
target latent自体より小さな次元へ押し込めているわけでもない。
64chは元latentの単なるpixel shuffleではなく、別codecの特徴である。
ぼけの原因がhidden容量不足だとは確定しておらず、枝の効果は共通設計のmatched比較で判定する。

## 2. Anima Prediction/FeaturePort

Animaのこの構成ではqを外部velocityとして指定し、共通設計のidentity assembleを使う。

```text
x_sigma = (1 - sigma) * z_clean + sigma * eps
q_target = eps - z_clean
q_base = 既存head → unpatchify → output bridge＋推定noise残差
delta_q = R(x_sigma, q_base, U, sigma)
q_final = (q_base.float() + delta_q).to(q_base.dtype)
z_pred = x_sigma - sigma * q_final
loss = mean((q_final - q_target)^2)
```

Hは最後のDiT block出力、`final_layer`のLayerNorm/AdaLN前の画像hidden。
q_baseは[map_image](../../backend/core/models/anima/vae_alignment.py)まで終えた値で、
その後に一度だけ枝を呼ぶ。枝へ旧16chや内部80chの教師を渡さない。
sigmaは現在の物理係数、clean=0/noise=1。真のepsやz_cleanはloss側だけが所有する。

```mermaid
flowchart LR
    X["現在のtarget x_sigma"] --> B["既存Anima・N/Dを維持"]
    B --> V["外部velocity q_base"]
    B -->|Hを小幅化・格子へ展開| R["共通局所枝"]
    X --> R
    V --> R
    T["現在のsigma"] --> R
    V --> A["q_final"]
    R -->|delta_q| A
```

## 3. 最初のprofile候補

profile IDは`image_p2_l4`（任意幅）と旧presetの`image_p2_k128_l4` / `image_p2_k256_l4`。
`latent_refiner_width`で任意の正整数幅を指定でき、0はpreset/保存幅を使用する。
この適用の初期値を他architectureのdefaultにしない。

| field | 候補値 |
|---|---|
| axes / patch | 画像2D、外部5D境界ではT=1を検証、spatial patch=(2,2) |
| x_sigma / q_base / delta_q | `[B,C,h,w]`、C/格子はtarget宣言から取得 |
| H / U | `[B,1,h/2,w/2,D]` / `[B,k,h,w]`、Dは本体宣言から取得 |
| local module | 共通local_dense_v1、L=4、kernel=(3,3)、対称zero padding 1 |
| k | 任意の正整数。128/256はpreset。k<Cは出力補正が低rankになる。最適値の主張ではない |
| context配置 | channel-major、`U[b,c,2i+r,2j+s]=P(norm(H))[b,i,j,4c+2r+s]` |
| step embedding | Anima Timestepsと同じcos/sin順、max period=10000、物理sigmaのみ |
| time MLP | Linear(k,4k) → SiLU → Linear(4k,k) |
| precision/init | 共通FP32契約、最終出力層だけzero-init |

Anima出力headの`(phase_y,phase_x,channel)`とcontextの
`(channel,phase_y,phase_x)`を混同しない。local経路の半径は8 latent cellで、Hの大域依存は別である。
このprofileは単一画像用であり、動画や他patchへ名前だけ変えて流用しない。

## 4. 接続時の範囲と入口

この最初の適用はGaussian alignment v2、full passthrough、native AnimaのFull FTを対象とする。
noise_estimate/noise_outputの両側推定を要求し、legacy leak拒否を保持する。
これは共通refinerがfull passthroughやGaussianを必須とするという意味ではない。

既存画像側scopeの`train_unet=true`を要求し、枝groupのowner componentは`unet`とする。
refiner_onlyではDiT/bridge/LLM adapterを凍結し、joint/base_onlyは既存scopeに従う。
LR因子の初期比較候補は1。optimizer/EMA/parked state/GAS等の契約は共通設計をそのまま適用する。

| 既存の入口 | 接続の責務 |
|---|---|
| [anima_models.py](../../backend/core/models/anima/anima_models.py) `forward_mini_train_dit` | Hを明示取得し、外部velocity確定後に共通枝を一度呼ぶ |
| [anima_loader.py](../../backend/core/models/anima/anima_loader.py)、[residual_unet.py](../../backend/core/models/anima/residual_unet.py) | 共通manifest/profileのpreflight、FP32 strict load |
| [anima_adapter.py](../../backend/core/training/adapters/anima_adapter.py) | mode別scope、専用group、named保存/復元 |
| [anima_ops.py](../../backend/core/training/ops/anima_ops.py) | loss/reconstruction/debugをq_finalへ統一 |
| [anima_pipeline_ops.py](../../backend/core/models/anima/anima_pipeline_ops.py) | 各solver評価とCFG両側を同じforwardへ接続 |

通常Full FT、定期sample、txt2img/img2img/inpaintを一致検証する。
分割学習、TREAD、BlockSkip/dropout、FBCache、Spectrum、NAG、
reference-style、LoRA/ReLoRA/ControlNet、外部adapter、compile、量子化本体は最初のprofileでは拒否する。
学習partition設定は全予定bucketでfull-grid fallbackを保証できる場合だけ受理する。
Anima単一main streamのresidual/hybrid U-Netは、最終headより前に外側の格子へ戻すため、
全体キャンバス実行でrefinerを継承できる。parent-grid変換は対象外とする。
旧swapを直接poolするU-Netでも外側のH・q_base・x_tは対応するが、
縮小による本体の出力差をrefinerが補償する保証はない。
生成は`anima_partition`でnative本体を分割できる。CFG各側のq/Hをcore単位で組み立て、
共通枝のhalo付き分割を一度適用する。noise推定は両境界ともfull x_t推定の切出しを使う。
この分割生成の受理範囲は従来どおりであり、legacy U-Netの分割生成は受理しない。
詳細は[共通execution契約](LOCAL_LATENT_REFINER_DESIGN.md#8-capabilityと非対応経路)と
[検証記録](../audits/LOCAL_LATENT_REFINER_IMPLEMENTATION.md)を参照する。
他architectureの共通core利用を、このAnima固有の拒否一覧で制限しない。

共通metadata `sushi.latent_refiner`と共通APIを使う。
tensor prefixはAnima DiT rootに対する`latent_detail_refiner.`で、単一ファイル内では`net.`が付く。
幅の拡張・縮小は共通設計のreader v2 migrationを使い、codec・patch・深さは維持する。
training modeは`sushi.latent_refiner.training_mode`に保存し、明示指定がない継続では保存値を使う。

## 5. この寸法での解析費用

以下は**測定値ではなく主要演算数の解析**。Norm/FiLM、transfer、backward、optimizer、
TE/VAEやFP32 kernelの実効速度を含まない。
N=1288、D=2048、28層、text長T=512、text幅E=1024、MLP比4の場合:

```text
M_block = 14*N*D^2 + 2*N^2*D + 2*N*T*D + 2*T*E*D
M_base  = 28*M_block = 2.443709513728e12 MAC
A = 4*N = 5152; C = 64; P = 4; L = 4; V = 9
M_refiner = N*D*P*k + A*(2*C+k)*k + A*L*2*V*k^2 + A*k*C
```

| k | 枝forward主要GFLOPs | M_refiner / M_base | 主要行列parameter数 |
|---|---:|---:|---:|
| 128 | 15.2783 | 0.3126% | 2,269,184 |
| 256 | 55.2044 | 1.1295% | 6,930,432 |

parameter数欄はprojection/Convのweightのみ。格子特徴一つは659,456 / 1,318,912要素。
この百分率をstep時間の増分に使わず、他architecture・codecへ転用しない。
全層D=8192案の約14.4倍という主要演算数とは、追加箇所と幅が異なる。

## 6. この適用の実験候補

共通設計のP1-P4を満たした後、本体固定の枝のみ学習、続いて通常Full FT対jointを比較する。
品質評価候補はheld-outのsigma帯別velocity/clean MSE、decoded pixel/LPIPS/gradient差と、
事前固定8 prompt×4 seedの顔・髪・線・構図・ringing/粒状感。
本体固定比較が不合格ならjointへ進まず、悪化例と不確かさも報告する。

この画像profileの暫定費用予算は、通常Full FT対jointでstep中央値増分10%以内、
GPU allocated peak増分1 GiB以内とする。未測定の受入予算であり、他profileの保証ではない。
同じbucket/batch/GAS/dtype/offloadで測り、128が予算を満たさなければ原因を調べる。
256は別armとする。設計commitだけでは学習を開始しない。
