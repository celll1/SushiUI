# Anima: target latent格子上の局所velocity精緻化枝

状態: **未実装の設計、2026-10-16**。所有者の「実装前に設計書をコミットする」
指定に基づくtracked decision。実装済み機能や画質改善の受入記録ではない。
この文書作成ではrun 184、学習設定、checkpointを変更しない。

## 1. 目的と判断の範囲

VAE swapで減らした画像token数と本体hidden幅を維持し、target latent格子上の
小幅な残差枝でチャンネル間・近傍位置の非線形処理を追加する。
本体全層の幅拡張、patch size変更、VAE再学習はこの案に含めない。

現在のぼけの原因がhidden容量不足だとは確定していない。入出力行列のfull rank、
訓練MSEの低下、背景の高周波RMS低下だけでは、鮮明さや汎化の改善を証明できない。
この枝は元Animaと同じ大域的な処理自由度を復元するものではなく、品質比較で棄却できる仮説である。

前提となる正しさの契約は[両側noise推定の決定](VAE_SWAP_NOISE_LEAK.md)と
[他architectureへの移植計画](VAE_SWAP_NOISE_LEAK_PORTING.md)が所有する。
本案でnoise推定・bridge校正・codec正規化を変更しない。

## 2. 現在の構造と表現量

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
64chは元latentの単なるpixel shuffleではなく、別codecが学習した特徴である。

## 3. 採用する接続

枝を`latent_detail_refiner`と呼び、**外部target座標のvelocity**へ残差を加える。
旧16chへの再射影や、80ch内部領域への出力補正は行わない。

Animaの規約を固定する:

```text
x_sigma = (1 - sigma) * z_clean + sigma * eps
v_target = eps - z_clean
v_base = 既存head → unpatchify → output bridge＋推定noise残差
delta_v = R(x_sigma, sigma, v_base, H)
v_final = v_base + delta_v
z_pred = x_sigma - sigma * v_final
loss = mean((v_final - v_target)^2)
```

`H`は最後のDiT blockの出力で、`final_layer`のLayerNorm/AdaLN前の画像hidden。
`v_base`は[map_image](../../backend/core/models/anima/vae_alignment.py)まで終えた値。
その**後**に一度だけ枝を呼び、refined velocityをsampler、loss、debug、reconstructionへ渡す。
枝の出力に再びbridgeやnoise残差を適用しない。

```mermaid
flowchart LR
    X["現在のtarget x_sigma・64ch"] --> B["既存Anima・NとDを維持"]
    B --> V["外部velocity v_base"]
    B -->|Hを小幅化・格子へ展開| R["局所残差枝"]
    X --> R
    V --> R
    T["実際のsigma"] --> R
    V --> A["加算 → v_final"]
    R -->|delta_v・64ch| A
```

### 入力の所有権

- `x_sigma`はそのforwardの**現在の外部状態**。bridge前の値を明示引数で保持する。
- `sigma`はそのforwardの実際の係数。Animaの`[0,1]`規約を使い、別モデルの時計や
  1000倍された値、前のsolver段階の値を渡さない。
- `z_clean`と生成に使った真の`eps`はloss側だけが所有する。
  枝・context・hidden cacheの入力に含めない。
- `H`と`v_base`は同じforward・同じ条件側から取る。条件付き/無条件側を共有しない。
- `delta_x0 / sigma`を経由せずvelocityを直接補正し、sigma=0での除算を作らない。

これにより最終予測全体は引き続き`F(x_sigma, sigma, text)`となる。
枝は各denoise評価で実行し、最終画像だけにかけるsharpen処理にはしない。

## 4. local_v1のテンソル仕様

v1は単一画像、patch temporal=1、patch spatial=2を対象とする。
外部格子をh×w、target幅をC、本体幅をD、枝幅をkとする。
最初の評価候補は**k=128、depth=4**。k=256は比較候補で、最適値の主張ではない。
v1の受理幅は128/256、depthは4に固定する。C/codec縮小率は宣言から読み、64/16を実装に固定しない。

| 入力/出力 | shape |
|---|---|
| 現在の外部状態とv_base | `[B,C,h,w]` |
| 最終hidden H | `[B,1,h/2,w/2,D]` |
| context特徴 U | `[B,k,h,w]` |
| sigma | `[B]`、scalarまたは`[B,1]`は検証後に正規化 |
| delta_v / v_final | `[B,C,h,w]` |

既存forwardの5D境界ではT=1を検証してsqueezeし、戻り値は元の5D形式に戻す。
batch間のbroadcast、画像のresize、端数格子の切り捨ては行わない。

```text
U = PixelShuffle2(Linear_D_to_4k(ChannelRMSNorm_D(H)))
r = Conv1x1_2C+k_to_k(concat(x_sigma, v_base, U))
e = MLP_k_to_4k_to_k(sinusoidal_embedding(sigma))
repeat depth=4:
    scale, shift = Linear_k_to_2k(e)
    u = ChannelRMSNorm_k(r) * (1 + scale) + shift
    u = Conv3x3_k_to_k(SiLU(u))
    u = Conv3x3_k_to_k(SiLU(ChannelRMSNorm_k(u)))
    r = r + u
delta_v = Conv1x1_k_to_C(r)  # この出力層のweight/biasだけZERO-INIT
```

contextの並びはPyTorch PixelShuffleと同じ`(channel, phase_y, phase_x)`。
`U[b,c,2i+r,2j+s] = P(norm(H))[b,i,j,4c+2r+s]`と定義する。
Animaの出力headの`(phase_y,phase_x,channel)`順を流用しない。

sinusoidal embeddingは既存Anima `Timesteps`と同じcos/sin順・max period=10000で、
物理sigmaをそのまま受け取る。time MLPは`Linear(k,4k) → SiLU → Linear(4k,k)`とする。

すべてstride 1、3×3はzero padding 1、1×1はpaddingなし。
ChannelRMSNormは各位置のchannel軸だけをFP32で正規化し、epsilon=1e-6、学習scale付き・biasなし。
H/Wを含む正規化は使わない。局所演算部分のx_sigma/v_baseに対する半径は8 latent cell。
H由来の大域的依存を含む予測全体の受容野が局所という意味ではない。

各Convはdenseにchannelを混合する。latentの空間高周波だけに出力を制限しない。
pixelの細線が、latentの空間変動とchannelの組合せのどちらに表れるかはcodec次第である。

### 初期化と精度

- context/stem/body/time層は通常の非ゼロ初期化、Norm scale=1、最後の出力層だけゼロ。
  学習gateも同時にゼロにして枝全体の勾配を止めない。
- attach直後は有限入力に対して既存出力と`torch.equal`で一致させる。
  初回は出力層、次の更新からstem/body/contextにも勾配が到達することを検証する。
- 枝のparameter・計算はFP32。本体BF16からcontext/入力をFP32へ変換し、
  `v_final = (v_base.float() + delta_v).to(v_base.dtype)`で戻す。
  小LR更新がBF16 parameter丸めで消える問題を避ける。保存時もFP32を保持する。
- 枝初期化は専用seedで行い、既存のdata/noise/sampling RNG状態を進めない。
  seedとattach元のprovenanceを記録する。

## 5. 学習・追加・再開

v1の追加と更新はAnima Full FTに限定する。VAEとtext encoderは従来どおり凍結する。
画像側Full FTの選択として`train_unet=true`を要求し、その中で下記modeが更新範囲を決める。
枝を付ける操作は停止済みcheckpointからの再開境界で明示的に行う。
稼働中プロセスへの追加、既存重みの上書き変換、自動rescanは行わない。
初回attachとmode変更はoptimizer更新境界で、pendingなGAS/exposure勾配がないことを要求する。
途中勾配を持つ保存は同じ構造・modeで境界まで継続して保存してから扱い、勾配を黙って捨てない。

| mode | 既存DiT/bridge/LLM adapter | 枝 | autograd |
|---|---|---|---|
| `refiner_only` | 全て凍結 | 更新 | 本体はno_grad、枝は通常のbackward |
| `joint` | 既存の学習scopeに従う | 更新 | H/v_baseから本体にも流す |
| `base_only` | 既存の学習scopeに従う | 凍結 | 枝を経由する本体への勾配を保持 |

最初の比較は`refiner_only`で本体を固定する。その後のjointは別実験とする。
`base_only`で枝を`no_grad`にしない。`refiner_only`の本体にも、保存tensorの制約がある
`inference_mode`を安易に使わず`no_grad`を使う。Hをグローバル変数やtrain専用tapに残さない。

新しいoptimizer groupは`latent_detail_refiner`、componentは`unet`。
`anima_refiner_lr_factor × body LR`を用い、既存IO/bridge groupへ重複登録しない。
因子の初期比較値は1とし、LR探索を行う場合は別armに分ける。
既存のglobal clip・per-parameter clip・集計を共有し、枝だけの二重clipを追加しない。

attach再開では以下を保存・照合する:

1. 既存parameterの名前・重み・存在するoptimizer moments・EMAを保持する。
   新規stateは枝prefixに限定し、保存時からmomentがない旧parameterは別途記録する。
2. 枝のEMAはlive値から開始し、新規parameterだけ既存のwarmup機構で初期化する。
   global step、scheduler位置、既存groupのLRを巻き戻さない。
   refiner_only中のbase EMAは固定し、枝のEMAだけ更新する。
3. dataset manifest、batch ledger、concept順、RNGを保持する。
   同じ構造・modeの通常resumeはexposure/GAS途中状態も復元する。
   refiner追加だけを理由にepochやデータ順を再構築しない。
4. `refiner_only`中も再joint用の旧optimizer momentsを保存する。
   非active分はparameter名、shape、optimizer class、元group設定とともにCPU上へ退避し、
   optimizer sidecar内のversion付きparked stateとして保存する。外部の元runへの参照だけにしない。
   jointへ戻す際にactive stateへ統合し、不一致は拒否する。この保持機構をmode公開の前提とする。
   凍結中のparameter別update counterは進めず、global schedulerの進行と区別する。
5. 同じ枝の通常resumeでは全stateを復元し、出力層を再ゼロ化しない。
   mode切替で新規momentが必要になるparameterだけtargeted warmupする。

attachのseed、親artifact identity、global step、mode遷移はtraining stateに記録する。
枝のmodeを変えたという理由だけで、既存momentの欠損を警告付きresetへ逃がさない。

## 6. checkpoint・互換性

proposed metadata keyは`sushi.anima.local_refiner`、tensor prefixは
`net.latent_detail_refiner.`。どちらも**現時点の実装済みkeyではない**。
本体とVAEの既存宣言を保持し、codec/alignmentのidentityを枝の宣言に結び付ける。

宣言version 1は次を必須にする:

- kind=`local_velocity_v1`、inputs=`external_x_sigma, external_v_base, final_hidden, sigma`。
- C、codec spatial scale、D、patch spatial=2、temporal=1、width、depth。
- context layout=`c_p1_p2_pixelshuffle_v1`、norm=`channel_rms_v1`、parameter dtype=`float32`。
- time embedding=`anima_cos_sin_sigma_v1`。
- sigma convention=`t0_clean`、velocity sign=`eps_minus_x0`、alignment宣言のcanonical digest。

readerは宣言と全tensor shape/dtype/prefixを照合する。宣言なしの枝tensor、
tensorなしの宣言、未知version、codec/配置不一致を拒否する。
本体をdtype変換するloaderで枝までBF16化しないよう、payloadの分離復元を設計する。
sharded checkpoint、通常full保存、停止保存、EMA、再開、対応するexportを同じ契約で扱う。
枝を落としたexportや未知tensorの黙殺は認めない。

枝のない既存checkpointは従来の経路をそのまま使う。
装備済みcheckpointの幅やdepthをUI初期値で上書きしない。
構造変更の要求は明示送信fieldで判定し、materializeされたAPI既定値を変更要求とみなさない。
新artifactには対応readerの識別情報を残す。旧buildが未知metadataを自動拒否するとは仮定しない。
v1では枝の削除・幅変更を提供せず、attach元の保存checkpointをrollback点とする。

## 7. 初期対応範囲と相互作用

v1はGaussian alignment v2、full passthrough、単一画像のnative Animaを対象とする。
`noise_estimate`と`noise_output`の両側推定を必須にし、legacy leak経路の学習拒否を維持する。

| 経路 | v1の契約 |
|---|---|
| 通常Full FT、定期sample、txt2img/img2img/inpaint | 共通forward内で枝を一度実行。全経路の一致試験が公開条件 |
| CFG / negative prompt | cond/uncondそれぞれを精緻化してから既存CFG合成。片側のHを他側へ流用しない |
| latent/text cache、256-step buffer | cacheはcodec/TE出力だけ。H、v_base、delta_vをcacheしない |
| gradient checkpointing、block swap、activation offload | bodyの責務を維持。枝のcheckpointはnon-reentrant。FP32枝と混合dtype勾配を試験 |
| partition設定があるがfull-frameへfallbackする場合 | 全予定bucketでfull-frameを保証できれば受理。実際のpartition_boxは拒否 |
| 実partition、U-Net/hybrid rewiring | v1では追加・継続を事前拒否。tile haloや多段contextは別設計 |
| TREAD、BlockSkip/dropout、FBCache、Spectrum、NAG、reference-style | v1装備時は事前拒否。未試験のhidden reuse/forward bypassを許可しない |
| LoRA/ReLoRA/ControlNet、外部adapter適用、torch.compile、量子化本体 | v1対象外。無関係なarchitectureのcapabilityを変更しない |

非対応設定を黙って無視したり、枝なしで生成するfallbackは作らない。
推論は全画像を一度に処理する。将来の枝だけのtilingは、固定済みUと8-cell haloで
full-grid一致を検証してから別途開く。本体をtileごとに再実行して同値とはみなさない。

## 8. 計算量の解析値

以下は**測定値ではなく主要演算数の解析**。FP32 Convの実時間、kernel起動、
転送、autograd、Norm/FiLM、optimizer、TE/VAEを含めた速度・VRAMの改善を主張しない。

1472×896、N=1288、D=2048、28層、text長T=512、text幅E=1024、MLP比4の場合、
本体の一層の主要MAC数は:

```text
M_block = 14*N*D^2 + 2*N^2*D + 2*N*T*D + 2*T*E*D
M_base  = 28*M_block = 2.443709513728e12 MAC
```

外部格子位置数A=4N=5152、C=64、depth=L=4として、枝は:

```text
M_context = N*D*(4*k)
M_stem    = A*(2*C+k)*k
M_blocks  = A*L*(2*9*k^2)
M_out     = A*k*C
M_refiner = M_context + M_stem + M_blocks + M_out
FLOPs = 2*MAC
```

| k | 枝forward主要GFLOPs | M_refiner / M_base | 主要行列parameter数 |
|---|---:|---:|---:|
| 128 | 15.2783 | 0.3126% | 2,269,184 |
| 256 | 55.2044 | 1.1295% | 6,930,432 |

parameter数欄は上のprojection/Convのweightのみで、bias、Norm、time/FiLMを含まない。
枝の一つの格子特徴はそれぞれ659,456 / 1,318,912要素で、追加activationはゼロではない。
BF16本体との演算特性の違いもあるため、この百分率をstep時間の増分として使わない。
全層D=8192案の約14.4倍という主要演算数とは、追加箇所と幅の両方が異なる。

## 9. API・UIの実装時契約

本コミットではAPI/OpenAPI/defaultを変更しない。実装時には
[parameter追加手順](../guides/ADD_A_PARAMETER.md)を満たす。
提案keyは次の通りで、まだ送信可能なAPIではない。

| key | 意味 |
|---|---|
| `anima_latent_refiner` | `inherit` / `local_v1`。inheritは有無も構造もcheckpointに従う。local_v1は明示attachまたは同構造の継続 |
| `anima_refiner_width` | 新規attach時のみ128/256を選択。inheritでは保存宣言を優先 |
| `anima_refiner_training_mode` | `joint` / `refiner_only` / `base_only` |
| `anima_refiner_lr_factor` | 枝groupのbody LR比。構造変更とは別の学習設定 |

depth=4はv1構造として固定し、publicなdepth knobは設けない。
枝がない状態のrefiner_onlyは拒否する。枝なしinheritは現行の通常Full FTを維持する。
実装時の全API既定値は`backend/api/param_defaults.py`だけに置く。
文書の初期実験値を、各層の新たなhardcoded fallbackにしない。

公開順はOpenAPI、request/default、YAML、trainer/loader、frontend型/送信/restore。
UIは新規attachとinheritを区別し、装備済み幅を非同期default読込で消さない。
非対応理由と保存済み設定の保持を確認し、cancel時にrun設定を書き換えない。
feature表示はserved arch capabilitiesとartifact宣言に従い、frontendだけのモデル名判定を増やさない。
frontend build/type-checkは所有者が実施し、agentは経路の静的レビューを行う。

## 10. 実装箇所

| 既存の入口 | 必要な変更 |
|---|---|
| [anima_models.py](../../backend/core/models/anima/anima_models.py) `forward_mini_train_dit` | Hを明示的に渡し、既存の外部velocityが確定した後に共通枝を一度呼ぶ。枝なし分岐を保持 |
| [anima_loader.py](../../backend/core/models/anima/anima_loader.py)、[residual_unet.py](../../backend/core/models/anima/residual_unet.py) preflight | metadata/shape/supportをGPUロード前に検証。FP32枝の復元と互換性拒否 |
| [anima_adapter.py](../../backend/core/training/adapters/anima_adapter.py) | mode別requires_grad、専用group、保存。refiner_onlyから旧stateを失わない |
| [base_trainer.py](../../backend/core/training/base_trainer.py) | named optimizer/EMA継続、fresh-only warmup、既存clipのmixed-dtype集計 |
| [anima_ops.py](../../backend/core/training/ops/anima_ops.py) | loss/reconstruction/debugを最終vへ統一。教師をmodel引数へ追加しない |
| [anima_pipeline_ops.py](../../backend/core/models/anima/anima_pipeline_ops.py) | CFG前・各solver評価の共通forwardを保証。非対応cache/参照機能をpreflightで拒否 |
| [training_config.py](../../backend/core/training/training_config.py)、[train_runner.py](../../backend/core/training/train_runner.py)、[routes.py](../../backend/api/routes.py) | attach/inherit/mode伝播、保存構造との照合、停止済みrunでの明示設定 |
| [arch_capabilities.py](../../backend/api/arch_capabilities.py) | served feature能力と非対応理由。adapterのalgorithm/weight_decompose表とは分離 |
| [api.ts](../../frontend/src/utils/api.ts)、[TrainingConfig.tsx](../../frontend/src/components/training/TrainingConfig.tsx)、[trainingParams.ts](../../frontend/src/components/training/trainingParams.ts)、[trainingConfigDefinitions.tsx](../../frontend/src/components/training/trainingConfigDefinitions.tsx) | 型・default取得・保存/編集復元・clone/inherit・送信の静的確認 |

新moduleはAnima専用で開始し、SenseNovaのx0 head refinerをそのまま接続しない。
画像/動画/別prediction形式へ一般化する場合は、座標と時計をarchitectureごとに宣言する別作業とする。

## 11. 機能検証と実装順

| 段階 | 合格条件 |
|---|---|
| P0 設計 | 本書と参照をcommit。コード/runを変更しない |
| P1 CPU数値・構造 | 枝なし回帰、zero-attach一致、非対称phase配置、batch分離、sigma=0/1を含む有限値、C/格子拒否 |
| P1 勾配・リーク | 同一x_sigma/sigma/textでは教師・真epsの変更がforwardを変えない。出力層の初回勾配と次更新後のbody/context勾配。3 modeの更新境界 |
| P2 永続化 | 通常/sharded/full/停止/EMA保存→strict load。欠損宣言/tensor/shape拒否。FP32枝を保持 |
| P2 再開 | attach・通常resume・mode往復で既存moments/EMA/RNG/step/ledger一致。既存stateの黙殺や全optimizer resetがない |
| P2 生成 | 定期sampleと公開txt2img/img2img/inpaint、CFG両側、solverの同一中間x_sigmaで最終v一致。unsupported経路は起動前拒否 |
| P3 実機 | BF16本体＋FP32枝のforward/backward、clip、checkpointing/offload、保存→再開→生成。NaN/Inf・勾配欠落なし |
| P4 品質/コスト | 下記のmatched比較。smoke updateだけで品質合格にしない |

実装段階のbackend変更は`py_compile`とCUDAを触らないstub付き実importの両方で検証する。
v1の公開はP1-P3を満たしてexperimentalとし、P4を別の受入状態として記録する。

## 12. 品質とコストの比較計画

最初は本体固定・枝のみ更新とし、同じbase checkpointから未装備のbaselineと比較する。
比較中はdataset manifest、caption処理、bucket、noise/time分布、NFE/CFG/solver/schedule、
seedを固定する。初期化用RNGを学習用RNGと分け、dataset追加やrescanを同時に行わない。

| 比較 | 対照 | 実験 | 示せる範囲 |
|---|---|---|---|
| A: 枝の能力 | 同一の凍結base、枝なし、更新なし | 同じ凍結base＋refiner_only | 既存の本体を変えずに細部を補えるか |
| B: 継続Full FT | 枝なしの通常Full FT | 枝付きjoint | 同じ学習exposureでの品質/コストの差 |

Aが通る前にBへ広げない。Aの対照に架空のoptimizer更新を行わせず、
開始/終了の評価位置は実験側の更新数で対応付ける。

### 品質

1. 学習から除いた同一画像/latent集合を固定する。target VAE round tripを先に測り、
   codecの再構成上限と予測器の誤差を分ける。
2. 同じx_sigma/noise/textでsigma帯ごとにvelocity MSE、clean latent MSE、
   decoded z_predのpixel/LPIPS・教師との差のgradient L1を比較する。
   教師やnoiseの共有は評価入力の再現だけに使い、modelへ渡さない。
3. 事前固定した8 prompt×4 seedの生成を、共通の開始/終了update数で比較する。
   caption追従、顔/髪/線、色・構図、ringing/粒状感を確認し、平均だけでなく悪化例と
   prompt単位の不確かさも報告する。
4. 更新後checkpointの枝on/offも診断に用いる。ただしjoint学習後のoffは
   未装備で同量学習した対照ではないことを明記する。

held-out誤差と複数生成で細部が改善し、大域的品質が悪化しないことを品質受入条件とする。
判定に使う主要指標と許容悪化幅は実験開始前に固定する。
高周波エネルギー増加、edge強度増加、背景RMS低下、訓練loss低下だけでは合格にしない。

### コスト

主たる追加コストはBの通常Full FTとjointを、同じGPU、bucket、batch/GAS、既存optimizer設定、
本体dtype、offload/checkpointingで比較する。Aは凍結baseのforwardに対する枝のbackward込みの
絶対時間も別記し、Full FTの倍率と混同しない。warmup後の定常updateについて、
forward/backward/optimizerの内訳、中央値/p95、GPU allocated/reserved peak、
host RSS、buffer補充と保存時間、定期sample時間を別々に記録する。
VAE/TE buffer補充込みのwall timeも併記し、解析FLOPsの割合と区別する。

初期評価予算は**step中央値の増分10%以内、GPU allocated peak増分1 GiB以内**とする。
これはBに対する未測定の受入予算で、性能予測ではない。batch/解像度を落として合格扱いにしない。
幅128で予算を満たせない場合は公開を進めず、原因を測る。幅256は別armで判定する。
GPU使用と学習再開は実装後の所有者の依頼範囲で行い、設計commitだけでは開始しない。

## 13. 参考と残る判断

- [SenseNova refiner設計](../guides/SENSENOVA_LATENT_REFINER_DESIGN.md)と
  [実装](../../backend/core/models/sensenova/latent_refiner.py): 局所Conv、sigma条件、
  zero-init残差、再開modeの接続例。x0予測・時計が異なり、画質受入の代用にはしない。
- [SANA §2.2](https://arxiv.org/html/2410.10629v1#S2.SS2): 圧縮latentのDiTで局所情報を
  Convにより補う例。本案とは構造も学習条件も異なり、既存Animaの継続FTの効果を実証しない。
- [bridge再設計](VAE_SWAP_BRIDGE_REDESIGN.md): 入出力の到達性と、本体の局所容量を区別する。

幅、学習期間、jointへ移る必要性、補助pixel lossの要否はP4で判断する。
最初の比較には追加の周波数/perceptual lossを入れず、枝そのものの効果を分離する。
