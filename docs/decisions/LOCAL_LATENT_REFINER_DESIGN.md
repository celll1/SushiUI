# Architecture・codec非依存の局所latent精緻化枝

状態: **共通core・Anima/MOSS native接続をexperimental実装、2026-10-17**。
CPU回帰とAnima実checkpointのGPU数値検証は通過。MOSSは[CPU受入](../audits/MOSS_IMAGE_LOCAL_REFINER_TRAINING_2026_10.md)まででGPU未検証。長期の品質受入P4は未了。
実装範囲と測定条件は[検証記録](../audits/LOCAL_LATENT_REFINER_IMPLEMENTATION.md)に記載する。
本書が共通契約を所有し、[Anima接続例](ANIMA_LOCAL_LATENT_REFINER_DESIGN.md)はその一適用である。
他architectureの有効化は各portの接続・受入を要する。

## 1. 目的と適用原則

既存の生成本体のtoken数・hidden幅・block数を維持し、**使用中のtarget codecの
外部latent格子**に小幅な残差枝を追加する。現在のnoisy stateから、channel間と近傍位置の
非線形な相互作用を学習する。全層の幅拡張、patch変更、VAE再学習は含めない。

設計は本体architecture、swap元/先のVAE名、channel数、圧縮率、prediction形式に依存させない。
DiT、U-Net、hybridを同じ接続契約で扱い、画像・動画・音声の違いは軸と予測規約の宣言に置く。
source/targetのchannel増減、格子の拡大/縮小、同一codecでも枝の原理は同じである。
ただし、受理できるcodec pairは既存swap subsystemの契約に従う。
本書の一般性によって、未対応のswap、pixel-spaceモデル、離散/自己回帰出力に対応したことにはしない。

hiddenの総要素数や入出力行列のrankは品質上限を単独では決めない。
この枝も本体の大域的な処理自由度を復元するものではなく、細部改善の検証可能な仮説である。
target VAEの表現能力そのものは変更せず、本文中の計算量も画質改善の証拠ではない。

## 2. 共通境界と責務

`source`はswapで置き換えるcodec、`target`は現在encode/decodeするcodecを表す。
多段swapでは元祖codecだけで識別せず、現在有効なtargetとalignment chainを識別する。

| 所有者 | 宣言・処理するもの |
|---|---|
| codec/alignment subsystem | 正規化、実channel数、格子と実データの対応、入出力bridge、noise補完、codec pairの受理 |
| architectureのprediction port | 予測量、時計、preconditioning、feature取得と配置、loss/samplerへの接続 |
| 共通refiner component | 宣言に従う局所演算、FP32重み、zero-init残差、shape/maskの検証 |
| training adapter / trainer | 更新scope、optimizer/EMA、停止・再開、保存、clip |
| loader / capability / API | artifact照合、経路ごとの対応判定、起動前拒否、設定伝播 |

共通componentはarchitecture名やVAEクラス名で分岐しない。
既存の[component wiring](../../backend/core/models/components/wiring.py)と
[ArchHandler](../../backend/core/training/arch/base_arch.py)の責務分担に沿い、
生成と学習の両方から使うmoduleを`backend/core/models/components/`配下に置く。
CodecGridSpec、StepSpec、PredictionPort、RefinerSpecとmetadata/API keyは初回実装に対応する。
FeaturePortの責務はRefinerSpecのtap/配置宣言とproject_contextで表現し、独立した同名classは設けていない。

### CodecGridSpec

各生成streamについて次を解決する。数値はartifactの宣言から取得し、モデル名から推測しない。

- 正規化済み外部状態のshape `[B,C,*G]`、axis名・順序、valid mask、生成対象channel。
  packed tokenは可逆なviewとして別途宣言し、旧codec/bridge内部channelと区別する。
- target/source codec identity、正規化の方式・値・pack順、alignment宣言のcanonical digest。
  同じC/圧縮率の別codecを同一視しない。通常resumeではtargetを変更できない。
- 各格子点とpixel/frame/sample位置の対応、padding/crop、patch tuple、端数の扱い。
  動画の先頭frame特例・chunk配置、音声のsample rate/hopもcodec側の契約から受け取る。
- temporal・layer・周波数などの軸の意味と、許される依存方向。
  Layer軸を動画時刻とみなしたり、codecの因果性だけから本体にも因果制約があると推定しない。

現行の[画像](../../backend/core/models/components/latent_adapter.py)、
[動画](../../backend/core/models/components/video_latent_adapter.py)、
[音声](../../backend/core/models/components/audio_latent_adapter.py)契約を再利用する。
動画のframe数を常に`latent_frames * temporal_scale`とはせず、先頭offset/chunk policyを保持する。
音声のsample rateやwaveform channelの一致条件を枝側で緩めたり、暗黙resampleしたりしない。
非整数比や非対称scaleも、既存pairとfeature配置の両方で明示対応した場合だけ受理する。

## 3. PredictionPort: 予測形式を保持する

共通内部表現をAnimaのvelocityへ固定しない。architectureが、target外部座標にある
**学習可能な予測成分 `q`**を指定する。通常は外部epsilon、velocity、x0そのものを使う。
preconditioningがある場合は、外部座標のlearned residualをqとし、既存の解析項と合成できる。
追加のvariance/logit等は別headとして維持し、latentと同shapeの予測に混ぜない。

```text
x_t = 現在の正規化済みtarget状態
(q_base, features) = existing_forward_to_external_prediction(x_t, step, condition)
step_context = prediction_port.step_context(step)
feature_context = refiner.project_context(features, grid_spec, valid_mask)
delta_q = R(x_t, q_base, feature_context, step_context, valid_mask)
q_final = (q_base.float() + delta_q).to(q_base.dtype)
P_final = prediction_port.assemble(x_t, step, q_final)
loss = prediction_port.loss(q_final, P_final, target, mask)  # 教師はここだけ
sampler_output = prediction_port.to_sampler(q_final, P_final, step)
```

`q_base`はportが宣言した外部境界までのbridge・noise補完を終えた値である。
`assemble`は既存のpreconditioning等を一度だけ適用し、出力bridgeを再適用しない。
実装では`forward`/`forward_tiled`がq_final、`predict`がassembleまでを返す。
既存の出力補完をqと解析項のどちらが所有するかもportで固定し、二重加算を拒否する。
loss、reconstruction/debug、定期sample、公開生成が同じ`q_final`から派生することを必須とする。
`project_context`は枝の学習可能部分であり、本体凍結時もそのno_grad範囲の外で実行する。

枝はtargetのx_tを直接読み、全生成channelへ直接残差を出す。
枝の出力を旧codecのchannel/hiddenへ射影してから戻す経路は作らず、
q_baseの出力射影が表現しない方向も学習できる入口にする。
これは推定に必要な情報や大域contextが十分であること、学習が成功することの保証ではない。

### 予測契約の例

線形corruptionを`x_t = a(t)*z_clean + s(t)*eps`と書く場合:

| kind | qと接続上の制約 |
|---|---|
| epsilon | `q=eps_pred`。既存epsilon loss/solverを維持。x0への変換はa=0の特例をportが所有 |
| VP v-prediction | `q=a*eps-s*z_clean`。a²+s²=1なら`z_pred=a*x_t-s*q`。flow velocityと同一視しない |
| rectified-flow velocity | a=1-sで`q=eps-z_clean`なら`z_pred=x_t-s*q`。逆符号なら`x_t+s*q` |
| x0 prediction | `q=z_pred`。既存lossが`(q-x_t)/d(t)`を使う場合、その重み・endpoint規約を保持する |
| preconditioned residual | `q=F_ext`、例えば`P=c_skip*x_t+c_out*q`。c_out=0の解析的境界を保持し、qを求め直すための除算を作らない |
| その他の連続予測 | a′z+s′eps、noise scale等を含む式とclockをportがversion付きで定義。未宣言形式は拒否 |

学習targetを作る式とsamplerへ渡す式を両方宣言する。既存lossを一律のx0/velocity MSEに変更しない。
共通v1の`assemble`は宣言済みの有限なaffine合成を対象とし、非線形な出力制約は別profileの検証を要する。
外部Pへの補正は`delta_P = c_out*delta_q`等になるため、hard endpointを壊さずに精緻化できる。
prediction成分に固有の固定channel制約も、出力mask/projectionとして宣言し保持する。

### StepSpec

`step_context`は同じforwardの実際のsolver/model時刻と、使ったcorruption係数から作る。
clean側がt=0か1か、離散step、shift、noise scale、preconditioning係数、stream別時計を宣言する。
共有コードで`t/1000`、`1-t`、`sigma=t`を推定しない。
embeddingに使うfieldと順序・単位・sin/cos規約をprofileに保存し、学習と生成で同じ写像を使う。
flow以外に一般のa/sを使う場合、`a+s=1`を仮定しない。

alpha/sigmaがゼロになる点を含めて有限な接続を設計する。
枝のために`delta_x0/sigma`や`delta_epsilon/alpha`へ変換しない。
既存portがendpointを評価しない場合も、共通componentの有限性とportの拒否/解析処理を別々に試験する。
現在の[予測復元helper](../../backend/core/training/ops/x0_recovery.py)と
`resolve_timestep_convention()`/`velocity_sign`は根拠として使うが、x0直接予測や固有preconditioningまで
このhelperが扱うとは仮定しない。SD/SDXLのnoise process等、runtime設定も解決に含める。

## 4. 教師リークを防ぐ入力契約

最終予測は、推論でも利用できる`F(current x_t, current step, allowed condition)`である。
教師のtarget latentや、それをnoisingした真のepsをforwardへ渡さない。
教師画像をtarget VAEでencodeしてloss targetとx_tを構成することと、教師を条件入力へ与えることは区別する。

- 枝へ渡すx_tはinput bridge前の現在の外部状態。前のsolver段階やclean latentで代用しない。
- q_baseとfeaturesは同じforward・batch要素・CFG条件側から取得する。
  global hookの残骸、前stepのhidden、他sampleのcontextを使わない。
- target/真eps/教師由来の補助featureはlossと評価コードだけが所有する。
  ambient noise contextやhidden cacheを介しても予測に入れない。
- text等の条件は既存本体に渡したものに限る。t2iでは教師画像やreferenceを追加しない。
  reference対応profileでは生成時にも与えられる明示referenceだけを認め、生成対象とmaskを区別する。

既存swapの入力と最終出力の両側がこの契約を満たすことを先に確認する。
[noise-leak修正](VAE_SWAP_NOISE_LEAK.md)と[移植計画](VAE_SWAP_NOISE_LEAK_PORTING.md)は
Gaussian補完を使う経路の前提である。該当時は両側推定の宣言を要求し、legacy leakを拒否する。
Gaussian/full-passthrough以外にその方式を強制せず、各bridgeでも推論可能入力だけで閉じることを検証する。
枝を付けて既存リークを隠したり、未修正portを受理したりしない。

## 5. FeaturePortと局所演算

本体のN/Dを増やさず、既存forwardの有限個のfeatureを小幅化してtarget格子へ配置する。
DiTの最終hidden、U-Netの宣言済みfeature map、hybridの生成側featureを選べる。
常設の明示戻り値/引数とし、train専用tap、全block出力の保持、hiddenの二度取りはしない。
取得位置、norm前後、D、配置、勾配、生成時の可用性をportが宣言する。
最初のprofileは同一forwardで条件付け済みのfeatureを必須とし、featureなしhead-onlyは別評価とする。

### 格子への展開

patch tupleを`p=(p1,...,pd)`、`P=prod(p)`とする。
同じ格子をpatch化したtokenなら、`Linear(D,P*k)`と宣言済みphase permutationで
`[B,k,*G]`へ展開できる。channel-majorの基準配置は:

```text
U[b,c,p1*i1+r1,...,pd*id+rd]
  = project(norm(H))[b,i1,...,id, c*P + row_major(r1,...,rd)]
```

input packing、output head、contextの並びを別々に定義し、相互流用しない。
packed sequenceのtext/reference/padding tokenを除き、生成tokenだけを明示indexで取り出す。
非対称patch、ラグ付き時刻、異なる解像度のfeatureは登録済みmappingを要する。
配置が不明なときのreshape、無条件resize、端数切捨て、batch broadcastは拒否する。
複数tapを使うprofileでは各projectionと合流方法を固定し、保持activationと計算をすべて計上する。

### local_dense_v1

一つの整列済みcontext U、幅k、block数L、生成channel C、局所kernel tuple Kを宣言する。
image/audio/videoで値を固定せず、profileがshapeと依存方向を選ぶ。
幅kは任意の正整数。最後の1×1射影のrank上限は`min(k,C)`なので、k<Cは明示した
低rank補正として受理し、全channel方向を補正できる構成と同等には扱わない。
k>=Cでも枝全体の表現能力や実際のrankを保証しない。

```text
r = Conv1x1((2*C+k) -> k)(concat(x_t, q_base, U))
e = declared_step_embedding(step_context) -> MLP -> k
repeat L:
    scale, shift = Linear(k,2*k)(e)
    u = ChannelRMSNorm(r) * (1 + scale) + shift
    u = Conv_K(SiLU(u))
    u = Conv_K(SiLU(ChannelRMSNorm(u)))
    r = r + u
delta_q = Conv1x1(k -> C)(r)  # 最後のweight/biasだけzero-init
```

各Convはstride 1でchannelをdenseに混合する。ChannelRMSNormは各位置のchannelだけをFP32で
正規化し、epsilon=1e-6、学習scale付き・biasなし。空間/時刻を含めて正規化しない。
padding maskをstem/body/出力で適用し、FiLMやbiasによって無効領域が再活性化しないようにする。
latent channelがpixelの細線を符号化する可能性があるため、出力を空間high-passに制限しない。

| 軸/profileの例 | 局所演算の制約 |
|---|---|
| 画像2D | 3×3 dense Conv。対称padding 1、L=4なら局所経路の半径8 cell |
| 音声1D | kernel 3等のConv1d。hopに基づく時間範囲を記録。causal本体なら左paddingのみ |
| 動画3D | 1×3×3のframe独立、または宣言済み時間kernel。時間方向の因果/双方向制約を保持 |
| layer/複数画像/周波数軸 | 軸の意味ごとにkernelとmaskを宣言。layerを時間として自動混合しない |
| audio/video等の複数stream | stream別C/格子/時計/portと枝。cross-stream接続は明示profileがある場合だけ |

causal指定時はcontext mapping、norm、padding、maskも未来情報を使わない。
局所枝の受容野と、既存本体由来の大域contextの受容野は区別する。
時間長/ragged batchへの変更、loss mask、referenceを凍結する範囲は生成経路と同じ意味で扱う。

### 初期化と精度

parameter・計算はFP32。本体BF16等から入力をFP32にし、加算後だけq_baseのdtypeへ戻す。
小LR更新が低精度parameterの丸めで消えることを避け、保存・復元でもFP32を保持する。
context/stem/body/timeは非ゼロ初期化、Norm scale=1、最終出力だけゼロ。
学習gateを同時にゼロにして勾配を止めない。
有限入力のzero-attachで既存出力との`torch.equal`一致を要求する。
初回は出力層、次更新以降はstem/body/contextへ勾配が流れることを、合成係数が非ゼロの時刻で確認する。
初期化専用seedを使い、data/noise/sampling RNGを進めず、seedと親artifactを記録する。

### 幅の変更（artifact reader v2）

`latent_refiner_width`は0で保存幅を継承し、初回attachだけpreset幅を使用する。正整数は明示override。
`latent_refiner_resize_policy=preserve`は拡張を受理し、縮小には`truncate`を明示する。
どちらもpendingなGAS/exposure勾配のない停止checkpointから再開する。codec・深さの変更は含めない。

拡張では既存channel/patch-phase、時刻MLP、FiLMのscale/shiftを対応させてコピーする。
追加channelの状態をゼロに保つ一方、非ゼロのreadoutを与え、初回更新から勾配を受けられるようにする。
RMSの除数`normalization_channels`と時計の幅`step_embedding_width`を保存し、拡張前の値を維持する。
これによりノイズ量の周波数や正規化を変えず、拡張直後の予測を浮動小数点誤差内で保持する。
奇数の時計幅はcos/sinを連結後に宣言幅で切る。旧偶数幅の演算は維持する。

縮小は先頭channelと対応するphase/FiLM/MLPを残す損失のある変換で、予測保持を保証しない。
幅変更では枝のoptimizer momentsだけをリセットし、既存本体のmoments・LR位置・RNG・データ順を保つ。
枝は設定済みfresh-parameter warmupへ接続し、EMAは同じ幅変換を適用する。
変換履歴には親artifact・step・元/先の幅・spec digest・初期化seed・policyを保存する。

## 6. 学習・追加・再開

最初の統合は、各architectureで既に許可されている生成本体のFull FTを対象とする。
`unet`等のcomponent名を共通codeで決めず、training adapterが所有componentと更新可能scopeを解決する。
VAE・text encoderの更新やreference学習を枝の追加によって有効化しない。

| mode | 既存本体/bridge/条件adapter | 枝 | autograd |
|---|---|---|---|
| `refiner_only` | 選択した予測経路の全てを凍結 | 更新 | 本体no_grad、枝backward |
| `joint` | 既存の明示学習scopeに従う | 更新 | context/q_baseから本体にも流す |
| `base_only` | 既存の明示学習scopeに従う | 凍結 | 枝を通る本体への勾配を保持 |

枝なしのrefiner_only、新規zero枝を更新しないbase_onlyは拒否する。
`base_only`で枝をno_gradにせず、`refiner_only`の本体に保存tensorの制約があるinference_modeを使わない。
modeと別に本体のeval/train規約を宣言し、凍結比較のdropout等を統制する。
枝のoptimizer groupはstreamごとの安定した名前とし、`latent_refiner_lr_factor * owner component LR`を使う。
既存bridge groupへ二重登録せず、global/per-parameter clipとmixed-dtype集計を共有する。

初回attachとmode変更は停止済みcheckpointのoptimizer更新境界で、pendingなGAS/exposure勾配が
ない場合のみ受理する。途中勾配があれば同構造・modeで境界まで継続して保存し、黙って捨てない。
同じ構造・modeの通常resumeは途中勾配も含めて復元する。

1. 既存parameterの名前・値・moments・EMAを保持し、新規stateを枝prefixへ限定する。
   元々momentがないparameterを記録し、欠損stateを全optimizer resetで処理しない。
2. 枝のEMAはlive値から開始し、新規parameterだけtargeted warmupを行う。
   global step/scheduler/LRを巻き戻さず、refiner_only中のbase EMAとparameter別counterを凍結する。
3. refiner_only中の旧optimizer momentsは、名前/shape/class/元groupとともにCPUのversion付き
   parked stateとして同じoptimizer sidecarに保存する。jointへ戻すとき照合し、不一致は拒否する。
   元runを参照しないと復元できない保存にしない。この機構をmode公開の前提とする。
4. dataset manifest、caption処理、batch ledger、concept順、RNGを保持する。
   attachだけを理由にrescan、epoch巻戻し、データ順再構築を行わない。
5. 通常resumeで出力層を再ゼロ化しない。attach seed、親artifact、step、mode遷移を保存する。

## 7. Artifact契約と互換性

metadata keyは`sushi.latent_refiner`。既存SenseNova固有宣言を自動的に同じ形式とは扱わない。
共通manifestにversionとstream別entryを置き、物理tensor prefixはarchitecture所有rootから解決する。
prefixの推測や未知tensorの黙殺を禁止し、各entryに次を保存する。

- component/profile IDとversion、stream ID、tensor namespace、owner component、minimum reader情報。
- source/target codec identity、正規化/axis/格子policy、alignment chainのcanonical digest。
- prediction kind、符号、corruption/clock/preconditioning、qと最終出力の合成責務、生成channel/mask。
- feature tap位置、width、配置/phase order、patch tuple、mapping version、条件側の対応。
- k/L/kernel、padding/causal policy、norm、step embedding、parameter dtype=`float32`。

readerは宣言と全tensor shape/dtype/prefixを照合し、欠損・余剰・未知version・不一致を拒否する。
dtype変換で枝までBF16化しないよう分離して復元する。
通常/sharded/full/停止/EMA保存と対応exportで同じ契約を使い、枝を落としたexportを禁止する。
旧buildが未知metadataを自動拒否するとは仮定せず、必要readerをartifactに明記する。

枝なしartifactの既存経路はそのまま維持する。
装備済みartifactの構造をUI既定値で上書きしない。明示送信fieldとmaterializeされたdefaultを区別する。
v1 artifactは変更せず読み込める。任意幅・幅変更はreader v2を要求し、旧readerへ黙って渡さない。
幅変更は上記の明示migrationで提供し、枝の削除・codec交換は通常resumeとして提供しない。
後のcodec交換では古い枝を黙って流用せず、別の明示migrationと受入試験を要する。

## 8. Capabilityと非対応経路

設計の共通化とarchitectureの有効化は別である。integrationごとに
`architecture + resolved prediction + codec/alignment + profile + execution path`を判定する。
generation一覧とtraining registryを根拠にし、固定されたモデル名一覧を新たな真実源にしない。
既存adapter algorithm/weight_decomposeのcapability表とも混同しない。

各portについて少なくとも次を記録する。

| 経路 | 公開するための条件 |
|---|---|
| 通常Full FT / 定期sample / 公開生成 | 同一forward hookで一度だけ実行し、同一中間状態でq_final一致 |
| CFG / negative / distilled guidance | 既存合成位置を保持。CFGなら各条件側を精緻化後に合成し、featureを共有しない |
| img2img/inpaint/reference | 既存condition、既知領域合成、mask、loss対象を維持。t2iへreference入力を追加しない |
| codec/TE cache、学習buffer | codec/TE出力だけをcache。x_t依存のfeature/q/deltaを再利用しない |
| checkpointing/block swap/offload | feature lifetime、mixed dtype、枝のbackwardを検証。枝checkpointはnon-reentrant |
| partition/tiling | 共通枝は固定canvasのq/Hと受容野haloで1D/2D/3D分割。Anima生成は各条件側のtile q/Hを組立後に適用。分割学習は初回profileで拒否 |
| hidden reuse / block skip / prediction cache | bypass、近似、異条件のfeature reuseを個別検証するまで拒否 |
| LoRA/ReLoRA/ControlNet、外部adapter、compile、量子化本体 | 初回Full FT統合とは別gate。無関係な既存capabilityを変更しない |

非対応はGPUロード前に理由付き拒否し、枝なしへのsilent fallbackは作らない。
既知のunsupported設定は明示列挙し、新しいforward経路は対応を宣言するまで有効化しない。
共通枝の`tile_shape`は外部latent cell単位、patchの整数倍とする。
対称軸の必要haloは各側`depth*(kernel-1)`、因果軸は左だけ`2*depth*(kernel-1)`。
feature切出しもpatch境界へ外向きに揃え、実canvas端以外でpadding値を参照しないcoreだけを採用する。
固定q/H・同じmaskで、非ゼロ枝の全体実行と数値誤差内の一致を試験する。
1D/2D/3D、非対称patch、端数tile、BF16入出力、mask、因果性を含む。

本体をtileごとに再実行したattentionと全体attentionの同値性は主張しない。
Anima生成は現在のfull x_tから推定したnoiseを両bridge境界へ切出し、各tileのq/Hのcoreを
一つのcanvasへ組み立て、その条件側のrefinerを一度適用する。隣接tileのhiddenもこのcanvasから読む。
CFG条件間・solver評価間でHを共有しない。全体q/Hの保持分は必要であり、全体attentionの費用削減と
枝の一時activationの削減を別々に評価する。tileのqへ既に精緻化した値を混ぜて再度補正しない。

`anima_partition`はoff/auto/manualを持つ生成API設定で、token ceiling/haloはswap先のpatch格子単位。
txt2img/img2img/inpaintと、そのinpaint経路を使うoutpaintへ伝播する。defaultはoffで既存runを変えない。
同じnoisy canvasを一つのsolver評価内で分割する画像DiT入口は現時点でAnima/Qwen/Mingであり、
他architectureへ追加された意味ではない。
Qwen/Mingの既存分割生成には共通refiner portをまだ接続していない。
既存のdiffusion tile upscaleはpixel cropごとの独立したimg2imgとfeather blendで、
対応img2img architectureへ委譲する。VAEのtiled encode/decodeとも別経路である。

## 9. 一般の計算量

本体のN/Dを増やさなくても、枝のactivationと計算は追加される。
target位置数`A=prod(G)`、channel C、枝幅k、block数L、kernel要素数`V=prod(K)`とする。
単一tapで`N*P=A`の厳密なpatch展開を行うlocal_dense_v1の、1 sample・1 forwardの主要MACは:

```text
M_context = N*D*(P*k)
M_stem    = A*(2*C+k)*k
M_blocks  = A*L*(2*V*k^2)
M_out     = A*k*C
M_refiner = M_context + M_stem + M_blocks + M_out
W_major   = D*P*k + (2*C+k)*k + 2*L*V*k^2 + k*C
FLOPs = 2*MAC
```

複数tap、別gridへのmapping、stream間接続はその費用を追加する。
上式はbias、Norm、time/FiLM、mask、転送、backward/optimizerを含まない。
同じshapeのbatch BならB倍し、ragged batchでは実kernelが処理するpadding領域も計上する。
保持する格子特徴一つにつき`B*A*k`要素を要し、FP32/autogradの実メモリを別に測る。
3D kernelと1D kernelではVが異なり、大きいCや高密度targetではstem/outの負担も増える。
channelが増えてtokenが減る場合だけを前提に、全codec pairへ同じ倍率を使わない。

`M_refiner/M_base`の分母は接続先本体に即して算出/計測する。
DiTの式をU-NetやMoTへ流用しない。解析MAC比はstep時間・VRAM増分の予測ではない。
具体的なAnima寸法での解析例は[適用例](ANIMA_LOCAL_LATENT_REFINER_DESIGN.md)に分離する。

## 10. API・UIと実装の配置

共通設定は`latent_refiner`（inherit/attach）、`latent_refiner_profile`、
`latent_refiner_training_mode`、`latent_refiner_lr_factor`である。
profileがk/L/kernel/step embedding等を定義し、任意値を無検証で組み合わせるAPIにはしない。
複数streamは安定したstream IDでentryを指定する。単一streamの値を全streamへ暗黙broadcastしない。
初回APIはAnimaの単一image streamだけを公開し、複数streamの設定transportは各portの統合時に追加する。
inheritは有無と構造をartifactに従わせ、明示attachだけが新規枝を作る。
SenseNova等の既存専用keyを置換する場合は別の互換移行として設計する。

実装時のdefaultの真実源は`backend/api/param_defaults.py`だけとし、
[parameter追加手順](../guides/ADD_A_PARAMETER.md)に従いOpenAPI-firstで進める。
実験候補のk/L/LR因子を各層のhardcoded fallbackにしない。
served capabilityとartifactからUIを構成し、frontendだけのモデル名判定を増やさない。
attach/inherit、非対応理由、保存/編集/clone/restore、非同期default、cancel、明示field保持を静的確認する。
ownerによるfrontend build/type-checkとagentの静的確認は別々に記録する。

| 実装層 | 変更の責務 |
|---|---|
| `backend/core/models/components/` | 共通spec、局所module、manifest validator、phase/mask演算 |
| 各`models/<architecture>/`とloader/pipeline | Prediction/FeaturePort、共通forward、CFG、strict load、preflight |
| [ArchHandler](../../backend/core/training/arch/base_arch.py)と各training adapter/ops | 解決済みport宣言、学習scope/group、最終予測からのloss/debug |
| [base_trainer.py](../../backend/core/training/base_trainer.py) | named optimizer/EMA継続、parked state、fresh-only warmup、clip |
| [arch_capabilities.py](../../backend/api/arch_capabilities.py)・config/runner/routes | resolved capability、設定/保存/再開の伝播、起動前拒否 |
| [api.ts](../../frontend/src/utils/api.ts)・training panels | 型、default取得、profile表示、artifact復元、送信/cancel |

共有trainerに`if architecture == ...`を足して予測形式を推定する設計にはしない。
既存SenseNova refinerから局所演算の知見を使えるが、内部座標・x0/time契約・checkpointを
共通外部境界へ無検証で移植しない。

## 11. 実装順と検証gate

共通coreを先に作り、CPUの合成portで形式差を検証してから、実architectureを一つずつ接続する。
Animaは最初の候補であり、共通契約の定義元や唯一の対応形式にはしない。
初回実装はこのAnima portまで。一般の1D/2D/3D演算とprediction宣言はCPU合成検証済みだが、
動画・音声・他画像architectureの実forwardへ接続済みという意味ではない。
各integrationは実装・CPU・GPU・品質の状態を個別に記録し、smoke成功から全対応へ広げない。

| 段階 | 合格条件 |
|---|---|
| P0 設計 | 本書、適用例、参照をcommit。runtime/runは変更しない |
| P1 予測形式 | epsilon、VP-v、flow両符号、x0、affine preconditioningを合成portで検証。時計反転/離散/scale差、endpoint、lossとsampler一致 |
| P1 格子 | C増減とk>=C、1D/2D/3D、非対称patch、phase、padding/ragged mask、batch分離、stream別shape。axis/codec不一致は拒否 |
| P1 因果・リーク | causal profileの未来入力が過去枝出力を変えない。同一x_t/step/conditionで教師・真eps変更が予測を変えない。ambient/cache経路も確認 |
| P1 初期化・勾配 | 枝なし回帰、zero-attach一致、初回out/次更新body勾配、3 modeの更新scope、端点の有限性 |
| P2 永続化・再開 | full/shard/停止/EMA/export strict load、FP32保持。attach/通常resume/mode往復で旧moments/EMA/RNG/step/ledgerを保持 |
| P2 実architecture | 定期sampleと対応公開経路、CFG両側、複数solver評価で一致。unsupportedは起動前拒否 |
| P3 実機 | 本体mixed dtype＋FP32枝、clip、checkpoint/offload、保存→再開→生成。NaN/Inf/勾配欠落なし |
| P4 品質・費用 | architecture/codec pairごとのmatched比較。実画質と実費用を個別受入 |

合成portだけで実本体のfeature/packingを検証したことにしない。
P1には誤ったport宣言を意図的に与える拒否試験を含める。
実装時のbackend変更は`py_compile`とCUDAを触らないstub付き実importの両方で確認する。
P1-P3通過後も品質は未受入と記録し、P4で判定する。

## 12. 品質と実費用の比較

architecture、source/target codec、resolved prediction/profileを固定したarmを作る。
最初は本体固定のrefiner_onlyと未装備の同一凍結baseを比較し、その後に通常Full FTとjointを比較する。
dataset/caption/manifest/bucket、noise/time分布、初期checkpoint、seed、NFE/CFG/solverをそろえる。
初期化RNGを分離し、dataset追加やrescanを同時に行わない。
凍結対照に架空のoptimizer更新を行わせず、評価位置を実験側update数で対応付ける。

target codecのheld-out round tripを先に測り、codec再構成誤差と予測誤差を分ける。
同じx_t/step/conditionについてnative予測誤差とclean latent誤差を、noise/SNR帯ごとに比較する。
clean復元が未定義のendpointは除外理由を記録する。教師/真epsの共有は評価状態の構成だけに使う。
loss形式・正規化が違うarchitecture間で生MSEを直接比較しない。

decoded品質はmodalityに適した指標と生成確認で評価する。
画像ならpixel/LPIPS/gradient差、顔・線・構図・粒状感、動画なら時間整合性、音声なら知覚的な
帯域・音色・時間artifact等をprofileごとに事前定義する。reference leakageと条件追従も確認する。
複数prompt/seed、平均と悪化例、不確かさを報告し、主指標と許容悪化幅を開始前に固定する。
訓練loss低下、高周波/edgeエネルギー増加、背景RMS低下だけでは合格にしない。
joint後の枝offは診断であり、未装備で同量学習した対照の代わりにはならない。

費用は同一hardware、bucket/長さ、batch/GAS、optimizer、dtype、offload/checkpointingで測る。
定常updateのforward/backward/optimizer、中央値/p95、GPU allocated/reserved peak、host RSS、
buffer補充、保存、定期sample、VAE/TE込みwall timeを分けて記録する。
refiner_onlyの絶対時間とjointの通常Full FT比を区別する。
相対時間と絶対メモリの受入予算は**各profileの実験前**に固定し、batch/解像度/長さを下げて合格扱いにしない。
一般設計から全architectureへ同じ速度倍率や1 GiB等の予算を保証しない。

## 13. 関連資料

- [Anima接続・解析例](ANIMA_LOCAL_LATENT_REFINER_DESIGN.md): 16ch/8x→64ch/16xの一例。
- [VAE swap移行設計](../guides/VAE_SWAP_MIGRATION_DESIGN.md)と
  [bridge再設計](VAE_SWAP_BRIDGE_REDESIGN.md): swapの受入と到達性の契約。
- [SenseNova既存refiner](../guides/SENSENOVA_LATENT_REFINER_DESIGN.md): 固有座標での実装例。

幅、期間、jointの要否、補助lossはP4で判断する。
最初の比較は既存native lossを維持し、周波数/perceptual loss追加の効果と枝の効果を混ぜない。
