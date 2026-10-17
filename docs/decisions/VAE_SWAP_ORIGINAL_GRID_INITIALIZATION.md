# 元のtoken格子を保つVAE swap初期化

追補: 新規swapの既定値と全portの実装契約は
[VAE_SWAP_SOURCE_GRID.md](../guides/VAE_SWAP_SOURCE_GRID.md)へ移した。
以下はAnimaでの初期検証・親token最適化の設計記録として保持する。

状態: **初期化coreとAnima probe、親token展開＋1段U-netのFull FT/生成portを実装、2026-10-17**。
解析的codec変換の初期化は実験段階。既存swapの親token展開は
[通常学習の実装契約](../guides/ANIMA_PARENT_TOKEN_UNET_TRAINING.md)を参照する。
数値受入と制限は[検証記録](../audits/VAE_SWAP_ORIGINAL_GRID_INITIALIZATION_20261017.md)を参照する。
生成破綻の切り分けと改良は[codec変換監査](../audits/VAE_SWAP_CODEC_REFINEMENT_20261017.md)を参照する。
展開後のU-netの演算・位置・深さの比較は[U-net初期化監査](../audits/VAE_SWAP_LIFT_UNET_20261017.md)を参照する。

## 方針

VAE変更時には、同じ画像・frame/sample範囲に対する**元のtoken格子Nとhidden幅Dを維持**する。
計算量削減は、その後のU-net化・中間格子変更として独立に扱う。
画像tokenを減らすことをVAE交換の暗黙の副作用にしない。
元から多段解像度のarchitectureは、元の各段・streamの格子と幅を基準にする。

N/Dの一致は情報保存や画質の保証ではない。codecの意味・統計、tokenのpayload寸法、
位置座標、noise process、出力形式を別に検証する。
動画・音声の時間圧縮、因果性、複数streamは独立したportを要する。

## Animaでの等寸法ケース

元のcodecの縮小倍率をs、patchをpとし、元の画像token間隔s*pを固定する。
新codecの縮小倍率s_newに対するpatchは`p_new=s*p/s_new`である。

| 項目 | 元Anima | 今回のtarget |
|---|---:|---:|
| codec | 16ch / scale 8 | 64ch / scale 16 |
| patch | 2×2 | 1×1相当 |
| 1 tokenのimage payload | 16*4=64 | 64*1=64 |
| 1472×896画像のN | 5,152 | 5,152 |
| D / block数 | 2048 / 28 | 2048 / 28 |

両VAEで**同じ解像度の同じcrop**をencodeする。
元latentの2×2をchannel-majorにpackすると、新latentと同じ64ch・同じtoken格子になる。
source VAEを必要とするのはpaired初期化だけで、forwardではtargetの現在のstateだけを使う。
16chへ戻すprobeの内部viewも、空間を縦横2倍へ展開する可逆なpermutationであり、
同じ格子の64chを16chへ圧縮する処理ではない。

`TokenGeometry`は現在、画像2D・整数patchだけを受理する。
分数patchやpayload不一致は、このprobeでは対応済みと扱わない。

## 初期化の座標とnoise

以下はrow vectorで記す。target cleanをz、source側に近似するcleanをyとする。

```text
y = g*z*Q + b
Q^T*Q = I, g > 0
```

Qは同じ画像の対応tokenからProcrustesで求め、gは単一の正の倍率、bは平均差である。
全方向の特異値がgなのでrankを落とさず、逆のcondition numberは1となる。
ただしgが小さければ出力誤差を拡大するため、condition numberだけで受理しない。
これはnoiseを保つ座標の初期値であり、実codecのclean表現が相似であることを意味しない。
実測でcleanの逆変換が不適切だったため、以下の解析的逆写像だけを最終readoutには採用しない。

通常のridge回帰はclean誤差を下げても、特異値が不揃いになりnoiseを着色する。
その逆写像を出力へそのまま使うと弱い方向の誤差が増幅する。
単一clockでnoiseを保つ初期化には、直交写像と単一倍率をまず比較する。

### Rectified flow

targetの実際のstateは`x=(1-sigma)*z+sigma*eps`、予測は`v=eps-z`とする。
次を同時に変換する。

```text
d = 1-sigma+g*sigma
u = g*sigma/d
x_source = (g*x*Q+(1-sigma)*b)/d
v_target = ((v_source+b)*Q^T+(g-1)*x)/d
```

このとき`x_source=(1-u)*(g*z*Q+b)+u*(eps*Q)`が成り立つ。
`eps*Q`はunit white Gaussianのままで、元のモデルには対応する物理clock uを渡す。
入力だけscaleし、clockやvelocity変換を省略してはならない。
clean=0/noise=1の両endpointは有限で、g=1なら直交写像＋clean biasの変換へ戻る。

forwardで必要なのは**現在のx、sigma、text条件と固定のQ/g/bだけ**である。
教師のcleanや真のepsはcalibration/loss専用で、noise推定器や教師由来の残差を追加しない。
calibrationは元モデルの予測とtargetの正解が完全一致する保証ではない。

### VPと他の予測

VPで`x=a*z+s*eps, a^2+s^2=1`なら、正規化は`d=sqrt(a^2+g^2*s^2)`となる。
source係数は`a_source=a/d, s_source=g*s/d`、stateは`(g*x*Q+a*b)/d`である。
VP-v変換にはcurrent xの項も必要で、flowの式をそのまま流用しない。
probeの`vp_state`/`vp_prediction`が解析式との数値一致を検証する。
epsilonはQ逆回転、x0はbiasを引きgで割る。学習可能なpreconditioned residualは、
既存の解析項を含むprediction portで合成規約を宣言してから接続する。
sourceの係数からnative model clockへの逆変換もarchitectureが所有する。
Anima以外の実モデル接続を、この解析試験の通過だけで有効化しない。

## 既存重みの利用

元の28 block、D、text経路、元のtoken座標を保持する。
probeは可逆pack/unpackで元のpatch入力・出力を呼ぶ。
同じ演算を入力image列と出力head行へ合成できることも独立に検証する。

Anima入力はchannel-major、出力headはphase-majorなので、head行を並べ替えてから合成する。
元のpadding maskは4 phase分を保持する。境界で異なる4値を1値に平均しない。
source clean biasの入力係数は`(1-sigma)/d`であり、通常の固定Linear biasへ畳み込まない。
gのstate scaling、clock、出力のcurrent-state項は、重みの合成後も明示して残す。

## 初期baselineのhead校正

paired cleanの写像だけでは、codecの非線形な差を解消できない。
実装した第二段階は、Q/g/bと本体を凍結し、**targetの実noisingから作った特徴**で
出力headのdeltaをridge回帰する。正解はtargetの`eps-z`である。
元のheadをpriorとし、初期重みからのdeltaを正則化する。

source側のheadで校正する場合、target lossとの対応には`1/d^2`の重みが必要になる。
head入力をhookで取る範囲は同じforwardだけで、教師featureを予測入力へ混ぜない。
実験ではfit用画像・captionとheld-out画像・captionを分離する。
noise endpointも校正に含め、開始時刻を未学習の外挿にしない。

これはheadだけで最終品質を獲得するという設計ではない。
held-outで初期化を確認した後、target lossで入出力と必要な本体scopeをwarmup/fine-tuneする。
旧swap runのoptimizerやrefinerからの継続を、本方式の前提にしない。

## 独立したcodec変換の試験（生成初期値として未受入）

`vae_codec_refinement.py`の`RefinedAnimaProbe`は、元の本体・patch層・出力headを保つ。
入力と出力に独立した空間CNNを置き、相似写像の逆をcodec decoderとみなさない。
Animaの画像RFだけを接続した実験で、他architectureや通常APIへのportではない。

入力補正Rのforwardは現在のtarget xとsigmaだけを受け取る。
上記の相似stateをx_base、対応するsource clockをuとして、

```text
x_source = x_base + (1-u) * R(x, sigma)
R_label  = source_clean - (g*target_clean*Q+b)
```

paired noisingから作ったlabelで、source stateのMSEに対応する`(1-u)^2`を掛けて校正する。
sigma=1では補正係数が厳密に0となり、元モデルへの入力は白色Gaussianの回転だけになる。
中間時刻は学習した近似であり、正確なcodec間RF同値性を主張しない。

元モデルのvelocityからsource cleanを推定し、別に学習したGでtarget cleanを読む。

```text
source_clean_hat = x_source - u * source_velocity
target_clean_hat = G(source_clean_hat)
target_velocity  = (x - target_clean_hat) / sigma       # sigma > 0
```

Gは周辺tokenを使う空間線形回帰をpriorとし、非線形な残差を加える。
clean pairでGを、実際にnoisingしたtarget stateでRを校正する。
元画像のlatentや真のnoiseは校正データ・教師の作成に用いる。生成forwardには教師latent/noiseを渡さない。
実験では本体と元headを凍結し、R/Gだけを学習する。N/Dやblock数は変えない。

独立したGを使い始めたら、source側のnoise予測を回転してGの出力を引くだけでは不十分である。
両者は一般に現在のtarget xを再構成せず、最後のEuler step後にも誤ったstateが残る。
上記のcurrent-state式なら、sigmaから0へのEuler stepはGの予測に着地する。
ただし、この整合だけで生成軌道の安定性は保証されず、入力補正と実生成も検証する。

sigma=0の監査用forwardは、ゼロ除算を避ける有限なsource-noise readoutへfallbackする。
独立したR/Gに対して、これが正確な0極限や真のnoiseを復元するとは主張しない。
通常の生成は正のsigmaでのみモデルを評価し、最後はschedulerが0へ更新する。
今後のjoint warmupでは、正のsigmaのclean loss、または等価な`sigma^2 * velocity_MSE`を使い、
小さいsigmaでcodecのcycle誤差だけを過度に増幅しない。sigma=0のvelocity MSEを画質の基準にしない。

clean変換、noised stateの校正、ノイズからの生成は別々に受入する。
既知source latentの変換画像や元VAEでdecodeした診断画像を、新VAEのt2i生成結果と混同しない。
入力補正は全payloadを受け、native Dを小さなCNN幅へ通す処理ではない。
それでも、元VAEにない画像情報や新codecの細部が校正だけで獲得される保証はなく、target lossでの学習が必要である。
cleanの変換は改善したが、現校正だけのt2iは破綻した。以下の旧経路を保つ方式を優先する。

## 旧swapの予測を保つtoken展開

`vae_token_lift.py`の`AnimaTokenLiftProbe`は、既にtarget VAEで動く旧swapをteacherにする。
codec間の写像や旧headを置き換えず、native patch 2の1 tokenを2×2の子tokenへ展開する。
今回の64ch / scale 16では、子tokenの間隔は16画像pixelとなり、元AnimaのN/Dに戻る。

初期化は次を同時に行う。

1. 旧patch embeddingのhを2×2へ複製し、全28 blockを子tokenの格子で実行する。
2. RoPEも各親のものを4回使い、子token間に位置の差をまだ付けない。
3. 元headのphase-major出力を各子で計算し、その子のphaseに対応する行だけを選ぶ。
4. targetの各位置からDへの入力射影とphase embeddingはゼロ、fine RoPEの混合係数もゼロにする。

Animaのself-attentionは画像tokenだけを読むので、各Key/Valueの重複数4はsoftmaxの分子・分母で相殺する。
text cross-attention、tokenごとのMLP/norm/AdaLNも同じhを同じ値へ写す。
したがって、実数演算では各子のhは親と同一で、phase選択後の外部target predictionも旧モデルと一致する。
RoPEを最初からfine座標へ変更したり、headを平均したりすると、この性質は保てない。

旧local refinerがある場合は、refinerのcontextだけを4子の平均から読む。
初期状態では旧hと同一であり、全ての子を個別にheadへ渡す経路は残る。
補正前後のprediction、x_t、clockは旧refinerの契約を維持する。

N=5152 / D=2048でも、初期の4子は重複しており、独立した情報量が直ちに4倍になるわけではない。
一方、ゼロ初期化したfine入力・phase・位置係数に勾配が流れ、更新後は子ごとの特徴を持てる。
全28 blockがfine tokenを処理し、出力前に全体をcoarse hiddenへ平均して戻す構成ではない。
この2点を、予測一致と別々に検証する。

検証のteacherはrun 184の学習済みcheckpointで、追加token経路は0 stepで生成を比較した。
新規baseからの旧swap初期化を再現した実生成ではない。構成上の同値性はteacherの重みの値に依存しないが、
新規swap自体の品質や、子tokenを学習させた後の改善までは今回の結果から保証しない。

probeは一時的なmethod差し替えを使う単独process用で、full canvasだけを受け付ける。
このmethod差し替えprobe自体は通常APIへ接続せず、通常実装は別のnative moduleを使う。
production portでは専用geometry/phase/position宣言を保存し、通常Animaのpatch値だけで復元しない。

joint image/text attentionでは、画像Keyだけを4倍にするとtextとの重み比が変わる。
その場合は重複画像Keyへの`-log(4)`相当の補正などを別途設計・検証する。
局所mask、可変の複製数、動画・音声のcausal境界も、Animaの証明だけで対応済みとしない。

## U-net化・中間patch調整との順序

1. 元N/Dのflat構成で、VAE・noise・predictionの一致を確認する。
2. そのtarget codecで動くflatモデルをteacherにし、中間のNだけを減らす。
3. 初期値の予測・生成を確認してから、高密度skipを保持した学習のtarget loss/生成を比較する。

`AnimaLiftUNetProbe`はshared `residual_delta_unet` runtimeのskipを使い、
up extensionでbilinearをnearestへ補正する。
通常Full FT実装はtopologyに`up: nearest`を保存し、補正extensionを使わず直接復元する。
外側のpatch 1相当の格子を2×2縮小すると、旧swapの通常Nに戻る。
全28 blockのうち前後2 blockずつをfine、中央24 blockをcoarseとする構成を実生成で検証した。

親を4子へ複製する演算をE、2×2平均をPとすると、`P E = I`である。
縮小領域のblock列をFとし、復元は次の形にする。

```text
H_out = H + E(F(P H) - P H)
```

初期値は`H=E h`なので`H_out=E F(h)`となり、flatのtoken展開と同じ関数になる。
coarse側のRoPEは入力fine格子の角度を2×2平均する。初期には元の親のRoPEと一致し、
fine位置の混合係数を学習した後も同じ座標系から導出できる。
headのphase選択、現在のtarget state、旧refinerのcontext規約を変更しない。

bilinearで戻すと隣の親の更新を混ぜ、`E(F(h)-h)`にならない。
今回の初期値ではRMS poolingへ替えるだけでも解決しなかった。
nearest・親RoPEの1段構成はFP32のprediction差MSEが約1e-12、BF16実生成のSSIMが0.9968以上だった。
これは初期値の保持であり、追加学習後のteacherとの一致や画質改善の保証ではない。

学習で子が異なると`H=E(P H)+R, P R=0`となる。
同じ復元は`H_out=E F(P H)+R`なので、高周波のRはskipを通り、後段fine blockで処理できる。
中央24 blockは親の情報を処理し、全blockで子ごとの相互作用を学習する構成ではない。
fine入力・phase・位置係数はゼロから開始し、実weightのbackwardで有限・非ゼロの勾配を確認した。
fine RoPEを一度に通常のfine座標へ変更すると予測差が増えるため、固定の即時切替は初期化に採用しない。

旧swapよりさらに小さい格子へ縮小する2段目は、既に異なる親を平均する。
この場合のteacher特徴は縮小後の単純複製では元に戻らず、nearestでも初期生成は保てなかった。
さらに圧縮する場合はteacher fittingと実生成を別に受け入れる必要がある。
ゼロ初期化した局所補正は**rewired baseline**だけを保存する。
初めから崩れたbilinear経路にゼロ補正を足しても、flat teacherとの一致にはならない。
VAEとtopologyを同時に変更して、両者の誤差を一つのcalibrationで隠さない。

## 一般化の境界

N/Dを固定しても、targetの1 tokenのpayloadがsourceと同じとは限らない。
payloadが増える場合、source payloadだけへの射影を固定してtarget全方向を失わせない。
targetの全payloadへ学習可能な入出力を用意し、hiddenへのrankや追加方向を検証する。
payloadが減る場合、独立なsource noiseの全方向を決定論的に作れるとは限らない。
等寸法のsimilarity初期化を、矩形行列へ置き換えるだけでnoise一致と情報保存を主張しない。
分数patch、位置の非整数対応、動画の時間規約も別の受入を要する。

解析的codec変換probeは通常API、artifact loader、tiled生成、resumeへ未接続である。
Animaの親token展開＋1段U-netは、
専用のtopology宣言と構造weightを保存して通常Full FT・生成・1段分割生成へ接続した。
他architectureのproduction portにはgeometry/clock/predictionの宣言と各経路の検証が必要である。
