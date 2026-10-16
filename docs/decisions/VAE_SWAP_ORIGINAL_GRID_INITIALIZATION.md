# 元のtoken格子を保つVAE swap初期化

状態: **初期化の実験coreとAnima probeを実装、2026-10-17**。
通常のtraining/generation APIへは未接続。既存swapの移行仕様ではない。
数値受入と制限は[検証記録](../audits/VAE_SWAP_ORIGINAL_GRID_INITIALIZATION_20261017.md)を参照する。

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

## 本体凍結でのhead校正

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

## U-net化・中間patch調整との順序

1. 元N/Dのflat構成で、VAE・noise・lossの一致を確認する。
2. そのtarget codecで動くflatモデルをteacherにし、既存rewiringで中間のNだけを減らす。
3. 高密度skipを保持してteacher fittingし、targetのloss/生成も比較する。

現行`residual_delta_unet`のdown/upとidentity delta addを利用できる。
外側がpatch 1相当になれば、その中間2×2縮小が、旧swapの通常Nに相当する。
既存の`hybrid_unet_ssdit`の境界補正・融合は追加の選択肢である。
ゼロ初期化した局所補正は**rewired baseline**を保存するだけで、flat teacherとの一致を保証しない。
VAEとtopologyを同時に変更して、両者の誤差を一つのcalibrationで隠さない。

## 一般化の境界

N/Dを固定しても、targetの1 tokenのpayloadがsourceと同じとは限らない。
payloadが増える場合、source payloadだけへの射影を固定してtarget全方向を失わせない。
targetの全payloadへ学習可能な入出力を用意し、hiddenへのrankや追加方向を検証する。
payloadが減る場合、独立なsource noiseの全方向を決定論的に作れるとは限らない。
等寸法のsimilarity初期化を、矩形行列へ置き換えるだけでnoise一致と情報保存を主張しない。
分数patch、位置の非整数対応、動画の時間規約も別の受入を要する。

本段階では通常API、artifact loader、tiled生成、resume契約を変更していない。
production portにはgeometry/clock/predictionの宣言、保存・復元、全学習/生成経路の接続が必要である。
