# VAE swapの教師依存性の再監査

2026-10-18。対象は画像系VAE swapの共通bridgeとarchitecture境界、
Animaの通常／分割学習、ND保持・低N・U-Net・SDXL-like・refiner、
初期化／再開時のteacher所有権。
referenceを明示する学習は通常T2Iと区別する。

## 結論

**run184の現行Anima経路に、教師clean latentや別の元DiTの出力を
予測へ渡すリークは確認しなかった。** ND保持でも低Nでも、入力・出力変換を
含む予測は現在の`(x_t, timestep, text)`の関数になる。
校正済み係数や学習済み重みを固定したときの主張である。

別件として、旧MiniT2I／SenseNovaのpatch-noise契約に学習許可漏れがあった。
`patch_noise_estimate`がない旧契約は実ノイズに依存するのに、
`uses_exposure_noise`がGaussian契約しか検査していなかった。
共通判定へ追加して学習開始時に拒否する。新しい推定ノイズ契約は受け入れ、
旧checkpointを推論時に自動再解釈することもしない。
これは実ノイズへの依存を確認した結果であり、旧patch経路から教師latentを
完全復元できることまで実証したわけではない。
run184はGaussian v2の両側推定契約なので、この修正の対象ではない。

## 追跡した情報の流れ

| 場所 | 読む情報 | 判定 |
|---|---|---|
| `training/ops/anima_ops.py::train_step` | `x_t=(1-s)x_clean+s*eps`をDiTへ渡し、`eps-x_clean`と比較 | 正規の拡散学習。clean別入力なし |
| `anima/vae_alignment.py::noise_kwargs` | checkpointの契約 | run184では空dict。実ノイズをDiTへ渡さない |
| `SpatialAlignmentPair::_correct_input_noise` | 現在の外部`x_t`、sigma、固定noise prior | exposure noise引数を推定値へ置換 |
| `SpatialAlignmentPair::_output_noise` | 同じ外部`x_t`、sigma、固定noise prior | 最終予測の残差にも実ノイズ・初期ノイズを使わない |
| `anima_models.py::_forward_mini_train_dit_base` | 入力を`external_x_t`へ保持 | 出力変換にも元の外部noisy stateを渡す |
| ND保持の`ParentTokenLift`／汎用parent IO | noisy stateからのhidden、noisy stateまたはそのpatch | cleanの細部を別途注入しない |
| U-Net／SDXL-like skip・local block | 同じforwardのhidden | clean画像や元DiTの別予測を参照しない |
| `anima/local_refiner.py::refine` | `x_t`、現モデルの予測・hidden、timestep | q_baseは正解latentではない |
| 分割global adapter／tile estimate | full **noisy** canvasとsigma | full clean canvasは渡さない |

Animaでは`transformer_original = transformer`であり、別の凍結base-model
teacherを保持する名前ではない。`target_input_ids`はcaption由来のT5 token。
通常T2Iにreference画像を追加する引数でもない。

共通のnoise priorは、初期化時の校正画像からmeanとradial powerを保存する。
`estimate`はその固定統計と現在の`x_t`だけを読む。各batchの正解画像や
そのlatentを検索する機構はない。bridgeのbiasも、画像ごとの教師値ではなく
学習する共有Parameterである。

したがって概略は`v_hat = B_theta(F_theta(A_theta(x_t,s),s,c)) + R(g(x_t,s))`となる。
ND保持やU-Netが変えるのは`F_theta`の内部表現と計算経路であり、
そこで別の`x_clean`を参照しない限り、新しい教師情報は増えない。
priorの不正確さやhidden容量不足は残り得るが、教師リークとは別の問題である。

## 元ネットワーク／teacherを使う箇所

1. `components/spatial_swap.py::calibrate_images`は元VAEとswap先VAEの
   clean latentを使って初期bridgeを校正する。DiTの予測値は使わない。
   校正完了時にpending sourceを削除し、通常学習に各画像の元latentを渡さない。
2. hybrid初期化の`rewiring/fitting.py`は、明示した初期化transactionの中で
   native teacherの予測へ新規moduleをfitする。`initialization.py`は終了時に
   teacherの所有権・参照・active flagを除去し、context外の呼び出しを拒否する。
   parent方式はこのteacher fittingを使わずzero-output初期化を行う。
3. 旧オプション`preserve_output: gated_teacher_v1`は、現在の同じblockを
   fine hidden上で再実行してcoarse結果と混ぜる。これは元の構造の出力を使う
   経路ではあるが、その入力も同じ`x_t`由来のhiddenであり、推論時にも実行する。
   別の教師画像を受け取る経路ではない。現run184と既定parent方式にはない。
4. optional guidance lossは、同じ現在モデルの無条件予測から**教師target**を
   作り変える。REPAやcrop decodeも教師側の補助lossで、DiTの入力には戻さない。
   教師に依存するloss自体は正規の教師あり学習であり、forwardへのリークと区別する。

run184のAPI設定はguidance weight0、constant weight schedule、REPA off、
crop decode off、reconstruction weight0、BlockSkip off、refiner off、
token policy `target_native`。checkpointにもrewiring宣言はない。

## 反証実験

追加した`backend/tests/vae_swap_teacher_independence_test.py`は、
任意の差分deltaに対して
`clean'=clean+delta`、`eps'=eps-(1-s)/s*delta`とする。
これにより同じ`x_t`を作り、異なる正解`eps-clean`で実際のAnima `train_step`を
forward／backwardする。dyadic値で入力のbit単位の一致も確認する。

- 構造7種：低N flat、低N U-Net、旧teacher replay、ND保持flat、ND保持U-Net、
  ND保持SDXL-like、汎用parent-grid U-Net。
- FP32／BF16 autocast、gradient checkpointing有無の計28条件。
- 新規経路の行列も非zeroにして、初期zero-outputだけの検査にしない。
- 全条件でDiTへの引数と最終予測がbit単位で一致し、教師に応じてlossは変わる。
  headには有限かつ非zeroの勾配が流れる。
- これは小型Animaを使った実productionコードの検査。公式2B全体のGPU再学習を
  28条件実施したという意味ではない。

run184の129000step checkpointからもbridgeの16tensorを実際にCPUへロードした。
SHA256は`e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`。
その実重みでexposure noiseを反転・省略しても、入力と最終出力変換の最大差は
全て**0**。契約v2、prior calibrated、両側estimate markerを確認した。
実測receiptはローカルの
`outputs/audits/anima_clean_sampling_20261018/trained_bridge_noise_independence.json`。

## 他architectureと検証範囲

画像系のZ-Image／Flux2／Krea2／Lens／SD1.5／SDXL／Chimera／Qwen／Mingでは、
入力の外部noisy stateと係数を出力boundaryまで保持している。
Qwen／Ming／Animaのtile estimateもfull noisy canvasから作る。
referenceを持つQwen／Ming／Flux等では、明示したreferenceをcleanで渡す場合がある。
これは通常T2Iの教師画像が自動的にreferenceになることを意味しない。
Z-Imageのoptimized wrapperはGaussian時にnative boundaryへ迂回する。
IdeogramはGaussian補正なしのbridgeを使用する。
新MiniT2I／SenseNovaのpatch補正も`x_t`からの推定を使用する。

既存16moduleの回帰では初回366件合格、Flux2の古いtest trainerに`config`がない
4条件が失敗した。fixtureへ`config={}`を追加し、Flux2全件とteacher初期化・
refiner境界を含む41件が合格した。新規反証テストは構造拡張後29件合格。
Gaussianのepsilon／VP v／x0出力、分割・checkpoint round trip、
複数architectureの境界を含む。構文チェックとCUDA-stub付き実importも成功した。
本リーク監査の検証ではCUDA contextを作らず、run184の学習は継続した。
最終API確認ではrunning、129618step、finite loss、LR7.5e-7。

全architecture・VAE組合せの公式重みで長期学習した保証ではない。
音声／動画の全training loop、明示reference学習のデータ構築、
captionが画像情報を記述すること、通常の学習によるmemorizationは本監査の対象外。
