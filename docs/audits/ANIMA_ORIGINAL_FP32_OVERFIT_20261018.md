# Original Anima：swapなしのFP32・1画像学習対照

2026-10-18。[swap側のFP32対照](ANIMA_FP32_TRAINING_CONTROL_20261018.md)で
細部保持の条件を満たさなかったため、残りのdtype対照を停止し、元Anima＋元VAEで
同じ1画像への学習を検査した。

**ユーザーの一時停止要求後、停止処理の不備により560更新の重みを保存する前に
processが終了した。完成した生成比較は300更新時点のみである。**
1000更新の対照は完了しておらず、560更新の生成結果や保存済み重みは存在しない。

## 対照の範囲

| 項目 | Original Anima | 完了済みswap対照 |
|---|---|---|
| 開始重み | 元pretrained Anima base | run184の固定129000-step |
| VAE | 元Qwen-Image VAE、16ch／W・H各8倍圧縮 | Qwen-Image2.1 VAE、64ch／W・H各16倍圧縮 |
| 拡散状態 | native正規化済み`[1,16,1,128,128]` | native正規化済み`[1,64,1,64,64]` |
| DiT | flat ssDiT28、patch2、N4096／D2048 | flat ssDiT28、patch2、N1024／D2048 |
| bridge | なし | 学習済みfull passthrough bridge |
| U-Net／SDXL-like／refiner | 全てなし | 全てなし |
| 重み／学習演算 | FP32／FP32、TF32なし | FP32／FP32、TF32なし |
| optimizer | fresh AdamW8bit | fresh AdamW8bit |
| 更新数 | 当初1000を予定、ログは560まで、生成は300まで | 1000成功更新 |
| body LR | 7.5e-7 | 7.5e-7 |
| native IO LR | bodyと同じ7.5e-7 | fresh swap IOは7.5e-6 |
| その他LR | LLM adapter2e-7 | LLM adapter2e-7、bridge7.5e-7 |

両者は開始重み・VAE座標・N・IOの学習履歴が異なる。この比較だけでN、bridge、
DiTの責任を単独に確定しない。異なるVAEのlatent MSEの絶対値も直接順位付けしない。
original側でも同じ条件で細部を学べるかを確認し、swap固有か、共通する検査条件かを
切り分ける対照である。optimizerのmomentは8bitであり、全FP32 optimizerの試験ではない。

## 固定した入力と実行

教師は前回と同じgeneralの1画像、dataset19 private item。
元3774×3777を1024角へ1回Lanczos縮小し、実`BaseTrainer.encode_image`の
VAE直前pixelが直接縮小の参照と一致することをassertする。拡大・augmentationはない。
originalとswapの教師PNG・凍結text encoder由来のBF16 contextをbit照合する。

VAEはFP32で凍結し、seed611809508のposteriorを1回取得する。
BF16保存した教師latentをFP32へ展開して固定する。従って、今回のFP32学習は
teacherやtext条件の値まで別のFP32 encoder試行へ変更する検査ではない。

batch1、CFG dropoutなし、velocity MSEのみ。通常の`anima_ops.train_step`を呼び、
追加のteacher hidden、reference入力、再構成loss、guidance teacherは使用しない。
sigmaはseed817263による8帯域のuniform stratification。
canonical BF16 noiseを専用generatorから取得してFP32へ展開する。
clipはper-parameter factor8／warmup200、その後global norm1。
group LRは200更新でwarmupし、以後一定。先頭24 blockをcheckpointする。

通常runのAnima起動処理はBF16演算を強制するため、dataset runを作らない
独立probeを使用した。設定値だけの変更ではなく、全2,091,068,928 parameterが
実際にFP32で、初回forwardのinput／outputがFP32、autocastなしであることを記録した。
初回backwardのgradient coverageは100%だった。

## 評価の意味

純T2Iは教師を入力せず、同じcaptionとnoiseからEuler40／fixed shift3で生成する。
seed611809507・918273645のCFG1と、前者seedのCFG3.5を使用する。
negativeは空。途中300／600更新と主比較の1000更新を計画したが、
実際に生成できたのは0／300更新の画像のみである。

一次比較は両モデルともBF16 DiT推論にそろえ、state／CFG／Euler／full-canvas VAEを
FP32で処理する。学習自体のFP32とは区別してmatrixに記載する。
終了後のFP32 DiT推論と、保存重みからのBF16再読込一致も計画していたが、未実施である。

別の評価として、4本の固定noise、sigma .0625／.125／.25／.5／.75／.95を使用し、
既知教師のnoisy stateから1 forwardで`x0 = x_sigma - sigma*v`を推定する。
この単回復元はnoiseからの純T2Iとは区別する。
PSNR／SSIMは各VAEの固定再構成への接近度であり、構図の差も含む。
固定cropも生成位置が動くため、数値だけをartifact検出指標にはしない。

## VAE単独の対照

BF16保存teacher latentの固定FP32 decodeと教師pixelの比較。
clothing cropは`(175,470,335,630)`。full画像は1024角。

| VAE | full PSNR／SSIM | clothing PSNR／SSIM |
|---|---|---|
| Original 16ch／8x | 32.7812dB／.976192 | 37.6208dB／.973793 |
| Swap 64ch／16x | 32.5255dB／.965532 | 37.6333dB／.974189 |

どちらの再構成も教師の衣装の細線を残す。
この1画像・固定posteriorの測定であり、VAE一般の品質順位にはしない。

## 300更新で確認できたこと

固定4 noise平均のvelocity MSE。original自身の更新前との比較であり、swapのMSEと
直接順位付けする表ではない。

| sigma | 更新前 | 300更新後 | 減少率 |
|---:|---:|---:|---:|
| .0625 | .289107 | .266517 | 7.81% |
| .125 | .193961 | .170994 | 11.84% |
| .25 | .127682 | .108675 | 14.89% |
| .5 | .087772 | .071294 | 18.77% |
| .75 | .081461 | .061129 | 24.96% |
| .95 | .115745 | .079336 | 31.46% |

300更新の純T2Iでは教師の構図・衣装へ近づき、衣装の細い模様も現れた。
swapの1000更新対照にあるモザイク状の乱れは目立ちにくいが、教師の模様・配置を
正確に再現する段階には達していない。更新数も開始重みも異なる途中比較であり、
originalの過学習完了や、bridge／Nの単独責任の証明とはしない。

停止後の掲示用matrixはprivate証跡の`paused_report_300/`。
画像内容は`preview_300/`と同じで、見出しに560更新の保存失敗と表示画像の300更新を追記した。
`incremental_t2i_full.png`は教師／元VAE／学習前／300更新後の3生成条件。
`cross_swap_clothing.png`は教師／元VAE／original300／swap先VAE／swap1000の固定衣装crop。
入力teacher pixelと凍結text contextはoriginal／swapでbit一致した。

## 一時停止処理の失敗

独立probeには実行中の停止要求を受け取る処理がなく、agentが外部から更新境界の
保存処理を設定した。その処理が、次のloop変数と直前に完了した更新数を同じと
仮定してassertし、560更新後のprocessを終了させた。重みとoptimizerの保存前だった。
これはagentの停止処理の不備であり、学習数値の破綻ではない。

生成済み画像を560更新と表示せず、300更新として掲示した。
partial report・入力・ログは保持したが、重みがないため560更新からの継続はできない。
同じseedから再学習しても、GPU backward等を含めたbit単位の学習軌跡再現は保証しない。
次回の実験では、開始前に協調的な停止受付と中間checkpoint保存を検証する必要がある。
ユーザーの一時停止指示に従い、再学習と本番runの再開は実行していない。

## 証跡と保護

original開始checkpointのSHA256は
`bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e`。
元VAEのSHA256は
`a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f`。

再現scriptは`examples/anima_one_image_overfit_probe.py`の
`--model-profile original_anima --weight-precision fp32 --compute-precision fp32`。
実行管理・途中matrix・最終照合はswap対照文書と同じscriptを使う。
private証跡は`outputs/audits/anima_native_training_precision_control_20261018/`。
本試行は`trials_preview/fp32_control/fp32_fp32/`。
旧`trials/fp32_fp32/`はプレビュー対応前の20更新prefixであり、完成試験ではない。

本番run184は133852stepで正常停止し、model／optimizer／stateのchecksumを保存した。
実験は別の重みファイルへ保存し、本番設定・checkpoint・optimizerを変更しない。
最新の一時停止指示により、本番も停止したままとする。

教師画像・VAE再構成・生成物・matrix・raw latent・overlayはGitへ含めない。
本文と再現コードだけを収録する。

2026-10-20以降の共通1画像probeはLLM adapterを標準で凍結する。
本文の過去条件を再現するときだけ`--train-llm-adapter`を明示する。
新しい構造比較の条件は`docs/decisions/ANIMA_NATIVE_MULTISCALE_OVERFIT_PROTOCOL.md`を参照。

後続の元Anima28F対照では、LLM adapter固定・FP32重み/BF16計算・1000更新で
顔と衣装の細部まで再現した。2つのCFG1 seedで顔PSNR36.5dB以上、衣装39.9dB以上。
新旧条件は異なり、本文の300更新を過学習完了として読み替えるものではない。
詳細は`ANIMA_NATIVE_MULTISCALE_OVERFIT_20261020.md`を参照。
