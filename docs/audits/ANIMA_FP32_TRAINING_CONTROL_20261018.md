# Anima VAE swap: FP32学習の1枚過学習対照

検証日: 2026-10-18。

## 結果と範囲

旧来の低N VAE swapについて、DiT重みと学習演算をFP32にした1000更新を完了した。
その学習済み重みをFP32推論でも評価したが、衣装の裾のモザイク状の崩れや、
教師VAE再構成にある細い模様を十分に復元できない状態は残った。
**FP32学習への変更だけでは、今回の細部保持の達成条件を満たさない。**

optimizerは対照と同じAdamW8bitであり、主なmoment tensorは実際にuint8だった。
従って、これはoptimizerの量子化も含めた全ての数値誤差を否定する検査ではない。
FP16対照は750成功更新で依頼者の方針変更により停止し、他のdtype対照は実施しなかった。
FP16の完成画像による判定や、未実施条件の優劣は述べない。

この結果だけではswap固有の問題と、共通する学習条件の問題を区別できない。
次の対照は元Animaと元VAEによるFP32学習であり、別の検証として扱う。

## 固定条件

- 開始元: run184の固定129000-step。
  SHA256 `e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`。
  本番の停止時checkpointとは異なる、従来検査と共通の開始元。
- Anima flat ssDiT、28 blocks、patch2、**N=1024、D=2048**。
  1024角での元AnimaのN=4096に対する1/4Nであり、N保持構成ではない。
  U-Net、SDXL-like、latent refinerは全てオフ。
- Qwen-Image2.1 VAE、64ch、W/Hとも16倍圧縮。
  実際の拡散状態は`[1,64,1,64,64]`。
- 既存の監査済みmanifestから同じgeneral画像1枚とcaptionを使用。
  1回のLanczos縮小で1024角にし、`BaseTrainer.encode_image`への入力pixelを照合。
  拡大、画像augmentation、CFG dropoutはなし。
- VAE encoder/decoderは固定FP32。posterior seed611809508の同じBF16保存latentを全条件に使用。
  text encoderから得た同じBF16 contextも固定し、DiTの学習精度と区別する。
- fresh AdamW8bit、batch1、1000成功更新。
  body/bridge LR7.5e-7、fresh IO7.5e-6、LLM adapter2e-7。
  最初の200更新で線形warmup、その後は一定。
  per-parameter clip factor8/warmup200とglobal norm1。
- 本番の`anima_ops.train_step`によるvelocity MSEのみ。
  追加の再構成loss、guidance teacher、REPAなどはなし。
- seed817263、uniform sigmaの8分割stratification。
  canonical BF16 noiseを独立generatorで作り、各学習dtypeへ変換する。
  BF16重みのstochastic rounding用乱数がnoise列を変更しない設計。
- checkpointは前24 blocks、末尾4 blocksはcheckpointなし。
  SDPA、TF32オフ。

通常のAnima run起動処理はcompute dtypeをBF16に強制するため、今回の検査は
dataset runを作らない独立probeを使用した。設定表示だけをFP32へ変更した試験ではない。
実際の全2,092,403,728 parameterはFP32で、初回のgradient coverageは99.9907%だった。

## 評価

既存のFP32重み/BF16学習・global clip1の1000更新対照と比較した。
教師latent、encoder出力、context、評価noise4本はbit一致し、
初期の6 denoising latentと3 T2I latentもbit一致した。
全1000更新のsigma、LR倍率、group LR、clip設定を照合した。

既知の教師noisy stateの評価は、seed911001～911004のnoiseを用いた6 sigmaの
1回推定である。ここでの`x0 = x_sigma - sigma * v`は純T2Iとは区別する。

純T2Iは教師latentを入力せず、noiseとtext条件からEuler40/fixed shift3で生成した。
seed611809507・918273645のCFG1と、seed611809507のCFG3.5を使用。
negativeは空。state、CFG、Euler積分とfull-canvas VAE decodeはFP32、PNG保存。
一次比較のDiT推論は両学習条件ともBF16でそろえ、追加で同じFP32学習済み重みを
FP32 DiT/state/timeによる推論でも評価した。

## Held-out velocity MSE

4 noiseの平均。先の2列は共通BF16推論、最後の列はFP32学習済み重みのFP32推論。

| sigma | FP32/BF16学習の対照 | FP32/FP32学習 | 対照からの減少 | FP32学習＋FP32推論 |
|---|---:|---:|---:|---:|
| 0.0625 | 0.878859 | 0.878221 | 0.07% | 0.877752 |
| 0.125 | 0.656790 | 0.654959 | 0.28% | 0.654469 |
| 0.25 | 0.333216 | 0.331332 | 0.57% | 0.330924 |
| 0.5 | 0.110783 | 0.109616 | 1.05% | 0.109311 |
| 0.75 | 0.049453 | 0.049196 | 0.52% | 0.048920 |
| 0.95 | 0.094690 | 0.073273 | 22.62% | 0.073645 |

高noise側には差がある一方、clean側の差は小さく、純T2Iの細部崩れも残る。
FP32学習＋FP32推論のseed611809507/CFG1の画像は、固定VAE再構成に対して
PSNR17.9003dB、SSIM0.687881だった。これは構図の差も含む画像距離であり、
この値だけを鮮明さの指標にはしない。

同じFP32条件を途中まで再実行したprefixでも数値差がある。
600更新での差はsigma0.0625～0.75で約0.20～1.06%、sigma0.95で約6.29%だった。
GPU backwardと8bit optimizerを含む学習軌跡をbit再現すると仮定しない。
これは部分的な再実行の観測であり、統計的な信頼区間でも、最終結果の反復検査でもない。

## 入力側の丸め量

固定BF16教師latentと元のFP32 encoder出力とのlatent MSEは`5.04521e-6`。
それぞれのFP32 VAE再構成pixelの差はPSNR56.4853dB、SSIM0.999607、
最大channel差24/255だった。全体の差が小さくても、全pixelが同値という意味ではない。

同じBF16表現可能なclean/noise値に対し、CPUでsigma0.25のBF16混合を計算すると、
FP32混合との差はstate MSE`6.65775e-6`、velocity換算で`1.06524e-4`。
これは単純な演算の比較値であり、学習誤差の下限ではない。
入力境界の丸め量だけから、gradientやoptimizerの誤差蓄積を否定することもできない。

## 実装・検証証跡

再現用script:

- `examples/anima_one_image_overfit_probe.py`: dtype、scaler、SR、独立noise列、native VAE profile。
- `examples/anima_training_precision_control.py`: 条件の直列実行、条件単独実行と事前検証。
- `examples/anima_one_image_precision_probe.py`: 同じ学習済み重みでの推論精度対照。
- `examples/anima_training_precision_incremental_report.py`: 条件ごと・途中更新のmatrixと入力照合。
- `examples/anima_training_precision_report.py`: finite/形状/入力/初期予測/重み変化の照合と集計。

FP32試験はOOMなしで完了し、観測peak allocatedは19.584GiB。
通常更新の観測medianは1.328秒で、並行するCPU検証もあるため、厳密な性能benchmarkとはしない。
モデルoverlayのSHA256は
`95efe0e2c82546a5f6669996cf5cc0283cce9c730549ed82485411e79c4b86e2`。
1000本のcanonical training noiseの連結SHA256は
`744ec164ad6446d66ad36b2c1433df9a24af3055ffbddd9df3676eb35c33d01c`。

BF16推論の6予測をoverlay再読込後にbit再現し、全保存latentのfinite性とnative形状、
VAE再構成の前後pixel一致、元checkpointのchecksum不変を確認した。
precision/scaler/SRのCPU回帰は52件と25 subtestsが通り、CUDAを要する13件をskipした。
その際に現行trainerに合わせたtest stub修正は`b194194b`へ分離した。

privateな証跡の所在は`outputs/audits/anima_training_precision_control_20261018/`。
完成試験は`trials_v2/fp32_fp32/`、共通FP32推論はその`inference_precision/`、
掲示用matrixは`incremental/fp32_fp32/`、数値照合は`completed_swap_fp32_report/`にある。
重みの実保存先はprivate reportの`weights_overlay`で参照する。

教師画像・再構成・生成matrix・raw latent・学習済みoverlayは全てGit対象外とし、
commitには再現コードと本文だけを含める。
