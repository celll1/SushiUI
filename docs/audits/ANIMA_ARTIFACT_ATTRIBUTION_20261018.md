# Animaの細部artifactの切り分け

2026-10-18。run184の固定129000stepで、教師画像のVAE再構成、
bridgeの情報保持／出力範囲、学習済みdenoiserを比較した。
前回の[推論刻み比較](ANIMA_CLEAN_SAMPLING_20261018.md)と同じ重みを使う。

## 結論

今回の3教師画像では、swap先VAEだけの再構成は細線・顔・衣装模様を
よく保持する。生成で目立つモザイク状の乱れを、その再構成誤差だけで
説明することは難しい。学習済みbridgeにも、入力情報の不可逆な欠落や
target latentを表現できないrank不足は確認されなかった。

教師latentを既知noiseで汚して現在のモデルでdenoiseすると、類似する
輪郭・色面の乱れが残る。今回の出力bridgeだけの補正やnoise残差の係数調整では
解消しないため、優先して改善すべき対象は**DiTを含む学習済みdenoise経路**。
ただし、入力bridge／noise推定・座標適応とDiT本体を個別に最適化した対照実験ではない。
DiT単独の責任割合や、低Nが根本原因であることまでは確定しない。

## 固定条件

- checkpoint129000step、SHA256
  `e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`。
  retentionから独立したhard linkを使用し、重みは変更しない。
- Anima flat ssDiT、28block、patch2、N1024／D2048、1024×1024。
  旧来target-native alignment v2、bridge内部80ch、U-Net／SDXL-like／refinerなし。
- original VAEは16ch／8倍圧縮、normalized latent `[1,16,1,128,128]`。
  実体のfingerprintはcheckpointの`source_identity`と一致した。
- targetはQwen-Image2.1 VAE、64ch／16倍圧縮、normalized latent
  `[1,64,1,64,64]`。encoder wrapperではsingleton frame軸を省く。
- weight／state／CFG／Euler／VAEはFP32、DiTはBF16 autocast、TF32無効。
  Flash指定、masked callはnative fallback。full-canvas decode、tilingなし、PNG。
- dataset19のgeneral教師画像3枚。EXIF反映、alphaを白へ合成、
  Lanczosで1024角に収めて中央letterbox、cropなし。
  各列は同一前処理画像を使い、画像指標はpaddingを除外する。
  実際の学習bucket／augmentationを再現したbatchではない。
- `teacher-A`（private item）、`teacher-B`、
  `teacher-C`。選択manifestにsource hash／raw tags／captionを保存。
  以前の生成3characterと同じ教師ではなく、線・色面・レースを比較する3作例。
- diffusion seed611809507、全教師・全denoise条件で同じFP32 noise tensor。
  target posterior sample seed611809508。text条件も一度encodeして固定した。

## VAEとbridgeの限界を分ける

入力bridge Aと出力bridge Bは相互逆変換として学習されていない。
単純なB(A(z))の誤差を、そのまま生成時の情報欠落とみなすことはできない。
以下のORACLEは教師latentを使用する診断で、通常の推論経路には入らない。

1. original／target VAEのposterior mode、target posterior sampleを直接decodeする。
2. Aのbiasを除き、AᵀAの共役勾配法で入力を復元する。
3. BBᵀの共役勾配法で出力範囲内の表現を作り、Bで教師latentを表す。

Aの末尾64chとBの末尾64入力chの3×3畳み込みについて、中央行列の
最小特異値から近傍行列のspectral normの和を引くと、正の下限が得られた。
zero paddingの有限格子でも、Aのこの部分は単射、Bのこの部分は全射となる。
入力のnoise補正が加わるのは先頭16chなので、Aの末尾64chの結論は変わらない。

| 実測 | 入力Aの64ch部分 | 出力Bの64ch部分 |
|---|---:|---:|
| 中央行列の最小特異値 | 0.938194 | 0.998162 |
| 近傍normの和 | 0.754532 | 0.260255 |
| 有限格子の正の下限 | **0.183662** | **0.737907** |

入力ORACLEのlatent MSEは2.9–3.3e-13、出力ORACLEは5.9–6.7e-12。
decode画像もtarget VAE直接再構成とほぼ一致した。
これはbridgeの情報／表現範囲の検証であり、DiTが適切な内部表現を
学習済みであること、bridgeの座標やnoise推定が最適であることは意味しない。

## denoiseを通した比較

targetのposterior-sampled教師latent zに、`x_t=(1-sigma)z+sigma*eps`で
noiseを付与する。単回推定はsigma=.0625／.25／.5、CFG1、
`z_hat=x_t-sigma*v_pred`。tailはsigma=.25から0へ物理sigma上で
32等分したEuler、CFG1と3.5。最後の正の評価sigmaは.0078125。
**教師由来の情報を含む復元診断であり、純粋なtext-to-image生成ではない。**

以下は前処理済み教師RGBに対するcontent領域のPSNR（dB）。

| 教師 | original VAE | target VAE | noised入力 .25 | 単回 .25 | tail32 CFG1 |
|---|---:|---:|---:|---:|---:|
| teacher-A | 35.33 | 36.75 | 16.30 | 21.91 | 21.32 |
| teacher-B | 39.40 | 40.29 | 20.22 | 25.32 | 24.81 |
| teacher-C | 32.79 | 33.59 | 18.11 | 22.64 | 22.27 |

target posterior sampleとmodeのlatent MSEは7.2e-10–3.1e-9。
posterior samplingで問題の乱れが生じるという結果ではなかった。
targetはこの3枚のPSNRでoriginalを上回るが、全指標で優れるわけではない。
teacher-CのSSIMはoriginal .9762、target .9686。

denoiseはnoised入力より大きく改善している一方、VAE再構成より細線や
色面に強い乱れが残り、CFG1でも発生する。CFG3.5との差は小さかった。
sigma=.0625の単回画像は比較的良好だが、clean誤差にはsigma²が掛かるので、
それだけでclean側の学習が十分とは判断しない。
非zero sigmaでの厳密な教師復元には条件付き不確実性があるため、
PSNR差の全てを学習不足やartifact量に換算しない。

## 出力bridgeだけで直せるか

入力A／DiT／noise残差を固定し、3×3出力Bへの残差補正を、他の2教師・
3sigmaでridge回帰した。評価対象の教師は補正fitに含めない。
両readoutをFP32で評価し、precision差を混ぜない。
このhold-outは追加fitに対するもので、3教師ともrun184の学習datasetに属する。

- sigma=.25ではvelocity MSEが4.6–8.0%増加し、細部の乱れも解消しない。
- sigma=.5では4–7%の改善。全領域でBが最適だという証明ではない。
- 固定noise残差を取り除くと、sigma=.25のMSEは3.77–4.25倍へ悪化。
- 他の2教師で残差のscalar gainだけをfitすると1.018–1.030となり、
  sigma=.25の改善は0.27–0.62%。単純な係数変更で解消する規模ではない。

GPU BF16で実行した予測と、出力bridge／noise残差をCPU FP32で再評価した差のMSEは、
sigma=.25で2.28–2.72e-5（元のvelocity MSEの約0.005%相当）。
画像の乱れも残る。[後続の照合](ANIMA_NORMALIZED_HEAD_CAPACITY_20261018.md)で
noise priorのCPU／CUDA差も見つかったため、この差を出力演算のprecisionだけへ帰属しない。
ただし、全projectionのoperator norm上限はA約3.02／B約23.04であり、
内部予測誤差の増幅まで否定したわけではない。これらはnormの上界で、実測gainではない。

前回の同じcheckpointによる3characterのEuler40画像もtarget VAEで
再encode／decodeした。乱れは残り、変化PSNR34.15–36.35dB、SSIM .976–.983。
これは変化量であり画質指標ではない。生成された粗い構造がVAEで再表現される
ことと整合するが、全てのoff-manifold問題を排除する検査ではない。

## 証跡と再現

生データはローカルの`outputs/audits/anima_artifact_attribution_20261018/`。
`selection.json`／`rois.json`、`attribution.json`／`image_metrics.json`、
各条件のlatent／PNGを保存した。matrixは次の通り。

- `codec_bridge_matrix`：教師、original／target VAE、posterior sample、A／B ORACLE。
- `denoising_matrix`：target再構成、3sigma単回推定、CFG1／3.5 tail。
- `noise_removal_matrix`：noised入力も含む対照比較。
- `readout_crossfit_matrix`：出力Bだけの補正。
- `generated_cycle_matrix`：以前の3characterのVAE再encode／decode。

最初の4matrixに全景／原寸／固定face・clothing ROI版がある。
ROIは160×160、2倍nearest拡大、列間で座標固定。
highpass residual RMSは位置や輪郭の誤差も含み、純粋なartifact検出量ではない。

```powershell
venv/Scripts/python.exe -X utf8 examples/anima_artifact_attribution_probe.py --selection <SELECTION_JSON> --previous <PREVIOUS_ROOT> --companion <BASE_MODEL> --output <OUTPUT_ROOT> --execute
venv/Scripts/python.exe -X utf8 examples/anima_artifact_attribution_report.py --output <OUTPUT_ROOT> --previous <PREVIOUS_ROOT> --rois <ROI_JSON>
```

probeは既定dry-run、`--execute`でのみ実行する。
stageはcodecs／model／analysis／decodeに分割でき、analysisはCPUのみ。
selectionには`cases`（label、teacher_png、content_box、caption等）を渡す。
previous rootは前回の固定checkpoint／generation reportとPNGを含む。
同じoutput rootへの異なるselection／checkpointの混在は拒否する。
GPU処理の上限26GiB、実測peak allocated約13.3GiB、全42decode完了。
今回のGPU検証は3教師を使う別processで、検証用の全dataset training runは作らない。
今後、検証専用training runが必要な場合も、必要な少数dataset・画像に限定する。
両scriptの構文チェックと実import、CPU共役勾配法のadjoint／復元／zero入力検証は成功した。
checkpoint実体のchecksum、全保存tensorのfinite性、単回clean MSEとvelocity MSEの
sigma²関係、追加fitからの評価教師の除外も確認した。CUDAはCPU検証中に初期化しない。

run184はAPIで正常停止し、129902stepのmodel／optimizer／state保存を確認した。
検証後にAPIから同じ設定でlatestを再開した。checkpoint129000の測定用重みと、
再開用129902の重みは混同しない。学習・sample設定やproduction codeは変更しない。
optimizerは691tensorのstateを復元した。freshと記録された5tensorは、保存時点から
momentを持たない`anima_partition_global_adapter`の5parameterと一致した。
学習paramsの再開前後のAPI差分は空だった。
再開後129924step、phase training、finite loss 0.295812を確認した。
再開時の総step再計算は最終3886890（保存時3886891）、base LR7.5e-7は維持された。
