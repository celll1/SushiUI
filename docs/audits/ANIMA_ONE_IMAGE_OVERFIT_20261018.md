# Anima VAE swap：1画像へのFull FT検査

2026-10-18。[検査前の問題整理](ANIMA_VAE_SWAP_DETAIL_FINDINGS_20261018.md)に従い、
通常の学習forwardで1枚の教師の細部へ近づけるかを検査した。
hiddenの逆解や教師hiddenの再生、reference画像を使う生成ではない。
本試験はproductionと同じper-parameter clip8＋global clip1を使う。
先行したglobal clipなしの2試行は、設定漏れを含む補助試行として分離する。

**1枚への1000更新で構図・衣装色のmemorizationは進んだが、細線の欠落と
モザイク状の乱れは残った。** 凍結VAEは同じ教師の細線を再構成でき、
推論だけをFP32に切り替えても生成は改善しなかった。
細部までの過学習完了や低Nの構造的限界を証明する結果ではない。

後続の同条件N1024／N4096比較は
[低NとN保持の対照](ANIMA_ONE_IMAGE_ND_CONTROL_20261018.md)を参照。

教師画像・VAE再構成・過学習生成・crop／matrix・復号可能なlatentはignoredな
ローカル検証物として保持し、Gitには含めない。過去の文書とGit履歴の確認は
[実験画像のGit監査](ANIMA_EXPERIMENT_ARTIFACT_GIT_AUDIT_20261018.md)を参照。

## 固定した条件

| 項目 | 条件 |
|---|---|
| 開始重み | run184の固定129000-step、SHA256 `e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca` |
| 教師 | dataset19 private item、generalのteacher-C、reference-character／reference-character。検査前のmanifestとsource hashを照合 |
| 画像 | 元3774×3777 → 固定1024×1024へLanczosで1回縮小。alphaは白へ合成。拡大・augmentationなし |
| 前処理 | 実`BaseTrainer.encode_image`のVAE直前pixelが直接縮小した参照と差分0 |
| VAE | checkpoint同梱Qwen-Image2.1、64ch／縦横16倍圧縮、per-channel正規化。FP32、凍結 |
| 教師latent | 実学習posterior sampleをseed611809508で1回取得し、BF16へcastした`[1,64,64,64]`を固定 |
| 外部拡散状態 | native正規化済み`[1,64,1,64,64]`。生成も同じcodec座標 |
| DiT | Anima flat ssDiT全28 block、patch2、N1024／D2048。target-native、bridge内部80ch |
| 追加構造 | N保持lift、U-Net、SDXL-like、local latent refinerは全てoff |
| 学習対象 | 実Anima Full FT adapterの6 optimizer group。DiT／LLM adapter／latent IO／両bridge。VAE／TEは凍結 |
| 精度 | FP32 master weight、BF16 DiT autocast、FP32 VAE。SDPA、TF32 off |
| checkpointing | production設定と同じ先頭24 block standard、残り4 block none |
| loss | 実`anima_ops.train_step`のvelocity MSE。reconstruction／guidance／REPA／crop decode補助lossなし |
| 学習入力 | `x_sigma=(1-sigma)*z+sigma*eps`、sigma・text。正解latentや実noiseを別引数で予測に渡さない |
| 更新 | batch1、画像は同じ、noiseは毎回新規。uniform sigmaを8帯域で順次stratify |
| clip | 実`FusedGradClipper`、factor8、scale warmup200。その後global max norm1。本試験はproductionと同じ順序 |
| optimizer実行 | AdamW8bitの通常step。run184もBlock Swapなしの通常stepであり、fused-backward pathではない |

元runのoptimizerを検証先に移さず、1画像用に新規作成した。
したがってproductionのbatch計画・momentum履歴をそのまま続けた比較ではない。
通常runのbatch4に対し本検査はbatch1、通常のcaption CFG dropout .1に対し本検査は
固定conditional captionのみとする。無条件branchも使うCFG3.5生成は補助評価であり、これらの差も残る。
1枚だけのlatent／textを使い、全15万画像のdataset初期化・20epoch計画は作らない。

### 本試験と先行補助試行

| 試行 | 更新数 | body／bridge LR | fresh latent IO LR | LLM adapter LR | global clip |
|---|---:|---:|---:|---:|---:|
| 本試験 | 元の129000-stepから1000 | 7.5e-7 | 7.5e-6 | 2e-7 | **1** |
| 補助第1段 | 元の129000-stepから1000 | 7.5e-7 | 7.5e-6 | 2e-7 | **なし** |
| 補助第2段 | 補助第1段の重みから追加1000 | 7.5e-6 | 7.5e-5 | 2e-6 | **なし** |

補助第1段では構図は教師へ近づくが細部の乱れが残り、評価誤差もゼロへは達していない。
小さいLRの有限更新だけで構造の限界としないため、構造を変えずにLRを10倍とした
追加診断も行った。これはproductionのLR変更を勧める対照ではない。
追加更新数・noise seed・momentum resetも異なるため、段間の差をLR単独の因果効果にはしない。

本試験と補助第1段の学習noise seedは817263、補助第2段は817264。
各phaseの最初のoptimizer stepはLR0で、以後200更新で設定値へ上げる。
各試行の設定は検証専用ファイルに置き、run184の設定は変更しない。

## 学習と独立した評価

### 既知教師の単回denoise

固定した4本のFP32 noise（seed911001–911004）と、sigma
`.0625 / .125 / .25 / .5 / .75 / .95`を使用する。
学習中のnoiseを流用しない。実モデルの1 forwardから
`z_hat=x_sigma-sigma*v_hat`を計算し、64ch native latentのvelocity／clean MSEを記録する。
sigma=0のvelocity MSEゼロは要求しない。

matrixはseed911001を表示する。評価表のMSEは4noiseの平均。
これは教師画像を汚した入力からの復元検査であり、純T2I生成ではない。

### noiseからの純T2I

同じ固定caption、empty negative、Euler40、固定shift3を使う。
primaryはCFG1でseed611809507／918273645の2枚、secondaryはCFG3.5で前者seedの1枚。
noise、state、CFG、Euler更新はFP32、モデル境界・computeはBF16。
学習前後で同じCUDA noiseを再現し、生成に教師画像・教師latent・逆算hiddenを渡さない。
CFG1を主とするのは、1画像だけを学習する追加段で無条件経路の挙動を混ぜないためである。

captionはmanifestの固定dataset captionで、exact textは`overfit.json`の
`teacher.caption`に保存した。教師に含まれる2人、衣装・色・構図に関するtagを使う。
1画像へのmemorizationの検査なので、教師とのPSNR／SSIMはその画像への接近度を表す。
配置の差も含む値であり、artifactの純粋な検出率や通常T2Iの品質スコアではない。

### VAE対照と継続境界

固定したBF16教師latentを、学習の前後に同じ凍結FP32 VAEでfull-canvas decodeする。
PNGで保存し、各試行で前後の最大画素差0を検査する。
BF16へのcast前のFP32 posterior sampleのdecodeも、別の対照として保存する。
学習encodeはproductionのbounded tilingを使い、decodeはfull-canvas。

第1段終了と第2段開始で、6sigmaの単回推定と3条件のT2Iの全9保存latentが
**bit単位で一致**した。4noise平均の評価表、FP32 encode値、BF16教師latentも一致した。
これはCPUから保存tensorを独立照合し、CUDA contextなしで確認した。
optimizer resetとは別に、重み再読込や条件の違いによる予測差を除外している。

### 設定漏れの訂正

先行probeは通常のoptimizer stepなのにglobal clipを省略し、reportのlabelでも
productionがfused pathだと誤記していた。実runのstartup log・optimizer分岐を
再照合し、run184は通常step＋global clip1であることを確認した。
この差を単に注記して本試験扱いすることはせず、元の129000-step・同じseedから
正しいclipを適用して再試行した。probeの現行実装は設定値のglobal clipを適用する。
元reportは`overfit_original_label.json`へ保持し、訂正後reportにはprotocol correctionを明記した。
先行2段の数値を、productionに合わせた本試験の結果として流用しない。

## 本試験1000更新の測定

| sigma | 更新前velocity MSE | 1000更新後 | 改善率 | 更新後clean MSE |
|---:|---:|---:|---:|---:|
| .0625 | .919234 | .878859 | 4.4% | .003433 |
| .125 | .734308 | .656790 | 10.6% | .010262 |
| .25 | .454858 | .333216 | 26.7% | .020826 |
| .5 | .249715 | .110783 | 55.6% | .027696 |
| .75 | .206751 | .049453 | 76.1% | .027817 |
| .95 | .392541 | .094690 | 75.9% | .085458 |

全1000更新で有限loss／normを確認した。per-parameter処理後のglobal normは全更新で1を
超え、global clipが働いた。96更新でper-parameter側のclip記録もあった。
最初のbackwardのgradient coverageはparameter要素数の99.9907%。
これらは経路がgradientを受ける確認であり、細部へ十分収束した証拠ではない。

補助第1段の開始時との比較では、9条件の予測latent・教師latent・4評価noise・
初期評価表が一致し、全1000更新のsigma列も一致した。
設定のglobal clip差を除き、異なる開始重み・評価条件を混ぜていないことを確認した。
global clipの有無で帯域ごとの結果は変わるが、どちらも細部まで収束した検査ではない。

純T2Iの凍結VAE再構成に対するPSNR／SSIMは次の通り。

| seed／CFG | 更新前 | 本試験1000更新後 |
|---|---|---|
| 611809507／1 | 10.23dB／.5153 | 16.55dB／.6607 |
| 918273645／1 | 10.13dB／.4627 | 19.62dB／.7336 |
| 611809507／3.5 | 10.68dB／.5374 | 16.14dB／.6721 |

原寸PNGとface／clothing matrixを目視した。教師の2人の配置・衣装色へ近づき、
seedの異なるCFG1の2枚とも教師の構図を再現するようになる。
一方、髪・帽子・スカート裾にはモザイク状の乱れが残り、教師のレースや刺繍を
正確な細線として再現できていない。CFG3.5でも解消しない。
既知教師の単回denoiseでもsigma=.25／.5で刺繍・レースが欠け、
lossの低下だけで細部の習得完了とは言えない。

VAE再構成は同じ箇所の細線を保ち、学習前後の最大画素差は0。
したがって、この1画像で見える大きな乱れは、凍結codecの再構成誤差だけでは説明できない。
実networkの学習によるmemorizationは進んだが、1000更新では細部まで収束していない。
clean側の改善が小さいという局在は見えるものの、bridge・trunk・最適化の責任割合や、
低Nの構造的限界はこの比較だけでは決まらない。

### 同じ学習済み重みでの推論精度対照

本試験1000更新後のFP32 master weightを変更せず、評価時だけ次の3条件で比較した。
1画像の追加学習は行わない。BF16条件の6sigmaの保存予測は、本試験の終了時と
**bit単位で一致**した。入力noise・教師latent・contextは保存tensorを再利用する。

| sigma | BF16 compute | FP32 compute、入力・時刻のみBF16量子化 | DiT・入力・時刻FP32 |
|---:|---:|---:|---:|
| .0625 | .878859 | .878409 | .878304 |
| .125 | .656790 | .656688 | .656643 |
| .25 | .333216 | .333367 | .333338 |
| .5 | .110783 | .110907 | .110897 |
| .75 | .049453 | .049479 | .049478 |
| .95 | .094690 | .095761 | .095812 |

表は4noise平均のvelocity MSE。純T2Iもseed611809507・CFG1でFP32 compute／入力／時刻に
切り替えたが、VAE参照へのPSNR／SSIMはBF16の16.55dB／.6607に対して
16.52dB／.6604。原寸・衣装cropとも同じ種類の細部の乱れが残った。
**推論だけのFP32化では今回の問題を解消しなかった。**
FP32での追加学習は実施していないので、BF16学習時の更新・勾配精度の影響までは除外しない。
TEをFP32で再実行した対照ではなく、同じ保存済みBF16 contextの値をFP32へcastしている。

## 補助第1段1000更新の測定

| sigma | 更新前velocity MSE | 第1段後 | 改善率 |
|---:|---:|---:|---:|
| .0625 | .919234 | .860442 | 6.4% |
| .125 | .734308 | .633585 | 13.7% |
| .25 | .454858 | .325637 | 28.4% |
| .5 | .249715 | .121321 | 51.4% |
| .75 | .206751 | .065586 | 68.3% |
| .95 | .392541 | .081062 | 79.3% |

最初のbackwardで、モデルparameter要素数の99.9907%にgradientが存在した。
これはgradient coverageの検査であり、全parameterが同じだけ更新されたという意味ではない。
学習中はlossが有限で、per-parameter clipが作動したstepも記録した。

純T2Iのtarget VAE再構成に対するPSNR／SSIMは以下の通り。

| seed／CFG | 更新前 | 第1段後 |
|---|---|---|
| 611809507／1 | 10.23dB／.5153 | 16.80dB／.6466 |
| 918273645／1 | 10.13dB／.4627 | 19.87dB／.7112 |
| 611809507／3.5 | 10.68dB／.5374 | 15.19dB／.6163 |

生成は教師の2人の配置・衣装色・概形へかなり近づくが、原寸では髪・帽子・衣装の
多角形状の乱れが残る。細線を明瞭に再現するVAE再構成との差は大きい。
補助第1段は「概形を覚えること」と「細部まで十分に過学習したこと」を分けて読む必要がある。

この実training前処理によるVAE再構成の教師RGBに対するPSNRは32.53dB、SSIM .9655。
FP32 posterior sampleのdecodeは32.5308dB、同じ値をBF16保存した対照は32.5255dBで、
latent保存dtypeによる変化だけでは生成の大きな乱れを説明しにくい。
以前のletterbox／非tiled encode検査とは前処理が異なるので、そのPSNRとの単純な順位比較はしない。

## 補助第2段：高LRで追加1000更新

global clipなしの第1段から、LRを全groupで10倍にし、fresh optimizerで
追加1000更新した。累計2000更新の補助診断であり、本試験1000更新と同じ条件ではない。

| sigma | 第1段後 | 追加段後 |
|---:|---:|---:|
| .0625 | .860442 | .936305 |
| .125 | .633585 | .666048 |
| .25 | .325637 | .305316 |
| .5 | .121321 | .085319 |
| .75 | .065586 | .033472 |
| .95 | .081062 | .053986 |

純T2IのVAE参照に対するPSNR／SSIMは、seed611809507・CFG1で17.47dB／.6965、
seed918273645・CFG1で19.48dB／.7223、前者seed・CFG3.5で18.68dB／.7350。
高noise側の誤差はさらに下がったが、clean側では第1段より悪い水準もあり、
全帯域が単調に改善する結果ではない。有限更新で「細部まで十分に過学習できた」とはしない。

## 保存物と再現

`examples/anima_one_image_overfit_probe.py`は既定dry-run、GPU実行は`--execute`を要求する。
開始checkpointのchecksum、教師のrating／source hash、pixel一致、latent形式を検査し、
既存の検証重み・結果JSONがある保存先を上書きしない。
重みoverlayの保存先はproduction training領域から分ける。

```powershell
venv/Scripts/python.exe -X utf8 examples/anima_one_image_overfit_probe.py --checkpoint <PINNED_129000> --companion <ANIMA_BASE> --params <SAVED_RUN_PARAMS> --selection <TEACHER_MANIFEST> --output <OUTPUT_ROOT> --weights-output <AUDIT_ROOT>/after_model.safetensors --updates 1000 --execute
venv/Scripts/python.exe -X utf8 examples/anima_one_image_overfit_report.py --output <OUTPUT_ROOT>
```

第2段は`--initial-overlay <AFTER_1000_WEIGHTS> --initial-updates 1000 --training-seed 817264`を
追加し、検証専用LR設定と別output／weight名を渡す。
reportに`--earlier <PHASE1_OUTPUT>`を渡すと、累計0／1000／2000更新のmatrixを作る。
overlayはDiT-onlyの実験用stateであり、VAEを同梱したproduction checkpointではない。
復元時には同じsourceからFull FT用IO splitを作ってstrict loadする。

ローカルの`outputs/audits/anima_one_image_overfit_20261018/`に第1段、
その`accelerated/`に第2段を保存する。各`overfit.json`にcaption、group LR、
全更新のsigma／loss／clip、4noise評価、checkpointとoverlayのchecksumを記録する。
`image_metrics.json`、原寸PNG、各latent、`learning_curves.png`を併記する。
matrixにはarchitecture、VAE、native latent形式、N/D、更新数、LR、精度、
sampler／CFG／shift／seed、教師を使う復元か純T2Iかを明記する。

正しいclipを適用した本試験は`matched_global_clip/`に保存する。
補助試行の再現には、検証専用設定の`max_grad_norm`を0（無効）にする。
productionの設定ファイルは変更しない。

`examples/anima_one_image_precision_probe.py`も既定dry-runで、`--execute`が必要。
`--experiment <MATCHED_OUTPUT> --companion <ANIMA_BASE> --output <PRECISION_OUTPUT>`を渡す。
source／overlayのchecksumを照合してstrict loadし、推論だけを実行する。
`precision_control/precision.json`に全3条件・4noiseの結果とBF16再現一致を、
`precision_matrix.png`／`precision_clothing.png`／`precision_face.png`に純T2I比較を保存した。

本試験の主要matrixは次の通り。縮小全体図と原寸PNGを分けて保存する。

| ファイル（`matched_global_clip/`以下） | 内容 |
|---|---|
| `matrix.png`、`matrix_full_resolution.png` | 教師RGB／VAE再構成前／純T2I前／純T2I後／VAE再構成後、3 seed・CFG条件 |
| `matrix_face.png`、`matrix_clothing.png` | 上記と同じ5列、固定位置の細部crop |
| `denoising_matrix.png`、`denoising_matrix_face.png`、`denoising_matrix_clothing.png` | VAE参照／実DiT単回推定前／後、sigma=.0625／.25／.5／.95 |

固定ROIはface `(270,105,430,265)`、clothing `(175,470,335,630)`の160角。
detail matrixはnearestで2倍表示し、生成画像の人物の位置に合わせたcropの追跡はしない。

## 本番runの保護

run184は公式APIで正常停止し、**131695-step**のmodel／optimizer／stateの保存完了を
確認した。3ファイルのchecksumとstate内global_stepを別receiptに保存した。
検証の開始重み129000-stepや実験overlayを、productionの再開元に置き換えない。
再開前に3ファイルのchecksumを再照合し、全API設定が停止前と同じことを確認した。
全GPU probeの正常終了後、16:53 JSTにAPIから再開した。
最新startup log `training_20261018_165325.log`で、131695-stepのmodelが実際に読み込まれたことを
確認した。本番datasetは同じ154,304件。検証専用の重み・LRは反映していない。
本書記録時点は通常の20epoch batch計画の初期化中であり、再開後のoptimizer更新は未確認。
`restart_receipt.json`と`status_after_restart.json`にAPIの受付結果・進行状態を保存した。

## 検証

3スクリプトは`py_compile`と実importを確認した。
実GPUの各1000更新、before／after生成・単回denoise、FP32推論対照が正常終了した。
CPUで3試行各36本の保存latentと精度対照の全latentのfinite性、source checksum不変、
VAE前後一致を再照合した。確認中にCUDA contextが作られていないこともassertした。
主要matrix、face／衣装crop、精度対照を目視し、文書の相対リンクとgit差分も確認した。
production backend／frontendのコード・API契約は変更していない。
