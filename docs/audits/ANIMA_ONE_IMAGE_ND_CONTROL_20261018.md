# Anima 1画像学習：低NとN保持の対照

2026-10-18。[1画像Full FT検査](ANIMA_ONE_IMAGE_OVERFIT_20261018.md)に続き、
同じ開始重み・教師でN保持経路の効果を調べる。外部VAE latentとDは変えない。

**この条件では、Nを4倍にして1000更新しても細部artifactの明確な改善はなかった。**
clean側の誤差はLOWとほぼ同じで、髪・衣装の乱れが両者に残った。
追加経路は学習可能で子は分化したが、学習済みliftを外した1条件の生成差は約52dBと小さい。
従って「N不足が原因」とも「Nの追加容量が不要」とも確定しない。
今回の初期化・LR・更新数では、追加経路の出力への寄与が限定的だったという結果である。

追加行列のLRだけを10倍にした後続対照は
[parent liftのLR対照](ANIMA_PARENT_LIFT_LR_CONTROL_20261018.md)を参照。

今回の到達点を次のように固定する。

| 判定対象 | 結果と限界 |
|---|---|
| N保持変換の配線 | 全28 blockでN4096／D2048、外部拡散状態はQwen VAEのnative64ch／16xのまま |
| 初期出力 | FP32単回予測は相対RMS差1.46e-6～5.73e-6。BF16の40step生成には小さい積分差がある |
| 追加経路の学習 | gradient・非zero weight・子tokenの分化は確認できるが、取り外し対照では生成差が小さい |
| 細部の改善 | 同じ1000更新でclean側MSEの改善は.13～.19%に留まり、目視でも明確な改善なし |
| 原因の確定 | VAE再構成は細線を保持する。N不足だけの原因確定や、十分に育ったN4096の容量限界の判定には至らない |

教師RGB、そのVAE再構成、過学習生成、crop／matrixと復号可能なlatentはGitに含めない。
以下の画像名はignoredなローカル検証物の所在を示す文字列であり、文書への画像埋め込みではない。
過去の文書とGit objectの確認結果は
[実験画像のGit監査](ANIMA_EXPERIMENT_ARTIFACT_GIT_AUDIT_20261018.md)に記録する。

## 条件

| 項目 | 共通条件 |
|---|---|
| 開始重み | run184の固定129000-step、SHA256 `e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca` |
| 教師 | generalのteacher-C 1画像。前回と同じ1024×1024への1回縮小、拡大・augmentationなし |
| VAE／拡散状態 | 同じ凍結Qwen-Image2.1 VAE、64ch／16x、native正規化済み`[1,64,1,64,64]` |
| backbone | Anima flat ssDiT全28 block、D2048、native patch2。U-Net／SDXL-like／refiner off |
| 更新 | 1000、batch1、fresh AdamW8bit。保存済み本番optimizerを実験に使わない |
| LR | body／bridge7.5e-7、fresh IO7.5e-6、LLM adapter2e-7。warmup200 |
| clip | per-parameter factor8・warmup200 → global norm1 |
| loss | 実`anima_ops.train_step`のvelocity MSE、補助lossなし |
| 精度 | FP32 master weights、BF16 DiT、FP32 VAE／生成state／CFG／Euler、SDPA、TF32 off |
| activation保存 | 先頭24 block standard checkpoint、残り4 block none |
| 学習noise／sigma | seed817263、毎回新規BF16 noise、uniformを8帯域で順次stratify |
| 評価 | 前回と同じ4本の固定FP32 noise、6sigma。純T2IはEuler40／shift3／2seedのCFG1＋1seedのCFG3.5 |

| arm | 内部N | 構造 |
|---|---:|---|
| LOW | 1024 × 28 block | 前回の正しいclip付き本試験を再利用 |
| HIGH | 4096 × 28 block | productionの`preserve_nd`変換で2×2 parent liftを追加、pooling領域なし |

HIGHのliftは、親hiddenの複製に、zero-initのlocal input・phase・position mixを加える。
追加139,265 parameterは本番adapterのbase group、LR7.5e-7で学習する。
元の2,092,403,728 parameterに対して約0.00666%だが、機能上の影響が小さい保証ではない。
この比較はN保持の実装全体の対照であり、抽象的なNという整数だけの因果効果ではない。
改善した場合は、raw target latentを読むlocal input経路やphase readoutの寄与も検討する。

## 一致と分化の検査

HIGHの変換前に、前回LOWの教師latent、FP32 encode値、context、4評価noiseを
bit単位で照合する。LOWの6sigmaの保存済み単回予測もbit一致を要求する。
同じsourceからの学習を比較し、前回の1000更新後の重みをHIGHの開始元にはしない。

変換前後を同一noisy stateでFP32実forwardし、6sigmaの相対RMS差を測る。
初期出力は数学的には保持されるが、BF16／SDPAの演算形状差による差は記録する。
HIGHの全28 blockの入力token数を実hookで検査する。

liftと最終blockの出力から、同じ親に属する4子のhidden差RMSを記録する。
zero-initの新パラメータにgradientがあり、学習後は子が分化することを検査する。
複製したtokenが最後まで同じ値のままなのに「Nを増やした」と解釈しない。

初期検査では、LOWの保存予測と全6sigmaでbit一致した。
変換前後のFP32相対RMS差は1.46e-6～5.73e-6で、最大MSEは6.33e-11。
HIGHの全28 blockが4096 tokenを受けることを実測した。
初期の子hidden差はlift直後・最終blockとも0。
最初のbackwardではphase／position mix／fine inputにそれぞれ
1.32166／.01752／3.54003のgradient normがあり、追加経路は学習可能だった。

100更新ではlift直後の子差RMSが4.88e-6、最終blockの子差RMSが1.7968となった。
この時点で全6sigmaの評価誤差はLOWとほぼ同じだった。子の分化は確認できるが、
分化したhiddenが必要な細部情報を十分に学んだ証拠とは区別する。

BF16でのEuler40生成の初期差は次の通り。FP32 forwardの同値性と、
有限精度で40回積分した結果のbyte一致は区別する。

| seed／CFG | HIGH対LOWの最終latent MSE | 相対RMS差 |
|---|---:|---:|
| 611809507／1 | 5.303e-5 | .518% |
| 918273645／1 | 7.068e-5 | .613% |
| 611809507／3.5 | 3.963e-4 | 1.368% |

## 評価の読み方

教師RGB／凍結VAE再構成／LOW・HIGHの生成前／LOW・HIGHの1000更新後を同じmatrixにする。
face・衣装は同じ固定ROIのnearest2倍で、人物位置を追跡したcropではない。
教師を汚した単回denoiseは別matrixとし、純T2Iと混同しない。

N保持で細部が改善した場合も、一般datasetでの優越やN不足だけの原因確定とはしない。
両者とも未収束なら、有限更新だけで構造の限界を断定しない。
同じ更新数の対照であり、同じGPU時間・計算量の対照ではない。

## 1000更新後の単回denoise誤差

同じ4本の評価noiseに対するnative64ch latentのvelocity MSE。
改善率は`(LOW-HIGH)/LOW`であり、初期状態に対する改善率ではない。

| sigma | LOW N1024 | HIGH N4096 | HIGHの改善率 |
|---:|---:|---:|---:|
| .0625 | .878859 | .877491 | .16% |
| .125 | .656790 | .655915 | .13% |
| .25 | .333216 | .332590 | .19% |
| .5 | .110783 | .110801 | -.02% |
| .75 | .049453 | .049668 | -.44% |
| .95 | .094690 | .082544 | 12.83% |

高noise側の一部では差が出たが、clean側の誤差はほぼ同じだった。
HIGHの1000更新後は、lift直後の子差RMSが5.42e-5、最終blockでは2.1560。
追加weightのnormはfine input .0049069、phase .0007183、position mix .00004664だった。
hidden差やRMS比は情報量・使用容量の割合ではなく、出力への寄与は取り外し対照と併せて読む。

## 純T2Iと細部

VAE再構成へのPSNR／SSIMは次の通り。1画像への接近度であり、位置・姿勢・色の差も
含む。artifactだけの品質スコアではない。

| seed／CFG | LOW 1000更新後 | HIGH 1000更新後 |
|---|---|---|
| 611809507／1 | 16.55dB／.6607 | 15.56dB／.6281 |
| 918273645／1 | 19.62dB／.7336 | 18.10dB／.7076 |
| 611809507／3.5 | 16.14dB／.6721 | 14.02dB／.5833 |

原寸PNG、face／衣装matrix、既知教師denoiseを目視した。
両者とも教師の構図・衣装色は覚えたが、髪・帽子・スカート裾のモザイク状の乱れが残り、
教師・VAE再構成にあるレース／刺繍の細線を十分には再現できなかった。
HIGHの明確な細部優位は確認できない。sigma=.25／.5の単回復元もほぼ同じ種類の乱れが残る。
VAE再構成は細線を保ち、全armの前後で同じ値だった。

## 学習した追加経路の寄与

保存したgzip FP32 overlayを展開・strict loadし、初期1条件と学習後6sigmaの予測が
保存tensorとbit一致した。以下はsigma=.25、評価noise seed911001のhidden測定。

| 箇所／精度 | hidden RMS | 4子の差RMS | 差／全体RMS |
|---|---:|---:|---:|
| 学習後lift直後、BF16 | .298779 | .00005415 | .0181% |
| 学習後最終block、BF16 | 860.025 | 2.15603 | .2507% |
| 学習後lift直後、FP32 compute | .298732 | .00003846 | .0129% |
| 学習後最終block、FP32 compute | 859.592 | .32869 | .0382% |

FP32対照も入力・時刻は同じBF16量子化値を使い、TEを再実行しない。
1noiseのvelocity MSEはBF16 .333072、FP32 .333241で、推論精度だけでは誤差は下がらない。
BF16の最終hiddenには丸めの影響も含まれるため、子差の絶対値をそのまま学習情報量と解釈しない。
raw hidden RMSには最終normalization前の共通成分も含まれる。

fine input行列のrankは64、singular valueは.00018189～.00260564。
ゼロのまま・rank欠損のままではないが、そのことだけで有効な細部処理が育ったとはしない。
position mixの値は+4.66397e-5で、初期の親座標からの変化も小さい。

さらにHIGHの共通DiT／IO／bridge重みを変えず、学習済みlift／phaseを外してN1024へ
flattenし、Euler40／CFG1／shift3／seed611809507で追加学習なしに生成した。

| 取り外し前後 | 値 |
|---|---:|
| RGB MSE（0–1） | .00000634855 |
| PSNR | 51.97dB |
| SSIM | .999365 |
| VAE参照へのPSNR、HIGH → flatten | 15.5598 → 15.5589dB |

原寸と衣装cropで、取り外しても同じ細部の乱れが残った。
この1seedでは追加経路の出力への寄与は小さく、N保持で追加した自由度を十分に
細部へ使うところまで育っていない。これは「N4096の上限を試して負けた」という検査ではない。
初期出力を保つzero-init経路の成長・最適化と、長期の容量比較を分ける必要がある。
取り外し対照は同じHIGHの共通重みを使うablationであり、別に学習した第3armではない。

## 時間とVRAM

同じRTX6000 Ada／1024角／batch1の記録から、評価処理の直後のgapを除いて
optimizer更新間隔の中央値を求めた。VRAMは当該プロセスの最大allocated値。

| arm | 更新間隔中央値 | 最大allocated VRAM |
|---|---:|---:|
| LOW N1024 | .609秒 | 19.66GiB |
| HIGH N4096 | 1.781秒 | 20.39GiB |

今回の実測では更新時間は約2.92倍、allocated VRAMは約3.7%増。
weight／optimizer等の固定部分があるため、N倍率をそのままVRAM倍率にはしない。
他解像度・batch・保存方式や、一般datasetの収束時間への一般化はしない。

## 再現と本番保護

`examples/anima_one_image_overfit_probe.py`の既定dry-runを維持し、
`--token-policy preserve_nd --comparison-baseline <LOW_OUTPUT> --updates 1000 --execute`を使う。
それ以外の引数は前回と同じcheckpoint／companion／params／selectionを指定する。
HIGHの保存先は`outputs/audits/anima_one_image_nd_control_20261018/n4096/`。

重みはproduction training領域と分け、`--weights-format torch_gzip`で
`torch.save({state_dict,metadata})`をgzip streamへ書く。FP32値はcastせず、圧縮は可逆。
単独のVAE同梱checkpointではなく、元sourceと同じ構造変換・IO split後にstrict loadする
実験用overlayである。`torch.load(gzip.open(path),weights_only=True)`で読み取る。
実際の診断readerは、ZIPのbackward seekによる再展開を避けるため同じ監査用directoryへ
一時展開して読み、`finally`でその一時ファイルだけを除去する。元の圧縮重みは保持する。

reportに`--nd-baseline <LOW_OUTPUT>`を渡し、`nd_matrix*.png`、
`nd_denoising_*.png`、`nd_learning_curves.png`と`nd_comparison.json`を生成する。

`examples/anima_parent_token_diagnostics.py`は完了済みHIGHの圧縮FP32重みをstrict loadし、
保存予測の再現を確認した上で、liftと全blockのhidden RMS・子差RMS・比率を測る。
さらに学習済みliftを外し、共通DiT重みは変更せずN1024へ戻した生成を追加する。
これは学習済み経路の取り外し対照であり、同じパラメータ数で別途学習した第3armではない。
`--experiment <HIGH_OUTPUT> --baseline <LOW_OUTPUT> --companion <ANIMA_BASE> --output <DIAGNOSTIC_OUTPUT> --execute`で再現する。

| 保存先 | 内容 |
|---|---|
| `n4096/nd_matrix.png`、`nd_matrix_full_resolution.png` | 教師／VAE／LOW前／HIGH前／LOW後／HIGH後、2seedのCFG1と1seedのCFG3.5 |
| `n4096/nd_matrix_face.png`、`nd_matrix_clothing.png` | 同じ6列の固定ROI細部比較 |
| `n4096/nd_denoising_full.png`、`nd_denoising_face.png`、`nd_denoising_clothing.png` | 既知教師の4sigma単回復元。純T2Iではない |
| `n4096/nd_learning_curves.png`、`nd_comparison.json` | sigma別の学習曲線と全測定値 |
| `diagnostics/removal_*.png`、`diagnostics.json` | 学習済みlift除去、hidden量、FP32対照、圧縮重み再読込の証跡 |

run184は初期化中にAPIで正常停止し、131695-stepのmodel／optimizer／stateが
前回のchecksumと一致することを再確認した。全run設定も前回LOW時と一致している。
実験重みを本番に適用せず、全GPU検証の正常終了後、17:46 JSTに同じ131695-stepから
元の低N構成でAPI再開した。全設定の不変と、保護3ファイルのchecksumを再照合した。
最新log `training_20261018_174619.log`で当該modelの実読込成功を確認した。
記録時点は通常datasetの初期化中で、再開後のoptimizer更新は未確認。
空き14.38GiBに対し、次のcheckpoint一式＋5% headroomの必要量は13.67GiBで、保存余地を確認した。

## 検証

3スクリプトの`py_compile`・実importが通った。HIGHは1000更新、全before／after生成、
VAE decode、FP32重み保存・strict再読込、lift取り外し検査まで正常終了した。
LOW／HIGHの全1000更新のsigma列・LR列・clip設定が一致した。
CPUで全保存latentのfinite性とnative形状、全VAE参照の画素一致、元source不変を再照合した。
追加診断では全28 blockのN4096／D2048と、flatten後の全blockのN1024を確認した。
主要matrix・細部crop・取り外し比較を目視し、文書リンクとgit差分も確認した。
production backend／frontendのコード・API契約は変更していない。
