# Anima continual Full FT: calibration and real-data replay pilot

2026-11-03。run185のstep242174とnamed optimizer stateを起点に、元のvelocity MSE、
高noise多尺度補助loss、実データreplayを各64更新で比較した完了記録。
[継続Full FTに限定した方針](../decisions/ANIMA_GUIDANCE_STABILIZATION.md)の最初の対照であり、
製品の学習loss・API・frontendは変更していない。

**今回の多尺度loss設定は採用しない。** 新規側のDC誤差は少し減ったが、旧キャラクター側の
粗い構造誤差が増え、暗化も解消しなかった。実データreplayは旧キャラクター側のdenoising誤差を
下げた一方、新規側の高noise誤差が増えた。生成の特徴回復は確認できず、こちらも本番採用を
示す結果ではない。今後の候補としての有用性と、今回の本番採否を分ける。

## 比較条件と継続契約

- 同じsource重み・optimizer・stateを専用出力へコピーし、各armからhardlinkで参照した。
  元ファイルは読み取りのみ。全armがglobal step242174から242238まで64回実更新した。
- 元のhybrid U-net/CNN topology、FP32所有重み・BF16 compute、AdamW8bitのnamed状態を保持。
  batch4、GAS1、MNT1、denoiser LR7.5e-7、adapter LR2e-7、constant schedule、grad norm上限1。
  全denoiser/LLM adapter parameterを学習し、TEと**元の不変なQwen-Image VAE**を凍結した。
- sourceのconcept設定と記録seed1305666193を保持。専用dataset変更を既存の継続規則で受け入れ、
  dataset側epoch cursorを再構築した。momentsやglobal stepをリセットしていない。
- 新規側proxy16画像、旧キャラクターreplay4画像、held-out8画像（新規側4・旧キャラクター4）。
  実データは準備時のAPI metadataとexact source pathでgeneralを確認した。
  同一item IDを学習とheld-outへ重複使用していないが、旧側held-outには近いsource variantがある。
  「新規」「held-out」は本pilot内の分割で、source checkpointの学習履歴で未見とは保証しない。
- aspect比を保った中央cropで768×1344、実latentは`[4,16,168,96]`。
  本番の全dataset・可変resolutionの再現や、本番復旧の受入ではない。
- timestepは元のuniform/stratified設定、gradient checkpointing・activation dispatcherを維持。
  保存値`min_snr_gamma=5`はこのAnima経路では作用しない。既存guidance/reconstruction lossは0。

| Arm | 変更 | 実更新 | named復元 / fresh | CNN |
|---|---|---:|---:|---|
| baseline | 元のvelocity MSE | 64 | 942 / 0 | 194 tensors、FP32、eps1e-10 |
| multiscale | 同じMSE＋下記補助loss | 64 | 942 / 0 | 同上 |
| replay | 同じMSE、16新規＋4旧画像の混合 | 64 | 942 / 0 | 同上 |

replayは固定更新予算での**実画像の混合**であり、`replay_interval`機能の受入ではない。
元のconcept設定を保持しているが、この小datasetのplannerは`concepts=0`だった。
新規に使える更新割合が減り、epoch長・sample順・乱数消費も変わる。replayとbaselineの
学習入力/教師noise/sigmaを一致させたとは主張しない。

baseline/multiscaleでは、全64更新の入力latent・教師targetのSHA256と実sigma列が完全一致。
全3armの初期held-out評価も、予測hashと数値が一致した。
サンプル抽出したparameter値が変わったtensor数はbaseline934、multiscale934、replay935 / 942。
全parameter要素の差分検査ではないが、単なるforwardやno-opではなくoptimizer更新を確認した。
記録したloss・更新結果・評価値・抽出parameterは全て有限だった。

## 多尺度補助loss

RFの`x_sigma=(1-sigma)*clean+sigma*noise`、教師`target=noise-clean`は変更しない。
予測velocityを`prediction`とすると、`error=sigma*(prediction-target)`はclean予測誤差の負号である。
既存MSEに次を各sample単位で加算した。

```text
dc     = mean_channel(mean_spatial(error)^2)
coarse = mean(adaptive_avg_pool2d(error, 4x4)^2)
u      = clamp((sigma - 0.8) / 0.2, 0, 1)
ramp   = u*u*(3 - 2*u)
aux    = ramp * (dc + coarse) / 2
```

最大係数1、DC/coarse各0.5。正しい画像の平均を0へ寄せるlossではなく、教師との誤差を測る。
coarse項にもDCが含まれる。元MSEを消さず、高周波の教師を維持する。
teacher model、追加denoiser forward、新しいnoise priorは使用しない。
256 sample評価中、multiscaleの52 sampleでsigma>0.8となり、補助項が実際に作用した。
全sampleの補助loss平均は0.0057003。

実装はignored probe内の一時的なMSE hookであり、製品の共通training経路には接続していない。
baselineでも同じ補助統計を計算して結果だけを加算しないため、後述の時間差は
共通の計測負荷を含む対照である。補助演算自体の製品上の全overheadを測った値ではない。
CPUの定数誤差・解析gradient・checkerboard・batch独立性の10例、probeのcompileと
実trainer/Anima import（CUDA未初期化）が成功した。

## 固定held-outでの誤差

8画像に固定noiseを与え、caption条件の既知clean/noiseに対する誤差を比較した。
各groupは4画像、各sigmaで1つの固定noise draw。名目sigmaは1/.99/.95/.9/.75/.25、
BF16での実値は1/.98828125/.94921875/.8984375/.75/.25。
高noise集計は最初の4点を等重み平均した。分布全体の期待lossや品質scoreではない。

| 高noise・caption条件 | 初期共通 | baseline | multiscale | replay |
|---|---:|---:|---:|---:|
| 新規 clean MSE | 0.187661 | 0.184092 | 0.184551 | 0.187968 |
| 新規 DC MSE | 0.023103 | 0.018843 | 0.018218 | 0.022952 |
| 新規 coarse MSE | 0.050316 | 0.046514 | 0.046691 | 0.050583 |
| 旧character clean MSE | 0.150581 | 0.142308 | 0.146733 | 0.121811 |
| 旧character DC MSE | 0.006025 | 0.003329 | 0.004383 | 0.002720 |
| 旧character coarse MSE | 0.024748 | 0.017511 | 0.021041 | 0.011230 |

baseline比でmultiscaleは新規DCが3.32%減少したが、旧側cleanは3.11%、DCは31.65%、
coarseは20.16%増加。高noiseの新規coarseも0.38%増えた。
この係数・sample数での全体的な校正改善は得られていない。

replayは旧側cleanが14.40%、DCが18.29%、coarseが35.87%減少した。
旧側cleanの改善は4つの高noise点全てに現れ、baseline比12.37〜16.13%減。
一方、新規cleanは2.11%、DCは21.80%、coarseは8.75%増加した。
旧側に近いデータへの再適応と新規側のtradeoffを示すが、忘却を根本解決した証拠ではない。
そもそもこの短いpilotではbaselineの旧側高noise clean MSEも初期より改善しており、
baselineで新たな忘却を起こしてからreplayで救済した実験ではない。

| 低めのsigma（.75/.25平均）のclean MSE | 初期共通 | baseline | multiscale | replay |
|---|---:|---:|---:|---:|
| 新規 | 0.032840 | 0.032887 | 0.032878 | 0.032819 |
| 旧character | 0.022416 | 0.022483 | 0.022545 | 0.020561 |

空caption枝もsigma1/.95/.9で別途評価したが、候補による一貫した改善はない。
このnull評価は、生成時の非空negative文の校正を保証しない。
pairへのMSEには不可約なposterior分散も含まれ、実効SNR・solver誤差と同一視しない。
CFG外挿後の自由生成軌跡を校正した証拠にもならない。

## 生成画像の確認

各arm終了後、同じ既存private gallery caseの衣装を明示したprompt/negative、seed4285265134、
960×1696、Euler20、CFG7、shift1で初期CFG更新制限のoff/onを比較した。
onは既存のcap0.025・sigma_min0.9。prompt/negativeへ抑制語を追加していない。
生成と閲覧はownerのgeneral〜sensitive許可範囲。生成物は全6枚を目視した。

| Arm | 制限offの平均luma / luma<32割合 | 制限onの平均luma / luma<32割合 |
|---|---:|---:|
| baseline | 45.14 / 84.25% | 98.31 / 29.92% |
| multiscale | 38.36 / 85.27% | 96.83 / 35.12% |
| replay | 43.62 / 82.82% | 97.85 / 33.49% |

offは全armで大きな暗紫〜黒の前景が画面の大半を覆い、胴体・衣装を隠した。
multiscaleもreplayもこの失敗を解消していない。
onでは全armでキャラクターと衣装が見え、画面を広く使うが、以前の比較指標であった
額中央の宝石はどれにも戻らなかった。replayではposeや手の配置も変わる。
宝石が全variantで必須という意味ではなく、[以前の局所比較](RUN185_CHARACTER_RESPONSE_2026_11_02.md)との
応答指標である。lumaは暗さの補助統計であり、衣装の忠実度や画質のscoreではない。
余白の再現性や小人物の抑制について結論できるprompt/seed数はない。
学習前の同harnessによる最終画像は作っておらず、ここでの画像比較は学習後のarm間とon/offである。

最終画像の画素hashとcase対応はGit外の非公開証跡に保持する。

## 時間・メモリと追加計算

RTX 6000 Ada 48GB上で順次実行。先頭2更新を除く中央値はforward/backward/optimizerを含み、
epoch境界のTE/VAE移動・encoding等を除く。training wallはそれらも含む。

| Arm | 更新中央値 | baseline比 | training wall（64更新） | peak allocated / reserved GiB | training model forward |
|---|---:|---:|---:|---:|---:|
| baseline | 2.6745秒 | — | 246.89秒 | 24.6113 / 27.0527 | 64 |
| multiscale | 2.6983秒 | +0.89% | 245.15秒 | 24.6113 / 27.0293 | 64 |
| replay | 2.6241秒 | -1.88% | 228.20秒 | 24.6149 / 26.9766 | 64 |

各armのload・評価・生成を含むprocess wallは332.20/329.93/306.06秒。
速度差は反復試験の信頼区間ではなく、この実行の観測値。replayのepoch長とencoding回数も異なる。
forward数はtop-level model呼出しを計数し、既存checkpointing内部のblock再計算を除く。
補助loss/replayのための追加model評価は0。共通のheld-out評価と最終生成の評価コストは
この64回とは別であり、通常学習の追加負荷と混同しない。

8秒間隔のsystem記録では、完成した各armのGPU全体使用量の最大は
35078/34645/34712 MiB、host availableの最小は19.42/18.10/21.93 GiB。
GPU全体値は常駐backend分も含み、上表のprocess allocatedとは異なる。
持続する47GB級飽和は記録されず、全試験がOOMなく完了した。
共有GPUメモリはこのmonitorの採取項目ではなく、使用0とは主張しない。

## 保全・証跡と採否の限界

source3ファイルは全arm完了後にSHA256を再計算し、準備時と全て一致した。

| Step242174 source | SHA256 |
|---|---|
| weights | `3fd57311ddb750e197983ad8a333768e71422e9ebc7a6713f14ceb984003080f` |
| optimizer | `51f7043f1f1eab43d7cb0c295324c593988f829a46a5e8a923c8677976ba6226` |
| state | `d9e885f698581f187b6a1540afda11362dd2db384b3c597dee53885a297384ad` |

ローカル証跡は`local/fullft-calibration-20261102/`の`job.json`、`summary.json`、
`analysis.json`、各armのrestore/update/evaluation/weight-change/complete記録、
`prepared-items.json`、`input-match.json`、`system.jsonl`と実行script。
`summary.json`のSHA256は`e0be6097551a1cff4b0fba57de8f96ce3ee2a2ac29360673da6def203880a443`、
item/path/rating/split証明の`prepared-items.json`は
`74d8cb408a95b695acea4ab26902e4515101420d990fa12d0487e3d31ca21f8b`。
media・latents・source path・詳細promptはignored出力のみで、本文は方法/hash/集計に限定した。

初期組立時にTE companion探索とconcept無効化による拒否が各1件あり、どちらも実更新前だった。
元base model pathによるcompanion探索、元concept設定と記録seedの保持で修正した。
製品の継続guardを緩めず、成功3armと失敗時のlogを分離して保持した。

学習後のcheckpointは保存していない。probeはcheckpoint I/Oを明示的に省略したため、
共通trainerの終了logの「saved」は保存成功の証拠に使わない。
出力中のstep242174ファイルはsourceのhardlinkであり、学習後重みではない。
本試験はsave/reload、長期収束、統計的な一般化、複数seed・夜景・多様なcharacter、
LoRA/partition等との全合成の受入を含まない。

run185は検証前からstep242174で停止しており、停止/再開・設定変更を行っていない。
常駐backendの再起動・serving model切替・gallery保存も行わず、ownerの
`frontend/.package_hash`と`backend/last_model.json`を保持した。
backend/frontendの実装差分がないため、新たなfrontend build/UI受入の成功は主張しない。

専用`outputs/fullft-calibration-20261102/`は比較完了・再開不要として台帳を
`cleanup_proposed`にした。97 files、physical/reclaimable estimateとも
13,516,929,024 bytes（12.59 GiB）。hardlink重複を含むlogical sizeは53,837,472,376 bytesで、
実解放見込みと混同しない。証跡scriptと数値記録は別rootでretained。
ファイルは削除しておらず、削除にはowner許可とfresh dry runが必要である。

## 追試：Original由来の初期重みとの学習前比較

Ownerの起点変更案を受け、追加学習なしでOriginal未改変、run185開始前のU-net/CNN
initializer、現在のstep242174を同じ8 held-out入力で比較した。
上記64更新の試験をやり直したものではなく、各起点の現在の応答を測る対照である。

開始前initializerはignored監査出力に残っており、SHA256
`037bbd9ca6f9f0f6d8fa24678b20643d474f3e6d0d96df4efc4a8409beb3720b`が
[保存時の記録](RUN185_ORIGINAL_UNET_CNN_20261022.md)と一致した。
現在のcheckpointとのU-net/CNN spec宣言も完全一致し、spec SHA256は
`40da6b95a071df4038ef54db26f695d73e6f7f4f5b8081ddba0ef0400262dcdf`。
このinitializerは構造変換後にOriginalの応答を近似する320更新のoffline校正を受けている。
純粋な未改変Originalの同値cloneではなく、Original→initializerの差には変換と校正の両方が含まれる。

全3sourceのファイルSHA256を実行前に照合し、現在のAPIでgeneral/pathを再確認した
同じheld-out画像の既存VAE/TE cacheを共有した。FP32重み・BF16 compute、全画面forwardで、
optimizerの作成・状態復元・更新、最終画像生成、checkpoint保存は一切ない。
現在モデルのpartition-only global adapterは全画面評価では作用しない。
currentの共通評価値は前回の学習前評価と全sigmaで数値完全一致した。

| 高noise・caption条件 | Original未改変 | U-net/CNN initializer | 現在242174 |
|---|---:|---:|---:|
| 新規側 clean MSE | 0.188372 | 0.191417 | 0.187661 |
| 旧character clean MSE | 0.141780 | 0.154610 | 0.150581 |
| 新規側 DC MSE | 0.024827 | 0.022068 | 0.023103 |
| 旧character DC MSE | 0.005443 | 0.008555 | 0.006025 |
| 新規側 coarse MSE | 0.052234 | 0.053035 | 0.050316 |
| 旧character coarse MSE | 0.019868 | 0.025364 | 0.024748 |

caption条件の高noise clean MSEはinitializer比で現在が新規側1.96%、旧側2.61%小さい。
低めのsigma（.75/.25平均）でも現在は13.95%/19.31%小さい。
この小さい対照では「継続学習後に通常の高noise誤差が一律に悪化した」とはいえない。
ただしOriginal比では現在の旧側clean MSEが約6.2%大きく、変換前のOriginalと
同じ精度を維持しているともいえない。

同じ固定noised入力に対し、空captionをnullとして`v_cfg=v_null+7*(v_caption-v_null)`も計算した。
次はsigma1/.94921875/.8984375の3点平均であり、上表の4点平均と区別する。

| CFG7後のclean予測・DC MSE | Original未改変 | U-net/CNN initializer | 現在242174 |
|---|---:|---:|---:|
| 新規側 | 0.846460 | 0.159060 | 0.552304 |
| 旧character | 0.366145 | 0.246415 | 0.382605 |

initializerから現在へ、CFG後のDC誤差は新規側3.47倍、旧側1.55倍に増えた。
通常のconditional MSEの改善と、両枝の差を外挿したときの校正は同じではない。
Original自身のCFG7誤差も大きいため、Originalから再開すればCFG暗化が解消するとする根拠もない。
DC誤差は符号を失うため、この表だけで暗化方向を特定したとは主張しない。
空null・固定noised入力の対照であり、ownerの非空negativeによる自由生成軌跡や画質の評価ではない。

初期重みからの学習比較は、劣化の発生過程と対策の予防効果を調べる次の対照として有用である。
実施する場合はinitializerから各候補を同じ新規optimizer・同じ入力列で開始し、
step0から帯域別・枝別・CFG後の変化を追う。現在のrun185のmomentsを初期重みに移植せず、
前回の継続64更新を新規optimizerの対照と混同しない。本追試ではその追加学習は実行していない。

各source18回、計54回のmodel forward、optimizer更新0。load込みの評価時間は
29.54/15.59/15.16秒、peak allocatedは8.76/9.40/9.41 GiBだった。
source・serving identity・ownerファイルは保持し、本番runの状態・設定は変更していない。
数値と再確認したrating/path証跡は`local/fullft-origin-20261103/`に保持し、
生成mediaやdecodable tensorを新たに保存していない。
