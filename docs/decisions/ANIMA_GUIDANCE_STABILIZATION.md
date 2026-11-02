# Anima guidance安定化とAdvanced CFGの見直し

2026-11-02の調査・方式選定記録。生成側の採用案は実装し、
[実装受入記録](../audits/ANIMA_CFG_UPDATE_LIMIT_2026_11_02.md)へ結果と制限を記録した。
学習lossと稼働runの設定は変更していない。
初期暗化の再現・上流padding調査は
[先行監査](../audits/ANIMA_INITIAL_CFG_DARKENING_2026_11_02.md)を参照。

## 生成側の実装計画（2026-11-02着手）

採用対象は初期CFG追加更新制限とAdvanced CFGの操作・説明の整備。
APG、DC単独補正、CFG-Zero*、学習loss変更は今回の実装へ含めない。

1. Canonical defaults、OpenAPI、共通JSONモデルと4つのmultipart生成route、metadata、
   capability契約を先に整備する。新機能は既定off、AnimaのEuler積分で提供する。
2. FP32の共通tensor演算で、各画像の実際の追加変位RMSを制限する。
   step幅・絶対sigma・編集maskを使用し、offと非介入時の数値結果を維持する。
   Styleの独立guidanceを弱めず、partitionの全画面出力に対して一度だけ作用させる。
3. 各生成paneとloopのAdvanced CFG controlを共通化し、目的・費用・非対応理由を
   表示する。SNR/mimicの名称を正し、設定継承・reset・画像からの復元を揃える。
   実際のAnima sigma grid上のCFG curveと、developer用の補正実測を表示する。
4. 学習中の生成sampleにも同じ生成契約を渡す。学習の目的関数やrun設定を変更しない。
5. CPUの数値・API/metadata/継承契約、変更Pythonのcompile/import、frontendの
   type-check/build、実重みのoff再現・失敗seed・shift/明暗対照・編集/合成を検証する。
   有効時に成立しないsampler/予測cacheの組み合わせは明示的に拒否する。
6. ステージ本文を監査し、生成mediaを含めずmainへ記録する。完了の判断は
   上記の実装と検証結果に基づく。自動受入と未確認のowner UI受入を区別する。

## 問題を二つに分ける

学習不足による予測誤差と、正しく学習した条件間の差をCFGが過剰に外挿する
問題は異なる。後者は、通常の学習を長く続けるだけでは解消を保証できない。

Animaのforward pathは `xt = (1-sigma)*x0 + sigma*epsilon`、教師velocityは
`epsilon-x0`。学習分布上で定義できる条件に対する二乗損失の母集団最適解では、純粋なnoiseのsigma=1で
`v_c = epsilon - E[x0|c]` となる。従ってCFGのclean推定は
`mu_negative + g*(mu_positive-mu_negative)`。
この期待値はlatent画像全体についてのもので、DC成分以外の構図の傾向も含む。
真の条件付き平均が異なるなら、完全な学習でも高いgによる外挿は残る。
これはこのpathと二乗損失からの導出であり、全モデルで暗化が起きるという主張ではない。

今回のnegativeは空条件ではなく、ユーザーが指定した別のテキスト条件である。
caption dropoutで学ぶnull枝の精度と、任意のnegative文の精度も同一視しない。

## 既存Advanced CFGの実装監査

| 項目 | 実処理・用途 | 今回の評価と見直し案 |
|---|---|---|
| Constant | 全時刻で同じCFG | 再現性の基準として残す |
| Linear | noisy-start値からclean-end値まで全行程で補間 | 初期暗化は改善。ただし中盤まで弱いCFGとなり、構図・配色も変える |
| Quadratic / Exponential | powerで後半寄りの補間 | 独立の安定化方式ではなくcurveの選択。短い初期warmupとは区別する |
| Cosine | 始端・終端で緩やかな補間 | 全行程のcurve。適用される離散step上のCFG表示が必要 |
| SNR-Based Adaptive | `g/(1+alpha*norm(v_pos-v_neg)/norm(v_neg))`を既存start/end範囲にclip | 拡散過程のSNRではない。「枝差によるCFG制限」と説明する。start/endがUIで隠れる一方、その値は制限範囲に使われる |
| Dynamic Thresholding | 合成後のraw予測を絶対値quantileでclip。閾値には下限あり | Imagenのpixel x0 thresholdingでも、別CFGを参照するmimic法でもない。「予測値clip」として区別し、旧設定の数値的意味を変えない |
| Mimic Scale | 上記clip閾値の下限 | 表示名を「最小clip閾値」へ。モデル・予測座標に依存する値であることを示す |
| NAG | attention内部でnegative条件の寄与を補正 | 出力CFGの色調安定化とは別機能。追加分岐の費用と対応architectureを別表示する |

実装箇所は `custom_sampling.py:729`、`:826`、
`anima_pipeline_ops.py:416`、`Txt2ImgPanel.tsx:2726`。
通常の標準偏差ベースCFG rescale helperは存在するが、AnimaのAdvanced CFG
経路からは呼ばれていない。SNR alphaを同じ機能として扱ってはいけない。

保存済みの最初の予測に既存処理を適用したCPU実測では、CFG 7は
SNR alpha 0.1/0.5/1.0で6.854/6.327/5.771にしか下がらない。
Threshold 99.5%、閾値下限7では258,048要素中1要素だけが変化した。
これらは当該予測についての結果であり、全モデルで無効という意味ではない。

またAnimaのschedule値取得には`value or default`があり、APIで明示した
start=0が1として扱われる。新オプション追加前に、欠損値と数値0を区別する
共通処理へ揃えるべきである。0〜1のCFGを認める場合は、branch確保も
「最大値が1を超えるか」だけでは足りない。今回はproductionコードを変更していない。

## 実機比較

既存の失敗2seedと、同じランタンを昼・夜に置く新しい2条件で30枚を生成した。
現在のhybrid checkpoint、768x1344、20 Euler step、CFG 7、shift 1を使用。
各条件内のpositive/negative/seedを保持し、各候補とも40回のmodel評価を実行した。
既存の失敗baselineは先行監査のpixel-exact再現を参照した。
評価指標は保存RGBのRec.709平均輝度Y、範囲0–255。
Yは暗さの指標であり、画質・忠実性・良否のスコアではない。

| 方式 | 失敗A Y | 失敗B Y | 昼 Y | 夜 Y |
|---|---:|---:|---:|---:|
| Constant | 35.40 | 59.47 | 246.42 | 2.40 |
| 既存Linear 1→7 | 198.90 | 212.59 | 191.38 | 29.78 |
| 既存SNR alpha=1 | 46.35 | 70.46 | 247.06 | 4.02 |
| 既存Threshold 99.5 / 下限7 | 35.47 | 59.60 | 246.60 | 2.41 |
| 初期warmup | 193.03 | 189.01 | 193.54 | 25.85 |
| 初期DCだけwarmup | 170.27 | 170.03 | 164.22 | 66.53 |
| APG試作 | 189.86 | 197.98 | 195.39 | 25.11 |
| CFG-Zero*試作 | 103.20 | 113.84 | 120.22 | 45.70 |
| 更新幅を考慮した制限（追加比較） | 124.53 | 135.52 | 236.45 | 9.52 |

初期warmupは、sigma 1→0.9でCFGの追加分`g-1`をsmoothstepで0→通常値へ戻す。
DC版は同じrampを各channelの空間平均差にだけ適用する。
APGはx0座標でmomentum=-0.75、norm cap=15、parallel係数0を使用した。
これらはAnimaで最適化した値ではない。論文のdouble投影ではなくFP32で計算した。
CFG-Zero*は最初のvelocityを0とし、以後はconditional/unconditionalの投影比で
unconditional出力を補正した。比較では最初の2forwardも実行しており、速度最適化はしていない。

視認ではwarmup/APGが失敗2例のキャラクターを回復させ、夜の対照も夜景として残した。
ただし構図・衣装・配色が変わり、APG/Linearには淡色化も見られた。
DCだけの制限は夜のランタンに不自然に大きな光の塊を作ったため、既定案から外す。
CFG-Zero*では失敗Bに小さな人物・大きな追加モチーフが現れたため、第一候補にしない。

さらに以前のshift 3、36 step、CFG 7.5の背景小キャラクター例を元設定で再生成し、
保存画像とのpixel一致を確認した。この対照ではwarmup/APGの両方で小人物・顔の
背景モチーフが増えた。一律に有効化する候補としては両方式とも未受入である。

### 更新幅を考慮した制限の追加検証

Eulerでpositive予測を超えて加える分は`(g-1)*(v_pos-v_neg)`であり、
そのstepの追加変位RMSは
`e = abs(sigma_next-sigma)*(g-1)*RMS(v_pos-v_neg)`。
`e > b`の場合だけ`g_eff = 1+(g-1)*b/e`へ下げる。
追加分を画像全体で同じ比率に縮め、DCだけと空間成分の不均衡を避ける。
純粋なconditional更新や初期noiseは変更しない。

試作はsigma>=0.9、b=0.025で、上記4条件とshift 3の計5枚を追加した。
これは標準化されたAnima latent座標での診断値で、全modelへ移す既定値ではない。
失敗Aの最初のCFGは2.947、Bは3.287となり、次のstepは6.946/6.078へ戻った。
黒つぶれ画素率（Y<32）はAで80.25%→10.39%、Bで72.01%→15.41%。
夜の対照は暗い背景を維持し、DC単独版の巨大な光塊は現れなかった。
昼の高輝度と元の構図・配色は完全保存ではなく、生成結果の変更として扱う。

shift 3の対照は、対象全stepで追加変位が上限以下だったため介入せず、
最終画像が元画像とpixel-exactで一致した。既存の背景小キャラクターを解消したのではなく、
今回の補正によって増やさなかったという結果である。
最初の30枚、shift比較3枚、この追加5枚の計38枚で、学習更新は行っていない。

この方式を現時点の第一実装候補とする。ただしEuler以外のsolverは、内部評価・
履歴項・実際の積分係数を調べて別途対応する必要がある。単に全samplerへ
Eulerのdtを渡す変更はしない。batchでは画像ごとに算出し、他画像の値に依存させない。
普遍的な品質保証や既定化の受入を主張するものではない。

## 生成側の候補と判断

| 順位・方式 | 実装可否 | 計算・互換性 | 判断 |
|---|---|---|---|
| 更新幅を考慮した初期CFG制限 | 条件付きで有望 | 現在の2予測と実際のsolver更新幅を使う。追加model評価なし | 小さい更新では元の処理を保持し、大きな初期外挿だけを抑える候補 |
| 短いwarmup / guidance interval | 実装可能 | 追加評価なし。CFG=1区間のnegative評価を省けば削減余地あり | 説明しやすい任意オプション。全行程のLinearと分ける。既定化は不可 |
| APG | 条件付きで可能 | x0変換、momentum 1tensor、norm調整が必要。追加model評価なし | 色調・飽和補正の専門オプション。Animaでのnorm校正と構図対照が必要 |
| DC固定除去 | 実装は容易 | reductionのみ | 夜景対照の副作用から、単独の既定対策として不採用 |
| CFG-Zero* | 実験候補 | 最初のODE更新を省く。CFG=1 warmupとは異なる | 本比較では構図の変化が大きい。よく学習済みのモデルへの普遍的改善ともいえない |

初期制限はstep番号やimg2imgの再開位置だけで判定しない。実際のnoise levelと
更新幅を使い、shift、step数、低denoise開始時に不必要な介入を避ける。
単に明るさを上げる処理、negative文の自動追記、初期noiseの色変更は行わない。

既存研究として、[Guidance Interval](https://arxiv.org/html/2404.07724v1)は
noise区間外でCFG=1に戻す方式で、EDM2/DiT/SDXLで評価している。
完全なtoy denoiserでも初期外挿が分布から逸脱する例を示す。
論文の最適区間やFID値をAnimaへそのまま移すことはできない。
[APG](https://arxiv.org/html/2410.02416v2)は、denoised予測に対して平行成分の低減、
norm制限、reverse momentumを行う。raw velocityに同じ投影をする実装とは異なる。
[CFG-Zero*](https://arxiv.org/html/2503.18886v1)はflowの投影比補正と初期更新0を組み合わせるが、
論文自身も学習が進んだモデルでzero-initの利点が失われる対照を報告する。

## 学習側の改善案

### 1. 高noise域の校正評価と低周波loss

最初にheld-outでsigma別、caption/null別のvelocity誤差、x0のDC誤差、
低周波誤差、CFG後の外挿量を測る。pixel lossやpreviewの暗さだけで学習不足を判定しない。
run185はuniform [0,1]、caption dropout 0.1で、BF16丸めによりsigma=1も現れる。
「初期時刻を全く学んでいない」という前提で設定を変える根拠はない。

追加候補は、通常MSEに`lambda(sigma)*mean_channel(mean_spatial(pred_x0-x0)^2)`、
必要なら小さいpool gridでの誤差を加える方式。VAE decodeや追加model forwardは不要。
同じforwardのgradientで大域的な色・構図誤差の重みを上げられる。
通常MSEもDC誤差を含むため、これは欠落項の修復ではなく重みの変更である。
明るさの目標を固定値にしたり、positive/nullの平均を無条件に一致させたりしない。

判定は **条件付きで有望、未実証**。高noiseでの予測誤差は減らせても、正しい条件間の
平均差をg倍にする問題は残る。sigma=1で各サンプル固有の画像を復元できるという期待も置かない。

### 2. 高noise域のsampling配分とnull枝の保全

上の評価で誤差が集中する場合、既存の全域samplingを残したmixtureで高noise域の
比率を増やす比較を行う。1updateのmodel評価数は維持できるが、他時刻に割ける
更新は減る。最適化の利得と収束時間は未測定であり、学習速度向上は保証しない。
empty captionのcoverage、datasetごとのnull混合比、品質・照明captionのcoverageも調べる。
datasetごとにdrop率を変えるだけでは、null枝が学ぶ画像分布も変わり得る。

### 3. Guidanceを考慮した学習・蒸留

長期的には、安定したguided fieldを教師にし、guidance scaleを条件として学ぶ方式が
外挿を生成時に繰り返さない方向となる。ただし、現在の学習の小さな設定変更とは別設計である。
可変CFG・任意negative・LoRAの互換性、checkpointのguided/distilled宣言が必要。
negativeを入力として学ばずに、現在の任意negative機能を維持したまま1forward化できるとはいえない。
教師の不具合を蒸留しないよう、教師側の明暗・構図対照を先に受け入れる。

[Model-guidance](https://arxiv.org/html/2502.12154v1)は、conditional/nullの
stop-gradient差を教師へ加える学習で、scale conditioningも検討している。
主な証拠はImageNet、DiT/SiT、batch 256、from-scratchである。
単GPUのAnima追加学習で同じ品質・収束利得が得られる証拠はない。
追加のteacher forwardやEMAの記憶量が必要となり、推論NFE削減と学習費用を分けて評価する。

**現在の`guidance_loss`は上記論文そのものではない。** 実装は
`u=stopgrad(model(null))`、`target_guided=u+g*(target-u)`をconditional予測の教師とする。
差を強調する方向なので、今回のanti-overshoot修正として有効化してはいけない。
blend率lambdaの下では教師平均は`u+[1+lambda*(g-1)]*(target-u)`となる。
null教師を固定した局所的な説明では、推論CFGとの強調が重なる。
実際の共有モデル学習の全ダイナミクスまでこの式で予測するものではない。

### 4. Conditioning保全とデータの校正

LLM adapterの低LR/凍結は追加学習によるconditioningの劣化を防ぐ比較候補。
ただし公式Baseでも同じ暗化が起きたため、この凍結だけを根治策とは呼ばない。
`cpu_prefetch`の最終conditioning長の不整合は、先行監査に記した別の修正対象である。
新しい学習実験では先に条件を統一する。現在run185のswap経路は生成と同じ512長。
照明・色調・品質captionに欠損や偏りがある場合は元データ/sidecarの意味に沿って改善し、
画像を一律に明るくしたり、ユーザーのnegativeをシステムで書き換えたりしない。

### 優先しない案

velocityからx0へ予測対象を替えるだけでは、同じaffine変換にCFGが可換なので
生成時の外挿は消えない。現行Animaのreconstruction MSEも、丸めを除けばvelocity誤差の
`sigma^2`倍と等しく、新しい教師情報を与えるものではない。
noise offsetやnoise分布変更も、現在の正規Gaussian初期化との新しい不一致を作り得る。
今回の証拠から、architecture再設計やVAE交換を第一手にする理由はない。

## SNR検証後の優先順位の再評価

同日の[追加測定](../audits/ANIMA_INITIAL_CFG_DARKENING_2026_11_02.md#follow-up-nominal-noise-level-versus-early-state-calibration)を踏まえた設計更新。
以下の新候補は未実装・未受入であり、稼働runの設定変更や追加の対照学習は行っていない。

失敗Aの初回更新では、初期noiseへの射影係数は予定0.95に対して0.950444、
高周波powerも予定比1.000931で、大きなnoise消失は検出していない。
一方、注入する予測のchannel別全画面平均powerはCFG 1の6.136倍。
general実画像3枚を同じsigmaでforward noisingした対照に対しては5.216〜6.493倍だった。
少数の近いportraitによる対照なので、学習分布全体の閾値や真のSNRを決めた値ではない。
生成stateの予測成分にはbiasも含まれるため、これを全て正しいsignalとして扱わない。

従って、生成側は過大なcoherent displacementの防止、学習側は予測の校正と
悪い入力stateからの回復性、さらに長期案として帯域ごとのnoise pathを区別する。
固定輝度への補正、latent平均のゼロ化、推定した単一SNRによるtimestep付け替えは採らない。

### 生成側

| 優先度 | 対策 | 費用・根拠・限界 |
|---|---|---|
| 1 | 既存の初期CFG追加変位制限を基準に、DC・小さいpool grid・全体の校正指標を加えて比較 | 追加model評価なし。現行実装は全体RMSによるstep単位の制限で、過去のbiasやpositive自身の誤差は直さない |
| 2 | 同じmodel評価予算で初期区間へ評価点を再配分し、中盤の最大間隔も抑える | 初期だけ23stepへ細分した改善実績はあるが、20stepの固定予算でtailを削る対照は未実施。shiftの一律増加と同一視しない |
| 3 | 短いguidance interval、APGを比較候補として残す | 追加model評価を増やさず試せるが、既存の実機対照で構図・小人物・夜景への副作用があるため既定化しない |

優先度1の新しい試作案は、周波数帯ごとの量を**判定**に使い、CFG追加変位の
ベクトル全体へ一つの係数を掛ける方式。DCだけを切って空間成分との比率を変える
先行試作とは区別する。conditional更新を基準とし、意図した夜景や色指定を保持する制約を置く。
これは独自の未検証案であり、band別の基準量・canvas依存性の校正が必要。
初回の抑制量だけでなく、sigma区間内の蓄積も測る。step単位の上限だけでは分割数で
総外挿量が変わり、過去のCFGで変わったstateがconditional予測へ戻る効果も捉えきれない。
この蓄積指標も真のSNRの測定器とは呼ばない。

[DCW](https://arxiv.org/html/2604.16044v1)は、更新後stateとclean予測の差をwavelet帯域別に
加える、追加model評価不要の補正である。ただし理論は再構成の収縮と追加誤差によるSNR不足を
仮定する。今回のCFG後bias増大を証明する論文ではなく、FLUX/Qwenの証拠も主に定性比較。
補正式や係数をAnimaへ直接採用する根拠にはしない。

通常のwhite noiseを毎step少量追加しても、大域平均では相殺されやすい。
DCへ効く量の構造化noise追加は既存の学習pathから外れ得る。
restart/SDEは軌跡を変える対照にはなるが、今回noise不足を検出していない以上、第一手にはしない。
CADSのconditioning撹乱も色調校正そのものではなく、今回求めるキャラクター保持と別の対照を要する。

### 学習側

**今回の対象は、既存checkpointから継続するFull FTで、通常updateのモデル評価数を
増やさずに使える方法に限定する。** Animaは既にRectified Flowの形式であり、
ここで新しいflowへの移行を行うという意味ではない。新しいnoise prior、reflow用の
軌跡作成、教師モデルの常駐・追加forward、教師出力bankの作成は今回の候補から外す。
以下の参考案のうち、応答保持の蒸留、入力撹乱、colored-noise pathは今回の実装対象にしない。

| Full FTで比較する候補 | 通常updateへの追加費用 | 主な目的 |
|---|---|---|
| 高noise域の多尺度補助loss | 既存予測への平均・pool・二乗演算。追加モデル評価なし、実時間とpeak VRAMは要測定 | DC・粗い構造の予測誤差の校正 |
| 実データのconcept replay | 同じ1updateのモデル評価数を保持。固定step予算では新規データに使える割合が減る | 長期間再提示されないconceptの忘却抑制 |
| timestep別のloss配分・sample配分 | scalar重みまたはsampling変更。追加モデル評価なし | 高noise域の誤差・更新の偏りへの対処 |

まず多尺度補助lossと実データreplayを別々に比較する。高noise域を一律に強調/抑制する
weightは先に決めず、固定held-outで帯域別の誤差・biasを見て選ぶ。
samplingとlossを同時変更すると実効weightが両方で変わるため、一変更ずつにする。
今の学習経路の`min_snr_gamma`を設定するだけではこの比較にならない。
教師なしの実データreplayと、後述する教師応答を使う蒸留は別方式である。
モデル形状・標準noise・velocity教師を維持するため既存Full FTから開始できるが、
lossやデータ順の変更は別の実験条件として記録し、既存momentsを黙ってresetしない。

第一候補は、通常flow MSEを残した**高noise域の多尺度誤差への重み付け**。
`e0 = predicted_clean - clean` として、
`L = L_flow + lambda(sigma) * sum_b w_b * mean(P_b(e0)^2)` を比較する。
`P_b`はchannel別の空間平均および線形の低解像度poolを表し、全体の誤差も残す。
同じforwardを利用し、追加backbone評価やVAE decodeは不要。通常MSEにも含まれる成分への
重み付けであり、出力を一律に暗く/明るくしたり平均ゼロへ寄せたりするlossではない。
sigma=1で個々の画像を当てられない不可約誤差も残る。
[simple diffusion](https://arxiv.org/html/2301.11093v2)に多尺度lossと解像度別noise scheduleの
根拠があるが、主な実験はpixel空間・事前学習であり、Anima追加学習での改善率は未測定。
partition学習では各tileを別画像としてDC集計せず、元のcanvasと面積重みの契約を守る。

代表conceptの実データreplayは今回の対象に残す。前回候補の**旧checkpoint応答の保持**は、
教師の計算・保存費用を伴うため今回の対象外とし、以下は参考設計として残す。
旧側で良好だった条件について同一noise・sigma・captionでvelocityを比較し、
高noise域の応答が一方的に変化しないようにする。教師の良否を先に選別し、
旧モデルにもあるCFG暗化をそのまま教師へしない。教師はCFG 1の応答を基準とする。
事前計算した有限replay bankなら通常updateへのteacher forward追加は避けられるが、
作成費用と保存容量は必要。bankは入力・caption・sigma・noise・教師版を固定して対応付ける。
高noise時だけlossを小さくする案は、この保持の代わりにはならない。
AdamW8bitではloss倍率と実際のparameter更新倍率も単純には一致しない。

今回対象外の研究候補は、**実測した低周波biasでずれた入力からの回復を学ぶ補助正則化**。
[Input Perturbation](https://arxiv.org/html/2301.11706v1)はその考え方の先行例だが、
DDPMの等方的な入力撹乱を扱う。Animaでband限定・高noise限定へ移す案は独自の未検証変更。
入力だけを変更して元のvelocity教師を無条件に流用し、正しいflow MSEだと説明してはいけない。
元のflow lossと目的を区別し、回復性と通常入力の忠実性を両方検証する。

今回対象外の長期案は、大域情報が早く固定されることへ対処する**生成と学習で整合した
colored-noise priorを持つRF**。例として`n = epsilon_white + eta * z_channel`、
`z_channel`は各channelに独立な標準正規変数を空間全体へbroadcastする。
`x_sigma = (1-sigma)*x_clean + sigma*n`なら、教師は`n-x_clean`、生成の始点も同じ`n`とする。
`eta`をsigmaに依存しない定数にしたこの例は、線形pathとしての整合性を保てる。
全画面平均のnoise varianceが`1/N + eta^2`となり、画素noiseを大幅に増やさずに
大域色調の不確実性を残せる。ただしCFG外挿自体は消えず、画質への効果は未検証。
これは既存noise-offsetをONにする提案ではなく、prior・教師・生成初期化・checkpoint宣言を
一体で設計し直す別実験である。既存checkpointやLoRAへ無宣言で適用しない。
[Adjusted Offset Noise](https://arxiv.org/html/2412.03134v1)もforward/reverse両側の整合性を扱うが、
主な証拠は合成データとMLPであり、その式や結果をAnima RFの実証と読み替えない。

Min-SNR、timestep sampling、LR変更だけでは帯域を区別できず、上記lossや保持の代替にしない。
現在run185のAnima経路では保存された`min_snr_gamma`は有効化されていない。
またnull枝の改善は、今回の非空negative文全ての校正を保証しない。
完全な条件付き平均を学んでもCFGの平均外挿は残るため、通常の追加学習だけで
任意CFG・任意negativeの過大変位を消せるとはいえない。

最初の対照は、同一checkpoint/configを保全した専用実験で、一変更ずつ比較する。
生成はoff/現行制限/校正指標を使う制限、学習は元MSE/多尺度補助/実データreplayを分離する。
既知のclean/noiseを持つheld-out入力でsigma別・帯域別誤差を測り、caption/nullも分ける。
個々のpairの誤差をそのままsolver誤差とせず、不可約なposterior分散と区別する。
最終画像は明暗だけでなく、色指定・夜景・キャラクター特徴・余白・小人物を評価する。
新方式の採用や稼働runへの変更は、この設計再評価では行っていない。

## UI/API整備の具体案

1. 「時間変化」「出力補正」「attention guidance」を分ける。curve、warmup、intervalは
   時間変化、APG等は出力補正、NAGはattention側として説明する。
2. 各項目に目的・対応model・追加NFE・既知の副作用を短く表示する。
   関連しないcontrolを有効にして無警告で無視する経路は作らない。
3. sigma/shift/step数/denoiseに対応する実際のCFG曲線と、補正が作用したstepを表示する。
   nominal CFG、実効CFG、追加更新RMS、DC比、clip率をdeveloper表示に用意する。
4. `snr_based`と既存mimic名はAPI・metadataの互換キーを維持し、説明と表示名を修正する。
   新方式の初期値は`param_defaults.py`に一元化し、既定はoff。
5. txt2img/img2img/inpaint/outpaint/loop/training sample、画像から設定復元、YAML、
   主設定継承、reset、cancelを同じ契約で揃える。OpenAPIを先に更新する。

## 実装箇所と合成時の注意

| 接続箇所 | 担当する変更 |
|---|---|
| `backend/core/inference/custom_sampling.py:729` | 共有curveと旧キーの数値契約 |
| `backend/core/models/anima/anima_pipeline_ops.py:416` | 最終guidance補正。solver state/x0変換を明示的に渡す |
| `backend/core/pipeline_backends/anima.py:383` | request設定、branch確保、未対応機能の拒否 |
| `backend/core/models/anima/partition_generation.py:62` | partition時の全画面統計・更新幅の一貫性 |
| `backend/core/training/ops/anima_ops.py:570` | 既存MSEと低周波aux lossの接続 |
| `backend/core/training/guidance_loss.py:261` | 現行の強調教師と新しい校正目的の混同を防ぐ |
| `backend/core/training/timestep_sampler.py:209` | 全域coverageを維持した高noise比較 |
| `frontend/src/components/generation/Txt2ImgPanel.tsx:2726` | 共通controlと曲線・説明。各paneのコピーを増やさない |

generation補正はLoRAやblock offloadのforward後に作用し、追加backboneは不要。
ただしAPGのmomentumはrequest単位で、cancel/loopの新画像開始時に解放・resetする。
style-guidanceは現状`_apply_advanced_cfg`を同じstepで再度呼ぶので、stateを二重更新しない
最終combineへの整理が必要。multi-evaluation samplerでもsolverの評価位置を区別する。
partitionごとのDC独立補正は境界ごとに異なる色を作る危険があるため、全画面集約後を基本にする。
`torch.compile`対象外のtensor演算として設計し、`.item()`による同期を避ける。
低周波lossはcheckpointingのforward replayでstateを更新しないpure演算とする。
TE cacheは変更しないが、guidance conditioningを新設する場合はcache keyも拡張する。

## 受入条件と保全

失敗2例での輝度改善だけでは既定化しない。複数prompt/seed、意図した夜景・暗色衣装、
明るい画像、shiftの大小、20/36以上のstep、低denoise img2img、LoRA/partition/Styleとの
合成を検証し、背景小人物、輪郭・衣装・色指定、余白、過飽和も評価する。
今回のpilotはtxt2img中心で、全architecture・全合成の受入ではない。
学習側は[2026-11-03の継続Full FT pilot](../audits/ANIMA_CONTINUAL_FULLFT_CALIBRATION_2026_11_03.md)で
元MSE/多尺度補助/実データreplayを各64更新した。今回の多尺度設定は不採用、replayは
旧側denoising誤差を下げたが新規側とのtradeoffがあり、生成の暗化・特徴回復の改善は確認できない。
長期学習の効果や本番採用を認めた結果ではない。
実装時にはoffの数値的互換性、CFG=1での非介入、batch独立性、zero norm、
更新上限、sampler毎のstate更新回数も検証する。今回のUI作業はsource監査と設計であり、
frontend実装・type-check・build・browser受入を行ったという意味ではない。

学習比較は既存runを書き換えず、元config/checkpoint/named optimizer stateを保全した
専用派生runで行う。loss/目標が変わる実験を同一条件のresumeと呼ばない。
診断は独立processで実行し、常駐backendの再起動・model切替・gallery保存・学習停止/再開はない。
生成mediaとdecodable tensorはignored出力に保持し、tracked文書には方法・集計だけを残す。
