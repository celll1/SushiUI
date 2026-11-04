# Anima分割学習の仕様照合 — 2026年11月4日

**小さい局所入力と全画面global summaryを組み合わせる経路は、run185で実行されている。以前のhalo自動拡張による全画面入力への逆戻りは解消している。同条件A/Bでは、CFGペアなしで約10%高速化、ペア1で速度はほぼ同等だった。ピークVRAMの増減は条件によって分かれた。後続の生成画像確認では、adapter有効でも上下に別々の人物像を作る失敗を確認した。構図を共有するという品質要件は未達である。**

初回監査の対象は`5e40d64de`のAnima学習経路と、融合修正後の本番履歴である。初回は学習の停止・再開、設定変更、GPUプローブ、データセット画像の表示を行わず、分割生成の変更も対象外とした。その後のGPU資源A/B・本番再開確認・生成画像確認は、それぞれ後続の節に記録する。

## 意図と実装の対応

| 確認事項 | 現行の実装と判定 |
|---|---|
| 局所計算を小さくする | noisy latentを空間的に切り出し、各入力をモデル全体へ順番に通す。各層でactivationを分割して隣接領域へ交換する実装ではない。主モデルのactivationは、その領域の空間サイズになる |
| 遠方情報を補う | 同じ全画面noisy latentからrank 64・16 summary tokensを作り、領域のpatch embeddingへ加算する。通常の非分割forwardでは迂回する。全画面のDiT中間特徴を共有する方式ではない |
| summaryの学習 | global adapterはDiTのtrainable parametersに含まれ、base optimizer groupへ入る。非分割更新で未使用のadapterに勾配を作らない。CPU試験で全パラメータの有限な非ゼロ勾配、領域外入力からの勾配、保存・復元を確認した |
| 全画面を一度ずつ教師にする | coreは重複・欠落なく全画面を覆う。入力haloは重複可能だが、lossはcoreだけを使い、`core面積 / 全画面面積`で重み付けする |
| 位置とノイズを保つ | 全画面上のRoPE座標を使い、coarse段でも原点を累積倍率で割る。noise・timestep・caption dropout・jitter・CFG pair選択は同じ元画像から共有する |
| backwardと更新 | 領域ごとにbackwardして勾配を蓄積し、全領域の処理後に通常のoptimizer更新を行う。gradient accumulationとGradScalerの倍率を維持する。共有conditioning graphがある場合だけ必要な期間retainする |
| MLP / CFG / jitterとの併用 | MLP投影はoptimizer更新後に1回。CFG制約は全画面のRMSを評価して領域勾配へ配分し、各領域を独立に閾値判定しない。jitterの物理入力とmodel labelは各領域・両分岐・global summaryで対応する |
| 領域間のactivation保持 | 通常は一領域のgraphをbackwardして解放する。debug時だけcore出力をCPUへ切り出して全画面を組み立てる。全画面latent、低ランクsummary用の入力、parameter gradientsは残る |

global adapterの要約は生のnoisy latentと座標から作る。native経路ではadapter自体にtextや明示的なtimestepを入力せず、その後の局所DiTがtext・timestep条件を処理する。各DiT層に新しい遠方特徴を供給する構成ではない。この範囲は実装どおりであり、要約だけで必要な構図・細部を補えるかは品質評価が必要である。

根拠: [プランと領域backward](../../backend/core/models/anima/partition_training.py)、[全体要約](../../backend/core/models/anima/partition_global.py)、[要約attention](../../backend/core/models/components/global_summary_attention.py)、[patch embeddingへの加算](../../backend/core/models/anima/anima_models.py)、[optimizer group](../../backend/core/training/adapters/anima_adapter.py)。

## haloと閾値の意味

現在は設定haloとcodec bridgeに必要な最小haloを使い、CNN全段の依存半径は入力haloへ累積しない。run185はnative codec・設定halo 0で、累積U-Net整列は2×2。CNNの診断用依存半径は79のままだが、入力halo 80への強制拡張はない。

`dit_partition_full_frame_max_tokens=4096`は、**各入力の上限ではなく非分割から分割へ移る閾値**である。全画面tokensが閾値以下なら非分割、超えると2領域、4倍以上なら4領域。領域を4096以下になるまで再帰分割する処理はない。固定数と非対称分割比率、halo、座標整列により、各入力は4096を超え得る。

保存topologyと学習設定を使い、合成canvasごとに16通りの分割位置をCPUで確認した。分割時は全caseでcore完全被覆、最大入力の縮小、入力tokens合計が全画面と等しいことを確認した。

| 合成canvas W×H | 全画面tokens | 領域数 | 最大実入力tokensの範囲 |
|---|---:|---:|---:|
| 1024×1024 | 4096 | 1 | 4096 |
| 1280×2048 | 10240 | 2 | 5280–6560 |
| 1824×1248 | 8892 | 2 | 4524–5616 |
| 1536×1536 | 9216 | 2 | 4800–5952 |
| 2048×2048 | 16384 | 4 | 4620–6724 |

## 本番記録との照合

17:24 JSTの読み取り時点でrun185はstep 251872で正常実行中。修正後resume sequence 28の保存済み271更新（251594–251864）を調べた。

- 201更新が2領域、残る70更新は閾値以下の通常経路。記録された全201分割更新で異なる実入力は2、入力tokens合計は全画面tokensと一致し、最大実入力は全画面より小さかった。
- 例として全画面8424 tokensの88更新では、最大実入力は4212–5460 tokens。core数だけを根拠にせず、`unique_inputs`・`executed_input_tokens`・`largest_tokens`を照合した。
- 分割時のcheckpointは全件28。global adapterは保存ヘッダーの宣言と5個のweight tensor形状が設定のrank 64・16 tokens・D2048に一致した。その5個だけを読み取り、計144768要素が有限値で、各tensorが非ゼロであることも確認した。稼働中の各tensorの勾配を直接取得したわけではなく、学習可能性・勾配の確認はソースとCPU試験による。
- OOM再試行と融合無効化カウンタは全件0。全データセット、CFG・jitter・MLP設定を変更していない。

## 資源削減が一律でない理由と未達事項

局所入力の縮小は確認できるが、以下の費用は残る。

1. halo 0でも全領域のtokens合計は元の全画面と同じ。Linear・MLPの主な演算量はtokensに比例するため、分割した数だけ全演算が軽くなるわけではない。self-attentionの二次項は小さくなる。
2. CFG pairあり・異なる実入力が複数ある場合、全画面RMSを確定するために、選択されたconditional/null行だけのno-grad surveyを各入力で実行する。元の全画面共有入力では不要だった追加forwardである。ゼロpairならこのsurveyは実行しない。
3. global summaryの小さなgraphを領域ごとに再計算する。主モデルの全画面activationは作らないが、全画面latentの保持と全画面の低ランク投影は必要である。
4. 重み・optimizer state・parameter gradientsは空間分割されない。後続領域のforwardは先行領域のparameter gradientsを保持した状態で動くため、局所activationが減ってもピークVRAMが必ず減るとは限らない。admissionはこのpending gradient分を予約する。
5. halo 0は内部境界の生の隣接特徴を供給しない。CNNは各局所入力の境界処理で動き、層ごとの隣接activation交換もない。全画面attentionとの等価性や継ぎ目の品質は保証されない。

[本番融合検証](ANIMA_DIT_TRAINING_FUSION_20261104.md#production-verification-after-repair)の前後比較には、融合と分割haloの変更が同時に含まれていた。以下の同条件A/Bで分割の純効果を測定した。**「分割が実行された」ことと「速度・VRAMが両方改善した」ことは区別する。** 実重みの境界・構図の品質確認は残る。

## 後続検証: 分割だけを切り替えたGPU A/B

オーナーの指示でrun185をstep 254011で正常保存・停止し、同じstepの重み・942個のnamed optimizer state・training stateが揃ったことを確認した。本番設定を変更せず、保存ファイルを読み取る独立プローブで比較した。

### 比較条件

- FP32 owner / BF16 compute、6F16C6F+CNN256、batch 4、FlashAttention、融合ON・`fused_norm`、checkpoint 28を両方で固定。
- 主比較はglobal adapterも両方ON。同じ領域executorへ、全画面1領域のplanと、小さい入力2領域のplanを渡す。通常の非分割経路でadapterが迂回される差、および本番の通常checkpoint 24との差を混ぜない。
- AdamW8bitの全942 stateを名前で対応付け、新規初期化0。**各warmup・測定の前に重みとoptimizerを同じ保存状態へ戻す。** resetの転送時間・一時メモリは計測外。測定開始時のallocated residentは両modeで一致し、約14.07 GiBだった。
- MLP制約32行列・半径0.005、CFG確率0.25・重み0.001、mismatch jitter 0.1、null rate 0.1を維持。合成latent/noise/text、timestep、pair選択、jitter drawsを各modeで共有した。per-parameter clip factor 8・warmup 200とglobal clip 1も含め、clipperは再起動と同じ初期warmup状態へ毎回戻す。
- 対象形状は両modeともGPUに収まり、activation offloadなしで固定した。GPU外部電力上限285 Wは変更していない。自動offload/admissionを含む比較ではない。
- 各modeをwarmup後、全画面2回 → 分割4回 → 全画面2回の順に測定し、各modeの4回の中央値を使う。ピークは測定4回の最大allocated値。予約済みメモリや`nvidia-smi`の使用量ではない。
- 時間にはforward/backward、勾配ノルム計測、parameter別/global clip、optimizer更新、MLP投影、zero_gradを含む。入力準備済みの学習更新時間であり、データ読込・VAE encode・text encoder・DBログ・checkpoint保存を含む本番iter全体の時間ではない。モデル内LLM adapterの処理は含む。

### 結果

| 合成canvas W×H | CFGペア | 全画面更新 秒 | 2分割更新 秒 | 時間短縮率 | 全画面peak GiB | 2分割peak GiB | 分割によるpeak増減 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1728×1248 / 8424 tokens | 0 | 5.33524 | 4.80550 | 9.93% | 29.53960 | 30.83372 | +1.29412 |
| 1728×1248 / 8424 tokens | 1 | 6.81132 | 6.85245 | −0.60% | 32.54747 | 32.14083 | −0.40664 |
| 1280×2048 / 10240 tokens | 0 | 6.93070 | 6.19843 | 10.57% | 31.73002 | 32.29617 | +0.56614 |
| 1280×2048 / 10240 tokens | 1 | 8.69737 | 8.63525 | 0.71% | 36.07844 | 34.00606 | −2.07238 |

**この2形状では、CFGペアなしは約10%高速化する一方、peak VRAMは0.57–1.29 GiB増えた。CFGペア1は時間差1%未満で、peak VRAMは0.41–2.07 GiB減った。** 小さい時間差の優劣を一般化せず、4測定の範囲ではほぼ同等と扱う。optimizer/clip/MLP等の更新部分は両mode約0.18–0.20秒で、差の主部分はforward/backward側にある。

最大局所入力はそれぞれ5304 / 5920 tokens。halo重複はなく、`sum(N_region²)/N_full²`は0.53361 / 0.51221となり、self-attentionの二次演算項は約47–49%減る。これに対してLinear・MLP・cross-attentionの主項や重み・optimizer stateは同じ規模で残り、ペア1の分割には全画面RMS surveyが加わる。attentionの理論削減と、更新時間の約10%またはほぼ同等という結果は矛盾しない。

各測定のloss・勾配ノルムは有限、MLP投影は32行列に各1回。同一mode内の反復lossは一致した。融合forward/backwardは実行され、fallback、CUDA OOM、allocator再試行はすべて0。初回compileを含むwarmupは時間表から除外した。

peakの増減はpartition forward/backward終了時点でも現れていた。後続領域でparameter gradientsを保持する実装構造は確認済みだが、増加分をallocation traceで全て帰属したわけではない。FlashAttentionのメモリは系列長に線形であり、attentionの演算量二乗則をVRAM二乗則へそのまま適用できない（[公式説明](https://github.com/Dao-AILab/flash-attention#memory)）。

これは実checkpointを使った合成入力・2分割・上記2解像度の資源測定であり、品質評価や全batch/解像度/4分割への保証ではない。

### 元設定での本番再開確認

測定後は元の全データセット・設定でstep 254011から再開し、21:57 JSTにstep 254061で正常継続中であることを確認した。保存YAMLは中断前と完全一致し、named optimizer stateは942個すべて復元、新規初期化0。初期化後、記録が揃った最初の40更新（254012–254051、resume sequence 29）を専用DBで確認した。

全40更新でloss・LR・勾配ノルムは有限、LRは7.5e-7、MLP更新対象は32行列。分割checkpointは28、融合forward/replayは各更新616回以上、backwardは336回以上、融合無効化とOOM再試行はいずれも0だった。指標のDB書き込みと勾配情報の後続mergeを待ち、未記録値を0で補完せずに検証した。runを再度止めず、元設定で継続させている。

## 後続確認: 分割生成での構図の分断

22:48 JSTから、オーナーが指摘した直近の生成2件をAPI記録と保存PNGで照合した。保存PNGをメタデータなしで再エンコードしたSHA256はgalleryの画像hashと一致する。画像・prompt・個別識別子・対応表はignoredの証跡にのみ保持する。実データセット画像は開いていない。

両ケースはnative codec、6F16C6F+CNN256の同じ保存重みを使い、1280×2048px、36 steps、Euler、CFG 7.5、shift 1.7で生成されている。Auto上限6992、halo 16、全画面10240 tokensに対し、実入力は各6400 tokensだった。coreは上下各1024px、入力は上側0–1280px／下側768–2048pxで、512px重なる。保存実行情報はglobal adapter有効、予測cache無効、local latent refinerなしを示す。

- ケースAでは、上部に大きな顔、下部に別の頭と身体が生成されている。境界の線や色の不連続だけでなく、人物の構図そのものが重複している。
- ケースBは単一人物の構図だった。ただし2件はpromptとseedが異なり、制御したA/Bではない。成功率やseedだけの効果は算出できない。
- いずれの保存promptも単一人物を指定し、調べた複数view・collage指定は含まない。具体的なタグは公開しない。

### 復元と情報経路

生成に使われた保存重みからadapterの5テンソルだけをCPUへ読み、strictな復元が成功した。宣言はrank 64、16 summary tokens、D2048、`partition_only`。全144768要素が有限かつ非ゼロだった。実行中GPUの重みを直接取得した検証ではないが、loaderは宣言されたadapterのmissing/unexpected weightsを拒否する。

同じ保存adapterと合成全画面入力で、各領域の出力は全画面adapter出力の対応sliceと一致した（最大絶対差0）。領域外入力を変更すると局所出力も変わった。したがって遠方情報を渡す経路は存在し、別々の全体要約を誤って使う挙動はこの試験では再現しない。これらは構図を制御できることの証明ではない。

現在のnative adapterは、生のnoisy latentと座標の線形投影から要約を作る。text・明示的なtimestep・全画面DiTの意味的な特徴は入力されず、局所patch embeddingへ一度だけ加算する。各層の遠方activationを更新・共有する経路はない。生成executorも各領域を同じ全画面latentから計算してからcoreを合成し、領域ごとにnoiseやtimestepを作り直してはいない。

### 合成高ノイズ入力での信号の規模

保存重みと1280×2048px相当の標準Gaussian入力（CPU seed 0）を使い、CPU BF16 autocastで入力patch embeddingとadapter加算を調べた。実生成の途中latentを取得した測定ではない。

| 測定対象 | RMS |
|---|---:|
| native patch embedding | 0.10831 |
| adapter residual全体 | 4.9345e-5 |
| adapter residualから空間平均を除いた成分 | 1.4168e-7 |
| BF16加算で実際に生じた差 | 4.9245e-5 |

この入力ではadapterの加算は小さく、空間的にもほぼ一定だった。BF16加算で90.83%の要素が変化しなかった一方、実現した差のRMSはresidual全体に近い。消失率だけで丸めを主因と結論しない。全体の構図を場所ごとに伝える信号の弱さは調査対象だが、この1入力の測定だけで実画像の失敗原因や全timestepの挙動を断定できない。CUDAは初期化していない。

以前のhalo拡張下では主モデル自身が全画面を見られたため、局所入力を要約で補う必要性が現在と異なる。小さい入力を使う本番更新は、融合修復後の251594から今回の保存状態まで約2700更新に限られる。学習の適応不足も候補だが、追加学習だけで解消するとは確認していない。

現時点では**生成品質は不合格、原因の切り分けは継続対象**とする。分割だけへの因果帰属には、同じ重み・prompt・seed・sampling条件で、通常の全画面、adapter有効の全画面1領域、adapter有効の局所2領域を比べる必要がある。初めの2条件でadapter自体の影響、後ろの2条件で局所化の影響を分けられる。今回このGPU比較、学習再開、設定や構造の変更は行っていない。既存の資源A/Bを品質の受け入れ結果として扱わない。

## CPU検証と修正範囲

関連9ファイルのCPU検証は初回109成功・1失敗。失敗は、共有を無効にした`[full, full]`入力のメモリ推定scopeを、別形状の`[smaller, full]`と同じにする古い期待値だった。順序付き入力形状を含む現行のscope分離は正しく、この等値期待だけを修正した。実行アルゴリズム・admission・学習設定は変更していない。

修正後は110テストが成功。core/halo、位置座標、global adapterの勾配・復元、実Anima U-Net/CNN、CFG全画面ペナルティの独立autograd比較、jitter、MLP投影、checkpoint復元、microbatchとOOM再試行時の私有乱数を確認した。CUDAは初期化していない。これは現行run185の実重みでの品質・資源削減の受け入れ試験ではない。

変更したテストの`py_compile`と実importも成功。frontendのAnima用分割条件・閾値・global summary設定の表示はソース照合のみ行い、UI変更・新たなtype-check/build・ブラウザー操作は行っていない。

生のAPI/DB結果、CPUプランとテスト出力はignoredのローカル証跡に保存する。
