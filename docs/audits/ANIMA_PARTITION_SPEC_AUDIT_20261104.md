# Anima分割学習の仕様照合 — 2026年11月4日

**小さい局所入力と全画面global summaryを組み合わせる経路は、現在のrun185で実行されている。以前のhalo自動拡張による全画面入力への逆戻りは解消している。ただし、速度・ピークVRAMの削減と実重みの品質まで達成した、という判定にはならない。**

対象は`5e40d64de`のAnima学習経路と、融合修正後の本番履歴である。学習の停止・再開、設定変更、GPUプローブ、データセット画像の表示は行っていない。分割生成の変更も対象外とした。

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

[本番融合検証](ANIMA_DIT_TRAINING_FUSION_20261104.md#production-verification-after-repair)で既に速度・VRAMの混在した結果が出ているため、**「分割が実行された」ことを「速度とVRAMの削減に成功した」ことと同一視しない。** 固定重み・同じ融合モードでの全画面入力と局所入力の資源比較、および実重みの境界・構図の品質確認は残る。通常の非分割経路はglobal adapterを迂回するため、比較時はadapterの有無も明示する必要がある。

## CPU検証と修正範囲

関連9ファイルのCPU検証は初回109成功・1失敗。失敗は、共有を無効にした`[full, full]`入力のメモリ推定scopeを、別形状の`[smaller, full]`と同じにする古い期待値だった。順序付き入力形状を含む現行のscope分離は正しく、この等値期待だけを修正した。実行アルゴリズム・admission・学習設定は変更していない。

修正後は110テストが成功。core/halo、位置座標、global adapterの勾配・復元、実Anima U-Net/CNN、CFG全画面ペナルティの独立autograd比較、jitter、MLP投影、checkpoint復元、microbatchとOOM再試行時の私有乱数を確認した。CUDAは初期化していない。これは現行run185の実重みでの品質・資源削減の受け入れ試験ではない。

変更したテストの`py_compile`と実importも成功。frontendのAnima用分割条件・閾値・global summary設定の表示はソース照合のみ行い、UI変更・新たなtype-check/build・ブラウザー操作は行っていない。

生のAPI/DB結果、CPUプランとテスト出力はignoredのローカル証跡に保存する。
