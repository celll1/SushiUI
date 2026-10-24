# run185 U-Net / CNN 更新精度の調査・検証

2026-10-25。新しい設定は専用ブランチで実装・検証した。mainへはマージせず、
run185のepsilon・LR・構造・sample設定を変更していない。

## 結論

LayerNorm倍率の更新消失とCNN入力側の弱い更新を再現し、次の連鎖を切り分けた。
粗解像度特徴と新設CNNの入力スケールの不均衡、小さい出力畳み込みを通る勾配、
AdamWのepsilonによる微小勾配の抑制、FP32パラメータへの加算時の丸めである。
CNNだけのepsilonを明示的に小さくすると、既存構造・重みキーを保ったまま実更新が増える。
短い試験は画質・汎化・長期収束を実証しないため、既定値はnullのまま維持した。

## 対象と方法

- 元の読み取り監査はstep62000と事前調整済みstep0を比較したもの。追加49,510,404
  パラメータ、252テンソル中236本に変化があり、CNNのnorm1倍率16本のみ完全に不変だった。
- 今回の一括GPU試験は正常停止で保存したstep63201と同じoptimizerを出発点とした。
- RTX6000 Ada、PyTorch2.10.0+cu130、bitsandbytes0.49.1。FP32重み、BF16 autocast。
- 全Animaネットワーク内のCNN194テンソルだけを更新し、既存DiT・他のU-Net追加部分・
  LLM adapterは固定。512px、固定生成latentから構成したflow/noise objectiveと保存済み
  実テキスト条件を使用した。実データ学習batchや本番の全パラメータ更新そのものではない。
- 通常epsilon、CNN限定1e-10、CNN限定1e-12を各8更新。同一の開始重み・moment・入力・
  RNG設定とした。GPU backwardはビット再現性がなく、その影響を別に記録した。

## 原因の切り分け

### 特徴スケールの不均衡

保存モデルの最初のCNN段までをCPU/native attentionで実行し、入力を取得して中断した。
GPUと同じ固定latent/条件を使うが、CPUとGPUの数値同一性を主張するものではない。

| 量 | RMS |
|---|---:|
| fine state | 154.191 |
| coarse state | 217.046 |
| 時刻embedding | 0.24999 |
| 入力conv1出力 | 0.337869 |
| coarse projection出力 | 114.006 |
| 時刻projection出力 | 0.0890003 |

coarse projectionは入力conv1の約337.4倍、
時刻projectionの約1281.0倍だった。
channel平均を引いたRMSでもcoarse約113.955、
conv1約0.337であり、単なる全channel共通offsetの差ではない。
これらを加算してからnorm2を適用するため、小さい入力側の寄与が弱くなる。
同じ実入力を使い、固定した合成cotangentでcoarse入力だけを1/100にすると、勾配ノルムは
norm1倍率93.65倍、conv1 96.42倍、
時刻projection 93.88倍になった。これは機構の切り分けであり、
coarse rescaleを本番に適用したり画質改善を実証したりしたものではない。

### 小さい出力層とepsilon

保存済み実寸FineResNetを使う別のCPU試験では、conv2重みをゼロにすると入力側勾配が
ゼロになり、10倍にすると入力側勾配もほぼ10倍となった。ゼロ出力初期化は初期の
出力維持に役立つ一方、その後も小さい出力重みは上流勾配を弱める。ランダム入力試験での
BF16とFP32の勾配ノルム差は小さく、BF16演算全体を主因と断定する根拠にはならなかった。

GPUの通常epsilon・最初の更新でのraw gradient RMSは、norm1倍率約2.29e-11、
conv1約2.74e-11、時刻projection約1.43e-11に対し、conv2約5.98e-7だった。
保存production momentでも入力側のsqrt(v)はeps=1e-8を下回る。
この領域ではAdamの分母をepsilonが支配し、小さな勾配に対する更新も小さくなる。
本GPU試験はproductionのclipを入れなくても弱い勾配を再現するため、clipは必須原因ではない。
本番全履歴に対するclipや空間平均の寄与を完全分解したとは主張しない。

### FP32での丸め

step62000のnorm1倍率は全て1。保存momentから推定したadaptive updateの最大値は
約1.42e-9で、1直下のFP32間隔5.96e-8の半分にも達しなかった。
FP32へ毎回丸めると増分を繰り越せず、学習回数だけ増やしても解決しない。
CPUの補助実験では-7.5e-10を8192回加えてもFP32は1のまま、FP64蓄積後のFP32値は
0.999993861となった。補償加算/FP64 masterは参考案で、今回のoptimizerには実装していない。

## 実装と共有範囲

新しい`multiscale_optimizer_epsilon`は既定null。対象はFP32 storageのAnima/MOSS Fullと
インストール済みのtrainable multiscale CNN、通常AdamW/AdamW8bit、swap/groupsとも0。
その他の構成を拒否し、グローバルepsilonや他の重みのhyperparameterを変更しない。
正規FP32範囲を検査し、CUDA引数でのepsilonのunderflow/overflowを防ぐ。

共通実装は`core/training/multiscale_optimizer.py`。両architectureが同じFineResNetを使うため、
実moduleのparameter所有権でgroupを分ける。個別forwardの変更・名前による二重実装・
LayerNormの再parameter化・checkpointキー変更は行っていない。
既存の名前付きoptimizer復元を再利用し、対象moment欠落・破損・名前なし復元はエラーにする。
既定nullの既存group/復元動作は維持する。

defaults/OpenAPI/REST/YAML/UIの数値とnullの保持を実装。構成変更後に非対応になった
overrideも表示を残して解除可能にし、非対応構成での新規有効化は防いだ。
詳細は[実装仕様](../guides/MULTISCALE_CNN_TRAINING_NUMERICS.md)。

## GPU実更新の結果

相対量ではなく、8更新での実際のFP32重み差を比較する。入力側2列はweightの差分RMS。

| epsilon | norm1倍率の変化要素 | conv1差分RMS | 時刻projection差分RMS | peak allocated |
|---|---:|---:|---:|---:|
| baseline | 0/4,096 | 4.08413e-09 | 2.32037e-09 | 8.4857GiB |
| eps1e-10 | 2,047/4,096 | 3.58619e-07 | 2.15623e-07 | 8.4857GiB |
| eps1e-12 | 4,041/4,096 | 2.77854e-06 | 2.0112e-06 | 8.4857GiB |

![実更新の比較](data/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.png)

1e-12では入力conv1の差分RMSが通常条件の約680倍、時刻projectionが約867倍となった。
これは改善した画質を意味しない。損失は全条件で有限だが、8更新・固定2入力では優劣や
長期安定性を判定できない。比較時間には初回cache・勾配観測・CPU保存が含まれ、
1e-12では再開診断用の勾配captureも追加されるため、速度比較として扱わない。

実bitsandbytes kernelには保存momentとゼロの新規勾配を与える27ケースも実行し、
通常epsではnorm1倍率が丸めで動かず、小さいepsで動くことを確認した。
学習後の3条件とも194 optimizer statesと全CNN重みをCPUで再読込し、有限性を確認。
固定した他の全parameterの前後SHAは一致。終了時allocated/reservedはともに0。

## 再開比較の失敗と切り分け

最初のGPU試験ではfreshなforward/backwardによる4更新の再開比較が、当初の最大重み差
1e-5の基準を超えて失敗した。失敗時の正確な最大値はassert前に保存されていない。
最初の出力・学習payload・logを保存し、失敗を成功扱いにはしていない。
run185の停止枠を維持して同じ条件を再検証し、許容差を緩める代わりに原因を分離した。

- 名前付き復元後のoptimizer tensor/scalar stateは保存値と完全一致。
- step4から元の4更新で観測した**同一勾配**を使うoptimizer replayは、全194テンソルが
  ビット一致（最大重み差0）。942本全体の本番再開とは別のCNN-only検証である。
- 同じ重みで再計算したfull-network backwardには、CNN全勾配の相対L2差約5.38〜9.30%が
  あった。該当4回のforward lossは一致していたが、どのCUDA backward kernelが支配的かは
  未特定。Flash/cudnn等の一つに原因を断定していない。

従ってoptimizer復元の数値保存は確認できたが、fresh-gradient学習軌跡のビット再現性は
未達である。機構修正と学習再現性・長期品質を同じ合否にまとめない。

## 採用判断と残る限界

| 案 | 判定・理由 |
|---|---|
| CNN限定epsilon | 明示オプションとして実装。実更新の改善を確認したが既定null・本番未適用。 |
| coarse正規化/rescale | 実入力のCPU切り分けで勾配改善。forwardを変えるため、既存重みとの品質/校正検証前には採用しない。 |
| FP32 fine残差蓄積 | 別の丸め候補。既存生成・checkpointの精度契約も含めた検証が必要で、今回は診断のみ。 |
| 補償加算/FP64 master | CPUで増分保存の原理を確認。optimizerの追加state・保存・fused更新との整合が必要で未実装。 |

GPUの実fine state RMSは約154。観測した段6/13/21で、BF16加算後に実際に値が変わった
要素は約2.42%/3.24%/11.27%だった。raw updateのゼロ率はGPUで計測していないため、
残りすべてが丸めで消失したとは断定しない。別のCPU合成入力ではraw updateが非ゼロでも
20〜24%の要素がBF16加算で消えることを確認した。epsilon変更はこのforward丸めを解決しない。

MOSSは共有group/拒否条件をCPUで検証した範囲であり、公式MOSS重みのGPUや長期品質を
承認したものではない。生成画像の比較やprivate datasetの長期学習も今回の範囲外。

## 検証・本番復旧

CPU広域101件、最終重点84件（重複あり）。syntaxと実importでCUDA未初期化を確認。
frontend契約85件、type-check exit0、分離production build exit0。
ブラウザー検証・デプロイは実施していない。main側のserving .nextやowner変更は保持した。

補助CPUスクリプトの初回実行で、backend import前のCUDA遮断が漏れ、CUDA未初期化assertが
失敗した。その処理は終了し、失敗を保持したうえで遮断を追加した再実行は未初期化assertを通過。
run185の再停止・設定変更は行っていない。これを成功したCPU-only実行には数えない。

run185は元のstep63201と正しい対応optimizerから一度だけ再開し、
実step **63203**、有限loss **0.0767668486** を確認した。
**942 named states復元 / 0 fresh**、params/sample/YAML一致。probeのepsilonや重みは採用していない。
バックエンド/フロントエンドの再起動、追加の停止、他ジョブの停止は行っていない。

計画`c1e93a06e`、実装`315c7005b`、再開診断`982c67302`。
GPU後の変更はUIの構成切替`52f0bf93e`とoptimizerクラス/不完全momentの拒否`60d262b3c`。
後者はCPUで再確認したエラー処理のみで、正常なoptimizer数値経路は変更していない。
source SHA・GPU各条件・元設定復旧は機械可読証跡（非公開証跡）に記録。
私的な設定・入力・log・初回失敗履歴・比較重みは登録済みのlocal probe領域に保持し、削除していない。

## 参照

- [PyTorch2.10 AdamW](https://docs.pytorch.org/docs/2.10/generated/torch.optim.AdamW.html)
- [bitsandbytes0.49.1 CUDA optimizer](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.1/csrc/kernels.cu)
- [計画](../decisions/RUN185_CNN_TRAINING_NUMERICS_PLAN.md)
- 共有`core/rewiring/multiscale.py`、`core/training/multiscale_optimizer.py`、`base_trainer.py`の名前付き復元。
