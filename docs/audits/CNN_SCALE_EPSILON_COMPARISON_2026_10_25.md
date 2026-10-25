# CNN coarse scale / epsilon 4条件比較 — 2026-10-25

選定: **epsilon**。CNN eps=1e-10のみを保守的に採用する。現状比の評価lossは-0.300%（画像単位paired95%区間-0.482〜-0.121%）で事前の+1%非劣性基準を満たし、norm1の変更要素0→1867/4096、入力convのΔRMSは約87倍となった。loss/gradient/weights/momentsは有限で持続的な新規clip増加を認めない。生成は構図が変わるが、限定した4主題で新規崩壊や主題脱落は認めず、美的品質の向上は証明していない。併用のepsのみ比loss差-0.089%の区間は0を含み、生成品質の明確な追加利益もないため、forwardを変えるscaleは本番へ追加しない。128更新・general限定1024subset・固定4promptに基づく選択であり普遍的な最適性を主張しない。
これは固定条件の短期比較に基づく選択であり、長期収束・全データ分布での最適性の証明ではない。

## 比較条件

- 同一の本番step63724重み・全942 named optimizer momentから毎条件をリセット。
- 4条件×128更新、batch4、学習64枚・評価16枚を固定。すべて現在のAPIでgeneralとパスを読み込み前に確認。
- trial内では画像hashでtrain/holdoutを分離。本番の過去学習で未使用とは限らない。4datasetを各16/4枚で均等化。
- 固定1024正方形crop、共通noise・uniform sigma・CFG dropout0.1、clip1、元のLR7.5e-7／adapter2e-7。
- DiT・TE・VAEは本番と同じFP32、DiT計算はBF16 autocast。多解像度1280/1536・全aspect bucket・本番augmentationは今回の比較範囲外。
- 生成は固定した非性的な4promptとseed、元の1472×896・40step・CFG3.5。保存済みモデルを実際にロードし、通常の単一prompt用512-token encodeで採用判定用24枚を生成した。実データ画像の目視はしていない。
- 学習用batch encoderは可変長・per-item出力であり、通常生成とpaddingが異なる。比較中のbatch条件プレビュー24枚は保持するが最終品質判定には流用しない。

## 実測

| 条件 | CNN eps | coarse scale | 評価loss 初期→128 | 現状128比・95%区間 | norm1.weight変更要素 | conv1.weight ΔRMS | 最大grad norm | peak allocated GiB |
|---|---|---|---|---|---|---|---|---|
| current | 継承1e-8 | 継承1 | 0.156031 → 0.133710 | +0.000% [+0.000, +0.000] | 0/4096 | 9.790e-09 | 13.28 | 24.10 |
| epsilon | 1e-10 | 継承1 | 0.156031 → 0.133309 | -0.300% [-0.482, -0.121] | 1867/4096 | 8.491e-07 | 13.1 | 24.10 |
| coarse | 継承1e-8 | 0.01 | 0.156044 → 0.133414 | -0.221% [-0.350, -0.082] | 1997/4096 | 8.767e-07 | 14.13 | 24.09 |
| combined | 1e-10 | 0.01 | 0.156044 → 0.133189 | -0.389% [-0.595, -0.219] | 4087/4096 | 1.949e-05 | 15.41 | 24.10 |

評価は同じ16画像×4sigmaの64fixture。区間は画像単位・datasetごとのpaired bootstrapで、4sigmaを独立画像として数えていない。
固定された1回の学習seedに条件付けた区間であり、学習seed・CUDA backwardのばらつきや母集団全体の品質保証を表さない。
生成品質は別の目視所見で判断し、lossや更新量を美的品質のスコアとして扱わない。

全条件でloss/grad/重み/optimizerの有限値、全942 momentをCPU stateに退避して新しいGPU optimizerへ戻した完全一致を確認。保存ファイルはCPUでも別途検証した。
GPU解放はallocated/reserved **0/0**。
時間はvalidation・計測処理を含むため、厳密な速度比較とは扱わない。CNN勾配の記録はglobal clip後。

CPU **190件**、frontend contract **87件**、型検査・隔離production buildはいずれも成功。
mainの実API/trainer/直接起動workerもCUDA未初期化でimportした。ブラウザー操作の受入を静的検証から推定していない。

## 生成品質と選定

条件名を伏せた4パネル24枚を先に確認し、所見を保存してから対応表を開いた。全条件で湖・ポットと果物・防寒着の成人女性・水彩の家と川という主題を確認した。新たな白黒一色化・ノイズ崩壊・主題の脱落は見られない。一方、eps/scale系では顔が正面から横向きになり、家は大きく寄って屋根が上端で切れる例がある。epsと現状の人物、4条件の家を原寸でも確認した。構図差を隠さず、同一出力や美的品質の向上とは扱わない。家のsoftな点描状の質感や顔のぼけは各条件にあり、この試験では解消していない。プロンプトは正面向きや建物全体の収まりを指定しておらず、寄りの差を明確な主題追従の失敗とは判定しないが、微細品質の同等性・長期品質の保証はできない。scaleや併用にepsのみを上回る明確な品質上の利点は確認できなかった。

事前基準は、評価lossの現状比上側95%区間が+1%未満、有限値とclip安定性、目視で新たな崩れやprompt追従悪化を認めないこと。
差が判別できない場合、更新消失を改善できる最小の変更を優先し、forwardを変えるscaleを更新量の大きさだけで選ばない。
EPSはactivationsの不均衡やBF16残差加算の丸め自体を解消しない。coarse scaleもCNN出力全体の増幅ではない。

## 実装境界・保守

対象はAnima/MOSSのpooled2×2 coarse DiT＋保持fine CNN (`rewiring_multiscale`) のFull。
普通のlocal/refiner CNNには同じ合流部がなく、同じ補正を一律には適用しない。
共有FineResNet/scalar validator/optimizer所有権処理を利用し、モデル固有のcondition・native identity・package保存は既存の個別portが受け持つ。
scaleはtopology metadataに保存し生成でも復元。nullは継承、旧checkpointの省略は1。epsはCNNだけのoptimizer groupに適用。
通常AdamW/AdamW8bit、swap/group0を明示境界とし、named moment欠落や無言のresetを拒否する。
MOSSは共有CPU検証のみで、今回のAnima GPU結果を公式MOSS重みの品質受入とはしない。
詳細は[実装仕様](../guides/CNN_SCALE_EPSILON_OPTIONS.md)・[計画](../decisions/CNN_SCALE_EPSILON_COMPARISON_PLAN.md)。

## 失敗・範囲修正の保持

最初の2回は検証用呼び出しの補助設定・batch形状の誤りで学習開始前に失敗し修正した。
その後のBF16 TE/VAE予備試験は動作したが、本番のFP32との不一致を確認して自分の検証子だけを止め、不採用とした。
正式な比較はFP32で共通入力を作り直した4条件のみ。すべて同じ本番停止枠内で実施し、旧ログ・画像・途中結果を保持する。
保存モデルの生成確認では、比較用保存処理のglobal adapter宣言metadata漏れを通常ローダーが拒否した。
元の4ファイルを保持し、補助宣言だけを追加したコピーについて全tensor payloadのSHA完全一致と実CPU reloadを確認した。
学習は繰り返していない。有効だった変更前2状態の8枚はhash・sampling・prompt・precision一致を確認して再利用し、残り16枚だけを生成した。
最初のCPU選定ではrating未確認の80枚をPIL処理した確認漏れがあった。モデルによる目視は0枚。
旧setは採用せず、現在のAPIでgeneralを確認して再選定。既存guideの制約をAGENTS/計画とfail-closed metadata guardにも集約した。

## 本番復旧

元step **63724** と正しい `Anima_Original_UNet6F16C6F_CNN256_step_063724_optimizer.pt` から、選定したオプションだけで再開した。実step **63726**、有限loss **0.15714607**、named optimizer **942 restored / 0 fresh** を確認。sampleと無関係な設定・元重みは維持し、比較で更新したprobe重みは採用していない。

通常の本番再開で総stepが3,801,424→3,800,989と再計算される警告を保存した。
count変化の原因は今回分離していない。変更した設定はCNN epsだけで、5groupの元LR
（base/CNN/attn/mod=7.5e-7、adapter=2e-7）と元concept-order seedの復元をログで確認した。
データfilterやplanner設定を差し替えておらず、将来の全データ順序の完全一致を追加で保証する証拠ではない。

機械可読receipt（非公開証跡）・[比較図](data/CNN_SCALE_EPSILON_COMPARISON_2026_10_25.png)。
設定・ソース・全履歴・生成PNG・保護/再開証跡はignored領域に保持。実画像・生成PNGはGitへ追加しない。
