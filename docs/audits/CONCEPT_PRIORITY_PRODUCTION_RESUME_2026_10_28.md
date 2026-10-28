# Concept機能の実データ監査とrun185再開

2026-10-28。ユーザー指定のデータ追加・機能有効化・sample shift変更を監査し、
実装 `ce6976d26` をmainへff-only統合した。run185をstep139399の元重み・
named optimizerから一度だけ再開し、step139452までの有限更新と新epochを確認した。
停止・backend再起動・元checkpointの書き換えは行っていない。

[計画](../plans/CONCEPT_PRIORITY_PRODUCTION_RESUME.md) /
[実装仕様](../guides/CONCEPT_HISTORY_PRIORITY.md) /
[先行GPU検証](CONCEPT_HISTORY_PRIORITY_GPU_2026_10_28.md) /
sanitized receipt（非公開証跡）

## 監査で補強した境界

従来は、データ追加とconcept設定変更が同時にあると、新epochを選ぶ前に設定hash差を拒否していた。
保存済みfingerprintから画像集合の変更が証明でき、`existing`、正常な非packed plan v1/v2、
保存・現在GAS1、同じMNT、pending勾配/runtime・ledger・online journal・cropなしの場合だけ、
古いcursor/permutationを破棄して新epochへ移る。step・named moments・concept履歴・seedは保持。
同じデータの途中変更、strictや複雑な継続所有は拒否する。元stateを編集して拒否を回避しない。

13の新規入場ケースを含むCPU101件成功。最終の計時ログ追加後も実トレーナー継続を含む重点37件成功。
両者は重複する検証であり合算件数ではない。候補とmainでpy_compile／実import、現在の実DB
fingerprint・元stateを使うCPU入場を確認し、CUDA未初期化だった。数値計算を変更する修正ではなく、
前回GPU検証に加えて今回の実本番更新を証拠とする。frontend sourceは変更せず、先行の静的証拠を維持。

## 保存した設定と実データ

| 項目 | 結果 |
| --- | --- |
| データ | 154,304 → 190,608件（+36,304）。元の全4dataset指定を維持し、実workerのfingerprintと一致。 |
| 新epoch | 古いepoch途中cursorを使用せず、データのepoch bookkeepingを1／batch0から開始。global stepは139399から継続。旧epochを完了扱いにしない。 |
| 露出優先 | `least_mean`。実計画282,891バッチ中268,517バッチの位置が変わり、適用を本番ログで確認。 |
| NL照合 | `match_natural_language: true`、`caption_auto_discover: true`、`caption_match_mode: word`。メタデータでは自然言語5,984件が所属conceptに一致。 |
| 対象concept | 6,671。旧露出履歴に存在しない候補2,520は、データ追加だけでなく新たなNL分類によるものも含み得る。 |
| sample shift | run185の `sample.anima_timestep_shift: 1.0`。APIのsample-configとparams、DBのYAML、保存YAMLが一致。on-demandの保存設定継承にも同じ値。 |
| 保持 | CNN eps1e-10／194 FP32、942 named optimizer復元・0 fresh、5000step保存、HF keep1、全data・その他のtrain/sample値を維持。 |

自動発見名にはダッシュと空白だけが異なるcanonical名があり、`script_aware` は仕様どおり
衝突を拒否した。人物を勝手に統合せず、このrunでは索引を使う `word` 照合を選んだ。
大文字／全角／underscore／空白の正規化は有効。追加別名の意味推論はせず、未一致・rareな
画像は通常データのまま。自然言語全件の人物名を特定したという意味ではない。

configured epochs=20は保持するが、データ追加とNL所属の変化により、元の倍率設定を適用した
epoch内のbatch数・算出total stepsは変わる。優先permutation自体が学習回数を追加したのではない。

旧conceptの累積値は保持し、画像単位の履歴は139399から開始したことを実ファイルで確認。
通常データのfront配置も保持するため、開始直後の通常バッチ自体をconcept優先で並べ替えない。
学習timestepの分布・shiftは変更しない。全体既定値3.0も変更しない。

## 処理負荷と実更新

メタデータのみのCPU監査はquery 7.904s、分類 13.226s。
実画像を開く検証は行わない。本番最初のoptimizer更新は起動から453.667s、
実lossは有限。各段階はinclusive host wallで重複し、合算しない。

| 本番phase | wall | calls |
| --- | --- | --- |
| dataset_metadata | 56.056s | 4 |
| caption_processing | 44.469s | 4 |
| concept_count_preview | 134.556s | 2 |
| concept_execution_plan | 38.068s | 1 |
| concept_exposure_priority | 11.295s | 1 |
| optimizer_restore | 2.920s | 1 |
| initial_encoder_prefill | 158.724s | 1 |

priority段階の実ログ時間は11.316sで、epoch計画ごとの処理。
今回のcold previewは起動時と保存seedを復元した後の2回であり、追加設定／データ変更による
cache missを含む。保存seedを先に解決して不要previewを避ける余地は残るが、実行中runを
再停止してこの別最適化を重ねない。

初期2更新後のstep139401→139452、51更新の実測は
3.314s/step（169.026s/51）。通常のprogress／
telemetry／バッファ処理を含むread-only wall測定で、学習を停止せず測った。
比較可能な停止前のEMA値は取得できなかった。データ・bucket順と測定方式が異なるため厳密な速度比ではない。
連続した有限更新と実効速度に新たな継続的stallを認めず、今回の運用は許容と判断する。

## 証拠と制約

YAML変更は指定conceptキーとsample shiftのみを許可差分として照合。元weights／optimizer／stateの
SHAを再開前に確認し、main owner変更の現在bytesを保持。start requestは一度だけ送信。
新workerが最新mainを読むため、稼働backendの再起動は行わなかった。新UI/defaults schema全体を
再公開したという主張ではない。一般的な画質・収束や全architectureのGPU比較にも外挿しない。

初期read-only driverのlog_prefix不足と保存RNG dictの扱いの誤りは修正して再検証し、元ログを保持。
WSによる速度観測は子workerの指標が取得できないため、自分のobserverだけを終了し、
本番進捗のwall測定に変更した。本番停止・再開の追加操作はしていない。
設定・ソース・ログ・画像・元checkpointを保持し、新規削除と実生成例のコミットは行わない。
