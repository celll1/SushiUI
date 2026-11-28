# 概念バッチ計画の保存・再開

同一sourceの全scalar metadataと実GPU2更新で受入。初回保存の追加costとwarm復元を比較した。[2026-10-26 GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md)に数値判定・決定的対照・本番復旧を記録する。
計画は[実装前計画](../decisions/STARTUP_PLAN_RESTORE_PLAN.md)、測定結果は
[CPU監査](../audits/STARTUP_PLAN_RESTORE_CPU_2026_10_25.md)、物理受入は
[GPU検証項目](../decisions/STARTUP_PLAN_RESTORE_GPU_QUEUE.md)を参照する。

## 保存するもの

既存の再開はseed・cursor・RNGを復元するが、概念件数previewとepoch全体の
バッチ計画を再計算する。同じ入力から得られる派生結果だけを、runの
`output_dir/.startup_plan_cache/v1/`に自動保存する。新規API/YAML設定は追加しない。

| 結果 | 保存形式 | 復元後の処理 |
|---|---|---|
| 固定geometryの件数preview | epoch列に対応する整数件数 | 既存のstep数・LR計画処理へ返す |
| epoch全体計画（tail packingを含む） | 入力source番号、exposure記述、label/replay、分類groupとplan metadata。packed計画は、packing前バッチごとの件数・label・replayと、各memberのpacking前の位置 | 現在のitem/datasetへ再結合し、必要なlazy caption viewとpacking provenanceを作る |

concept refreshは保存した計画に適用する。refreshは前epochから引き継いだ不在期間に依存するため保存せず、起動ごとに現在のcarryで適用する。exposure priorityが有効な場合は、priorityの並べ替えの後に学習側が適用する。refresh専用の補充itemは入力キーに含まれ、計画のbatchには含まれない。

重み・optimizer・encoder出力・pixel・RNGやcheckpoint cursorは保存しない。
元のcheckpoint admission、plan digest比較、cursorによる残り区間の選択、
MNT/LR・RNG復元はそのまま通る。停止位置が変わっても、同じepochの完全計画は再利用できる。
現在のitemが参照するcaption・画像・buffer keyを、古いdataset objectで置き換えない。

## 再利用の判定

既存のpaths中心のdataset fingerprintはcaption変更を含まないため、別のキーを使う。
順序付きsource identity、geometry・reference/native batch signature、raw caption・tag_data・
NL補助caption、実効caption設定、concept設定、seed、epoch/batch sizeを検証する。
件数にはbucket候補・選択方式・除外bucket・epoch列なども含む。

tag_dataがない場合は、今回のraw captionから使うtagの**現在の実分類結果**も検証する。
これは`TagGroupManager`のRating/Quality優先と実category mapを反映する。
無関係な約172万tagの全表を毎回hashする必要はない。captionが変われば入力キーが変わる。
独自のclassifier、bucket selectorや動的objectは安全に共有できないので対象外にする。

Python・plan/caption RNG版と、現在実行している関連関数のcodeをキーに含める。plannerのmoduleは計画作成中に遅延importされるため、キー計算の前にimportする。こうしないと、同じ入力でも呼び出し順でキーが変わる。
ファイルだけが更新され、古いworkerが動いている場合も区別する。
対応する永続schema変更時はcache VERSIONも更新する。コード変更で保守的なmissが起きても再計算で継続する。

`seed=-1`では、admission前の一時seedによる最初のpreviewは毎回missし得る。
未検証sidecarから先にseedを採用しない。通常のadmission後、元seedへ戻ったpreviewと
同じepoch計画でhitを利用する。checkpointから再開する場合、最初のpreviewはLR scheduleを
作るための暫定値として使うだけなので、epoch 0だけを数えて全epochの件数として使う。
再開時の再計算が行われなかった場合は、学習開始前に全epochを数え直してLR scheduleを再設定する。この制約があるため、初期化全体を省略できるわけではない。
初回起動・設定変更・新epochの計画には計算と保存が必要になる。

## 共有と個別処理

| 適用箇所 | 所有 | 理由・境界 |
|---|---|---|
| Anima、SD1.5/SDXL、Z-Image、Flux2、Lens、Krea2、Qwen2.1、Ideogram4、MiniT2I、SenseNova/Chimera、Ming、Irisの既存concept経路 | 共有`concept_plan_cache.py`とBaseTrainerのbucketあり/なし両経路 | scalar metadataからの派生計画という契約が共通。各モデルの学習・tensor計算は変更しない。全公式モデルのGPU承認ではない |
| 件数preview | 標準BucketManager・cropなし・mode=maxだけ共有 | global RNGを消費するrandom geometry、動的crop、bucketなし、独自selectorは従来どおり計算 |
| epoch計画 | 準備済みの実geometryを共有キーに含める | geometry準備は省略しないため、そのRNG消費とcrop選択を維持する |
| replay / multiplier / tail packing | 共有 | exposure・分類group・packing provenanceを保存し、現在のlazy viewへ復元。packing開始位置はキーに含める |
| concept refresh | 保存した計画に毎回適用 | 前epochからのcarryに依存するため保存しない |
| MOSS | 既存native count/journal/curriculumへ個別委譲 | online注入とgeometry ownerの継続契約を共有memoで迂回しない。offlineも今回は保守的に対象外 |
| 重複source、既存OccurrenceItem、online画像bytes、非scalar参照 | 保存せず既存planner | 現在のsourceと単純な番号を一意・安全に結合できない |
| 動画/音声・YuE2、独立VAE/tagger/style trainer | 追加適用なし | 画像concept機能の非対応境界を広げない |

## I/O・計時・保守

gzip/JSONの版・key・payload checksum・構造・source番号・件数を検査する。
読み書きは512MiB payload上限、保存はtemp+atomic replace。最大8件/1GiBの
LRUで、専用directoryの`counts-<sha>.gz` / `epoch-<sha>.gz`だけを整理する。
モデル・設定・ログ・画像は対象外。derived cache自体もconcept名を含むのでprivateに扱う。
pickleや任意objectの復元は使わない。missing/破損/古い版/上限超過/書込不可は再計算へ戻る。
元計算の例外やcancelは隠さない。

startup logは`concept_plan_cache`のcounts/epoch hit/missと、key/read/write/rebindの
inclusive host秒を記録する。pathやcaptionは記録しない。
`tools/report_training_startup.py`はcacheイベントも集約する。GPU同期は追加しない。

prefill比較の`PrefillProfiles`はこのmemoを必ず抑制し、receiptの
`planning_cache_suppressed=true`をcollectorが要求する。decode/key高速化と計画復元の効果を混在させない。
以前のCPU receiptは当時のsourceの記録であり、新しいsourceの物理受入には転用しない。

合成CPU計測は、共有inventoryへ出力を登録してから実行する。

```powershell
venv/Scripts/python.exe tools/benchmark_concept_plan_cache.py --owner-root <MAIN> --output <FRESH_OUTPUT> --items 24000 --epochs 20 --repeats 3
```

初回保存には追加コストがあり、小さいplanでは復元が逆転する場合もある。
合成CPUの結果を本番再開全体・GPU速度・VRAM削減へ外挿しない。

## 実GPU受入と本番採用（2026-10-26）

同じ全scalar metadataのpixel前処理は再計算139.871秒、初回保存154.641秒、
復元111.488秒。warmは20.29%短縮、coldは10.56%遅く、両者のallocator peakは同程度。
検証済み派生cacheを自動利用する経路をmainへ統合し、元全データ・CNN eps=1e-10で
run185の実更新を確認した。本番cold起動の最初の更新は311.257秒だが、異なるcursorの
過去起動との因果的比較には使わない。数値判定の境界は[GPU受入・本番復旧記録](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md)を参照する。
