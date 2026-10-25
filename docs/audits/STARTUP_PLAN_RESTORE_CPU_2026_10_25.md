# 概念計画の保存・復元: CPU受入 (2026-10-25)

run185を止めずに、派生件数previewと完全epoch計画のrun-local保存を実装した。
mainには未統合、GPU未実行。計画`49a390351`、実装`58351eda3`、復元allocation削減`70b6c330c`。
[実装仕様](../guides/STARTUP_PLAN_RESTORE.md)、[実装前計画](../decisions/STARTUP_PLAN_RESTORE_PLAN.md)、
[GPU項目](../decisions/STARTUP_PLAN_RESTORE_GPU_QUEUE.md)、sanitized receipt（非公開証跡）。

## 計測

合成24,000件、20epoch、batch=4、固定multiplier=4、各3反復。
元計算と初回保存の順序を交互にし、復元はその保存後に実施。
自分の他のCPU検証が終了した後、コミット済みsourceで測定した。run185自体は継続している。
explicitは明示tag_data、fallbackは実際にロードした1,715,773件のcategory表で
合成captionを分類する。dataset画像・モデル・CUDAは読まない。

| 入力 | 元計算(s) | 初回計算＋保存(s) | 保存後の復元(s) | 復元時の短縮 | 初回の追加コスト |
|---|---:|---:|---:|---:|---:|
| explicit | 2.3896 | 2.9240 | 1.2885 | 46.08% | +22.37% |
| fallback | 2.1551 | 3.1022 | 1.3548 | 37.13% | +43.95% |

| 入力 | 件数preview 元→復元(s) | epoch計画 元→復元(s) |
|---|---:|---:|
| explicit | 0.6938 → 0.1690 | 1.7013 → 1.1205 |
| fallback | 0.3852 → 0.1490 | 1.7243 → 1.2058 |

各列は独立中央値なので、内訳の和が合計中央値とは一致しない場合がある。
最大保存量は494,955bytes。
process RSSは約1.75〜1.84GiBで、
既存import・tag表等を含む観測時working set。cache追加分やピーク差ではない。
key/read/write/rebindの全反復計時はreceiptに保持。中間参照リストの二重構築を省いた。
小さいplanで逆転した初期計測、owner-root不足の無効な初期計測、並行CPU診断は履歴として保持し、上表へ混入させていない。

初回保存にはコストがあり、全起動が速くなるとはしない。
`seed=-1`のadmission前preview、新epoch、入力変更、対象外のgeometry/native経路は再計算する。
本番の数十秒previewへこの合成短縮率を乗じた値、GPU/VRAM削減、全再開時間は未検証。

## 同値性・保守性

CPU広域435件/22files、最終重点97件成功（重複するため加算しない）。
別プロセス・異なるPYTHONHASHSEEDからのhit、現dataset再結合、plan/state/group/label/replay、
caption/buffer key、global RNG、次のAdamW更新と状態を照合。
入力・tag分類・設定・seed/epoch・実行codeの変更、破損・truncation・oversize・I/O失敗・cancel、
実trainerのpreviewとbucketあり/なしepoch配線、strict/rebase/packing/Iris/MOSS/Ming契約を確認した。

件数は標準BucketManager/max/cropなしだけを保存。epochは準備済みgeometryを使う。
packed provenance、MOSSのnative journal、重複source・online bytes・未知objectは既存ownerへ委譲。
分類groupをOccurrenceItem生成前に戻し、壊れたentry後も元計算へ戻る。
checksum/版/schema/番号/件数・上限・atomic書込・derived-only LRUを共有ownerで扱う。
元checkpoint・942状態・cursor/RNGのadmissionは変更していない。

全backend変更のpy_compileとBaseTrainer/APIを含む実importが成功、CUDA初期化false。
prefill比較は計画memoを抑制し、receipt欠落もcollectorが拒否する。
19 handlers/414 defaults/24 groupsのcensusを再生成。API/default/OpenAPI/frontendの変更なし。
worktreeにnode_modulesがなく型検査はtsc未検出で終了1、そのログを保持。
追跡frontend差分ゼロを確認してmainの既存依存で同一sourceの型検査を実行し終了0。
build/browserはUI変更がないため再実施していない。

## 本番と残る受入

GETのみでrun185はstep 75460→75798、
有限loss 0.0541640669を確認。CNN epsilon=1e-10、元params/sample/YAML不変。
stop/start/restart POSTは0、owner frontend/.package_hashも保持。
main未統合なので稼働中workerへの適用や再開短縮は主張しない。

次の承認済みGPU枠でrecompute/cold-write/restoredを同一起点からまとめ、
whole restart・RAM/VRAM・入力/RNG・942/0・実更新を照合する。
prefill候補の物理検証と一つの停止枠に集約し、必要な修正検証を終えてから
元の全dataset/params/sample/YAML・CNN eps=1e-10で一度再開し実更新を確認する。
今回そのGPU操作・main merge・自動化は行っていない。
