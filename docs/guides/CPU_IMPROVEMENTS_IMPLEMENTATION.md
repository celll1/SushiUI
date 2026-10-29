# CPU改善の実装仕様と保守境界

2026-10-30 status: 17項目のCPU受入完了。稼働公開/GPU/browserは別gate。
[最終対応表](../audits/CPU_IMPROVEMENTS_ACCEPTANCE_2026_10_30.md)を参照。

段階別の[計画](../plans/CPU_IMPROVEMENTS_ROADMAP_2026_10_29.md)、
[証拠/制約](../audits/CPU_IMPROVEMENTS_2026_10_29.md)、
進捗JSON（非公開証跡）を併用する。
本書は現在の実装所有権を示す。CPU成功は稼働中serverへの公開を意味しない。

| 所有者 | 共通/個別と理由 | 維持する契約 |
|---|---|---|
| backend/api/training_metrics_reader.py | 全学習architecture共通。DBのscalar系列を扱いmodelを参照しない | sparse全点、dense極値、resume別anchor、値を平均しない。targetは厳密上限ではない。stream scanのCPUコスト増を監査に記録 |
| frontend/src/hooks/useTagDictionary.ts | 辞書固有。page/total/filterは辞書APIの契約 | debounce/abort/obsolete reply破棄。backendの省略defaultを継承。read-only UI |
| frontend/src/utils/tagLoadState.ts | tag utility/provider共通。indexとpromiseを一箇所が所有 | 一つのload、remount時snapshot、partial失敗の抑制/明示retry、購読解除。utilityのindexを複製しない |
| frontend/src/hooks/useSerialPolling.ts | monitorのstatus/LR/timestepで共通。HTTP readの所有権を統一 | request直列化、応答後の間隔、identity/abort/最新callback。runtime command POSTはこのhookの責務外 |
| ItemGridColumn/HubUploadStatus | 個別guard。共有tag loadや既に送ったRetry POSTをconsumerからcancelしない | consumerだけの失効、run切替/unmount後のstate/親callback抑止 |
| backend/api/param_defaults.py | API defaultの共通所有者 | tagger inference/batch/dataset/metricsは用途別dict。false/0/null/省略を混同しない |

現在の差分はmodel forward/backward・学習data order・optimizer・生成数値を変更しない。
既存のsample/debug/export等の独立した取得経路は、それぞれの契約を保ったまま残す。
新しい経路へhookを適用する際は、初回取得・停止時の一回取得・callback所有者・
endpoint側の取消可能性を確認する。POSTをreadと同じ感覚で自動再送しない。

frontend変更はmock lifecycle、type、isolated buildを個別に確認する。
認証済みbrowser/実IndexedDBは[外部受入queue](../decisions/CPU_IMPROVEMENTS_EXTERNAL_GATES_2026_10_29.md)に残す。

## Dataset query

`backend/core/datasets/queries.py`のexact tag照合を共通所有者とする。
cursorだけafter_id/limitを渡し、full count/offset/batchの全件性を保つ。
DB captionを毎回参照する方式で、未確定変更やrollbackをglobal cacheへ漏らさない。
SQL LIKEは予備選択であり、Unicode casefoldとcomma tokenの最終判定を代替しない。
query resultは早期停止/例外でもcloseする。初回SQLite sortとfull countの改善は別課題。

## Dataset preview

`backend/core/datasets/previews.py`が静止画と既存video/audio posterのpreviewを共通所有する。
encoder/format/fingerprintを個別実装せず、同じrenderを最大2件に制限する。
canonical parent＋leafによるkey lockは待機者込みの参照が0になれば削除する。
global lockを保持したままkey/slotを待たない。publishとindex変更はglobal lock内。
metadata indexは8root、初回/期限60秒後missでdiskと再照合する。
外部writerの即時quota保証ではない。明示pruneは毎回全走査する。
維持コストと並行decodeのRAM増、warm hitの微小な遅延増は監査を参照。

## CPU受入の入口

repo venvで`tools/run_cpu_contracts.py`を実行する。pytest collection前にCUDAの
import triggerをstubし、fresh process/終了時の未初期化を検査する。
掲載suiteを追加する際はmodel/GPU操作がないことをsource reviewする。
GPU testや実重み品質の証拠には使わない。

## Component discovery

`api/component_discovery_cache.py`はarchitecture非依存のmetadataだけを所有する。
model object/Session/residencyはcacheしない。Task共有はloop別、完成snapshotは4key/1秒、
返却はdeepcopy。caller取消で他callerのscanを止めず、失敗をcacheしない。
routesはengineからscan専用Sessionを開き、model/settings/revisionのcontextを保持する。
`CatalogSnapshot.revision`はHTTPへ出さない内部属性で、off-thread format前後も検査する。
candidate公開fieldの選択はcomponent_catalogの共有関数が一箇所で行う。

Refresh componentsはforce_rescan=true。通常呼出しはAPI defaultを継承する。
live component切替のadmissionにはcacheを使わず、独立scanと既存expected revision gateを使う。
header/identity/TE内容hashの既存storeは置換しない。hash cacheを追加した機能ではない。
base-model一覧もmonotonic clockで最大1秒保持し、Windows等でrootのtimestampが変わらない
追加／削除を次の期限後readで再走査する。forceは期限内でも再走査する。
base-model nested置換の再分類には明示forceが必要で、全filesystem変更の即時watchではない。
新規architectureのswitch adapter対応を増やした証拠ではない。

## Portable TE identity（G02）

既存[TE仕様](PORTABLE_TE_PROVENANCE.md)を再利用する。schema/hash/local索引は共通、
Qwen3形状・既知公式由来・必須TEの拒否はAnima個別。optional Gemmaのfallbackと混同しない。
一覧のmetadata snapshotと内容hash索引は別の寿命を持ち、同じcacheへ統合しない。
warm索引は属性照合のみでpayloadとJSON再書込を省略する。
型不正shard mapを共有validatorで拒否し、load前後のstable_artifactで変更を検出する。
未確認sourceは新checkpointへ転記しない。既存checkpointを改変しない。
GPU/実TEロード/公開後UIの確認は外部gateを維持する。

## Image transport（G03）

`imageGenerationTransport.ts`はattention選択と純粋なFormData append部品を共有する。
undefinedだけ省略するflagとnullも省略するcompile/flattenを区別する。
partitionのtruthy条件、reference file順とcomponent pathの空値省略を維持する。
default解決・file fetch・ControlNet storage・endpoint選択・取消はここに持ち込まない。
動画/音声/学習previewはpayloadとadmissionが異なり、無理に同じbuilderへ合わせない。
新規optionは意味が一致する部品へ追加し、各modeのgoldenと明示値の契約を更新する。
golden fixtureの基準commitはJSON内に記載し、期待値を無検証で再生成しない。

## Generation cancellation（G05）

新しい生成取消producerは`GenerationCancelled`またはそのsubclassを使用する。
共通error_contextのcode伝播を再利用し、warning bucketや文言からcodeを推測しない。
class継承以外のsampling変更を伴わない。HTTP statusは元契約を維持する。
frontendのgenerationErrorsはcodeが第一、旧版用は有限の完全一致文だけを維持する。
stall/ネットワーク障害をcancelで隠さず、任意error全体のJSON stringifyをしない。
img2txtのHTTPExceptionも、生成contextがあるときは既存detail/status/headerを保持して追加する。

## Queue model identity（G04）

| 所有者 | 共通/個別と理由 | 契約 |
|---|---|---|
| api/generation_identity.py | architecture非依存。process/revision/要求contextだけを扱う | 厳密schema、任意header、task別set/reset、mutating snapshot拒否 |
| generation_status.start_generation | 全通常生成の共通admission | generation lease取得後に照合し、失敗時はleaseを戻す |
| pipeline.load_model / component_switcher | model所有者の個別mutation | componentとrevision/healthを同じgate内で確定。noop/失敗を成功revisionにしない |
| generationIdentity.ts | frontendの純粋identity/複製・request options | mutable設定だけ複製、File/Blob借用。取消世代はPOST前の停止意図用 |
| QueueProvider / root Processor | queue登録/実行の共通所有者 | 設定/identity固定、理由付き拒否、shared fresh確認、panel間の取消/継承 |
| API helper13種 | 個別file/JSON transport | 最後の任意requestOptionsを共通POSTへ渡し、payload順を維持 |

Header defaultはGENERATION_TRANSPORT_DEFAULTSだけにあり、schema/generation-defaultsの
request_identityへ公開する。旧clientの省略は許可するが、新queueは保証のないbackendへ暗黙続行しない。
401/通信失敗で古いprofileしか得られなければ再queueを案内する。
training-preview/upscale/Iris downstreamへ通常model tokenを流さない。
これはcontent hashではなく、旧checkpointを書き換えるものでもない。

## Metric writer（T01）

database/training_metrics.pyはTrainingMetricsのCPU-only mergeを共有する。
callerはcatalog/run-owned routing、session/commit/close、WS通知を所有する。
BaseのNone→0 insert/timestamp更新とVAEのnullable/timestamp保持は明示policyにする。
既存epochと非Noneだけのscalar更新、extra key merge、resume別keyを維持する。
tagger/style等の別table writerは格納契約が異なるためここへ移していない。

256組の先読みは旧SQLiteのbind上限を超えない。RAMは履歴全体でなくbufferに比例する。
force/cleanupは古い非同期jobを待ってから最終同期writeを行う。通常cadenceは変えない。
保存失敗はnonfatalのままで、耐障害journalや自動retryはこのserviceの責務ではない。
旧goldenと合成SQL/時間/RAM、失敗注入の範囲は[監査](../audits/CPU_IMPROVEMENTS_2026_10_29.md)参照。

## Caption mutation（D04）

| 所有者 | 共通/個別と理由 | 契約 |
|---|---|---|
| CaptionWriteTransaction | dataset種類に依存しないDB/sidecar mutationの共通所有者 | snapshot/統計一回copy/no_autoflush、明示commit、未確定exitはrollback |
| update_caption | 単一編集の互換API | 同じmutation、item単位commit/refresh。保存後refresh失敗でsidecarを戻さない |
| _batch_edit_tags | reorder/replace共通。CPU処理の取消/確定件数を共有 | 選択最大32件、失敗は現在未commit分をfailed、前のcommitは維持 |
| transform/reorder/replace | 個別のタグ順/照合policy | legacy lower/underscore照合やcategory順を維持。自然文照合と混同しない |
| tagger/backfill | 個別。長いGPU推論/既存の専用schemaが異なる | taggerはitem単位、backfillは既存chunk。transaction内にGPU推論を抱えない |

batchのfailure単位変更はOpenAPIにも記載する。現在範囲は全sidecarを復旧し、成功を先に通知しない。
復旧失敗は例外で止める。通常取消は処理済みprefixだけcommitしてprocessedのまま表示する。
全jobの原子的commitやcrash journal、跨processのeditor排他は保証しない。
追加操作は同じshared mutationへ参加させ、独自の統計/sidecar更新を複製しない。

## Metrics read service（R01）

HTTP routeは中央default/validation/async transport、training_metrics_serviceは同期metadata構築、
training_metrics_readerは系列samplerをそれぞれ所有する。全architectureのscalar履歴で共通である。
owned workerへ渡すのはEngineとrun_id/max_pointsだけ。request Session/ORMを渡さない。
同期serviceの直接callerはSessionを所有し、worker入口は自分でSessionを開閉する。
run-owned routing/fallbackとepoch/marker構築はservice内にあり、各architectureへ複製しない。

取消はCPU readの即時打切りを保証しない。workerのfinallyが解放を完了させる。
samplerは変更しておらず、全履歴scanのCPU量やGILによる遅延は残る。
trainer/plan/optimizer抽出は大きなGPU所有権変更になるため、このCPU-only範囲では行わない。

## Display and identity policies（R02）

| 所有者 | 共有/個別と理由 |
|---|---|
| viewer/categoryPresentation.ts | dataset3画面の色定義/alias共通。role指定でfallback/hover差を維持し、Tailwind既存走査内に置く |
| utils/tag_identity.py | exact key/comma tokens、batch、candidateのCPU-only所有者。旧import名はalias。per-caption token loopはinlineのまま |
| utils/tagIdentity.ts | browser候補indexの同じ意味を所有し、tagSuggestionsの既存exportを維持 |
| concept_matching | 自然文のNFKC/script boundary/alias collision。exactや候補indexと意味が異なるので個別所有 |
| taggerCategories/TagSuggestions palette | 他用途の配色/表現を維持。dataset chipのroleへ強制統合しない |

Python stripとJS trimのUnicode集合は同一ではない。U+0085/U+FEFF差をgoldenで固定する。
互換性の変更が必要なときは新規policy/移行として判断し、単なるrefactorで暗黙に変えない。
色を追加/移動するときは型/buildに加えてCSS抽出対象と生成selectorも確認する。
未参照epoch helperは削除済み。server epoch_timelineとchartの実境界を正とする。

## Readiness evidence（V01）

tools/cpu_readiness.pyがCPU宣言と任意の公開metadata GETを所有する。
live tensor/Session/model objectを参照せず、backend/frontendのruntimeを変更しない。
checkout、公開API契約、実装の採用、CPU/GPU/browserを別軸にし、
hash一致から公開完了へ自動昇格させない。[操作・状態仕様](CPU_READINESS.md)を参照。
