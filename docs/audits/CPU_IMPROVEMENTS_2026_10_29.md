# CPU改善の段階別監査 — 2026-10-29

## M0 — 計画・状態保護

main30d6ef456を基点に既存clean worktreeで専用branchを作成。
read-only APIでrun185の進行とuniform、sampling shift1.0、CNN eps1e-10を確認。
本番snapshotと失敗を含む作業履歴はignored local証跡に保持する。
GPU、モデル実load、実dataset画像、server lifecycle、本番DB変更は0。
本書は各実装commitで検証結果と未受入境界を追加する。

[ロードマップ](../plans/CPU_IMPROVEMENTS_ROADMAP_2026_10_29.md)と
機械可読進捗（非公開証跡）を併用する。

## M1/M01 — 疎な指標を保持する読取り

`training_metrics_reader`へ指標選択を分離した。全指標をlossの抽出stepに
合わせる方式をやめ、指標別に選択する。点数がtarget以下なら全点、超える場合は
step bucketの極値とresume sessionの先頭/末尾を残す。値を平均・補間しない。
`max_points`はtargetであり、多数の再開区間があればanchor分だけ超える。
メモリーは指標数×(target＋session数)とSQL fetch chunkで有界。
SQL射影は既存17列とextra JSON、step/session/timestampだけに限定する。
extraの非数値/NaN/InfはJSONへ流さず、未知の指標定義fallbackを維持する。
legacyとrun-owned DBのrouting、epoch/resume marker生成は変更しない。

CPU30件成功。dense lossと100step周期probe、未知extra、rollback sessionの重複step、
極値・0・False・tiny target・DB fallbackを確認した。最初の1失敗はrun-owned fixtureに
存在しないstep1を期待したテストの誤りで、実DBの先頭step2を期待して修正した。
changed backendのcompile、実routes import、OpenAPI parse成功、CUDA未初期化。
frontendのpayload型/series選択は互換で、frontend変更なし。

合成10万行の読取り計測（非公開証跡）は
warm3回medianで旧uniform SQL 0.0180秒、新stream 0.7175秒。
Python peakは約0.99/2.00MB。1000個の周期probeを旧方式は1個、新方式は全個保持した。
旧SQLは不完全な選択であり、同等品質での速度比較ではない。
全履歴を読むCPUコスト増加は明示した制約で、速度改善とは扱わない。
本番全体latency/非常に長い履歴の負荷を承認した証拠ではない。
Serving backendへの公開・再起動は未実施。

## M1/D01 — Tag Dictionaryを既存検索APIへ接続

常時空配列を表示するplaceholderと無動作のImport/Export/Addボタンを除き、
read-only表示、検索、category、totalとページ切替、Refresh、失敗時Retryを実装した。
APIの`TagDictionaryEntry/SearchResponse`型を再利用し、重複型を除いた。
pagination省略値はbackendに継承する。既存の4引数呼出しを維持し、
第5引数にAbortSignalを追加した。API surface/default/schema変更なし。

`useTagDictionary`が250ms debounceとrequest所有権を管理する。
検索/category変更でpage1へ戻し、削除などで最終pageを超えた場合も戻す。
cleanupでtimeout取消とabortを行い、abortを無視して到着する古いPromiseも破棄する。
loading・empty・通信失敗を分け、旧結果を新filterの結果として表示しない。

frontend契約101件、型検査0 diagnostics、分離Next build exit0。
逆順応答、page/category/total変化、空応答、失敗/Retry、unmount後の応答、
APIのsignal伝播とpagination省略/明示0維持をmockで確認した。
UI source reviewは型・状態・取消・error・operationを確認済み。
認証済みbrowserでの目視/操作は未実施。server/本番データ変更なし。

## M1/U02 — タグ候補の共有ロード状態

providerのglobal開始flagを廃止し、tag utility側のsingle-flight promiseと
snapshot/購読を利用する。実unmount後の再mountもロード中の進捗/完了を復元し、
解除した購読へ完了通知を送らない。全7リストが揃った場合だけisLoaded=true。
部分失敗は既に取得できた候補を利用しつつerrorを保持し、5秒のretry抑制と
明示retryLoadを用意する。同時retryも一つのpromiseに合流する。
UIの既存search/category/alias/indexを利用し、重複したindexは作らない。

従来は各search/category照合でtimestampsを再取得したが、同一SPAでロード済みの
categoryは更新しない実装だった。新方式は完了後のtimestamps取得も省略する。
リスト更新のための強制invalidatorを追加したものではない。

frontend104件、型0 diagnostics、分離build exit0。
実utilityにmock fetchを入れた並列load/search/categoryはtimestamps1＋7リストの
計8回だけで完了し、以降の検索/照合では追加fetch0を確認。
途中/完了後remount、部分失敗/拒否/明示retry、購読解除を確認した。
認証済みbrowserと実IndexedDBの受入は未実施。server/GPU操作なし。

## M1/U01 — 非同期取得の所有権と直列poll

共有`useSerialPolling`は応答完了後に次のtimeoutを予約し、遅いreadを重ねない。
run identity変更/disabled/unmountでabortとtimer取消を行う。
abortを無視したPromiseでも現在identityに一致する場合だけ最新callbackへ渡す。
callbackの変更だけではリクエストを再起動しない。
Training monitorのstatus/LR/timestepを共通hookへ移行し、open時statusとの
二重取得を除いた。停止済みrunも最初に一度取得し、activeだけ2/5秒の休止後に再取得する。
statusの親callbackも最新run設定を利用する。既存のsample/debug等のguardは保持した。
API helperへoptional AbortSignalを追加しただけで、endpoint/default変更はない。

ItemGrid候補検索はcleanup後の古い結果を捨てる。context object全体への依存を
検索関数/ロード状態に限定し、無関係renderで検索を繰り返さない。
blur timerもunmount時に回収する。Hub statusの手動Refresh/Retryもrun別requestを
所有し、別runやunmount後の結果を親へ通知しない。既に押したRetry POSTを
取り消した扱いにはせず、後続のread/表示だけを抑止する。

frontend109件、型0 diagnostics、分離build exit0。
fake timerと逆順Promiseで重複0・identity切替・最新callback・read失敗後の継続・
timer/blur回収・Hub run切替を確認。status3transportのsignal/URLを確認した。
認証済みbrowserでの操作は未実施。本番run/server/GPU操作なし。

## M1/A01 — dataset/batch/taggerのdefault・仕様整理

tagger単独/一括のthreshold・model versionなどをTAGGER_INFERENCE_DEFAULTSへ、
batchのoperation ID・除外list・merge/replace/backfill設定をDATASET_BATCH_DEFAULTSへ集めた。
辞書paginationとmetrics targetもparam_defaultsへ移した。値は従来と同じ。
Pydanticが除外listをrequest別に複製すること、明示false/0/{}/nullを保持することを確認した。
TaggerLoadModel/Requestは中央定義を共用するが、通常generation/trainingの既定値とは統合しない。

仕様に残っていたtaggerの古いmodel_name/multipart threshold0.35を、実装の
JSON image_base64/0.45とload設定へ合わせた。request/response/schema/exampleを更新。
BatchSelectionのexcluded_idsがrequiredと記載された差異も修正した。
辞書page/page_sizeとmetrics_db max_pointsはge1とし、0/負数による不正queryや
reader内500に到達する前に422で拒否する。OpenAPIにもminimum/422を記載した。
Annotatedを使い、直接呼ぶ既存CPU検証にも通常のint defaultを維持する。

backend70件＋6 subtests成功。中央定義/公開schema/文書schema、HTTP admission、
batch scope/sidecar rollback、metrics/epoch/params roundtripを確認した。
全変更backendのcompile・実import成功、CUDA未初期化、OpenAPI parse成功。
既存Starlette TestClientとhttpxの組合せはapp引数で失敗するため、依存更新せず
既存のAsyncClient/ASGITransport方式で通信契約を検証した。
frontendは直前109件・型/build成功から変更なし。実tagger/GPUは実行していない。

M1区切りのread-only確認ではrun185がstep 173229まで進行。params/sample全一致とlast_resumed_at不変、owner package hash不変を確認した。

## M2/D02 — タグ絞り込みのkeyset走査

初案のglobal revision cacheよりも、総件数を要求しないcursor取得を有界化する方法を採用した。
次pageはafter_id以降を読み、異なるitemのpage_size+1件が揃えば停止しcursorをcloseする。
総件数を求める場合/旧offset pageは全件照合を保つ。総件数付きcursorの切出しはbisectを利用。
永続index/schema変更、revision cache、未確定transactionのcache共有を加えないため、
caption更新・rollback後に古い結果を流用しない。

共通`exact_tag_item_ids`をbatch/offset/cursorが利用する。caption間でtagを合成しない。
ASCII LIKEは予備選択だけとし、非ASCIIを含むcaptionもPython casefoldへ渡す。
従来SQL lowerが落としたStraße/STRASSE、K/k、ﬀ/ffを修正した。
comma完全一致、underscore/percentのliteral、scope/search、重複captionを維持する。

CPU37件成功。Unicode、distinct page、全件数、変更とrollback、既存batch/revision/defaultを確認。
compileと実routes consumer import成功、CUDA未初期化。API signature/JSONは変更なし。
10万item/10万captionの合成比較（非公開証跡）はwarm3回median:

| cursor | 旧全ID走査 | 新keyset | Python peak（旧→新） |
|---|---:|---:|---:|
| 初回 | 184.86ms | 72.62ms | 9.37→0.48MB |
| 50000 | 211.63ms | 5.15ms | 9.37→0.49MB |
| 99950 | 210.61ms | 1.37ms | 9.37→0.09MB |

ID/total/cursor/has_more一致。実SELECTは旧新とも2回。
実SQLのEXPLAINでは途中pageはdataset_id/rowidとcaption item_idのindexを使用する。
初回はcaption_type indexとtemp ORDER BYが残り、Pythonの早期停止だけでは
SQLite内部の全処理を有界化しない。このため全pageで同じ速度改善とは主張しない。
native SQLite割当はtracemallocに含まれず、RAM全体や本番UIの計測でもない。
run185継続中の合成CPU比較であり、実datasetの読み直し/変更やGPU操作はしていない。

## M2/D03 — previewのsingle-flight/並行化とcache index

fingerprint・EXIF処理・LANCZOS・WebP82/method4・atomic replace・HTTP ETagを維持した。
同一出力だけをkey lockで直列化し、別出力はCPU render2件まで並行にする。
cache hitはkey lockを作らず、publish/prune/LRU metadataだけ短い共通lockで保護する。
keyは作成済みparentのcanonical path＋leaf名で固定し、終了時に参照を回収する。
初期案の並行回帰で同一出力の二重renderが出たため、leafの存在状態に依存する
resolveを除き、parent作成とidentityを固定した。最終は5round×8要求でrender各1回。

cache indexは最大8rootのLRU、所有するfile数/byteをpublish時に更新する。
cache全走査は初回と60秒経過後のmissに限定し、明示pruneは毎回再走査する。
cache hitはLRU順を更新する。自身のpublishは既存4096files/512MiB上限を維持し、
返すkeep fileが単独で上限を超える例外も旧契約どおり保つ。
別process/外部が増やしたfileは次の期限経過missまで即時には集計しない。
一つの画像をdecodeしていた旧方式より、PIL native RAMの同時使用は増える可能性がある。

合成preview計測（非公開証跡）は1024px入力→512px、
背景cache1000files、4並行要求×8画像、順序を交互にした3round。
batch medianは0.6922→0.3127秒（約54.8%短縮）。
warm100hitは0.0248→0.0343秒で、hit単体は約0.095ms/件の追加コスト。
全経路が速くなるとは主張しない。全batch、RGB/RGBA/palette＋EXIFのETagとWebP bytes一致。
実dataset/モデル生成/本番HTTP負荷・native RAM全体の測定ではない。

最終の専用CPU入口は10file、105件＋6 subtests成功、CUDA未初期化をassertした。
same-keyと別key最大2並行、scan回数、LRU/容量/外部file再集計、render/replace失敗後の
tmp/lock回収とretry、preview APIの200/304/422、query/default/metrics回帰を確認。
backend compileと実routes importもCUDA未初期化で成功。frontendコード変更なし。

### 検証入口の不備と是正

途中のpreviewテストは収集順によりroutesをstub前にimportした。
`d03-tests-final`の6つの未初期化assertが実際のCUDA初期化を検出した。
同じ順序の先行2回にも事前guardがなく、CPU未初期化の証拠として扱わない。
該当subprocessは終了済み。モデル/tensorのGPU検証を実行したものではないが、
一時的なcontext/VRAM使用が起きた点は運用条件からの逸脱で、peak VRAMは未記録。
read-onlyでrun185のstep173703、params/sample/再開identity不変を確認した。

V01の専用入口`tools/run_cpu_contracts.py`を前倒しで追加し、pytest収集前に
AGENTS所定のCUDA import stubを設定する。fresh processと終了時の実未初期化を検査する。
以後このGoalのまとまったbackend検証はこの入口を用い、manifestを追加していく。
任意のGPU testまでCPUに変換する道具ではなく、掲載した契約suiteのimport guardである。
途中失敗のログ/traceはignored local証跡に保持する。

## M2/G01 — component discoveryの共有と安全な再走査

`DiscoveryCache`は1秒・4keyのmetadata snapshotを複製して返す。
同一loop/keyのscanを一つに集約し、reader取消はshieldで共有jobへ伝播させない。
force refreshは完成済みcacheを無効化し、古い通常scanの完了が新しいcacheを上書きしない。
同時のforced reader同士は合流する。失敗はcacheしない。
pending keyは実行中だけ保持し、完了後のmetadataはLRUで4keyまでに戻す。

keyはDB engine、設定root、root stat、loaded model/component revision・health・source。
scanは要求元Sessionを使わず、同じengineに自分のSessionを開き、成功/失敗ともcloseする。
これにより取消や接続断で要求元Sessionが先に閉じてもscanの所有権を保つ。
既存のbase-model cacheもengine/root signatureで区別し、check/storeを短いlockで保護する。
通常のwarm base-model cacheを毎回forceする追加負荷は避ける。

GET components/candidatesへ`force_rescan`（中央default false）を追加。
UIのRefresh componentsは明示true、通常取得は省略してbackendを継承する。
root直下の追加/削除・root設定変更はsignatureで反映する。
TE/VAE等のnested変更は1秒のsnapshot期限またはforceで再照合する。
base-model一覧の既存cacheはnestedの同一path置換を自動検出するものではなく、
この場合の完全な再分類は明示forceが必要である。
**切替は共有snapshotを使わず、前後とも独立して再走査する。**

live residency/生成override/operationはcacheしない。表示時に再取得し、重いサイズ算出を
event loop外へ移した。scan時revisionをdictの非公開属性で保持し、format前後も検査する。
途中にmodel/componentが変われば409で返し、古い候補を新しいprofileの応答として出さない。
candidate一覧だけの取得は、全slotのlive情報/サイズを再計算しない。
未知サイズのcandidateも同じpathを二度stat/walkしない。
既存のadapter受入・expected revision・unload/復元の規約は変更しない。

CPU149件＋6 subtests成功。既存component切替29件を含む。
copied payload、TTL/強制refresh、逆順完了、取消、Session寿命、失敗/再試行、root/DB切替、
scan/format中のrevision変更、runtime residency、private field除去を確認した。
compileと実routes import成功。CUDA未初期化、runtime tripwire呼出0。
CPU入口はCUDA availabilityをfalseにし、synchronize/cache release/set_deviceも拒否する。
最初のtripwire実装は同一関数を複数のTorch entryに割り当ててDynamo登録と衝突したため、
entry別の関数へ分離した。source/依存設定を緩めず、失敗履歴を保持した。

frontend111件、型0 diagnostics、分離build exit0。
省略/false/trueのtransport、forced refreshと旧応答の逆順を確認した。
UI source reviewはbuttonの操作先、disabled/loading、error、取消後破棄、型を確認した。
認証済みbrowser/実weight分類/切替のGPU受入は未実施。

1000個の合成file tree計測（非公開証跡）は、実listing/
catalog builderに合成分類器を組み合わせ、同じ最終builderのsnapshot有無を比較した。
base-model cacheはwarm。6要求の3round medianは以下のとおり。

| 要求 | 毎回scanする参照 | snapshot共有 |
|---|---:|---:|
| 順次6回 | 0.881秒 | 0.216秒 |
| 同時6回 | 0.898秒 | 0.213秒 |

全roundでdirectory listing18→3、合成header読取4500→750、metadata JSON digest一致。
同時6応答を保持したPython tracemalloc peakは約8.65→5.67MB。
native SQLite/OS/PyTorch割当や本番HTTP全体/公式重み分類の速度ではない。
metadata snapshotとHTTPのlive formatは異なる責務であり、全moduleをcacheしたものではない。

M2区切りのread-only確認はrun185 step174471、元params/sampleと再開identity不変。

## M3/G02 — portable TEの再利用と統合監査

既存ブランチ`codex/portable-te-provenance`の`dade1948454`をこの作業ブランチに統合した。
重複したresolverを追加せず、完全hash/Windows ChangeTime/relocatable directory manifest/
既存HF cache・configured modelsからの借用を再利用する。
文書の競合はconcept exposureとportable TEの両方の受入範囲を保持して解決した。
mainへの反映と本番backendへの公開は未実施。

共通のcomponent_identityがschema/索引/hash/失効を所有し、AnimaのQwen構造・必須TEの
拒否条件はte_sourceが所有する。任意captionerのGemma fallbackは別policyのまま維持する。
全19architectureやVAEへ自動拡張したものではない。

追加監査では、型不正shard map/metadataの明示拒否、読めないrootからの継続、
ロード中の変更検出、warm索引の無駄なatomic rewriteの省略を実装した。
checkpointが宣言した任意のrepo名を新しいcheckpointへ無検証で転記せず、既知の公開digestのみ
公式locatorを付与する。ローカルpath/tokenはcheckpoint参照に含めない。

CPU236件＋6 subtests、compile16file/実import10module、CUDAfalse/runtime tripwire0。
frontend112件には実ModelSelectorのmock操作（モデル別選択、非Animaへの非流出、
明示clear、load失敗時の選択保持とerror表示）を含む。型検査0、分離build exit0。
認証済みbrowser/本番loadは未実施。

合成約8MBファイルの照合（非公開証跡）では、同じ内容参照を保持し、
warm250回のpayload再読取は旧新とも0、索引書込は250→0。
50照合×5round中央値は102.30→40.80ms。cold初回は約18.0/11.7msだが単発であり、
本番TEのcoldhashやmodel-load全体の高速化としては扱わない。実TEを再hash/loadしていない。
前日の77件と実Qwen hash計測は元監査の歴史として維持する。

read-only確認はrun185 step174949で進行、元params/sample・再開identity不変。

## M3/G03 — 画像transportの純粋な共有部分

txt2img/img2img/inpaint/outpaintのattention選択、Anima/固定KVの明示flag、partition、
compile選択、in-loop flatten選択、順序付きreference filesとcomponent overrideを
`imageGenerationTransport.ts`へ集約した。型だけapi.tsを参照し、runtimeの循環importを作らない。
MOSS optionsは既存のvalidatorを維持する。各routeの画像/latent/mask/placement、
ControlNet画像復元、既存default fallback、post/error/cancelはcallerの責務として残す。
新しいdefault literalや独自のdefault表を作っていない。

変更前commit`b5ee1d3c1`から、4transport×8条件のordered FormData goldenを先に記録した。
省略、false/0/null、空文字/空配列、JSON、Blob/URL file、複数reference順、latent入力、
ControlNet一時画像復元を含む。全fieldの順/値とfile名/type/bytesのSHAが32条件で一致し、
caller paramsも非破壊。legacyのnull文字列化や既存fallbackの癖を新しい受入仕様と誤認せず、
今回それらを変えない互換性検査として固定する。
フロント113件、型0 diagnostics、分離build exit0。backend変更と実生成はない。
これは重複解消であり、画像生成速度の改善として計上しない。

## M3/G05 — 機械codeで生成取消を判定

`GenerationCancelled(RuntimeError)`へ`generation_cancelled`を定義した。
共有denoise callback、既存の直接raise14箇所、Iris/Mingの専用取消classから同じcodeを返す。
RuntimeErrorとの互換性、元のmessage、sampling計算とunwind経路は保持する。
YuE2等の共有cancel callback利用者にも適用し、vendored codeは改変しない。
既存error_contextが例外codeをHTTPへ転送する機構を再利用する。HTTP statusは変更しない。

queueの画像/動画分岐は共通generationErrorsを利用する。
backendの明示codeを優先し、transport stallを取消と誤認しない。
旧backendに対しては既知の取消文の先頭行だけを許可し、Axiosの汎用HTTP codeがある場合も
この互換性を維持する。任意のfilename/detail内のcancel文字やJSON全体を検索しない。
循環error payloadで判定自体が例外になる問題も避ける。

追加した既存拒否codeの広域gateは、img2txtのHTTPException経路のcontext欠落で一度失敗した。
gateを緩和せず、code/警告があればdetail/status/headerを維持して返すように修正した。
code/警告がなければ従来のHTTPExceptionをそのまま返す。
合成PNGとGPU slot mockで実routeの409/Retry-After/警告とgeneration gate解放を確認した。
実dataset画像/実modelは使用していない。

最終CPU256件＋6 subtests、compileと実import成功、CUDAfalse/runtime tripwire0。
frontend114件、型検査0、分離build exit0。
取消codeの実HTTP、既存LoRA拒否code、無関係error、旧server traceback、誤検出を検証した。
稼働backendへは未公開。GPU上での中断・allocator解放は今回の実証範囲に含めない。

節目のread-only確認: run185 step175227、元設定/sample/再開identity不変。

## M3/G04 — queueのmodel/component同一性と生成開始gate

queue登録時にarchitecture/source・model/component revision・backend起動identityを固定する。
nested params/loop設定/参照のmutable containerを複製し、immutableなFile/Blob本体は借用する。
TE/VAE overrideは元paramsの値を保持する。model/TE/VAE内容を再hash/loadしない。
未対応backendや切替中snapshotは理由付きのfailed行へ残し、event handlerへ例外を漏らさない。

dispatch前の確認はStartupContextの既存single-flight fetchへ合流する。fresh=falseを拒否し、
cached profileだけでPOSTを開始しない。確認中の取消/削除、入力file取得中の取消もPOST前に照合。
loop/chainのitem更新は固定identityを変更せず、異なるmodelへ自動retargetしない。
同じpathのreloadは別revision、同じcounterのbackend再起動は別boot identityとして扱う。

通常13routeはX-SushiUI-Expected-Model（URI-encoded JSON、任意header）を共有する。
payload/PNG metadataへ混ぜず、13のAPI helperと14のqueue call siteへ明示request optionsを渡す。
省略defaultは中央定義null、既存clientは従来どおり省略可能。
training previewは固定run、upscale/専用Iris downstreamは既存の資源契約を維持する。

共通start_generationが既存generation leaseを取得した後に比較し、不一致は409/code付きで拒否。
拒否ではbucket/idを作らずleaseを戻し、比較後は既存gateがload/component switchを止める。
Header dependencyはContextVarをHTTP task別にset/resetする。load時のrevision/health確定も
mutation gate内へ移し、新componentと旧counterの混在を防ぐ。未変更load/失敗の規約は維持する。
GET/currentのenrichment途中に状態が変われば利用可能なidentityを返さない。

CPU279件＋6 subtests、compile8file/実import6module、CUDAfalse/runtime tripwire0。
thread barrier、並行HTTP、Unicode、bad header、旧client、metadata公開、拒否後解放を確認した。
frontend120件、型0、分離build exit0。最終build copyと現source6fileのbytesも一致した。
実provider/dispatcherの登録拒否・nested保持・model/component/restart差・fresh失敗・取消/削除・
成功options、13transportのheader-only配線、以前の32payload goldenを検査した。
新しいruntime回帰で見つかった改行escape混入を修正し、失敗履歴を保持した。

追加負荷は通常queue itemごとのshared current-model HTTP readと小さなidentity比較である。
GPU生成速度の改善として計上しない。既存single backend processのlifecycleが対象であり、
filesystemの同path書換、counterを通さない外部tensor改変、distributed multi-workerまで
保証するtokenではない。request単位overrideは従来のparams/admissionへ従う。
sanitized証跡（非公開証跡）。

M3区切りread-only確認: run185 step175983、元params/sample・再開identity不変。

## M4/T01 — metrics保存と同期flush順序（2026-10-30）

共通mergeはrun/resume/stepを256keyずつ先読みし、既存行とbuffer内の新規重複を同じmapで扱う。
17scalar/extraの旧writer golden、legacy/run-owned両store、Base/VAEの個別policyを比較した。
Noneは既存値を維持、新規Baseのloss/recon/LRは0、VAEはnullableのまま。
既存epochとVAE timestampは維持し、Base timestampだけ更新する。
extraは新しいdictで合流する。routing/session/commit/WSはcallerが所有する。

旧writerのforce flush順序逆転を合成thread制御で再現した（new→old）。
候補は古いfuture完了後に同期保存し、cleanupもexecutorをdrainしてから最終bufferを保存する。
通常の非同期cadenceは変更しない。DB失敗は従来同様nonfatalで、commit失敗をWS成功通知しない。
buffer再試行/永続journalを追加した変更ではない。

1万行の合成in-memory SQLite履歴、同入力・交互5反復の中央値。quiet時間とtracemallocは別測定。
scalar行は全条件で一致。routing/WSは計時からstubし、学習step全体の速度とは扱わない。

| buffer/操作 | SELECT旧→新 | 時間旧→新 ms | Python peak旧→新 bytes |
|---|---:|---:|---:|
| 10/existing | 10→1 | 3.0382→0.7358 | 28014→47272 |
| 10/insert | 10→1 | 3.0851→0.9792 | 29034→61753 |
| 1000/existing | 1000→4 | 285.1653→27.2999 | 53230→3097656 |
| 1000/insert | 1000→4 | 306.5284→41.7880 | 53378→4109983 |

buffer内のORM行を保持するため、1000行burstは一時RAMが約3～4MBへ増える。
全履歴をloadする方式ではない。SQLite query planはrun/resume/step index使用を確認した。
CPU389件＋6 subtests/21files、compile5file/実import4moduleでCUDAfalse/runtime0。
frontendは変更なしでM3の120contracts/型0/build0とsource一致を再確認し、同じ証拠を再利用した。
sanitized証跡（非公開証跡）。
read-only確認はrun185 step177000、元params/sample/再開identity不変。
稼働workerには未反映であり、停止/再起動は行わない。M4全体は未完了。

## M4/D04 — captionの有界保存と確定progress（2026-10-30）

reorder/replaceのCPU batchは最大32選択itemを一つのcommit範囲にする。
shared CaptionWriteTransactionが統計のdeepcopyをdataset/transactionごと一回にし、
no_autoflushで各item query前の大きいJSON再書込みを避ける。
caption選択、tag_data/分類、unknown JSON、total_tags、更新ごとのrevision増分を維持する。
single-item APIは同じmutationとitem単位commitを使い、GPU taggerもitem単位を維持する。
backfillは既存の独立chunk経路を残した。

失敗単位は旧item単位から、現在の未commit範囲へ明示的に変わる。
DBとその範囲の全sidecarを戻し、staged更新をfailedへ数え直して次itemから続行する。
以前のcommit範囲と、変更していないskipは維持する。自動retryはしない。
復旧自体の失敗は全snapshotを試してから例外とし、完了を返さない。
途中cancelは処理済みprefixだけcommitし、chunk間yieldで取消要求も受け付ける。
task cancellation/例外によるcontext exitは未確定分をrollbackする。
commit済みの後続refreshが失敗しても、保存済みsidecarを旧内容へ戻さない。

progress currentは確定outcomeだけ。cancel最後もprocessed/totalのままで、
frontendのreorder/replaceが結果を無条件100%へ上書きしない。
既存WSはglobal broadcastであり、job別routingを追加した変更ではない。

合成file-backed SQLite、65item、無関係な統計1000項目、実atomic sidecar writeを
同入力で5回交互測定。旧commit/copy65→新3、SELECT456→329、
中央値691.767→293.956ms（57.51%短縮）。
tracemallocはquiet計時と別に測り、peak1529164→1713449bytes。
旧新の全scalar/統計/sidecarは一致し、混在TXT/nested JSON/自然文captionの旧goldenも一致。
実画像は存在させず、decodeも行わない。sidecar内容の保持分だけRAMは増えるため、
32item boundを任意サイズfileに対する一定RAM上限とは扱わない。

CPU409件＋6 subtests/23files、compile5/実import3でCUDAfalse/runtime0。
frontend121件、型0/build0、分離copyと変更source3fileが一致。
最初のfocused runは28pass/4errorでYAML説明indentの不備を検出し、修正後全gateを通過した。
失敗履歴はignored証跡へ保持した。sanitized証跡（非公開証跡）。
run185 read-only step177287、元params/sample/再開identity不変。
main/稼働serviceへの公開は未実施。crash時のfile/DB二相commitや別process editorの
排他を新たに保証する機能ではない。

## M4/R01 — metrics metadata serviceの責務とSession所有（2026-10-30）

大きいasync routeから同期のrouting/系列/epoch/resume/extra定義構築を抽出した。
async互換入口と中央defaultは維持し、共通threadpoolへEngine/scalarだけを渡す。
request Session/ORM objectをworkerへ貸さず、catalogとrun-owned Sessionはworkerが開閉する。
成功/例外はfinallyで閉じ、取消後もworkerが使うSessionをHTTP側から閉じない。
legacy/run-owned/欠損fallback/空detail/空historyの旧全payload goldenが一致した。
404/500、未知extra family、複数resume同step、epoch context、timestampも旧契約を保持する。

既存testのthread専用in-memory fixture一箇所を共有可能な合成file DBへ変更した。
workerを迂回するtest分岐はなく、request Session queryをtripwireにして別threadの
Session生成/使用/close、並行read別所有、取消・エラー時解放を確認する。
旧fixture必須total_steps不足の失敗を修正し、製品schemaは緩和していない。
最初のローカル編集guardは同file内の別tagger fixtureを検出して停止し、
対象のmetrics fixtureだけへ限定して続けた。失敗履歴を保持した。

10万行＋6既存行の合成SQLite、旧新3回交互、同じsampler/outputを使用。
全response digestは一致。読取り完了中央値は1.1691→0.9882秒、
5ms tickerで観測した最大loop gapの中央値は1.1691→0.3127秒、
処理中のloop tickは1→104だった。HTTP JSON serializationは計測外である。
この実測をCPU総量削減や本番API全体の速度保証とは扱わない。
GIL/SQL/JSONのCPU負荷と残る約0.31秒のgap、multi-clientの負荷は残る。

trainer/VAE/plan/cache/concept/optimizerの6 source SHAはR01前と不変。
既存CPUのplan digest・RNG・cursor・次更新とnamed-state復元回帰をrunnerへ追加し、
別processのplan-cache testにもcollection前と同じCUDA guardを入れた。
CPU470件＋6 subtests/27files、compile6/実import3でCUDAfalse/runtime0。
frontendはD04後に差分がなく、121contracts/型0/build0の証拠を再利用する。
sanitized証跡（非公開証跡）。
run185 read-only step177552、元params/sample/再開identity不変。
大きい数値loopの所有権変更やGPU受入、main公開は行っていない。

## M4/R02 — 表示roleとtag identityの所有者（2026-10-30）

datasetのgrid/detail/summaryは色とcategory aliasを共有し、roleを明示する。
旧14入力×3roleのgoldenが一致し、grid Unknown緑、detail/summary Unknown橙、
summaryのhoverなしを維持する。最初の旧関数比較で、同一という既存コメントと
初期仮定がUnknownで異なることを確認し、計画を実装に合わせて訂正した。
prototype名constructor/__proto__はObject由来の値でなく、roleごとの文字列fallbackを返す。
tagger/suggestionの別paletteは意味と配色が異なるためこのdataset roleへ混ぜない。

型/buildだけではCSS抽出を保証しない。既存Tailwind globはutilsを含まないため、
色定義をcomponentの既存走査範囲内に置いた。最終分離buildは27selectorの存在と
変更source/fixture10fileのbytes一致まで確認した。最初のcheckerは分離projectの
frontend階層を省略して空directoryを見ていたため、実CSS存在をassertして修正した。

CPU-only tag_identityはexact key/comma tokens、旧batch key、candidate-index keyを所有する。
旧training/batch/migrationのimport名とfrontendのnormalizeTagForMatchingはaliasで維持する。
exactはstrip/casefold、batchはlower/underscore/末尾trim、suggestionは先頭trim後に
escape/underscore除去を行う。__Hero__の末尾空白等も旧結果のまま。
自然文のNFKC/空白collapse/script boundary/曖昧alias拒否は既存concept_matchingに残す。

18入力を各runtimeの旧関数から捕捉した。Python stripとJS trimはU+0085/U+FEFFの扱いが
異なり、その差も旧goldenへ明示した。一律の新正規化やcacheの意味変更は行わない。
exact comma-tokenのhot loopは旧inline処理をshared ownerへそのまま移し、
各tagに追加のPython関数呼出しを加えない。8token×10万captionの純粋micro-referenceで
旧0.1162秒、追加dispatch案0.1262秒、採用inline0.1196秒（各5回、非交互）だった。
本番queryや学習速度の改善率には計上しない。

全repo参照を確認し、未使用のcomputeEpochBoundariesFromPointsだけを削除した。
CLI entrypointと互換alias、使用中のepoch_timeline/実chart境界は維持した。
CPU511件＋6 subtests/30files、compile7/実import6でCUDAfalse/runtime0。
Unicode/underscore/空白/escape、自然文alias衝突、旧plan digest/RNG、cursor/named stateも成功。
frontend123件、型0/分離build0/CSS27。最初の契約testは新依存のmodule配線不足を検出し、
実moduleを配線したうえでassertionを変えずに通過、最終配置でも再検証した。
sanitized証跡（非公開証跡）。
M4区切りrun185 read-only step178055、元params/sample/再開identity不変。
17候補中16がCPU受入済み。V01の最終可視化/能力census/公開後gate整理は残る。

## M5/V01 — 最終受入（2026-10-30）

17項目を実commit/受入条件/通過したtest領域/公開後gateへ対応付けた。
[最終対応表](CPU_IMPROVEMENTS_ACCEPTANCE_2026_10_30.md)と
機械可読証跡（非公開証跡）を現時点の受入とする。
過去のCPU件数・計測receiptは歴史として残し、最新結果で上書きしない。

readiness CLIと能力coverageを追加。初回542pass/2failで生成専用Music3の表示名漏れを
検出し、共有catalogを補完した。表示名は学習/量子化能力を付与しない。
不正metadata、deep JSON、通信/サイズ上限、source-only key診断、prefix正規化、
schema一致を実装公開へ誤昇格させない回帰を含め、最終548＋6 subtests成功。
JUnitは548 case要素と554集計を別に検証した。local audit scriptの最初の同一視は修正し、
製品testの期待値は緩和していない。

全変更Python61 compile/42module実import CUDAfalse/runtime0。frontend123/型/build0、
現source298fileが最終分離copyと一致し、CSS27selectorを確認した。
稼働APIのmetadata差はGETだけで観測。global defaultsと保存runの設定を区別した。
D03のimport incidentは残し、counterをscheduled_gpu_validation_jobsへ明確化した。
main/稼働workerの公開・GPU/browserは未実施。全gateの具体手順と合否を記録した。
