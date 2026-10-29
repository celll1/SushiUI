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
TaggerLoadModel/Requestは中央値を共用するが、通常generation/trainingの既定値とは統合しない。

仕様に残っていたtaggerの古いmodel_name/multipart threshold0.35を、実装の
JSON image_base64/0.45とload設定へ合わせた。request/response/schema/exampleを更新。
BatchSelectionのexcluded_idsがrequiredと記載された差異も修正した。
辞書page/page_sizeとmetrics_db max_pointsはge1とし、0/負数による不正queryや
reader内500に到達する前に422で拒否する。OpenAPIにもminimum/422を記載した。
Annotatedを使い、直接呼ぶ既存CPU検証にも通常のint defaultを維持する。

backend70件＋6 subtests成功。中央値/公開schema/文書schema、HTTP admission、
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
