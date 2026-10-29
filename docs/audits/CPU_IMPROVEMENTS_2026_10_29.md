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
