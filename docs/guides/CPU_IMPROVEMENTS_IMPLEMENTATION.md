# CPU改善の実装仕様と保守境界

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
