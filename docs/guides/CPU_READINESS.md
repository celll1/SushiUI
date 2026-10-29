# CPU readinessと公開metadataの確認

専用CLIはsourceのregistry/能力宣言/既定値/OpenAPIを検査する。modelを構築せず、
repo venvのfresh processでCUDA import guardを先に設定する。

## 実行

repo rootから実行する。POSIXではvenv/bin/pythonを使う。

    venv/Scripts/python.exe tools/cpu_readiness.py
    venv/Scripts/python.exe tools/cpu_readiness.py --out local/verification/readiness.json

通常は通信しない。公開metadataの観測を明示する場合だけoriginを指定する。

    venv/Scripts/python.exe tools/cpu_readiness.py --backend-origin http://127.0.0.1:8000 --out local/verification/readiness-live.json

GET /openapi.jsonと5つの/schema/*-defaultsだけを読む。認証情報をURLへ入れない。
path/query付きoriginを拒否し、redirectを追わない。各requestは5秒/8MiB上限で一回だけ。
認証・回線障害・不正metadata・非有限値・過大responseはunavailableへ残す。
sourceにあるkey名・一致判定・未知key件数だけを返し、値/未知remote key/response本文を出さない。
reportに配置rootやtokenを含めない。import時のlocal path出力も抑制する。

## 状態の意味

| 項目 | 証明すること | 証明しないこと |
|---|---|---|
| source.revision/dirty | このcheckoutの状態 | 稼働中Python/frontend/workerのrevision |
| local_checks_passed | registry宣言/表示名/metric projection等のcensus整合 | 全CPU suiteや実モデルの能力 |
| cpu_import_guard | このprocessの未初期化/runtime tripwire件数 | 過去の全processのVRAM履歴 |
| metadata observed | 指定originへのreadが成功 | 実装の公開・利用許可 |
| openapi_document_equal | 文書全体の厳密digest一致 | APIの意味的互換性や同じsourceの稼働 |
| identity header routes | /api/v1 prefixを正規化した任意headerの宣言 | 実際のmodel lease/解放の動作 |
| defaults matches_candidate | そのschemaの値がsourceと厳密一致 | 保存runの値・workerへの採用 |
| unavailable/not_checked | 失敗/未観測を区別 | 空schemaや正常応答への読み替え |

実装revision、frontend公開、worker採用は常にunverified、restartの要否はnot_determined。
CPU suite/frontend test、GPU、browser受入もこのツールだけでは実行しない。
exit0はlocal censusと未初期化の成功であり、merge/restart/GPUの承認ではない。
公開metadataの差はsourceに反映されていない候補を見分ける材料で、勝手に再起動しない。

## 保守

ModelTypeとARCH_REGISTRYをauthorityとし、能力表の宣言範囲を別に確認する。
表示名があるだけで学習/量子化能力を追加しない。MiniMax Music 3は生成専用のまま。
canonical tablesと5public schemaは集約・派生fieldのためkey数が異なることがある。
全defaultのAPI conformanceをこのcensus単独で承認せず、既存の契約回帰と併用する。

CPU回帰はtools/run_cpu_contracts.pyを使う。pytest収集前にguardを入れる。
新しいsuiteを追加する際はCPU操作のみであることをsource reviewし、GPU testを混ぜない。
publication_stateの未確認軸は、schema digest一致だけを根拠に自動で昇格させない。

[全体仕様](CPU_IMPROVEMENTS_IMPLEMENTATION.md)／
[監査](../audits/CPU_IMPROVEMENTS_2026_10_29.md)／
[公開後gate](../decisions/CPU_IMPROVEMENTS_EXTERNAL_GATES_2026_10_29.md)。
