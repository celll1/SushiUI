# CPU改善 — 外部受入queue

このGoalの実装ではrun185を止めず、GPU検証・本番公開を行わない。
CPU証拠と実機証拠を混同せず、候補の実装後に必要な最小ケースを追記する。

| 対象 | 後日の受入 | 現在 |
|---|---|---|
| UI全体 | 認証済みbrowserで検索/切替/取消/表示保持 | 待ち。型/buildだけでは代替しない |
| portable TE | 実重みloadと生成、元TEの選択・hash一致 | 既存CPU実装を最新mainへ整合監査予定 |
| trainer大変更 | 同じcheckpoint・named moments・RNG/cursorから最小派生run、全設定本番復旧 | 数値/loop所有権の大変更はCPUのみで完了扱いしない |
| 公開 | 最新main整合、owner変更保持、承認された統合・再起動枠 | 本Goal中のmain統合/restartは未承認 |

追加の数値最適化が必要になれば計画を更新してまとめる。
新たな停止・再開・実dataset閲覧・重みdownloadを勝手に追加しない。

## G01の公開後受入

認証済みbrowserでComponentsを開き、通常取得・Refresh components・途中のmodel変更・
候補削除時の409/404と再取得を確認する。稼働backendへまだ反映していない。
切替GPU枠は既存adapterの安全規約を維持し、実TE/VAEのresident表示と切替前後の
source/revisionを確認する。CPU metadataの速度を実weight load速度として扱わない。

## G02の実機・公開後受入

認証済みGenerateでAnimaを選び、記録TEの自動解決、未配置時の明示選択、モデル別の選択保持、
意図的な互換置換と他architectureへの非流出を確認する。
将来の停止枠で実TEのfile/directory移動、同一hash借用、Full/LoRA保存・resumeを確認する。
run185をこのGoalで停止したり既存checkpointを書き換えたりしない。
元portable branchのCPU/実hash証拠をGPU生成品質の承認として扱わない。

## G05の公開後受入

将来の一括GPU枠で画像/動画/音声の代表1経路ずつを途中cancelし、generation_cancelled、
queue再始動、既存解放規約を確認する。通信断は別のstall表示になることを確認する。
このGoalではrun185停止やGPU中断試験を行わない。

## G04の公開後受入

認証済みbrowserで待機中にmodel reload/TE/VAE切替を行い、古いitemが理由付きで拒否され、
明示的に再queueしたitemだけが新identityを使うことを確認する。backend再起動も同様。
file取得/shared refresh待ちの取消、loop/chain継承、別panelへの移動を確認する。
旧clientのheader省略、学習preview固定run、upscale/専用Iris downstreamは従来契約を保つ。
将来の承認済みGPU枠では代表画像/動画/音声の正常経路とload/switch競合をまとめて確認する。
CPUの13route/mock成功を全公式weightの品質受入として扱わない。
このGoalでrun185停止・backend公開・main統合を行わない。

## T01の採用境界

現workerへは公開しない。将来の承認済みworker更新時に、通常flush、checkpoint時force、
最終cleanupでstep/resume別の最新値とWS通知順を確認する。学習step時間とDB待ち時間は別計測する。
合成in-memory SQLの改善率を全architectureのtraining throughputへ外挿しない。

## D04の公開後受入

承認済みの合成datasetでreorder/replace32件境界、途中cancel、失敗表示・明示retryをbrowser確認する。
WSが既存global broadcastである制約も確認し、他jobのmessageを所有jobとして保証しない。
実datasetを使う場合は別途承認とbackupを用い、agentが画像を開く場合はrating:generalを実証する。
GPU taggerの既存item単位保存は将来のまとめたGPU枠で確認する。現run185は停止しない。

## R01の公開後受入

承認済み公開後に長履歴のmonitor表示、別HTTP readの応答、同時client数を測る。
CPU read時間とHTTP JSON serialization/転送/描画を分け、取消でSessionが残らないことを確認する。
合成workerのticker改善をGPU速度や全体throughputへ外挿しない。
request Sessionを別threadへ渡す独自callerは追加せず、専用worker入口を再利用する。

## R02の公開後受入

dataset3画面のcategory alias/Unknown/hoverを認証済みbrowserで確認する。
候補検索/既存index復元、自然文alias/完全一致filterが別の意味を保つことを確認する。
epoch境界は使用中のserver timelineと重複marker描画で確認し、削除済みhelperを復活させない。
この作業ブランチのCPU/CSS証拠を稼働bundleの反映済み表示として扱わない。
