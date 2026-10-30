# CPU改善 — 外部受入queue

このGoalの実装ではrun185を止めず、GPU検証・本番公開を行わない。
CPU証拠と実機証拠を混同せず、17項目のCPU実装後に必要な最小ケースを以下へ具体化した。

| 対象 | 後日の受入 | 現在 |
|---|---|---|
| UI全体 | 認証済みbrowserで検索/切替/取消/表示保持 | 待ち。型/buildだけでは代替しない |
| portable TE | 実重みloadと生成、元TEの選択・hash一致 | 既存branchのCPU整合・hash/borrow/privacy検査済み。実GPU/UIは未実施 |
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

## 受入IDごとの具体手順（2026-10-30確定）

### E0 — source公開と採用

前提: 別途のmain統合・公開承認。最新main/owner変更を保護。backend変更は必要ならGPU枠と同じ停止窓。

手順: source/current-model/全run params/sample/YAMLとworker/checkpoint情報を保存→競合整合→CPU/型/build→承認されたmain反映。既存専用restart APIとownerのfrontend公開手順だけを使う。

成功: readinessを明示originへ実行しheader13/5defaultsの差を確認。公開source/PID/起動元・bundle hashと実施receiptを別に残す。schema一致だけで実装revisionを確定しない。

失敗/復旧: unknown/差/起動失敗なら公開済へ昇格しない。勝手な追加restartなし、証跡保持。

### B1 — 認証済みUI・CPU control plane

前提: E0後、ownerが許可した専用合成dataset/検証DB。実dataset変更や画像閲覧は別承認。

手順: dictionary検索/分類/ページ/empty/error/retry、遅延read中のrun/panel切替・unmount、tag loader remount/retry、cursor/preview、caption65件の32境界・5件取消・commit故障を確認。

成功: 既存CPU回帰を同じfixtureで再現し、確定件数/rollback/未知JSON/epochと重複resume境界、category3roleを画面で確認。長履歴はHTTP serialization/描画/複数clientを別計時。

失敗/復旧: 古い応答の反映、100%誤表示、rollback差、pool残留等は失敗。既存global WSの非job別性は明記し、成功へ読み替えない。

### B2 — component/TEのUIとmetadata遷移

前提: E0後の認証済みUI。model/TE/VAE mutationは承認済みGPU枠だけ。

手順: 通常一覧とforce refresh、追加/削除・候補未配置、選択保持・明示clear、取消と途中revision変更を確認。GPU枠では待機queue中にreload/switchし、旧item拒否と明示requeueを確認。

成功: read-only metadataは借用/未配置/scan失敗を区別。旧queueは理由付き失敗、新queueだけが新identityを使う。rootと候補pathを原状復帰。

失敗/復旧: 欠損TEへのsilent fallback、別architectureへ選択流出、旧identityでPOST開始は失敗。

### G1 — 代表生成・取消・lease解放

前提: 承認済みの一括GPU枠。配置済みの画像/動画/音声を各1代表、追加downloadなし。事前のモデル/生成設定を保存。

手順: 一般的なprompt/固定seedで4image transportの既存代表ケースとvideo/audio各1を実行。各modalityで通常完了と途中cancel、旧clientのheader省略、固定run preview/upscale/Iris downstreamの別契約を確認。

成功: 13routeのadmission宣言とCPUテストを併用し、実pipelineのcancel code/queue再開/lease解放を実証。速度/driver VRAM/allocatorを分け、数値比較は旧旧差で校正。

失敗/復旧: wrong-model開始、cancelを通常エラーへ誤分類、release漏れは失敗。公式全weightの品質承認には拡張しない。

### G2 — portable TEの実モデル経路

前提: 同じGPU停止枠、配置済みAnima/checkpointとTE。provenance/元source・hashを保護し、新checkpointのみ検証用へ保存。

手順: 同hashの別配置/borrow、未配置時の明示選択、互換な明示override、Full/LoRA保存とresumeを実施。移動は検証用参照に限定し、canonical sourceを破壊しない。

成功: 実TE hash/内容同一性とread/load先を照合、出力有限・生成比較。保存metadataにローカルpathがなく、記録TEで解決または明示選択要求になる。

失敗/復旧: random/別TEの黙示採用、privacy漏れ、元checkpoint改変は失敗。CPU hash検証をGPU画質へ外挿しない。

### T1 — writer実workerと本番復旧

前提: G*と一つの承認停止枠。停止直前の全設定・全data選択・weights/optimizer/named状態・RNG/cursorを保存。

手順: 最小代表subsetの専用派生runでordinary/force/checkpoint/final-cleanupのmetric順を確認。DB待ちと全step時間を別測定。必要な修正/再検証は本番を中断した一つの窓で終える。

成功: 通常cadenceと最新step/resume値、失敗時非fatal/no success通知を確認。最後に元全data/YAML/params/sampleとCNN eps1e-10・uniform・sample shift1を復元し、保存元からnamed状態/0 fresh一致と有限な実更新2回以上を確認。

失敗/復旧: subset更新だけを本番復旧としない。設定差/新規moment/実更新未確認なら完了にしない。追加停止/再開を自動で繰り返さない。

画像をagentが開く検証は、実datasetならDB/APIのrating:generalとexact pathを先に証明する。実生成例・生ログ・保護checkpointはcommitへ含めない。


## 2026-10-30 — 承認されたGPU停止枠

上記の停止・統合未承認という記述は当時のGoalの境界である。
後続のowner承認でrun185を正常停止し、G1/G2/T1の実重み・実worker検証を実施した。
結果・実機で見つかったACE-Step取消修正・採用境界は
[実重みGPU検証](../audits/CPU_GPU_ACCEPTANCE_2026_10_30.md)を参照する。
browser受入と稼働server/bundleの公開確認をGPU成功だけで完了へ変更しない。
