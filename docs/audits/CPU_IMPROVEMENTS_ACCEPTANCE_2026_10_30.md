# CPU改善17項目 — 最終受入と保留gate

## 結論とscope

17項目のCPU実装・契約回帰・文書整理を完了した。検証code revisionは
d259b840e20acf921c9a61602c5bf1204bd2c4b0。各段階の履歴は[段階別監査](CPU_IMPROVEMENTS_2026_10_29.md)に残す。
この受入は作業ブランチのsourceに対するもの。main統合、稼働backend/frontend/workerへの
公開、実重みGPU・認証済みbrowser受入は未実施である。

CPU548件＋6 subtests/32files、JUnitは548 case要素・集計554（subtests込み）、
failure/error/skip0。Python61files compile・42module実importでCUDAfalse/runtime tripwire0。
frontend123件、型0/分離build exit0、生成CSS27selectorを確認した。
最終分離copyと現在のfrontend source/fixture298filesのbytesも一致した。
数値loopの大きい所有権変更や全公式modelの品質をCPUだけで受入した結果ではない。

## 要件・実装・証拠の対応

各rowのtest領域が最終manifest/JUnitまたはfrontend契約で実際に通過したことを確認した。
詳細なsource SHA・該当test領域・Node case名はsanitized受入証跡（非公開証跡）。
gate IDは[後日の手順と合否](../decisions/CPU_IMPROVEMENTS_EXTERNAL_GATES_2026_10_29.md)に対応する。

| ID | 完了したCPU範囲 | 実装commit | 公開後gate |
|---|---|---|---|
| M01 | 疎な指標・極値・再開境界 | 09ace8d6a | B1 |
| D01 | Tag Dictionary実API接続 | 54589df7e | B1 |
| U01 | 非同期readの所有権・直列poll | b016a1d28 | B1 |
| U02 | 共有tag load・remount保持 | 8dacc289e | B1 |
| A01 | defaultとOpenAPIの一元化 | 7fbe7fd45 | E0, B1 |
| D02 | 有界cursorとexact tag照合 | c38d3945d | B1 |
| D03 | preview競合・並行render・index | 6f4bab358 | B1 |
| D04 | 有界caption保存と確定件数 | 15ab57488 | B1 |
| G01 | component一覧single-flight/cache | 52d881f39 | B2, G1 |
| G02 | 既存portable TEの統合・再利用 | b5ee1d3c1 | B2, G2 |
| G03 | 純粋image transport共有 | 8f853cd4d | G1 |
| G04 | queueの固定identityと開始gate | d34e7c538 | B2, G1 |
| G05 | 型付きcancelとerror分類 | 4c15bc6d2 | G1 |
| T01 | metric writerのbatch/順序 | 03d1ddb43 | T1 |
| R01 | metadata service/Session所有 | b40f04447 | B1, T1 |
| R02 | 表示role・tag policy・未参照整理 | c4357f05c | B1 |
| V01 | 能力・default・公開状態の監査 | d259b840e | E0 |

## 計測を伴う判断

| 処理/fixture | 実測と採用理由 | 制約 |
|---|---|---|
| dataset途中cursor/10万item | 211.63→5.15ms、全ID走査を早期停止 | 初回sort/full countは残る。SQLite native RAMは別 |
| preview batch/8画像4並行 | 0.6922→0.3127s、同一key1render/別key2並行 | warm100hitは0.0248→0.0343s。native PIL RAM増は未計測 |
| caption65件/統計1000 | 0.6918→0.2940s、commit/copy65→3 | 失敗単位は未commit chunkへ変更。Python peak1.53→1.71MB |
| metric writer/通常10行 | 3.0382→0.7358ms、SELECT10→1 | 1000行burstは一時RAM約3～4MB。全stepの改善率ではない |
| sparse metric reader/10万行 | 周期probe1→1000個保持、値を平均しない | 旧0.0180→新0.7175s。正確性の改善であり読取り高速化ではない |
| metrics worker/100006行 | 最大loop gap中央値1.1691→0.3127s | CPU scan/GILは残り、HTTP serialization/描画は別 |
| portable TE索引/8MB合成 | warm50回約102→41ms、JSON再書込を省略 | 実weight load/生成速度ではない |

fixture・反復・生の数値は各履歴receiptを参照。異なるfixtureの数字を足し合わせず、
本番の生成/学習throughputやVRAMの改善率として報告しない。

## 能力と公開状態

authoritative ModelTypeは生成20、ARCH_REGISTRYは学習19。MiniMax Music 3は生成専用。
全生成の表示名censusでMusic3の漏れを検出し、共有表へ補完した。学習/量子化宣言を増やしていない。
Base/VAE metric保存、HTTP metadata、dataset UIはcontrol planeの共通処理であり、
各architectureの公式weight・packed/compile/optimizer構成のGPU承認とは別である。

readiness観測（非公開証跡）では、sourceの13 identity header宣言に対し
稼働APIは0。generation/training defaultsに差、tagger/style/VAEの3schemaは一致した。
training差は_sample_defaults_by_archの欠損とconcept_batch_orderの値の差である。
これはglobal schemaの比較であり、run185の保存済み設定が変更されたという意味ではない。
schema一致だけで実装revisionを推測せず、frontend公開・worker採用・restart要否も未確定のまま。
[CLIの操作と状態の意味](../guides/CPU_READINESS.md)を参照。

## 運用境界と逸脱の記録

本Goalでproduction設定/DB/model変更、server lifecycle、実dataset画像の閲覧、
モデル生成/学習の検証job、新規artifact削除、main統合は実施していない。
一方、D03初期にguard前のimportでCUDA contextを作った逸脱がある。
1回を確定検出し、先行2回は未測定。該当processは終了、peak VRAMは不明。
この履歴を「GPUに一度も触れていない」と読み替えない。
以後は収集前guardと未初期化/runtime試行0のgateを使い、最終全回帰も通過した。
経緯と是正は[段階別監査](CPU_IMPROVEMENTS_2026_10_29.md)のD03節に保持する。

最終read-only確認はrun185 step179105、running/有限loss、
元params/sample/YAML/再開identity全一致。uniform、sample shift1.0、CNN eps1e-10を維持した。
mainとowner frontend/.package_hashのbytesも初回snapshotから不変である。

再生成可能な専用webpack/swc cache 13箇所、
logical 3.893GiB（回収可能推定3.893GiB）を
cleanup_proposedへ登録した。削除0。source/config/log/report/sidecar/生成画像/CSS/shared dependenciesは保持。
後日の削除にはowner承認とfresh dry runが必要。

## 再検証

repo venvでtools/run_cpu_contracts.py、frontendでnpm.cmd run test:contractsを実行する。
型/buildは[分離検証手順](../guides/FRONTEND_VERIFICATION.md)を使う。
readinessは通常通信せず、明示originの場合だけmetadataをGETする。
公開・GPU/browser gateを進めるには別の承認枠を用い、現在のrunを勝手に停止しない。


## 2026-10-30 — b5dfb3c7a監査への修正追補

上記の受入は当時の履歴として維持する。後続監査の4件を次の範囲で修正した。

| 指摘 | 修正と回帰の境界 |
|---|---|
| HF directoryの実ロードweightがidentityから漏れる | monolithic weightとindexed shardを共にmanifest／stable_artifactへ含める。固定Gemmaの自動借用は未検証の別weight表現を拒否し、既存fileは保持する |
| VAE切替でTE明示選択の意味が変わる | internal reloadに選択意図を別途渡す。VAE切替・失敗復元・ローカル設定の保存／再読込で元のbooleanを保持し、旧設定の明示pathと新しいowner選択も確認する |
| Windowsでdirectory stampの衝突を取りこぼす | base-model cacheにも既存の1秒TTLをmonotonic clockで適用する。stamp不変でも期限後readで追加／削除を再走査し、forceは期限内でも反映する |
| 深いidentity JSONが500になる | header上限内の深いJSONを400 generation_identity_invalidで拒否する。generation ID／leaseを消費せず、後続の正常requestが通ることも確認する |

修正前に主要回帰13caseの失敗を確認し、修正後は全13caseが通過した。
旧ローカル設定と共通loaderの選択意図の伝播について追加3caseも通過した。
最終CPU suiteは32files、564件＋6 subtests、failure/error/skip0。
py_compileは変更Python14files、実importは変更production7modulesで成功した。
これらの検証はCUDA未初期化、runtime tripwire0を確認したCPU検証である。

frontendは変更していない。型検査exit0、契約123件成功を再確認した。
分離production buildは同一frontend sourceに対する本監査時のexit0を参照し、
今回のbackend修正後に再buildしたとは主張しない。OpenAPIに重複keyはない。
差分を再監査し、API default／内部選択意図／Session・lifecycleの所有権を確認した。

稼働公開、実重みGPU、認証済みbrowser、main統合は引き続き未実施である。
production設定／DB／model／学習run／server lifecycleは操作していない。
