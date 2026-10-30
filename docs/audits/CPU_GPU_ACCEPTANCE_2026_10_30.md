# CPU改善ブランチ — 実重みGPU検証（2026-10-30）

ownerがGPU検証・正常停止・問題がなければmain統合を許可した枠で実施した。
run185はstep202000で正常停止し、全params/sample/YAMLと保存重み・optimizer・状態の
SHA-256をignored local evidenceへ保存した。検証は専用DB・出力先で行い、
稼働serverの起動・停止・再起動、実datasetの編集、追加weight downloadは行っていない。

候補はcf9a9ec7bに以下のACE-Step修正を加えた状態。RTX 6000 Ada 48GBを使用した。

| 対象 | 実機結果 |
|---|---|
| Anima画像 | txt2img/img2img/inpaint/outpaint成功。実denoise取消のtyped code、次の生成、lease解放、古いidentityの409を確認 |
| portable TE | 実Full保存metadataのTE hashを別配置の実TEと照合。自動解決・再移動・VAE切替後の生成は画素単位で一致。自動選択booleanを保持。欠損参照は既存モデルを壊さず明示選択要求。内容の異なる互換TEの明示選択も生成成功 |
| Anima Full worker | 元checkpoint/全named moments/architecture/topologyを保持した8件派生runで202001–202003を更新・保存し、202003から202004–202005を更新。両方942状態復元、fresh0、CNN194 FP32 tensorsのepsilon1e-10を確認 |
| Anima LoRA worker | 専用の通常Anima runを保存し、step15から16へ再開。682 named状態復元、fresh0、記録TE一致、有限lossを確認 |
| metric writer | 実LoRA workerの10件通常非同期flushと最終同期flushを観測。step10/15の通知時に同一値がcommit済み。Fullでは保存・終了・resume_seq別の最新DB値を確認 |
| MiniMax-H3 | 配置済みFP8 DiTと明示4B TE/ClipProjで256×256・124frames・2stepsの動画＋音声が完了。実denoise取消、次の生成、lease解放も成功 |
| ACE-Step 1.5 turbo | 5秒・3stepsの音声生成、実decoder途中の取消、次の生成が成功。修正前後と再生成の通常音声は全sampleがbitwise一致 |

派生Fullは元のresolution・batch・optimizer・概念設定を保持し、rating:generalを
現API metadataとexact source pathで再確認した8件だけを専用DBへ複製した。
元checkpointのRNG/cursorは書き換えていない。subset変更時の既存admissionを維持し、
その規約によるcursorの再構築と、同じsubsetでの再開を別に記録した。
LoRAは独立runであり、Full専用global-summary等を引き継ぐ本番再開の証拠にはしない。
画像生成入力は合成RGB、promptは一般的な内容を用いた。

## 実機で見つかった修正

ACE-Stepのvendored通常denoise loopには取消検査がなく、受付後も成功保存していた。
任意のcancel_callbackを開始前・各step前・最終step後に加え、txt2aud/cover/repaint/
outpaintから共通のGenerationCancelledを渡した。既存のfinallyによるoffloadを保ち、
VAE処理後にも取消を確認する。callback省略時の計算とAPI parameter/defaultは変えない。

修正前は実tiny sampler/backendの7回帰が失敗した。修正後はCPU suite584件と
6 subtestsが成功し、最終追加したdecode中の取消も含むfocused24件が成功した。
callback省略/no-opのtiny実sampler出力はbitwise一致。変更Pythonのpy_compileと
実importは成功し、CPU検証のCUDA未初期化/runtime tripwire0を確認した。
最終curated suiteは33files・576件＋6 subtests成功（exit0）。
frontend sourceは先の監査から不変で、契約123件・型検査exit0・同一sourceの分離build
exit0を参照する。今回のGPU枠でfrontendを再buildしたという意味ではない。

## 証拠と残る境界

機械可読集計、実生成物、一般ratingの証明、worker log、復旧用snapshotは
main checkoutのignored local配下で保持する。probe台帳は保存batchごとに更新する。
driver全体使用量とPyTorch allocatorは別に記録し、driver採取前のFullのpeakを推定しない。
合成SQLの改善率をGPU throughputへ外挿せず、全architectureの画質承認とも扱わない。

認証済みbrowserの操作受入は別gate。Git統合は稼働backendのmodule更新や
frontend公開を証明しない。元全設定・全datasetでのrun185本番復旧と有限更新は、
派生runと区別した復旧receiptで確認する。


## main統合と本番復旧

GPUと最終33-file CPU suite（576件＋6 subtests）の合格後、329ad685eをmainへ
fast-forward統合した。ownerの既存frontend/.package_hash変更はbyte単位で保持した。
main上の変更Python64filesのpy_compileと主要8moduleの実importも成功した
（CUDA未初期化）。このGit統合で常駐backendを再起動したとは主張しない。
生成用の既存ロード状態を維持し、新しい学習workerはmain配下のsourceから起動した。

run185は元の全dataset38/42/39/19、全params/sample/YAMLを保持したまま、
保全したstep202000からAPIで再開した。942 named状態復元・fresh0、CNN194 FP32
tensorsのepsilon1e-10を新しい本番logで確認した。元のuniform timestepとsample
shift1を含む設定本体はsnapshotと完全一致し、step202001の有限更新と
step202031の有限lossを確認した。subset-onlyの復旧ではない。

派生weight/DB/mediaの測定容量は39.88 GiB。再開・受入に必要な依存がなくなったため
cleanup_proposedへ登録した。ignored local evidenceは別に保持し、production出力・
canonical weight・他chatのworktreeは削除対象にしない。削除はowner承認とfresh dry run後に行う。

その後の長時間稼働でVRAM飽和と異常遅延が発生した。上記の有限更新は復旧時点の
確認であり、長時間の性能・メモリ受入ではない。追加調査と修正は
[run185のVRAM回帰監査](RUN185_VRAM_REGRESSION_2026_10_31.md)に記録する。
