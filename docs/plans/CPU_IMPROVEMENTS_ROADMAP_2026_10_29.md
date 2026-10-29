# SushiUI CPU改善ロードマップ — 2026-10-29

2026-10-30 status: 17項目のCPU受入完了。稼働公開/GPU/browserは別gate。
[最終対応表](../audits/CPU_IMPROVEMENTS_ACCEPTANCE_2026_10_30.md)を参照。

## 目的と運用境界

main `30d6ef456`の静的調査17候補を段階的に実装する。
run185のuniform学習・sampling shift1.0・CNN eps1e-10を含む元設定を維持。
GPU利用、モデル実load、学習stop/start、server restart、本番DB/実dataset変更、
実dataset画像の閲覧、生成例のcommit、未承認の削除・main統合は行わない。
既存clean worktreeを再利用し`codex/cpu-improvements-roadmap`で作業する。

ユーザーはGoal継続と区切りごとのcommit・文書整理を依頼した。
実装・CPU受入まで進め、公開承認や実機が必要な範囲は具体的な検証queueへ残す。
CPU成功を公開中backendやGPU品質の成功と扱わない。

## 段階と成果物

| 段階 | 候補 | 実装の区切りと受入 |
|---|---|---|
| M0 | 計画・保護 | read-only本番snapshot、probe台帳、計画・進捗表を先にcommit |
| M1 | M01/D01/U01/U02/A01 | 疎なmetrics保持、辞書閲覧API接続、async応答/ロード状態、中央defaultの小さな独立commit。合成DB/モックUI/契約回帰 |
| M2 | D02/D03/G01 | タグ絞り込み、preview競合、component一覧の増分cache。有界な合成負荷で旧新同値・時間・RAM・失敗/無効化を確認 |
| M3 | G02/G03/G04/G05 | 既存portable TEを整合監査して再利用、共通transport、queue identity、cancel code。旧checkpoint/client互換とfake dispatchを検査 |
| M4 | D04/T01/R01/R02 | 有界batch transaction、metrics DB書込み、純粋metadata/API/UIの責務分割・重複整理。sidecar故障/rollback・state/golden比較 |
| M5 | V01/全体 | CPU gateと能力/公開revisionの明示、対応表・実装仕様・検証queueを整理し、全変更の回帰と最終commit |

各候補は`planned → implementing → cpu_verified`または`prepared_external_gate`で追跡する。
何もしなかった候補をverifiedにせず、非適用は根拠を記載する。
大きい段階は候補単位に分けてcommitし、進捗表と監査へ実SHA・検証範囲を追記する。
速度向上は同じ入力の反復測定が成立した範囲だけ報告する。

## 共有処理と個別処理

- metricsの系列選択・境界・DB保存は共通化するが、指標の測定頻度・resume識別・None/extra JSONの意味を維持する。
- datasetのrevision、query、preview、caption transactionを既存serviceに集約。tag完全一致、自然文、aliasの正規化を一つの意味へ潰さない。
- frontendはrequest世代・poll所有権・category表示・FormData部品を共有する。画像/音声/videoのpayload順序や意味は個別契約として残す。
- portable TEは既存`dade19484`を基に監査し、別resolverを作らない。ローカルpathをcheckpointへ公開しない。
- giant trainerは純粋な計画/再開判定/保存metadata境界から扱う。forward/backwardやoptimizer所有権の大変更は本GoalでGPU受入済みにしない。
- 未参照判定はregistry/getattr/CLI/export/fixtureを照合し、互換aliasやnative拒否をdead codeとして消さない。

## 各commitのgate

1. 対象差分と既存consumer・defaults・API型・async/cancel/失敗処理を自己監査（Astraはsubagent禁止）。
2. 合成入力の意味ある回帰。実DB・datasetを変更しない。既存不具合をfixture緩和で隠さない。
3. backend変更はpy_compile＋実import、CUDA初期化triggerをstubして未初期化をassert。
4. APIはOpenAPI先行。UI変更は既存depsでcontracts・型検査、機能まとまりごとに分離build。稼働.nextを触らない。
5. docs/audit/機密情報を除いた進捗JSONを揃え、Co-Authored-By付きcommit。失敗履歴をignored証跡に保持。
6. read-only本番config/再開identityの不変と進行を節目で確認。main owner変更をreset/stashしない。

## 外部gate

CPUで完了できるものは完了させる。認証済みbrowser、実重み生成、学習loopの
大変更に対する実resume/GPU受入、main統合と稼働backendへの公開は別gate。
追加承認がないままrun185を止めない。長い非actionableな待機や固定pollは作らない。

詳細：進捗（非公開証跡）、
[監査](../audits/CPU_IMPROVEMENTS_2026_10_29.md)、
[将来検証queue](../decisions/CPU_IMPROVEMENTS_EXTERNAL_GATES_2026_10_29.md)。

## 測定後の選択

- D02はcache追加よりも、既存cursorの走査停止を先に採用した。
  未確定transaction/rollbackの無効化責務を増やさず、10万件で効果を確認した。
  初回sort/full countは残るため、全queryを高速化完了とは扱わない。

## G04の生成開始契約

queueは登録時にmodel/component revision、architecture/source、backend起動identityを固定する。
TE/VAEの明示overrideとnested params/参照はqueue側で複製する。モデル実体をhash/loadしない。
dispatch前に最新model情報を再取得し、さらに任意のexpected-model headerを共通生成開始gateで
照合する。これによりUIでの事前確認とPOSTの間のload/component switchも409で拒否する。
revisionの確定を既存mutation gate内へ移し、起動ごとのidentityでcounter再利用を区別する。

headerはURI-encoded JSON、API defaultは省略（既存client互換）。13の通常画像/動画/音声/理解
routeへ共有dependencyを付ける。payload/metadataへ混ぜず、フロントは明示的なrequest optionsで
渡す。globalなexpected-modelの一時変数や隠れたparams属性は使用しない。
training previewはrun identity、upscale/専用Iris downstreamは固有のmodel選択契約を保持する。
新しいqueueがidentity非対応backendに対して無保証で続行せず、公開更新と再queueを案内する。

取消が事前確認・入力file取得中に来た場合も、共通POST直前で停止意図を照合して送信を抑止する。
loop/chainでidentityを引き継ぎ、retryで別モデルへ自動で向け直さない。
合成managerのthread barrier、ContextVar並行HTTP、旧client、Unicode header、mock queue/chain/
取消/再送と全transportの入力・出力契約をCPU検証する。実GPU/公開後browserは外部gate。


## T01のmetrics永続化契約

BaseTrainerとVAEの同じTrainingMetrics格納処理をCPU-only serviceへ切り出す。
run/resume/stepの組を有界chunkで先読みし、buffer内の同一keyも一行へmergeする。
Noneは既存値を消さず、extra JSONはkey単位で合流し、既存epochを上書きしない。
Baseの新規loss/recon/lrのNone→0とVAEのnullable policy、timestamp更新の差は明示して残す。
catalog/run-owned sessionの選択とcommit/close、WS通知はcallerの所有権とする。

通常の非同期flush間隔は維持する。force flushとcleanupの最終同期書込みは、
古い非同期書込みが完了してから行い、同stepの新しい値を後から巻き戻さない。
DB失敗は学習を止めず、失敗を成功通知しない。合成SQLiteの旧新全scalar比較、
SQL回数/時間/RAM、resume別同step、None/extra、failure/rollback/closeと順序をCPUで検証する。
学習のdata order、RNG、forward/backward、optimizerには触れない。

## D04のcaption batch契約（2026-10-30）

CPU-onlyのreorder/replaceを最大32選択itemごとのtransactionにする。
共通caption serviceはsidecar snapshot、dataset statisticsのtransaction内一回copy、revisionを所有し、
single-item APIも同じmutationを使う。batch callerがcommit境界と確定済み件数を所有する。
個別captionの選択条件、tag_data、TXT/JSON未知field、tag統計、revision増分を維持する。

途中cancelは既に処理したprefixだけcommitし、未処理itemを成功表示しない。
失敗時は現在の未commit範囲をDB rollback＋全sidecar復旧し、その範囲の更新をfailedと数える。
以前にcommitした範囲は維持し、次itemから続行する。自動再試行はしない。
これは旧版のitem単位commitからの明示的なfailure単位変更であり、監査/仕様/OpenAPIへ記録する。
復旧そのものが失敗した場合は継続成功を返さず例外にする。progressのcurrentは確定済み範囲だけ。
chunk間でevent loopへyieldし、取消要求が処理される機会を確保する。

GPU tagger推論は長い処理をDB write transaction内へ抱えないためitem単位commitを残す。
backfillは既に有界commitの独立経路であり再実装しない。
合成DB/sidecarで旧新正常値、統計copy/SQL/commit回数、失敗/復旧失敗/cancel/再試行を確認する。
実datasetへの書込み・画像閲覧・GPU操作・main公開は行わない。

## R01のmetadata/API責務分離（2026-10-30）

metrics_dbの集計/routing/epoch/resume marker構築を同期serviceへ抽出し、HTTP routeは
中央defaultとasync transportの互換入口を保持する。共通threadpoolで処理し、渡すものは
Engineとscalar引数だけ。worker自身がcatalog Sessionを開閉し、request Sessionをthreadへ渡さない。
run-owned detail/fallbackのSessionもworker内で閉じ、取消後もworkerが後片付けできるようにする。
系列sampling/値/時刻/extra fallback/epoch・resumeのpayloadは旧版goldenと一致させる。

これはCPU総処理量の削減ではなく、HTTP event loopの同期占有を減らす責務分離である。
合成長履歴で全response時間とloop応答機会を別測定する。DBエラー/404、cancel、session所有、
parallel読取りをCPU検証する。in-memory thread専用fixtureは実際に共有可能なfile-backed
合成DBへ変更し、workerを迂回するテスト分岐は作らない。

trainerの計画/optimizer/数値loopはsource hashで不変を確認する。
既存のCPU plan digest・RNG・cursor・named moments回帰も同じguarded入口で確認する。
forward/backward所有権の大きい抽出はこのCPU-only枠で行わない。

## R02の共有policy・未参照処理整理（2026-10-30）

datasetのgrid/detail/summary category色定義を共有し、summaryのhoverなし、gridのUnknown緑、
detail/summaryのUnknown橙という実装上の役割差を維持する。
初回旧関数比較でgrid/detailのUnknown差を確認し、同一という旧コメント/初期仮定を修正した。
suggestion/taggerの別paletteは混同しない。
カテゴリmapでprototype名がstyleとして返る場合は明示fallbackへ直す。

タグ識別はexact casefold、旧batch lower/underscore/trim、候補検索escape除去/trim順の
別policyに命名する。共通CPU-only helperへ実装を集約して旧import名をaliasで維持し、
training/tagger migration/frontend候補indexの意味を変えない。自然文aliasのNFKC/空白collapse/
collision規約は既存所有者に残し、単一のnormalizeへ潰さない。
旧関数goldenとfrontend/backendのUnicode・空白・underscore・escapeを比較する。

全repo参照/CLI/registry/exportを確認して、未使用のcomputeEpochBoundariesFromPointsだけを削除する。
使用中のepoch_timeline/API境界、拒否コードや互換aliasは削除しない。
表示の旧golden、normalize/自然文alias衝突、静的参照、CPU全体/型/分離buildを確認する。

## V01の最終gateと公開可視性（2026-10-30）

再利用できるCPU readiness CLIを追加する。明示的なCUDA guard後にregistry・能力宣言・
canonical defaultsとOpenAPIを検査し、source revision/dirtyとCPU未初期化の結果を記録する。
任意の明示originへGETだけでOpenAPIと5defaultsを照会できるようにし、通信失敗/未確認/
不一致/観測済みを分ける。credential/response本文/ローカル配置pathはreportへ出さない。
redirectを追わず、timeoutとresponse bytesを制限する。通常実行は通信しない。

公開OpenAPI/default一致は実装revisionの証明ではない。実装の公開、frontend反映、worker採用、
GPU品質、browser受入は別々に未確認と表示する。作業ブランチを再起動待ちのmainと混同しない。
新しいruntime APIや稼働設定・server lifecycleは変更しない。

registry/能力/default/OpenAPIの既存回帰と新CLIの誤判定・privacy・失敗回帰をCPU入口へ加える。
全17候補をcommit/source/test/制約/将来gateへ対応させ、古いreceiptは歴史として保持する。
progressのGPU counterを予定した検証job数として明示し、初期D03のCUDA import incidentは
消さずに最終監査へ含める。未実施のGPU/browser/publicationを成功へ読み替えない。
完成時は最新CPU gate・frontend source一致・本番read-only不変・clean branch・docs link/finite/
inventoryを確認し、最終docsをコミットする。mainへの統合はこのGoalでは行わない。
