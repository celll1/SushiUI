# 定期チェックポイントのHugging Faceアップロード

学習設定のSave欄で有効化する。既定OFF。アカウント/organizationは必須で、
リポジトリ名が空ならrun名を使う。不正な設定・認証・通信失敗はアップロードだけを
拒否し、学習は継続する。認証はローカルのHF設定を使い、tokenをYAMLへ保存しない。

| 設定 | 中央既定値 | 動作 |
|---|---|---|
| `hf_upload_enabled` | false | 完成した定期/最終モデルを非同期送信 |
| `hf_upload_account` / `hf_upload_repo_name` | 空 / 空 | 明示account、空repo名はrun名 |
| `hf_upload_keep_last` | 1 | 完了時に最新N個のcheckpoint bundleを保持 |
| `hf_upload_private` | false | 新規作成時のみprivateにする |
| `hf_upload_gated` | off | 新規作成時のみoff/auto/manual。既存の設定は変更しない |
| `hf_upload_max_retries` | 3 | 初回後の最大再試行回数 |
| `hf_upload_retry_cooldown_seconds` | 60 | 指数backoff、上限86400秒 |
| `hf_upload_squash_history` | true | 専用mainの履歴を圧縮し、記録済みの不要LFS実体を削除・再確認 |

値の所有者は`backend/api/param_defaults.py`。公開API、YAMLの`save`、
create/edit、preset、Training monitorのCheckpointsタブを共通に配線する。
処理中はTraining Monitor上部に学習とは別の進捗を表示する。
チェックサム計算は読み取り済みバイト数を、Hub処理は公開・検証・履歴圧縮・容量回収の段階を表示する。
転送量を取得できないHub処理では、進捗バーを割合未定で表示する。
学習停止後もアップロードが続く間は既存のstatus取得を継続し、完了・エラーはCheckpointsタブで確認できる。

## 共通化・保存境界

| 経路 | 所有 | 理由 |
|---|---|---|
| BaseTrainerの完成bundle | 共有`checkpoint_upload.py` | 定期/最終の全保存stageとEMA完了後、local pruning前に通知。interruptedは除外。単一・分割safetensors/既存bundle memberを再利用 |
| YuE2 native / VAE decoder | 同じoutboxへ個別通知 | 保存loopがBaseTrainerと異なるため、完成点のみ各ownerが決定 |
| tagger/style/captioner | 今回追加なし | 独立UI/設定と保存契約。画像モデル学習の公開設定を流用しない |
| ネットワーク・保持・再試行 | CPU専用子process | torch/CUDAをロードせず、学習threadでhash/network/backoffを行わない |

モデルartifactだけを`checkpoints/step-000000000001/`以下へ保存する。
保持数1でもsubdirectoryを使う。optimizer、生のrun設定、dataset、生成画像は送らない。
artifactが曖昧/部分保存なら通知を拒否する。全公式モデルの実GPU保存形式を一括承認したものではない。

保存済みfileを`output_dir/.hf_upload/jobs/<job>/`のhardlinkでpinし、
その同じ実データをworkerがhash/uploadする。データのcopyや固定drive指定はない。
local pruningが元の名前を削除しても送信を完了でき、完了時にpinを解放する。
同じfileが上書きされた場合は変更を検出して拒否する。hardlink非対応の保存先では
コピーへ自動fallbackせず、そのuploadだけを拒否して学習を継続する。
active1個と最新pending1個に制限し、中間pendingを置換する。各jobはrepo/設定を固定し、
後から設定が変わってもactiveの送信先を変更しない。
`.hf_upload`のjournal/status/last_successと未完了pinを保護する。

## 保持と通信障害

所有manifestとparent SHAを使い、追加・古いfile削除・manifest更新を一つのcommitで行う。
通信結果不明時はjob IDを照合して再送を判定する。以前の完成モデルを先に削除しない。
main以外のbranch/tag/PR/conversion参照や他ownerのmanifestがあれば履歴圧縮を拒否する。
所有manifestのあるrepoでは、manifest外のbackup等を保持したまま定期送信できる。
そのfileは保持数の対象にせず、名前・size・blob/LFS hashの不変をcommit後と履歴圧縮後に照合する。
送信先と管理外fileのパスが衝突する場合は上書きせず拒否する。READMEも保持し、
`.gitattributes`はHubによるLFS管理を許す。所有manifestのない既存repoを自動的に引き取らない。
履歴圧縮はmain全体に適用されるため、fileの現在内容の保持と過去commitの保持は別である。
保持順は送信順であり、以前の大きいstepがあっても巻き戻し後のcheckpointを送信できる。

ツリーからの削除・履歴圧縮だけでは、旧OIDがLFS Files一覧に残る場合がある。
退役する所有モデルのSHA/sizeを、remote commit前に同じoutboxの`lfs-gc-<repo-owner>.json`へ
永続記録する。新しい全保持bundleをSHA/size照合し、専用mainの履歴1commitと全refsを
確認してから、`list_lfs_files`と`permanently_delete_lfs_files`で不要実体を削除する。
backup等の管理外fileを含む、全保持fileが使うOIDは保護するので、
退役checkpointとbackupが同じ重みを共有していても削除しない。
全refsが単一の検証済みcommitへ集約済みで対象OIDを参照しないため、LFS削除時は
`rewrite_history=False`とし、HEAD・manifest・保持fileの不変と対象OIDの消滅を再確認する。

所有記録にないorphanを、古さやfilenameだけで一括削除しない。これらと管理外fileのOIDは保持し、
`lfs_unmanaged_objects_preserved`で管理中のcheckpoint以外の残存OID数を報告する。従来版で既に退役したOIDは、
検証済み過去receiptとowner許可による個別修復で同じ共有処理へ渡す。
LFS API不足・破損journal・size/hash不一致・refs/HEAD変更では削除を拒否する。
削除応答消失は一覧を再取得して照合し、盲目的に再送しない。通信失敗は既存の有限retryを使い、
未完了journalとjobを残してuploadだけをblockedにする。学習は継続する。
`completed`には`lfs_reclamation_verified`、削除OID数/bytes、残存LFS数を含める。
履歴圧縮をOFFにすると実体削除も行わず、旧モデルの容量保持が続く。

履歴書換え・LFS実体削除は不可逆。OID消滅と保持fileの健全性を直接検証することと、
HFの容量表示の反映（最大36時間かかり得ること）は区別する。

一時的な通信/429/5xxは有限回backoff。認証・権限・入力・容量拒否はblockedとし、
無限再試行しない。上限到達後はcooldownを経た次checkpointまたは明示retryで再開する。
認証拒否は手動対応が必要。手動retryは最新pendingを優先する。
worker再起動でもjob/試行数/未確認作成設定を保持する。無効化後は新規通信を開始しないが、
既に送信中のHTTP要求が完了する場合はある。

CPU最終573件とfrontend契約89件、型検査・分離build、ブラウザーの設定保持表示を確認した。
run185は元の全データ・CNN eps=1e-10・942 optimizer statesから再開して実更新を確認。
初期step90923は別途手動SDKで送信し、通常save_everyのstep91000は実際の独立CPU workerから
自動送信した。送信完了時も学習はstep91179へ進行していた。
[指定repo](https://huggingface.co/celstk/Anima_Original_UNet6F16C6F_CNN256)の
`checkpoints/step-000000091000/`に最新1モデル、main履歴1commit、
保存fileとremote LFSのSHA/size一致、旧90923 directoryの除去を確認した。
既存public/manual-gatedを保持し、固定stepのtraining特例は追加していない。
[GPU受入・本番復旧記録](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md)にsource、速度・VRAM・数値判定、本番復旧と手動/定期送信の証跡を記録する。
Animaの実証を全公式architectureの保存形式・品質やHFの即時容量反映へ外挿しない。

参照：[HF容量と履歴](https://huggingface.co/docs/hub/en/storage-limits)、
[repo作成・設定](https://huggingface.co/docs/huggingface_hub/main/guides/repository)、
[統合計画](../decisions/PREFILL_RESTORE_HF_ACCEPTANCE_PLAN.md)。

## LFS実体保持の追加修正（2026-10-26）

前回のtree/main履歴1件の受入は、LFS実体の保持数を証明していなかった。
[追加監査](../audits/HF_LFS_RETENTION_2026_10_26.md)に旧OID修復、CPU故障注入、
5000step設定の永続化と本番再開の結果を記録する。

## backup併存の追加修正（2026-11-09）

以前はHF側にmanifest外のbackupがあると送信全体を拒否していた。
管理外fileを保持したまま所有checkpointだけ更新できるよう修正し、
学習を継続したままstep250000の送信・SHA一致・既存backupとLFS実体の不変を確認した。
[修正と受入記録](../audits/HF_BACKUP_COEXISTENCE_20261109.md)を参照。
