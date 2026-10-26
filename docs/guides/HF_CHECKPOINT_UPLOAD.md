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
| `hf_upload_squash_history` | true | 完了後に専用mainの履歴を圧縮 |

値の所有者は`backend/api/param_defaults.py`。公開API、YAMLの`save`、
create/edit、preset、Training monitorのCheckpointsタブを共通に配線する。
Monitorは既存のstatus取得と手動refresh/retryを使う。停止後も送信workerは継続する。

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
main以外のbranch/tag/PR/conversion参照や他owner/unmanaged fileがあれば履歴圧縮を拒否する。
README/.gitattributesは保持。専用repoで運用する。

容量解放にはfile削除だけでなく`super_squash_history`が必要で、完了後commit数1と
manifestを再確認する。履歴書換えは不可逆。HFの容量表示への反映は最大36時間かかり得る。
既定をOFFにすれば履歴に古いモデルが残るため、容量削減は保証しない。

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
