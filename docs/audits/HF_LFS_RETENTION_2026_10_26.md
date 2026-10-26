# HF LFS実体保持と保存間隔修正（2026-10-26）

旧実装はツリー1checkpointとmain履歴1commitを確認していたが、LFS Filesに
旧9.07GB OIDが残った。履歴圧縮の成功をLFS実体削除の証明と扱った点を修正する。

## 実装と検証

共有`checkpoint_upload.HubRemote`が退役OIDを永続記録し、全保持SHAと全refsを照合して
明示的なLFS実体削除・一覧再確認を行う。アーキテクチャの保存loopは変更しない。
未所有orphanは自動削除しない。応答消失は再列挙で解決し、失敗時は有限retry/blockedで
学習を継続する。hardlink pinを継続し、アップロード用copyや固定driveは追加しない。

CPU **59件成功**、変更backendのcompile/実importはCUDA未初期化。
保持1/N、共有OID、未所有OID、元refs/HEAD変更、破損journal、size/hash不一致、
削除の前/後の通信応答消失、API不足、retry上限、オプションOFFを検証した。
frontendの表示説明以外のdefault/state/API型は変更していない。frontend結果はJSONを参照する。
新たなGPU benchmarkや別モデル更新は不要で、本番再開の実更新を独立gateにした。

## 本番と実repo

旧OID `071fbbd2827e5b28b8245b08a9fdc3121920fb5ade2ab250f856e5c6be706616` の消滅と、現行モデルOID `6e5d5ff6b6fc917840ecb73821023405f9f66b3679de174bc0d353a4d2af2978`、1モデル/1commit/1LFS実体を確認。public/manual-gatedと現行HEAD/fileを保持した。

run185はsave_every=5000/stepsをYAML/DBへ保存し、元の全データ・CNN eps=1e-10を維持して一度だけ再開。元step91699の942 named optimizer states restored/0 fresh、194 FP32 CNN tensorsと、実step91717の有限loss 0.20587867を確認した。変更は保存間隔だけで、sampleと他の全設定を照合した。

旧90923は別途手動送信されたcheckpointであり、修復対象OIDはその過去receiptと照合した。
通常送信に固定stepの特例は追加していない。次の定期保存はglobal stepの5000間隔に従う。
今回の個別修復は共有の実体削除処理を実repoで検証するが、次の定期送信自体を前倒ししない。
全公式architectureの保存形式・学習品質の一括受入ではない。
HF容量表示の反映時間は、LFS一覧からの対象OID消滅とは区別する。

[仕様](../guides/HF_CHECKPOINT_UPLOAD.md)、[計画](../decisions/HF_LFS_RETENTION_PLAN.md)、
sanitized証跡（非公開証跡）。
公式：[LFS削除API](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api#huggingface_hub.HfApi.permanently_delete_lfs_files)、
[容量・履歴](https://huggingface.co/docs/hub/en/storage-limits)。
