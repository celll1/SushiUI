# Prefill・計画復元・HF保存のGPU受入（2026-10-26）

物理検証source `bcd258f12699f88342e1b94a56d6f475af663d00`、共通開始step 90923。
固定prefill13条件と計画5条件、必要時の旧旧校正だけを同じ停止枠で実行した。
予定の旧旧1条件に加え、数値判定失敗の診断で旧旧1条件と決定的3条件を実行し、合計23子processとなった。
HF送信はquiet計測終了後に分離した。全probe子の終了とGPU解放を確認した。

CPU最終573件、frontend契約89件、型検査・分離production build、実import・direct-file preflightは成功。
19学習architecture、423中央defaults、25機能groupを照合した。ブラウザーでもHF設定とCNN epsの保持表示を確認した。

## Prefill

| quiet中央値/peak | 旧 | combined |
|---|---:|---:|
| prefill_s | 5.666736 | 5.395759 |
| first_update_s | 35.219211 | 34.871548 |
| allocated_peak_bytes | 22236208128.000000 | 22236208128.000000 |
| reserved_peak_bytes | 22699573248.000000 | 22699573248.000000 |
| host_peak_rss_bytes | 17881350144.000000 | 17968533504.000000 |
| driver_peak_mib | 23433.000000 | 24008.000000 |

prefill中央値 4.78%短縮、最初の更新まで
0.99%短縮。診断5条件は帰属と同値性を調べるもので、
重いtensor hash時間を含むため速度採用表には入れない。

## 計画の保存・復元

| full scalar metadata / pixel前 | 秒 | allocated GiB | reserved GiB |
|---|---:|---:|---:|
| recompute | 139.871 | 16.099 | 16.111 |
| cold | 154.641 | 16.099 | 16.111 |
| restored | 111.488 | 16.099 | 16.111 |

実際の全件metadataからcountとadmitted epoch planを比較した。元seedのadmission前の
暫定previewは再利用しない。初回保存のcostとwarm復元を区別する。
この計測はpixel前までであり、本番全データ再開全体の速度とは区別する。

採用は共有のdecode lookaheadと適格input keyを組み合わせたprefill、および検証済み派生計画の自動保存・復元。
warm復元は20.29%短縮する一方、cold保存は10.56%遅い。同じdatasetと計画で繰り返し再開する用途で効果がある。
quiet比較のallocator peakは両方allocated **20.709GiB** / reserved **21.141GiB**で、VRAM削減は確認していない。
driver全体のpeak差は表のとおりで、allocatorの変化とは扱わない。

## 同値性と適用境界

general認定済みの固定subsetで入力・geometry・encoder出力・RNG・開始重み/optimizer・
loss・計画/count stateを照合し、各2回の実更新を確認した。独立backwardのweightと
浮動optimizer storage差は旧対旧の観測差と区別して報告する。
整数optimizer rawstorageは量子化codeを含むため復号moment誤差と扱わない。
長期trajectoryや全公式モデル品質のbitwise承認ではない。
host spansはinclusive、CUDA stream spansはhost待機を含みkernel単体時間ではない。
allocatorとdriver全体/他常駐client、RAMは区別した。

初回の独立backward判定では、telemetryとwarm復元の最大weight差が
約1.80e-7 /1.83e-7となり、旧対旧1回からの上限約1.45e-7を超えた。
追加の旧対旧1回でも上限を説明できず、元の失敗は保持した。
係数・floorを広げる代わりに、同じ入力・RNG・開始stateでtorch/CNN/FlashAttention
backwardを決定的にした旧/telemetry/warmの3条件を追加診断し、
全weight・optimizerをbitwise照合した。既定backwardのRMS上限は維持し、
最大値の元判定が未成立であることをJSONに明記した。
本番の決定性設定や速度測定設定は変更していない。

## 本番復旧と非同期送信

元step **90923** の重みとoptimizerから、元の全データとCNN eps=1e-10を含む設定で一度だけ再開。 **step 90934**、有限loss **0.08489642**、942 named states restored / 0 fresh、194 FP32 CNN tensorsとfirst_optimizer_updateを確認した。変更は明示許可されたHF9項目だけで、元の非HF設定・sampleを照合した。

初期step **90923** は別途手動SDKで送信した。指定repoのsubdirectoryに1checkpoint、main履歴1commit、実file size/LFS SHA一致、既存public/manual-gatedの保持を確認。アップロード用copy・固定driveはない。固定stepのtraining特例は追加していない。HF容量表示の反映には最大36時間かかり得る。

通常のsave_everyによるstep **91000** の保存では、実際の独立CPU workerから自動送信した。送信完了確認時も本番はstep **91179** へ進行。元の手動90923 directory削除、新directory1個、main履歴1commit、保存model/LFS SHA一致を確認した。

本番workerの最初の実更新までは **311.257秒**。同期間のwhole-driver peakは **25647MiB**。この本番起動はcold保存で、以前とcursor/処理画像が違うため旧本番ログとの因果的な速度比較には使わない。

共有と個別owner、設定、障害時処理は[HF仕様](../guides/HF_CHECKPOINT_UPLOAD.md)、
[計画復元仕様](../guides/STARTUP_PLAN_RESTORE.md)、[prefill検証仕様](../guides/PRODUCTION_PREFILL_PROBES.md)。
数値・source・本番証跡JSON（非公開証跡）。
