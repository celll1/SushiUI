# Prefill・計画復元・HF保存のGPU受入（2026-10-26）

物理検証source `bcd258f12699f88342e1b94a56d6f475af663d00`、共通開始step 90923。
固定prefill13条件と計画5条件、必要時の旧旧校正だけを同じ停止枠で実行した。
HF送信はquiet計測終了後に分離した。全probe子の終了とGPU解放を確認した。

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

初期step **90923** は別途手動SDKで送信し、元fileとremote LFS SHA/size一致、1checkpoint/1commit、public/manual-gated保持を確認した。固定stepのtraining特例は追加していない。本番再開・実更新と通常定期保存workerの実送信はこの時点で未確認。subset更新は本番復旧の証明ではない。

共有と個別owner、設定、障害時処理は[HF仕様](../guides/HF_CHECKPOINT_UPLOAD.md)、
[計画復元仕様](../guides/STARTUP_PLAN_RESTORE.md)、[prefill検証仕様](../guides/PRODUCTION_PREFILL_PROBES.md)。
数値・source・本番証跡JSON（非公開証跡）。
