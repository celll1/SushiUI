# 学習再開の初期化計時とCPU計画

## 所有箇所と適用境界

| 処理 | 所有・共通化 | 理由・境界 |
|---|---|---|
| host計時 | `backend/core/training/startup_timing.py` | 標準ライブラリのみ。workerが有効化し、共有BaseTrainerの初回有限optimizer更新で終了する。CUDA同期・tensor参照・API default追加は行わない。 |
| imports/config・dataset/caption | `train_runner.py` | 既存workerに構造化ログを加える。readyはtime import直後からログ設定終了までの経過時間で、純粋なimport時間ではない。 |
| model・fingerprint・optimizer/checkpoint | BaseTrainerの既存method | 各所有methodを計時し、ロードや厳密再開の判定を共有処理のまま維持する。model_componentsはloaderが所有する構造復元を含む。 |
| concept件数 | `concept_batch_order.py` | 分類・source schedule・multiplicityを完全な実行計画と共有。replay=0かつpacking=offではoccurrence実体・caption view・実行digestの構築を省く。実行用plan/stateは従来どおり生成する。 |
| 固定geometry preview | `count_concept_epochs` + BaseTrainer | 同一preview内で、cropなし・bucket mode=max（またはbucketなし）のgeometryを1回化。random modeと動的cropは毎epochの準備/RNG消費を維持。別preview/再起動へ持ち越す新候補は[派生計画復元](STARTUP_PLAN_RESTORE.md)で別途検証する。 |
| replay / tail packing | 完全な既存plannerへ委譲 | 並び・重複source・packing開始cursorが件数に影響するため。近似の件数や無条件ceilへの置換はしない。 |
| MOSS curriculum / online | 既存の専用count/journal owner | geometry・注入・curriculumが個別契約を持つため、BaseTrainerの既存delegateを維持。 |
| crop precompute | CropPlanner既存method | 計時のみ追加。既存のepoch/item sampling・fingerprint仕様は変えない。 |
| disk/swap prefill | 共有BaseTrainerの既存領域 | encoder/latent計時には既存のresidency移動・復元を含む。Ming等の専用prefillはこのspanで網羅できず、追加の個別計時はGPU acceptanceで必要なら判断する。 |

concept countの共通実装は対応済み画像アーキテクチャの共有ループに適用する。動画/音声、YuE2のtoken-native loop、独立VAE/tagger/style trainerへconcept機能や初回更新計時を新たに約束するものではない。worker側のmetadata計時があっても、native loopの初回更新まで測れたとは扱わない。

## ログの読み方

`##SUSHI_STARTUP## `に続くJSONはUTC、worker開始からのwall/process CPU秒、phase、begin/end、深さ、成否を含む。終了spanの`wall_s`と`process_cpu_s`はinclusiveであり、親子spanを足して総時間にしない。非同期CUDA呼び出しもhostから見た時間で、純粋なGPU実行時間ではない。phaseには画像path・caption・config値を含めない。ログ書込エラーは学習の例外を隠さず、cancel/errorはそのまま伝播する。

```powershell
venv/Scripts/python.exe tools/report_training_startup.py <WORKER_LOG> --output <REPORT_JSON>
venv/Scripts/python.exe tools/benchmark_training_startup.py --items 12000 --epochs 3 --repeats 3 --output <CPU_REPORT_JSON>
```

`first_optimizer_update`は既存の成功したoptimizer更新カウンターを進めた後の有限lossで一度だけ記録する。initializing中の古いstepや最初のtraining progress tickは代用しない。ready・end spanが欠ける古いログから、処理別の正確な時間を復元できたとは扱わない。

## GPU検証手順と実績

1. **最小構成の再開対照**: run185と同じHybrid U-Net/CNN構造、保護した同一起点weights/named optimizer、CNN epsilon=1e-10・194 FP32 tensorsを使う専用派生run。最小限の代表データで旧/新を交互に測り、各host span・RAM/VRAM・first update時間、942 restored/0 freshと厳密admissionを確認する。実画像をagentが開く場合だけ、事前に現在のrating:generalとexact source pathを証跡化する。
2. **prefill/転送の内訳**: 元のtext/latent modeとswap intervalで、VAE/TE計算、weights/momentsの退避・復元、disk cache warm/coldを区別する。CUDA event等の物理計時は検証job内のみ。今回の通常ログには強制同期を加えない。
3. **本番規模の確認と最終復旧**: metadata/caption/config/seed/bucket fingerprintとbatch counts・順序・RNGの一致を照合する。未検証の全trajectory bitwise一致は約束しない。追加修正が必要なら一つの停止枠で実装→検証を完結し、最後に元の全dataset/YAML/sample/epsilonで一度だけ本番再開する。元checkpoint/moments、942 restored/0 fresh、有限の実更新を2回以上確認する。subsetだけの更新は本番復旧の証拠にしない。

この手順の後続GPU実績、数値許容範囲、最終本番復旧の状態は[GPU監査](../audits/TRAINING_STARTUP_GPU_2026_10_25.md)を参照。先行CPU段階からの追加承認で一括実行した。

分類のpreview内再利用と初回prefillの転送統合は[共有/個別の実装仕様](CONCEPT_PREFILL_STARTUP.md)を参照。後続の[concept/prefill GPU監査](../audits/CONCEPT_PREFILL_GPU_2026_10_25.md)に別の一括受入、VRAM・数値差、本番復旧の状態を記録する。

## Prefill / planning / Hub acceptance (2026-10-26)

[2026-10-26 GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md)にprefillの反復比較、計画のcold/warm復元、独立backward上限の未成立と決定的対照、共有/個別Hub保存と本番復旧を記録する。Animaの実証を全公式architectureへ外挿しない。
