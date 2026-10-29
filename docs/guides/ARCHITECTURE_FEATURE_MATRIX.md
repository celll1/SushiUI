# Architecture feature / integration matrix

Updated 2026-10-25. Main source census:20 generation architectures,19 training handlers. Iris and MOSS are merged into main; bounded acceptance is recorded in the [joint integration audit](../audits/IRIS_MOSS_MAIN_INTEGRATION_2026_10_22.md).

The table records registered native execution ports, not blanket GPU acceptance. Per-method precision, ownership, saved-topology and per-run refusals still apply through the API capability tables. Individual generation modes differ for image, video and audio models. See [MODEL_FACTS](MODEL_FACTS.md) for those contracts.

| Architecture | Generation | Training handler | DiT to U-Net rewiring port | Phase / multiscale regions | Native Control training |
|---|---|---|---|---|---|
| [Iris-3B](IRIS_3B_DESIGN.md) | Registered | Registered | Registered | No port | Standard / LLLite |
| [MOSS-Image](MOSS_IMAGE_DESIGN.md) | Registered | Registered | Registered | Registered | Image-token LLLite |
| SD1.5 | Registered | Registered | Native U-Net | No port | Standard / LLLite |
| SDXL | Registered | Registered | Native U-Net | No port | Standard / LLLite |
| Z-Image | Registered | Registered | Registered | No port | Refused |
| FLUX.2 | Registered | Registered | Registered | No port | Refused |
| Anima | Registered; [fixed shift](ANIMA_SAMPLING_SHIFT.md) | Registered; live/on-demand shift | Registered | Registered | Refused |
| Lens | Registered | Registered | Registered | No port | Refused |
| Ideogram 4 | Registered | Registered | Registered | No port | Refused |
| MiniT2I | Registered | Registered | Registered | No port | Refused |
| Krea 2 | Registered | Registered | Registered | No port | Refused |
| Qwen-Image 2.1 | Registered | Registered | Registered | No port | Refused |
| Ming-Image 0.1 | Registered | Registered | Registered | No port | Refused |
| LTX-2.3 | Registered | Registered | Registered | No port | Refused |
| ACE-Step | Registered | Registered | Registered | No port | Refused |
| MiniMax H3 | Registered | Registered | Registered | No port | Refused |
| minimax_music3 | Registered | Generation only | No port | No port | Refused |
| SenseNova U1.5 | Registered | Registered | Registered | No port | Refused |
| SenseNova SDXL Chimera | Registered | Registered | No port | No port | Refused |
| YuE2 | Registered | Registered | No port | No port | Refused |

Training handler registration does not imply every training method: YuE2 supports Phase-A planner LoRA and conditional dense-BF16 Full (semantic/NAR/audio-VAE remain refused); MiniMax Music 3 is generation-only. Chimera exposes stage-aware Full; SenseNova and quantized architecture merge boundaries remain in their design documents and served capability declarations.

[Iris / MOSS feature-by-feature implementation and main compatibility](../audits/IRIS_MOSS_MAIN_INTEGRATION_2026_10_22.md) distinguishes CPU, GPU and remaining browser/quality acceptance. Adapter algorithm/decomposition pairs remain owned by `backend/core/adapters/capability.py`.

The [whole-training census](TRAINING_SYSTEM_CENSUS.md) and [system audit](../audits/TRAINING_SYSTEM_AUDIT_2026_10_25.md) cover all registered handlers, central option declarations, shared/native lifecycle ownership and remaining GPU gates.

The merged-main fixed eight-case GPU batch passed: official Iris and MOSS
generation, Iris Full/LoRA save/latest continuation, MOSS LoRA/native Control
updates and28 tiny CUDA topology cases. This does not grant GPU acceptance to
every registered port or option composition in the table.

Production run185 was resumed from its original step11148 checkpoint and
optimizer, with942 named entries restored/0fresh and finite updates verified
through step11150; a later snapshot confirms step11238. Its configuration and
sample settings are unchanged. The joint audit retains schedule-remapping
warnings and the precise acceptance boundary.

Sources: `backend/core/model_loader.py::ModelType`, `backend/core/training/arch/__init__.py::ARCH_REGISTRY`, `backend/core/rewiring/capability.py`, the native Control factory, and `/api/v1/schema/arch-capabilities`.

## Shared sparse inference (2026-10-23)

The component-by-component implementation census and shared/individual ownership
are in [SHARED_SPARSE_ATTENTION.md](SHARED_SPARSE_ATTENTION.md). This is opt-in
inference approximation; training, text decoders, audio/codec/cross/masked paths
retain their exact contracts. The [bounded MOSS GPU acceptance](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md)
+records15 physical gates, official SFT timings/actual use, exact hot/fusion
+images and sparse/cache quality differences. This does not grant other
+architectures official-weight GPU acceptance. Shared and individual ownership
+and exclusion reasons are in the20-architecture census; options alone imply no use.

[2026-10-24 main publication and cleanup](../audits/MOSS_MAIN_PUBLICATION_2026_10_24.md) records latest-main compatibility,208 CPU passes, frontend checks, preserved assets and uninterrupted run185.


## Anima generation optimization (2026-10-24)

Anima native and saved residual/hybrid U-Net generation expose opt-in CFG batching, tensor-only pointwise fusion and bounded hot allocator reuse. Shared helpers own packing/arithmetic/memory policy; Anima owns admission, block placement and sampler lifecycle. All defaults remain OFF. The [implementation specification](ANIMA_GENERATION_OPTIMIZATION.md) records exclusions and ownership; [bounded real-weight GPU acceptance](../audits/ANIMA_GENERATION_OPTIMIZATION_2026_10_24.md) records speed, memory, exact fusion/reuse parity, CFG rounding differences and original production restoration. Other architectures do not activate these helpers implicitly.


ConvRot shared Linear/adapter/QKV/frozen-forward callers preserve existing architecture admission and native CUDA priority. Compatible selected Triton gains independent expanded launch tuning; no new mutable INT8 training capability. [Implementation and GPU scope](CONVROT_GEMM_TUNING.md).


## Multiscale CNN training numerics (2026-10-25)

| Architecture / graph | Shared implementation and boundary | Acceptance |
|---|---|---|
| Anima pooled2x2 coarse DiT + retained fine CNN | Nullable CNN epsilon ownership split and persisted coarse contribution scale, Full AdamW/8bit, no swap/groups; either residual or hybrid U-Net topology | CPU190 and UI87/type/build; same full942 trainables/moments, four128-update arms,24 canonical PNGs and original run185 resumed with selected epsilon. |
| MOSS-Image pooled multiscale CNN | Same FineResNet, scalar validation/installer and parameter-ID ownership; native conditioning/package ports remain separate | Shared CPU scope/refusal/reload evidence. No official-weight MOSS GPU/quality acceptance from this Anima trial. |
| Ordinary local/refiner/boundary CNNs and other architectures | Refused: no coarse/fine sum for scale; epsilon ownership/state continuation is not validated there | No blanket CNN or global optimizer change. |

Both options defaultnull. Legacy omitted scale is1; an explicit nonunit value
changes the forward and is restored from topology during generation. Epsilon
affects only CNN optimizer dynamics. Saved metadata, named-state fail-closed
guards and inherited nonunit scales are covered by CPU contracts.
The [implementation contract](CNN_SCALE_EPSILON_OPTIONS.md) explains shared versus
native ownership. The [four-arm audit](../audits/CNN_SCALE_EPSILON_COMPARISON_2026_10_25.md) records limits and actual
step63726 restoration; the [earlier diagnostic audit](../audits/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.md)
remains historical CNN194-only evidence. These short trials do not establish
long-run image-quality superiority or deterministic fresh CUDA backward.

## 学習機能の横断監査（2026-10-25）

全19 handler・method・24 feature group・414中央defaultの宣言と共有/native所有者を
[Training system census](TRAINING_SYSTEM_CENSUS.md)へ列挙した。
宣言の許可と公式weightの動作承認は別であり、全組合せのGPU承認表ではない。
[CPU監査](../audits/TRAINING_SYSTEM_AUDIT_2026_10_25.md) と
[GPU監査](../audits/TRAINING_SYSTEM_GPU_2026_10_25.md)に検証範囲と採否を記録した。
ordinary CUDA clipのscalar batchと正確なnorm再利用は共通BaseTrainer経路の改善。
fused/monitor/CPU/host/alias/cold/mixed phaseは元経路を保持し、YuE2専用loopや
standalone VAE/Tagger/Style/Captionerへ同じ最適化を適用したとは扱わない。

## Production prefill CPU candidate (2026-10-25)

The [production-prefill ownership specification](PRODUCTION_PREFILL_ANALYSIS.md)
records shared initial-file decode and workload summaries, with synchronous
online/video/reference/native fallbacks. Exact-upload FP32 input fingerprints
are limited to Anima/SD1.5/SDXL/Flux2 handlers that pass the staged tensor to the
codec; PIL-rebuilding and other paths retain actual-pixel hashing. This is a
separate-branch CPU candidate, not main or all-architecture GPU acceptance.
The [CPU audit](../audits/PRODUCTION_PREFILL_CPU_2026_10_25.md) and
[grouped GPU queue](../decisions/PRODUCTION_PREFILL_GPU_QUEUE.md) define the bounds.

## Persistent concept planning CPU candidate (2026-10-25)

The [derived planning specification](STARTUP_PLAN_RESTORE.md) adds shared,
validated count/epoch restore to the existing image concept paths. Fixed
preview geometry and current item bindings are required; packed provenance,
MOSS native journal ownership, dynamic preview geometry and unsupported inputs
retain their original planners. No video/audio or standalone trainer capability
is added. This separate-branch CPU acceptance is not deployed to run185/main;
the [physical queue](../decisions/STARTUP_PLAN_RESTORE_GPU_QUEUE.md) covers whole
restart speed, memory and actual-update equivalence before adoption.

## Shared checkpoint Hub publication

[HF checkpoint upload](HF_CHECKPOINT_UPLOAD.md) shares completed BaseTrainer bundles, with native YuE2/VAE notifications. Tagger/style/captioner are separate; official per-architecture GPU artifact acceptance remains bounded.

## Prefill / planning / Hub acceptance (2026-10-26)

[2026-10-26 GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md)にprefillの反復比較、計画のcold/warm復元、独立backward上限の未成立と決定的対照、共有/個別Hub保存と本番復旧を記録する。Animaの実証を全公式architectureへ外挿しない。

FLUX.2 and Z-Image generation/training previews share config-preserving flow schedule utilities, while model-specific mu/calibration remain native. CPU142 and fixed10 tiny CUDA cases pass; Z preview is accepted only with FP32-owned weights. Official-weight quality and BF16-owned Z updates remain unaccepted. See [flow sampling schedules](FLOW_SAMPLING_SCHEDULES.md).

### Optional concept history ordering and caption names

The shared concept planner's 15 supported image architectures now have opt-in
cumulative-exposure ordering and indexed script-aware literal caption matching.
These are CPU control-plane features, not blanket official-model GPU acceptance.
Native tiny Iris/MOSS continuation and registry/API refusal contracts are CPU tested.
MOSS online journals call the common priority stage before recording execution order.
Existing unsupported modalities remain refused. See
[specification and limits](CONCEPT_HISTORY_PRIORITY.md) and
[CPU audit](../audits/CONCEPT_HISTORY_PRIORITY_CPU_2026_10_28.md).

Concept history follow-up: [bounded CUDA acceptance](../audits/CONCEPT_HISTORY_PRIORITY_GPU_2026_10_28.md)
passed official Anima native/hybrid direct steps and four tiny MOSS trainer continuation
methods, including saved priority and NL membership. Implementation is merged to main;
run185 remains stopped. Defaults stay off/legacy. Other official architectures,
quality/convergence and whole-worker production acceptance are not implied.

[Concept production activation](../audits/CONCEPT_PRIORITY_PRODUCTION_RESUME_2026_10_28.md) verifies changed-data fresh-epoch admission and actual run185 updates with least_mean/word NL discovery. Shared seam guards preserve pending-runtime/journal refusals; no broader official-model acceptance is added.

Anima Full/LoRA/ReLoRA checkpoints record their external TE's
[portable identity](PORTABLE_TE_PROVENANCE.md); generation/resume prefer exact
local content and require explicit selection when unavailable. This has CPU,
frontend-build and real-file hash evidence, not production publication or GPU
generation acceptance. The common index is reusable; other training handlers have
not all migrated to this reference contract.


### CPU改善作業ブランチの共通queue admission

通常画像/動画/音声/画像理解の13生成routeは、任意のqueued-model identity headerと
既存lifecycle gateを共用する。model/component revisionとbackend起動identityを比較する
architecture非依存の仕組みで、各モデルの生成能力・optimizer/学習対応を変更するものではない。
training-preview/upscale/専用Iris downstreamは既存の資源契約を維持する。
CPU279＋6 subtests、frontend120/型/分離buildが成功した。main/稼働backendへ未反映で、
公式weight/GPU/browser受入とは区別する。
[仕様](CPU_IMPROVEMENTS_IMPLEMENTATION.md)／
[監査](../audits/CPU_IMPROVEMENTS_2026_10_29.md)／
[公開後gate](../decisions/CPU_IMPROVEMENTS_EXTERNAL_GATES_2026_10_29.md)。


### CPU control-plane保存の共通化

TrainingMetricsのBase/VAE writerはscalar mergeを共有し、各callerのnullable/timestamp/store policyを維持する。
dataset reorder/replaceはarchitecture非依存の有界caption transactionを共有する。
GPU taggerの推論自体や各architectureの学習能力を追加承認する変更ではない。
CPU409＋6 subtests/frontend121/型/分離buildで受入した作業ブランチであり、main/稼働workerは未更新。
[仕様](CPU_IMPROVEMENTS_IMPLEMENTATION.md)／[監査](../audits/CPU_IMPROVEMENTS_2026_10_29.md)。


### CPU改善の最終受入 — 2026-10-30

| 機能層 | 共通/個別 | 今回の証拠 | 公開/実機 |
|---|---|---|---|
| registry/能力/表示名 | ModelType20とtraining registry19。Music3は生成専用 | 実import/census/能力表coverage。Music3表示名を補完 | 宣言であり公式weightの承認ではない |
| scalar履歴/API | shared sampler・metadata service。Base/VAE writerは個別policy | legacy/run-owned、疎値、RNG/cursor/named状態、FIFO/failure | 稼働worker採用と全体throughputはT1 |
| dataset管理/UI | query/preview/caption transactionと表示roleを共有 | 合成DB/sidecar/画像byte/CSS、rollback/取消/Unicode | browser B1、実datasetは別承認 |
| 生成共通制御 | image transport/identity/cancel共通、各modality数値は個別 | 32golden/13header/parallel admission/旧client | G1/G2で実pipelineとTEを確認 |
| 公開状態 | checkoutとobserved schema、実装/worker/browserを別軸 | read-only CLI、誤昇格防止、5defaults比較 | schema一致で公開済とは判定しない |

最終CPU548＋6 subtests/32files、frontend123/型/分離build/CSS27。
sourceの公開、各official-modelのGPU品質/速度を追加承認する表ではない。
[17項目対応表](../audits/CPU_IMPROVEMENTS_ACCEPTANCE_2026_10_30.md)／
[readiness](CPU_READINESS.md)／[後日のgate](../decisions/CPU_IMPROVEMENTS_EXTERNAL_GATES_2026_10_29.md)。
