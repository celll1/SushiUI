# Documentation map

This index lists the maintained, tracked documentation. See `docs/README.md`
for the tracking policy and the boundary between public documentation and
machine-local working material.

## Entry points

| Document | Purpose |
|---|---|
| [README.md](../../README.md) | Project overview and setup. |
| [AGENTS.md](../../AGENTS.md) | Repository rules and task router for coding agents. |
| [docs/README.md](../README.md) | Documentation taxonomy, privacy rules, and review checklist. |
| [docs/guides/DOC_MAP.md](DOC_MAP.md) | This detailed index. |

## Architecture and development guides

| Document | Purpose |
|---|---|
| [docs/guides/ARCHITECTURE_MAP.md](ARCHITECTURE_MAP.md) | Backend/frontend ownership map. |
| [docs/reference/architectures/](../reference/architectures/README.md) | Per-architecture components, load path, tensor contract, and hook points. |
| [docs/guides/REQUEST_LIFECYCLE.md](REQUEST_LIFECYCLE.md) | Generation request flow from frontend to persistence. |
| [docs/guides/ADD_A_PARAMETER.md](ADD_A_PARAMETER.md) | End-to-end parameter checklist. |
| [docs/guides/FRONTEND_VERIFICATION.md](FRONTEND_VERIFICATION.md) | Agent-run type-checks, isolated production builds and honest failure reporting. |
| [docs/guides/PROBE_ARTIFACT_LIFECYCLE.md](PROBE_ARTIFACT_LIFECYCLE.md) | Shared probe disk inventory, retention decisions, cleanup proposals and mandatory dry runs. |
| [docs/audits/FRONTEND_VERIFICATION_20261018.md](../audits/FRONTEND_VERIFICATION_20261018.md) | Frontend type/build baseline, successful source-repair acceptance and isolated-runner checks. |
| [docs/guides/ADD_A_MODEL_ARCHITECTURE.md](ADD_A_MODEL_ARCHITECTURE.md) | Architecture integration checklist. |
| [docs/guides/API_TESTING.md](API_TESTING.md) | Safe API verification procedures. |
| [docs/guides/ANIMA_PARTITION_TRAINING_DESIGN.md](ANIMA_PARTITION_TRAINING_DESIGN.md) | Anima partition/global-summary training with residual U-Net and target-native VAE IO, artifact tests and DRAM investigation. |
| [docs/guides/HYBRID_UNET_SSDIT.md](HYBRID_UNET_SSDIT.md) | Internal hybrid U-Net ssDiT graph/module foundation and its current integration boundary. |
| [docs/guides/DATABASE_MIGRATION.md](DATABASE_MIGRATION.md) | SQLite schema migration procedure. |
| [docs/guides/GENERATION_QUEUE_PROCESSOR.md](GENERATION_QUEUE_PROCESSOR.md) | Frontend queue ownership and dispatch invariants. |
| [docs/guides/DIT_REWIRING_DESIGN.md](DIT_REWIRING_DESIGN.md) | Implemented residual U-Net topology, artifact restoration, graph editor/acoustic export and GPU/CPU verification boundaries. |
| [docs/guides/DIT_ADAPTIVE_DETAIL_SKIP.md](DIT_ADAPTIVE_DETAIL_SKIP.md) | Shared conditional detail-skip gates, identity initialization, structural checkpoints and optimizer migration. |
| [docs/guides/DIT_EXECUTION_MEMORY.md](DIT_EXECUTION_MEMORY.md) | Token-grid checkpoint placement, execution-scoped memory calibration and transfer metrics. |
| [docs/audits/DIT_ADAPTIVE_DETAIL_SKIP_20261020.md](../audits/DIT_ADAPTIVE_DETAIL_SKIP_20261020.md) | CPU/GPU parity, backward checks and run184 introduction of adaptive boundary detail skips. |
| [docs/audits/ANIMA_GPU_PROBE_INCIDENT_20261020.md](../audits/ANIMA_GPU_PROBE_INCIDENT_20261020.md) | Concurrent diagnostic CUDA incident, surviving resume validation and stopped-training/CPU-render restrictions. |
| [docs/audits/ANIMA_PARENT_UNET_TRAINING_EFFICIENCY_20261020.md](../audits/ANIMA_PARENT_UNET_TRAINING_EFFICIENCY_20261020.md) | 6F16C6F timing/transfer evidence, execution-memory fixes, GPU checkpoint-placement tradeoffs and precision controls. |
| [docs/decisions/DIT_STRUCTURE_TRANSITIONS.md](../decisions/DIT_STRUCTURE_TRANSITIONS.md) | Mid-training token-grid/U-Net/flat transitions with shared DiT and named optimizer migration. |
| [docs/guides/NATIVE_DEPTH_CONVERSION.md](NATIVE_DEPTH_CONVERSION.md) | Native layer addition/removal, local/global repair, independent candidates and named optimizer/EMA continuity. |
| [docs/audits/NATIVE_DEPTH_CONVERSION_20261019.md](../audits/NATIVE_DEPTH_CONVERSION_20261019.md) | Native depth identity tests, full-weight compensation, overfitting findings and output-preservation limits. |
| [docs/audits/NATIVE_BLOCK_OPERATORS_20261020.md](../audits/NATIVE_BLOCK_OPERATORS_20261020.md) | Common packed/CNN block conversion, held-out generation preservation and matched GPU compute/memory measurements. |
| [docs/audits/DEPTH_LINEAR_FOLD_20261019.md](../audits/DEPTH_LINEAR_FOLD_20261019.md) | Analytical gated layer-removal compensation folded into existing MLP weights, fixed-seed matrices and held-out limits. |
| [docs/audits/DIT_STRUCTURE_TRANSITION_20261018.md](../audits/DIT_STRUCTURE_TRANSITION_20261018.md) | Anima step102624 conversion matrix, short full-parameter continuation and common-port verification. |
| [docs/guides/VAE_SWAP_SOURCE_GRID.md](VAE_SWAP_SOURCE_GRID.md) | Source-N/D VAE views across image/video/audio, output-preserving U-Net gates, refiner removal and new-port contracts. |
| [docs/decisions/VAE_SWAP_TARGET_CHANNEL_IO.md](../decisions/VAE_SWAP_TARGET_CHANNEL_IO.md) | Native target-channel spatial initialization, Anima execution port, precision and optimizer contracts. |
| [docs/audits/ANIMA_TARGET_CHANNEL_IO_20261019.md](../audits/ANIMA_TARGET_CHANNEL_IO_20261019.md) | Anima IO80-to-64 preservation and matched one-image learning control. |
| [docs/audits/ANIMA_RANDOM_NATIVE_20261019.md](../audits/ANIMA_RANDOM_NATIVE_20261019.md) | Random native64 Anima, legacy 1/4N geometry, frozen text conditioning and a one-image scratch-learning control. |
| [docs/audits/ANIMA_DIRECT_NATIVE_MIGRATION_20261019.md](../audits/ANIMA_DIRECT_NATIVE_MIGRATION_20261019.md) | Copied Anima133852 bridge/R removal, plain native64 IO, carried optimizer state and generation acceptance. |
| [docs/audits/ANIMA_OUTPUT_R_ANNEAL_20261019.md](../audits/ANIMA_OUTPUT_R_ANNEAL_20261019.md) | Native64 output-R transfer and retirement while retaining spatial/input coefficients. |
| [docs/audits/ANIMA_NATIVE_CLEAN_IO_20261019.md](../audits/ANIMA_NATIVE_CLEAN_IO_20261019.md) | Default saved80-to64 clean-prediction migration without output R, native clean loss and run184 continuation. |
| [docs/audits/ANIMA_CLEAN_VELOCITY_LOSS_CONTROL_20261019.md](../audits/ANIMA_CLEAN_VELOCITY_LOSS_CONTROL_20261019.md) | Matched native64 clean-head continuation with clean versus capped velocity-equivalent losses, zero-sigma policy and full-body generation controls. |
| [docs/audits/ANIMA_VELOCITY_PARENT_ROLLBACK_20261020.md](../audits/ANIMA_VELOCITY_PARENT_ROLLBACK_20261020.md) | Velocity rollback, N-preserved6F16C6F +SDXL-like continuation, added-path gradients/child features and analytical initialization candidates. |
| [docs/decisions/VAE_SWAP_ORIGINAL_GRID_INITIALIZATION.md](../decisions/VAE_SWAP_ORIGINAL_GRID_INITIALIZATION.md) | Experimental original-grid VAE initialization, codec-map limitations and function-preserving Anima token lifting before U-Net optimization. |
| [docs/audits/VAE_SWAP_CODEC_REFINEMENT_20261017.md](../audits/VAE_SWAP_CODEC_REFINEMENT_20261017.md) | Same-grid codec failure analysis, clean conversion vs generation controls, and GPU prediction/image parity for token lifting. |
| [docs/audits/VAE_SWAP_LIFT_UNET_20261017.md](../audits/VAE_SWAP_LIFT_UNET_20261017.md) | Bilinear/position/depth ablations and prediction/image preservation with a parent-aligned, nearest-delta Anima U-Net probe. |
| [docs/guides/ANIMA_PARENT_TOKEN_UNET_TRAINING.md](ANIMA_PARENT_TOKEN_UNET_TRAINING.md) | Production Anima parent-token U-Net defaults, Full FT/save/resume/sample paths, partition geometry and GPU update/reload verification. |

## Generation behavior

| Document | Purpose |
|---|---|
| [docs/guides/MODEL_FACTS.md](MODEL_FACTS.md) | Per-architecture generation, training, and adapter facts. |
| [docs/guides/CFG_UNCONDITIONAL_TRAINING.md](CFG_UNCONDITIONAL_TRAINING.md) | CFG and unconditional-training audit. |
| [docs/guides/FBCACHE.md](FBCACHE.md) | FBCache acceptance rules and video safeguards. |
| [docs/guides/NAG.md](NAG.md) | Normalized Attention Guidance behavior and hooks. |
| [docs/guides/SPECTRUM.md](SPECTRUM.md) | Spectrum forecasting behavior and constraints. |
| [docs/guides/MINIMAX_H3_HYBRID_LOADER_DESIGN.md](MINIMAX_H3_HYBRID_LOADER_DESIGN.md) | Current MiniMax-H3 hybrid-loader contract. |
| [docs/guides/MINIMAX_MUSIC3_DESIGN.md](MINIMAX_MUSIC3_DESIGN.md) | Current MiniMax Music 3 integration and refusal boundary. |
| [docs/guides/IRIS_3B_DESIGN.md](IRIS_3B_DESIGN.md) | Iris generation/training contracts, implementation tables, bounded evidence and remaining acceptance gates. |
| [docs/guides/IRIS_3B_TRAINING_OPTION_CENSUS.md](IRIS_3B_TRAINING_OPTION_CENSUS.md) | Exhaustive central training-default inventory with bounded Iris evidence and outstanding individual reviews. |
| [docs/guides/IRIS_3B_IMPLEMENTATION_PLAN.md](IRIS_3B_IMPLEMENTATION_PLAN.md) | Iris generation/training/UI plan and option feasibility evaluation. |
| [docs/audits/IRIS_3B_COMPLETION_AUDIT_2026_10.md](../audits/IRIS_3B_COMPLETION_AUDIT_2026_10.md) | P0–P8 reconciliation, aggregate frontend contract evidence and finite remaining acceptance gates. |
| [docs/audits/IRIS_3B_VISION_REFERENCE_FEASIBILITY_2026_10.md](../audits/IRIS_3B_VISION_REFERENCE_FEASIBILITY_2026_10.md) | Real tiny Qwen Vision/DeepStack-to-Iris flow feasibility, component guards and remaining reference-training implementation plan. |
| [docs/audits/IRIS_3B_REFERENCE_ENCODER_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_ENCODER_CPU_AUDIT_2026_10.md) | Actual Iris image-prefix processor/encoder foundation, CPU/native regression and open public artifact/training/generation gates. |
| [docs/audits/IRIS_3B_REFERENCE_ARTIFACT_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_ARTIFACT_CPU_AUDIT_2026_10.md) | Strict Iris Vision/decoder reference bundles, rollback, private CPU continuation and open public wiring gates. |
| [docs/audits/IRIS_3B_TRAINING_REFERENCE_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_TRAINING_REFERENCE_CPU_AUDIT_2026_10.md) | Iris shared caption/Full/MNT reference paths, nulls, image ownership, Vision gradients and pending public admission. |
| [docs/audits/IRIS_3B_FULL_VISION_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_FULL_VISION_CPU_AUDIT_2026_10.md) | Iris dense Full Vision optimizer/LR, EMA, private latest/pending continuation and complete weight budgeting. |
| [docs/audits/IRIS_3B_REFERENCE_LOADING_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_LOADING_CPU_AUDIT_2026_10.md) | Actual Iris native/decoder/reference source selection, immutable token budgets and API/YAML/gated UI contracts. |
| [docs/audits/IRIS_3B_REFERENCE_RESUME_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_RESUME_CPU_AUDIT_2026_10.md) | Iris Full reference conditioning/ownership state receipts, early semantic mismatch refusal and remaining public/content gates. |
| [docs/audits/IRIS_3B_REFERENCE_SAMPLING_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_SAMPLING_CPU_AUDIT_2026_10.md) | Actual Iris ordered-prefix conditioning, internal shared previews/PNG metadata, cache and ownership cleanup; public transport pending. |
| [docs/audits/IRIS_3B_SAMPLE_REFERENCE_TRANSPORT_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_SAMPLE_REFERENCE_TRANSPORT_CPU_AUDIT_2026_10.md) | Iris ordered sample prompt types, run-owned create/edit/live uploads and actual ASGI-to-preview CPU evidence; public flag/UI gates pending. |
| [docs/audits/IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md) | Public Full reference/Vision admission, actual runner/CPU continuation and ordered sample UI static evidence; GPU/generation gates remain. |
| [docs/audits/IRIS_3B_REFERENCE_GENERATION_LOADING_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_GENERATION_LOADING_CPU_AUDIT_2026_10.md) | Ordinary learned Vision bundle generation, single/sharded restoration and atomic multimodal TE override CPU evidence; image-prefix transport pending. |
| [docs/audits/IRIS_3B_REFERENCE_GENERATION_API_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_GENERATION_API_CPU_AUDIT_2026_10.md) | Ordered Iris multipart image-prefix generation in four operations, native promotion, PNG/gallery and UI static CPU receipt. |
| [docs/audits/IRIS_3B_SELECTIVE_REFERENCE_SOURCE_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_SELECTIVE_REFERENCE_SOURCE_CPU_AUDIT_2026_10.md) | Selective native Vision loading, meta-only decoder construction, real source formats and precision/ownership CPU evidence. |
| [docs/audits/IRIS_3B_REFERENCE_COMPOSITION_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_COMPOSITION_CPU_AUDIT_2026_10.md) | Ordered Qwen prefixes with dense Control companions, six adapter families, style/Reference Guide and request cleanup; bounded CPU evidence. |
| [docs/audits/IRIS_3B_PACKED_CONTROL_DECODER_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_PACKED_CONTROL_DECODER_CPU_AUDIT_2026_10.md) | Private FP8 Control decoder companions, borrowed Vision/original decoder ownership and bounded failure/precision CPU evidence. |
| [docs/audits/IRIS_3B_REFERENCE_ADAPTER_ARTIFACT_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_ADAPTER_ARTIFACT_CPU_AUDIT_2026_10.md) | Frozen Vision/image-prefix adapter declarations, export-generation oracles and weight/moment continuation CPU foundation; public admission pending. |
| [docs/audits/IRIS_3B_PUBLIC_REFERENCE_RELORA_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_PUBLIC_REFERENCE_RELORA_CPU_AUDIT_2026_10.md) | Public reference ReLoRA, complete conditioner bases, active-branch generation and shared continuation CPU evidence. |
| [docs/audits/IRIS_3B_PUBLIC_REFERENCE_LORA_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_PUBLIC_REFERENCE_LORA_CPU_AUDIT_2026_10.md) | Public frozen-Vision reference LoRA, shared samples/latest semantic continuation and frontend CPU evidence. |
| [docs/audits/IRIS_3B_REFERENCE_ADAPTER_BUDGET_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_ADAPTER_BUDGET_CPU_AUDIT_2026_10.md) | Saved reference-adapter budgets in four-operation HTTP generation, native borrowed views, immutable bundles and text-only/prefix refusal CPU evidence. |
| [docs/audits/IRIS_3B_GENERATION_SWAP_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_GENERATION_SWAP_CPU_AUDIT_2026_10.md) | Immutable Iris generation swap CPU transport evidence and open CUDA/encoder gates. |
| [docs/audits/IRIS_3B_STYLE_ATTENTION_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_STYLE_ATTENTION_CPU_AUDIT_2026_10.md) | Iris interwoven RoPE/GQA style attention foundation; public wiring is superseded by the generation audit. |
| [docs/audits/IRIS_3B_STYLE_GENERATION_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_STYLE_GENERATION_CPU_AUDIT_2026_10.md) | Public Iris RGB style generation/API/frontend contracts, CPU compositions and open GPU/browser acceptance. |
| [docs/audits/IRIS_3B_REFERENCE_GUIDE_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_REFERENCE_GUIDE_CPU_AUDIT_2026_10.md) | Public Iris RGB Reference Guide, ordered post-step blends, image transports and open GPU/browser acceptance. |
| [docs/audits/IRIS_3B_RGB_LOOP_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_RGB_LOOP_CPU_AUDIT_2026_10.md) | Iris typed float RGB loop cache, real API chaining, capacity/ownership and frontend boundaries. |
| [docs/audits/IRIS_3B_LOOP_GEOMETRY_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_LOOP_GEOMETRY_CPU_AUDIT_2026_10.md) | Loaded Iris axis-specific native/U-net grid, RGB loop scaling, API refusal and frontend static evidence. |
| [docs/audits/IRIS_3B_GENERATION_COMPILE_CPU_AUDIT_2026_10.md](../audits/IRIS_3B_GENERATION_COMPILE_CPU_AUDIT_2026_10.md) | Request-scoped Iris block compilation, actual CPU AOT graphs, fallback ownership and open Inductor/CUDA acceptance. |
| [docs/guides/MING_IMAGE_01_DESIGN.md](MING_IMAGE_01_DESIGN.md) | Implemented Ming Design/Layer integration contract, Qwen feature mapping, U-Net layout and unverified owner/GPU gates. |
| [docs/audits/MING_IMAGE_01_SOURCE_AUDIT.md](../audits/MING_IMAGE_01_SOURCE_AUDIT.md) | Pinned Ming source/configuration audit and provenance constraints; no GPU/API acceptance. |
| [docs/audits/MING_IMAGE_01_PARITY_AUDIT.md](../audits/MING_IMAGE_01_PARITY_AUDIT.md) | Source/wiring parity audit, CPU evidence, native differences and remaining owner/GPU acceptance. |
| [docs/audits/MING_IMAGE_01_DEPLOYMENT.md](../audits/MING_IMAGE_01_DEPLOYMENT.md) | Official ConvRot packages, main deployment, live Design/Layer UI inference, precision fixes and remaining quality limits. |
| [docs/legal/MING_IMAGE_01_PROVENANCE.md](../legal/MING_IMAGE_01_PROVENANCE.md) | File-level Ming vendoring licenses, upstream hashes and local modifications. |
| [docs/guides/QWEN_IMAGE_21_DESIGN.md](QWEN_IMAGE_21_DESIGN.md) | Qwen-Image 2.1 artifacts, generation/editing, training, quantization, and implementation gates. |
| [docs/guides/QWEN_IMAGE_21_GUIDANCE_LOSS.md](QWEN_IMAGE_21_GUIDANCE_LOSS.md) | Experimental mixed ordinary/guidance-target Qwen training objective and validation gate. |
| [docs/decisions/GUIDANCE_LOSS_GENERALIZATION.md](../decisions/GUIDANCE_LOSS_GENERALIZATION.md) | Architecture-independent guidance-target loss: core module, arch contract, canonical keys and per-arch rollout. |
| [docs/guides/QWEN_IMAGE_21_BRANCH_LORA_DESIGN.md](QWEN_IMAGE_21_BRANCH_LORA_DESIGN.md) | Proposed Qwen conditional/empty-branch LoRA separation, loss routing, negative-prompt policy, and checkpoint contract. |
| [docs/guides/QWEN_IMAGE_21_BRANCH_LORA_EVALUATION.md](QWEN_IMAGE_21_BRANCH_LORA_EVALUATION.md) | Paired Run 156 CFG branch-rollout plan and subsequent split-adapter acceptance gates. |
| [docs/guides/QWEN_IMAGE_21_PARTITIONED_TRAINING_DESIGN.md](QWEN_IMAGE_21_PARTITIONED_TRAINING_DESIGN.md) | Proposed complete-coverage partitioned training for Qwen-Image 2.1, including adaptive feasibility, optional halo, and validation gates. |
| [docs/guides/QWEN_IMAGE_21_PARTITIONED_GENERATION_DESIGN.md](QWEN_IMAGE_21_PARTITIONED_GENERATION_DESIGN.md) | Partitioned generation design, visual layouts, ordinary-path cost boundary, and implemented full-FT global-adapter checkpoint foundation. |
| [docs/reference/architectures/sensenova_sdxl_chimera.md](../reference/architectures/sensenova_sdxl_chimera.md) | Implemented Chimera component, tensor, generation, training, and constraint reference. |
| [docs/guides/SENSENOVA_SDXL_CHIMERA_DESIGN.md](SENSENOVA_SDXL_CHIMERA_DESIGN.md) | Chimera architecture contract, bootstrap workflow, and remaining measured acceptance gates. |
| [docs/guides/SENSENOVA_SDXL_CHIMERA_V2_DESIGN.md](SENSENOVA_SDXL_CHIMERA_V2_DESIGN.md) | Accepted v2 endpoint-observable path, analytic skip, residual target, versioning, and implementation gates. |
| [docs/guides/SENSENOVA_SDXL_CHIMERA_V3_DESIGN.md](SENSENOVA_SDXL_CHIMERA_V3_DESIGN.md) | Implemented format-4 polar path, tangent-only CFG, learned radial flow, one-NFE polar solver, and pending measured acceptance gates. |
| [docs/guides/SENSENOVA_SDXL_CHIMERA_V4_DESIGN.md](SENSENOVA_SDXL_CHIMERA_V4_DESIGN.md) | Proposed resolution-calibrated difficulty time, measured motivation, provisional v3 sampling response, and implementation gates. |
| [docs/decisions/SENSENOVA_TEXT_OUTPUT_DESIGN.md](../decisions/SENSENOVA_TEXT_OUTPUT_DESIGN.md) | Implemented SenseNova text-output and mixed-objective contract. |

## Training and data

[Training Edit Config preservation audit](../audits/TRAINING_CONFIG_EDIT_PRESERVATION.md)
records restore/transport and asynchronous-default repairs with regression scope.

Frozen VAE encode batching assessment (all training architectures, Ming GPU
measurements and proposed independent configuration):
[VAE_ENCODE_BATCHING_ASSESSMENT.md](../audits/VAE_ENCODE_BATCHING_ASSESSMENT.md).

Shared training memory/iteration audit and equivalent snapshot fixes:
[TRAINING_MEMORY_OVERHEAD_2026-10-05.md](../audits/TRAINING_MEMORY_OVERHEAD_2026-10-05.md).

| Document | Purpose |
|---|---|
| [docs/reference/DATASETS.md](../reference/DATASETS.md) | Dataset formats and validation requirements. |
| [docs/plans/DATASET_WORKSPACE_REFACTOR_PLAN_2026-09.md](../plans/DATASET_WORKSPACE_REFACTOR_PLAN_2026-09.md) | Dataset persistence, workspace, preview, and training-snapshot migration plan. |
| [docs/guides/DYNAMIC_CROP_BUCKETING.md](DYNAMIC_CROP_BUCKETING.md) | Epoch-dynamic crop and bucket behavior. |
| [docs/guides/SDXL_REGULARIZATION.md](SDXL_REGULARIZATION.md) | SD/SDXL regularization behavior. |
| [docs/guides/SENSENOVA_TRAINING_DESIGN.md](SENSENOVA_TRAINING_DESIGN.md) | SenseNova training contract and measured validation boundary. |
| [docs/guides/TAGGER.md](TAGGER.md) | Legacy WD and trainable SigLIP2 tagger ownership, safety, and resume contracts. |
| [docs/plans/COMPACT_CAPTIONER_DESIGN_2026-10.md](../plans/COMPACT_CAPTIONER_DESIGN_2026-10.md) | SigLIP2 captioner foundation and remaining training/API/quality gates; FoveaTag integration remains a future plan after main integration. |
| [docs/plans/CONCEPT_BATCH_ORDER_DESIGN_2026-09.md](../plans/CONCEPT_BATCH_ORDER_DESIGN_2026-09.md) | Character/Artist concept batch ordering, caption matching, replay, and resume contract. |
| [CONCEPT_SAMPLE_EXPOSURES.md](CONCEPT_SAMPLE_EXPOSURES.md) | Local sample exposure multipliers, caption/buffer ownership, versioned resume and GAS persistence. |
| [docs/plans/RESUME_DATASET_REBASE_DESIGN_2026-09.md](../plans/RESUME_DATASET_REBASE_DESIGN_2026-09.md) | Proposed mid-epoch batch-plan revision after adding or deselecting training datasets. |
| [docs/plans/STYLE_EMBEDDING_DESIGN_2026-09.md](../plans/STYLE_EMBEDDING_DESIGN_2026-09.md) | Standalone artist-supervised style encoder: training, HSIC comparison, UI, and CPU inference; generation conditioning remains planned. |
| [docs/decisions/TRAINING_RUN_STORAGE_V2.md](../decisions/TRAINING_RUN_STORAGE_V2.md) | Central catalogue and per-run database contract. |
| [docs/guides/INT8_CONVROT_TRAINING_DESIGN.md](INT8_CONVROT_TRAINING_DESIGN.md) | INT8 ConvRot investigation and measurements. |
| [docs/guides/FULL_PARAMETER_CHECKPOINT_EXPORT_DESIGN.md](FULL_PARAMETER_CHECKPOINT_EXPORT_DESIGN.md) | Architecture-neutral separation of exact training checkpoints and optional quantized inference exports. |
| [docs/guides/LR_SCHEDULER_DESIGN.md](LR_SCHEDULER_DESIGN.md) | Learning-rate schedule controls and measured limits. |
| [docs/guides/TRAINING_LIVE_SAMPLE_SETTINGS.md](TRAINING_LIVE_SAMPLE_SETTINGS.md) | Training Monitor sample settings that apply to future images during a live run. |
| [docs/guides/TRAINING_DIAGNOSTICS_AND_AUXILIARY_LOSSES.md](TRAINING_DIAGNOSTICS_AND_AUXILIARY_LOSSES.md) | Shipped diagnostics and auxiliary losses. |
| [docs/guides/TIMESTEP_DISTRIBUTION_MORPH_DESIGN.md](TIMESTEP_DISTRIBUTION_MORPH_DESIGN.md) | Morphing the timestep distribution across a resume: design and where it lives. |
| [docs/guides/ADAPTIVE_TIMESTEP_DESIGN.md](ADAPTIVE_TIMESTEP_DESIGN.md) | Metric-driven flow-timestep adaptation: log-SNR bins, safety bounds, resume state, and support boundary. |
| [docs/guides/CONVERGENCE_PHASE1_SENSENOVA.md](CONVERGENCE_PHASE1_SENSENOVA.md) | SenseNova diagnostic measurements. |
| [docs/guides/SENSENOVA_LATENT_REFINER_DESIGN.md](SENSENOVA_LATENT_REFINER_DESIGN.md) | Implemented local refiner for latent SenseNova: attach/resume and generation contracts; matched quality/convergence gate remains pending. |
| [docs/decisions/LOCAL_LATENT_REFINER_DESIGN.md](../decisions/LOCAL_LATENT_REFINER_DESIGN.md) | Common target-grid residual contract: native prediction/clock ports, image/video/audio axes, leak-free inputs and resume; common core and first Anima port implemented experimentally. |
| [docs/decisions/ANIMA_LOCAL_LATENT_REFINER_DESIGN.md](../decisions/ANIMA_LOCAL_LATENT_REFINER_DESIGN.md) | Experimental Anima external-velocity port, patch-2 profiles, numerical costs and pending matched quality gate. |
| [docs/audits/LOCAL_LATENT_REFINER_IMPLEMENTATION.md](../audits/LOCAL_LATENT_REFINER_IMPLEMENTATION.md) | Local-refiner implementation scope, CPU/GPU verification, measured overhead and remaining acceptance limits. |
| [docs/guides/LYCORIS_ADAPTER_DESIGN.md](LYCORIS_ADAPTER_DESIGN.md) | Current adapter subsystem contract. |
| [docs/guides/CONDITIONING_ADAPTER_TRAINING.md](CONDITIONING_ADAPTER_TRAINING.md) | Shared conditioning-bridge train/LR controls, architecture inventory, and exclusions. |
| [docs/guides/VAE_TRAINING.md](VAE_TRAINING.md) | VAE decoder training contract. |
| [docs/guides/VAE_DECODE_BEHAVIOR.md](VAE_DECODE_BEHAVIOR.md) | VAE tiled-decode behavior and measured non-locality. |
| [docs/guides/VAE_TRAINING_RESOLUTION.md](VAE_TRAINING_RESOLUTION.md) | VAE crop/resolution semantics and measurements. |
| [docs/guides/VAE_SWAP_MIGRATION_DESIGN.md](VAE_SWAP_MIGRATION_DESIGN.md) | Implemented VAE replacement and compatibility contract. |
| [docs/decisions/VAE_SWAP_SAMPLING_METHOD.md](../decisions/VAE_SWAP_SAMPLING_METHOD.md) | Proposed sampling profiles after VAE replacement; separates integration error from learned-field quality. |
| [docs/decisions/VAE_SWAP_BRIDGE_REDESIGN.md](../decisions/VAE_SWAP_BRIDGE_REDESIGN.md) | Full-passthrough bridge, learnable latent IO and training-scale calibration decision and validation record. |
| [docs/decisions/VAE_SWAP_NOISE_LEAK.md](../decisions/VAE_SWAP_NOISE_LEAK.md) | Revised Anima Gaussian-alignment contract: input and output noise estimated from the current external noisy latent. |
| [docs/decisions/VAE_SWAP_NOISE_LEAK_PORTING.md](../decisions/VAE_SWAP_NOISE_LEAK_PORTING.md) | Plan to port the revised two-sided noise contract to the remaining VAE-swap architectures. |
| [docs/audits/ANIMA_VAE_SWAP_DETAIL_FINDINGS_20261018.md](../audits/ANIMA_VAE_SWAP_DETAIL_FINDINGS_20261018.md) | Pre-test snapshot of the Anima swap detail problem, evidence boundaries, hypotheses and one-image overfit prerequisites. |
| [docs/audits/ANIMA_ONE_IMAGE_OVERFIT_20261018.md](../audits/ANIMA_ONE_IMAGE_OVERFIT_20261018.md) | One-image Full FT, held-out denoising, pure T2I, frozen VAE and BF16/FP32 inference controls, with protected production resume. |
| [docs/audits/ANIMA_ONE_IMAGE_ND_CONTROL_20261018.md](../audits/ANIMA_ONE_IMAGE_ND_CONTROL_20261018.md) | Matched low-N/preserved-N one-image Anima learning, initialization parity, child-token differentiation and trained-lift removal controls. |
| [docs/audits/ANIMA_PARENT_LIFT_LR_CONTROL_20261018.md](../audits/ANIMA_PARENT_LIFT_LR_CONTROL_20261018.md) | Isolated 10x learning rate for parent-lift input and phase parameters, with matched initialization, one-image learning and inference ablations. |
| [docs/audits/ANIMA_FP32_TRAINING_CONTROL_20261018.md](../audits/ANIMA_FP32_TRAINING_CONTROL_20261018.md) | Completed FP32-weight/FP32-training Anima swap overfit control, common inference precision, remaining detail artifacts and optimizer-quantization limits. |
| [docs/audits/ANIMA_ORIGINAL_FP32_OVERFIT_20261018.md](../audits/ANIMA_ORIGINAL_FP32_OVERFIT_20261018.md) | Original-Anima FP32 control, valid 300-update matrices, and the pause-control failure that lost the unsaved 560-update weights. |
| [docs/audits/ANIMA_BRIDGE_GAIN_CONTROL_20261018.md](../audits/ANIMA_BRIDGE_GAIN_CONTROL_20261018.md) | Output-bridge frequency gains, actual prediction-error projections and path decomposition, with a bounded-gain learning control and safe probe checkpoints. |
| [docs/audits/ANIMA_EXPERIMENT_ARTIFACT_GIT_AUDIT_20261018.md](../audits/ANIMA_EXPERIMENT_ARTIFACT_GIT_AUDIT_20261018.md) | Teacher-image exclusion audit of current files and reachable Git objects, including an isolated local recovery-tree exception. |
| [docs/audits/ANIMA_VAE_SWAP_DETAIL_THEORY_20261018.md](../audits/ANIMA_VAE_SWAP_DETAIL_THEORY_20261018.md) | Static/theoretical analysis of run 184 detail loss: affine equivalence of the bridges, half-resolution source view, IO gain and body drift measurements, candidate remedies. |
| [docs/audits/VAE_SWAP_SAMPLING_METHOD_VALIDATION_2026-10.md](../audits/VAE_SWAP_SAMPLING_METHOD_VALIDATION_2026-10.md) | CPU oracle and bounded Anima/Qwen VAE inference validation; long-training acceptance deferred. |
| [docs/audits/ANIMA_CLEAN_SAMPLING_20261018.md](../audits/ANIMA_CLEAN_SAMPLING_20261018.md) | Frozen Anima checkpoint comparison of 40/80/160 Euler steps and clean-tail refinement during continued training. |
| [docs/audits/ANIMA_ARTIFACT_ATTRIBUTION_20261018.md](../audits/ANIMA_ARTIFACT_ATTRIBUTION_20261018.md) | Frozen run184 teacher VAE reconstructions, learned bridge capacity, denoising errors and held-out output-readout controls. |
| [docs/audits/ANIMA_NORMALIZED_HEAD_CAPACITY_20261018.md](../audits/ANIMA_NORMALIZED_HEAD_CAPACITY_20261018.md) | Teacher-target witnesses through the actual frozen LayerNorm/AdaLN/head/bridge, including BF16 and CPU/CUDA prior parity. |
| [docs/audits/ANIMA_TRAINING_RESIZE_20261018.md](../audits/ANIMA_TRAINING_RESIZE_20261018.md) | Run184 image-to-bucket census, exact pre-VAE pixel checks, enlargement, aspect distortion and metadata caveats. |
| [docs/audits/VAE_SWAP_TARGET_INDEPENDENCE_20261018.md](../audits/VAE_SWAP_TARGET_INDEPENDENCE_20261018.md) | Teacher/clean-target independence in low-N and parent-grid Anima; legacy pixel-patch training refusal. |
| [docs/audits/ANIMA_OWNER176_BRIDGE_CAPACITY_2026-10.md](../audits/ANIMA_OWNER176_BRIDGE_CAPACITY_2026-10.md) | Actual learned bridge updates, fixed convolution capacity and normalized output-head limitations. |
| [docs/audits/ANIMA_OWNER176_FULL_PASSTHROUGH_LEARNING_2026-10.md](../audits/ANIMA_OWNER176_FULL_PASSTHROUGH_LEARNING_2026-10.md) | New direct-path gradient/update evidence and a measured BF16 bridge-bias stagnation case. |
| [backend/core/training/API_REFERENCE.md](../../backend/core/training/API_REFERENCE.md) | Training API reference. |
| [backend/core/training/TRAINING_PARAMS_GUIDE.md](../../backend/core/training/TRAINING_PARAMS_GUIDE.md) | Training parameters and configuration. |
| [backend/core/training/MODEL_ARCHITECTURES.md](../../backend/core/training/MODEL_ARCHITECTURES.md) | Per-architecture training internals. |
| [backend/core/training/adapters/MODEL_ADAPTER_DESIGN.md](../../backend/core/training/adapters/MODEL_ADAPTER_DESIGN.md) | Model-adapter pattern. |
| [backend/core/training/INT8_W8A8_TRAINING_GATE.md](../../backend/core/training/INT8_W8A8_TRAINING_GATE.md) | Registered quantized-training gates and results. |

## Memory and attention

| Document | Purpose |
|---|---|
| [backend/core/docs/ATTENTION_PROCESSORS.md](../../backend/core/docs/ATTENTION_PROCESSORS.md) | Attention backend selection. |
| [backend/core/memory_management/README.md](../../backend/core/memory_management/README.md) | Block swap and memory-management overview. |
| [backend/core/memory_management/RING_BUFFER_OPTIMIZER.md](../../backend/core/memory_management/RING_BUFFER_OPTIMIZER.md) | Optimizer-state residency mechanism. |
| [docs/plans/DIT_PARTITION_MEMORY_EXECUTION_PLAN_2026-09.md](../plans/DIT_PARTITION_MEMORY_EXECUTION_PLAN_2026-09.md) | Separates activation prediction, offload, batch reduction, checkpoint depth, and quantized-base prefetch. |
| [backend/core/training/optimizers/RINGBUFFER_OPTIMIZERS.md](../../backend/core/training/optimizers/RINGBUFFER_OPTIMIZERS.md) | Ring-buffer optimizer contracts. |
| [docs/audits/ATTENTION_ARCHITECTURE_RESEARCH_2026-09.md](../audits/ATTENTION_ARCHITECTURE_RESEARCH_2026-09.md) | Attention control-plane audit and dense/sparse acceleration roadmap through 2026-09. |
| [docs/audits/ANIMA_OWNER176_ATTENTION_PRECISION_2026-10.md](../audits/ANIMA_OWNER176_ATTENTION_PRECISION_2026-10.md) | Real Anima partition-loss attention gradients against FP64; FA2/SDPA and global-adapter BF16 precision. |
| [docs/audits/SOL_ATTN_GPU_VALIDATION_2026-09.md](../audits/SOL_ATTN_GPU_VALIDATION_2026-09.md) | Sol-Attn correctness, synthetic GPU measurements, and remaining full-H3 quality gate. |
| [docs/audits/ACTIVATION_DISPATCH_ARCH_COVERAGE_REPORT_2026-09.md](../audits/ACTIVATION_DISPATCH_ARCH_COVERAGE_REPORT_2026-09.md) | Static coverage and architecture boundaries. |
| [docs/audits/ACTIVATION_DISPATCH_GPU_VALIDATION_SUMMARY_2026-09.md](../audits/ACTIVATION_DISPATCH_GPU_VALIDATION_SUMMARY_2026-09.md) | Scope of completed GPU validation. |
| [docs/audits/MINIMAX_H3_ACTIVATION_DISPATCH_GPU_RESULT_2026-09.md](../audits/MINIMAX_H3_ACTIVATION_DISPATCH_GPU_RESULT_2026-09.md) | Measurements and limitations. |
| [docs/audits/UNIFIED_OFFLOAD_TRANSFER_VALIDATION_2026-09.md](../audits/UNIFIED_OFFLOAD_TRANSFER_VALIDATION_2026-09.md) | Completed common-engine validation. |
| [docs/audits/SENSENOVA_UND_BRANCH_DISCRIMINATION.md](../audits/SENSENOVA_UND_BRANCH_DISCRIMINATION.md) | Prompt-detail discrimination measurement. |
| [docs/audits/TAGGER_REFACTOR_PLAN_2026-09.md](../audits/TAGGER_REFACTOR_PLAN_2026-09.md) | Tagger correctness, usability, and equivalent-refactor plan. |
| [docs/audits/HIGH_RES_TAGGER_ARCHITECTURE_RESEARCH_2026-09.md](../audits/HIGH_RES_TAGGER_ARCHITECTURE_RESEARCH_2026-09.md) | High-resolution tagger research, FoveaTag proposal, licensing assessment, and measurement gates. |

## API, tools, and subapps

| Document | Purpose |
|---|---|
| [backend/api/WS_PROTOCOL.md](../../backend/api/WS_PROTOCOL.md) | WebSocket progress protocol. |
| [backend/backups/README.md](../../backend/backups/README.md) | Backup directory conventions. |
| [examples/api/README.md](../../examples/api/README.md) | API example scripts and measurement gates. |
| [subapps/aesthetic_scorer/README.md](../../subapps/aesthetic_scorer/README.md) | Aesthetic scorer overview. |
| [subapps/aesthetic_scorer/USAGE.md](../../subapps/aesthetic_scorer/USAGE.md) | Aesthetic scorer usage. |
| [subapps/fp8_quantize/README.md](../../subapps/fp8_quantize/README.md) | FP8 checkpoint quantizer. |
| [subapps/layer_pruning/README.md](../../subapps/layer_pruning/README.md) | Layer-pruning utility. |

## Legal and agent support

| Document | Purpose |
|---|---|
| [docs/audits/DOCUMENTATION_HYGIENE_2026-09.md](../audits/DOCUMENTATION_HYGIENE_2026-09.md) | Publication-boundary audit and cleanup plan. |
| [docs/legal/THIRD_PARTY_PROVENANCE.md](../legal/THIRD_PARTY_PROVENANCE.md) | Vendored/adapted source ledger and redistribution gate. |
| [.claude/agents/arch-maintainer.md](../../.claude/agents/arch-maintainer.md) | Architecture-maintenance agent definition. |
| [.claude/agents/api-tester.md](../../.claude/agents/api-tester.md) | API-test agent definition. |
| [.claude/agents/code-auditor.md](../../.claude/agents/code-auditor.md) | Code-audit agent definition. |
| [.claude/agents/docs-maintainer.md](../../.claude/agents/docs-maintainer.md) | Documentation-maintenance agent definition. |
| [.claude/agents/feature-worker.md](../../.claude/agents/feature-worker.md) | Feature implementation agent definition. |
| [.claude/agents/orchestrator.md](../../.claude/agents/orchestrator.md) | Multi-workstream orchestration definition. |
| [.claude/agents/research-integrator.md](../../.claude/agents/research-integrator.md) | Research assessment and clean-room boundary definition. |
| [local/README.md](../../local/README.md) | Rules for the ignored machine-local working area. |

Local strategies, research notes, raw measurements, drafts, and historical work
logs are intentionally not enumerated here: they may be absent in a fresh clone
and must not be referenced as current contracts.

- [Iris public reference Control CPU implementation table](../audits/IRIS_3B_PUBLIC_REFERENCE_CONTROL_CPU_AUDIT_2026_10.md): Standard/LLLite, optional decoder, schema-v4 continuation and four generation APIs.

- [Iris reference Control real-worker CPU audit](../audits/IRIS_3B_REFERENCE_CONTROL_WORKER_CPU_AUDIT_2026_10.md): runner reference forwarding, actual manager/subprocess/DB stop and latest restart.

- [Iris Control priority/tracking CPU audit](../audits/IRIS_3B_CONTROL_PRIORITY_TRACKING_CPU_AUDIT_2026_10.md): runner options, branch metrics and batch-entry stop continuation.
- [Iris priority epoch CPU audit](../audits/IRIS_3B_PRIORITY_EPOCH_ACCOUNTING_CPU_AUDIT_2026_10.md): no-bucket repeated batch targets, saved counts and normal-tail continuation.
- [Iris priority bucket/crop CPU audit](../audits/IRIS_3B_PRIORITY_CROP_BUCKET_CPU_AUDIT_2026_10.md): retained crop windows, repeated epoch plans, variable batch rounding and configured batch size.
- [Iris priority curriculum CPU audit](../audits/IRIS_3B_PRIORITY_CURRICULUM_CPU_AUDIT_2026_10.md): repeated warmup/normal counts, path-seeded phase assignment and saved-epoch continuation.
- [Iris Control priority transform CPU audit](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_CPU_AUDIT_2026_10.md): crop/curriculum condition oracles, Control weight continuation and inherited constructor resume.

- [Iris ReLoRA priority transforms CPU receipt](../audits/IRIS_3B_PRIORITY_RELORA_CPU_AUDIT_2026_10.md) — crop/curriculum continuation and frontend defaults.

- [Iris Control priority transforms real-worker CPU receipt](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_WORKER_CPU_AUDIT_2026_10.md) — public stop/latest crop/curriculum continuation.

- [Iris reference gradient-routing feasibility](../audits/IRIS_3B_GRADIENT_ROUTING_FEASIBILITY_2026_10.md) — decoder/Vision gradient separation and checkpointing constraint.

- [Iris public gradient-routing CPU acceptance](../audits/IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md) — Full/adapter update, checkpoint policy and frontend wiring.

- [Iris Control reference-routing worker CPU acceptance](../audits/IRIS_3B_GRADIENT_ROUTING_CONTROL_WORKER_CPU_AUDIT_2026_10.md) — decoder freeze/recovery, persisted metrics and latest policy across real workers.

- [Iris all-method reference-routing worker CPU acceptance](../audits/IRIS_3B_GRADIENT_ROUTING_ALL_WORKER_CPU_AUDIT_2026_10.md) — Full/LoRA/ReLoRA/Control worker gradients, public lifecycle and ReLoRA runner entry fix.

- [Iris separate training Vision source CPU acceptance](../audits/IRIS_3B_TRAINING_VISION_SOURCE_CPU_AUDIT_2026_10.md) — selective ownership and public training path.
- [Iris Vision-only public worker CPU acceptance](../audits/IRIS_3B_VISION_ONLY_PUBLIC_WORKER_CPU_AUDIT_2026_10.md) — frozen RGB/decoder/bridge, API admission, positive Vision updates, latest and bundle generation.
- [Iris dense Vision resume worker CPU acceptance](../audits/IRIS_3B_DENSE_VISION_RESUME_WORKER_CPU_AUDIT_2026_10.md) — checkpoint preservation with external source, mixed Full worker, ve SQL metrics and learned-bundle generation.
- [Iris training Vision source worker CPU acceptance](../audits/IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md) — five methods, selected weights and public stop/latest continuation in real CPU workers.
- [Iris generation Vision source CPU acceptance](../audits/IRIS_3B_GENERATION_VISION_SOURCE_CPU_AUDIT_2026_10.md) — request ownership/rollback, all four image operations, adapter identity and ordered Outpaint references.

- [Iris Vision source-change worker CPU acceptance](../audits/IRIS_3B_VISION_SOURCE_CHANGE_WORKER_CPU_AUDIT_2026_10.md) — Full checkpoint ownership, frozen adapter/Control refusals and API/UI diagnostics.

- [Iris frozen Vision recovery worker CPU acceptance](../audits/IRIS_3B_VISION_SOURCE_RECOVERY_WORKER_CPU_AUDIT_2026_10.md) — same-run source restoration, retry/stop/latest completion and cleared diagnostics.

- [Iris BF16 reference Full CPU acceptance](../audits/IRIS_3B_BF16_REFERENCE_CPU_AUDIT_2026_10.md) — six ownership/autocast cases, exact CPU continuation and learned-bundle generation.

- [Iris additive summaries on saved Full bases](../audits/IRIS_3B_GLOBAL_ADDITIVE_BASE_CPU_AUDIT_2026_10.md) — frozen original plus trainable payload, base identity, six families and native/residual/hybrid continuation.

- [Iris packed saved-summary base CPU acceptance](../audits/IRIS_3B_GLOBAL_PACKED_BASE_CPU_AUDIT_2026_10.md) — four formats, floating additive payloads, native/residual/hybrid continuation and FP8 companions.

- [Iris saved-summary header inspection](../audits/IRIS_3B_GLOBAL_INSPECTION_CPU_AUDIT_2026_10.md) — API inspection, saved dimension action and frontend static review.
- [Iris Control saved-summary settings](../audits/IRIS_3B_CONTROL_GLOBAL_SETTINGS_CPU_AUDIT_2026_10.md) — frozen-base UI reuse and public region preflight.
- [Iris public Control topology](../audits/IRIS_3B_CONTROL_PUBLIC_TOPOLOGY_CPU_AUDIT_2026_10.md) — inherited structure editor, explicit public assertions and latest continuation.
- [Iris region folded BlockSkip](../audits/IRIS_3B_PARTITION_BLOCKSKIP_CPU_AUDIT_2026_10.md) — folded trunk/Control auxiliary replay, gradients and continuation.
- [Iris region TREAD](../audits/IRIS_3B_PARTITION_TREAD_CPU_AUDIT_2026_10.md) — cached local routes, Control/auxiliary replay and mixed dropout scopes.

- [Iris region stochastic depth](../audits/IRIS_3B_PARTITION_STOCHASTIC_DEPTH_CPU_AUDIT_2026_10.md) — shared canvas/Control mask, seam replay gradient fix and actual continuation.

- [Iris full-image region regularization](../audits/IRIS_3B_PARTITION_REGULARIZATION_CPU_AUDIT_2026_10.md) — original SNR/Energy statistics, sequential replay and actual continuation.

- [Iris full-image region RGB crop loss](../audits/IRIS_3B_PARTITION_CROP_LOSS_CPU_AUDIT_2026_10.md) — four metrics, global crop/SNR gate, replay RNG and actual continuation.

- [Iris native folded-region Block Swap](../audits/IRIS_3B_PARTITION_FOLDED_BLOCK_SWAP_CPU_AUDIT_2026_10.md) — folded full/middle ownership, auxiliary gradients, threshold/MNT/GAS continuation and public settings.
- [Iris region Block Swap](../audits/IRIS_3B_PARTITION_BLOCK_SWAP_CPU_AUDIT_2026_10.md) — host gradient accumulation, mutable CPU-engine continuation, threshold fallback and strengthened REPA body oracle.
- [Iris region REPA](../audits/IRIS_3B_PARTITION_REPA_CPU_AUDIT_2026_10.md) — one full-image teacher grid, core alignment, scaler gradients and projector continuation.

- [Iris fixed main U-Net merge](../audits/IRIS_3B_MAIN_UNET_MERGE_CPU_AUDIT_2026_10.md) — reconciled fusion/multigrid/offload, full-rank region REPA and projector continuation.

- [Iris packed region Block Swap](../audits/IRIS_3B_PARTITION_PACKED_BLOCK_SWAP_CPU_AUDIT_2026_10.md) — four packed formats, frozen bytes, Full materialization, actual continuation and generation rollback CPU subsets.

- [Iris packed Control region Block Swap](../audits/IRIS_3B_PARTITION_PACKED_CONTROL_BLOCK_SWAP_CPU_AUDIT_2026_10.md) — packed Standard/LLLite, projector/optimizer restoration, generation and H2D-only UI recovery.

- [Iris packed Control swap numerical continuation](../audits/IRIS_3B_PARTITION_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md) — independent continuous/resumed state comparison with retained optimizer sidecars.

- [Iris common REPA auxiliary execution](../audits/IRIS_3B_COMMON_REPA_AUXILIARY_CPU_AUDIT_2026_10.md) — actual shared-helper loss setup, whole-canvas crop/regularizer calls and corrected historical scope.

- [Iris training memory recipe recovery](../audits/IRIS_3B_TRAINING_MEMORY_UI_RECOVERY_AUDIT_2026_10.md) — explicit checkpoint/group/H2D recovery and region-specific optimizer guidance with served-default callback tests.

- [Iris inspected Block Swap count](../audits/IRIS_3B_INSPECTED_BLOCK_COUNT_UI_AUDIT_2026_10.md) — physical stream bounds, disabled-pixel ownership, header-to-TSX flow and cancellation/retry.

- [Iris patch-only RGB runtime](../audits/IRIS_3B_PATCH_ONLY_TRAINING_CPU_AUDIT_2026_10.md) — Math SDPA sampler/training continuation with a recorded default CPU precision boundary.

- [Iris resident-region optimizer UI](../audits/IRIS_3B_RESIDENT_REGION_OPTIMIZER_UI_AUDIT_2026_10.md) — swap-scoped CPU requirements and preserved GPU-optimizer admission.

- [Iris short native inspection](../audits/IRIS_3B_SMALL_NATIVE_INSPECTION_CPU_AUDIT_2026_10.md) — physical metadata without a U-Net template, nullable contract and editor guards.

- [Iris loaded quantized export job](../audits/IRIS_3B_QUANTIZED_EXPORT_JOB_CPU_AUDIT_2026_10.md) — strict native publication, learned bundles and API/job/UI CPU evidence.

- [Iris owned runtime FP8 decoder export](../audits/IRIS_3B_RUNTIME_DECODER_EXPORT_CPU_AUDIT_2026_10.md) — floating effective-weight snapshots with exact CPU outputs and no live mutation.

- [Iris packed export topology and CPU alignment](../audits/IRIS_3B_PACKED_EXPORT_TOPOLOGY_CPU_AUDIT_2026_10.md) — actual RGB reloads, nonzero hybrid/summary state and alignment repair.

- [Iris hybrid region Block Swap](../audits/IRIS_3B_PARTITION_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md) — resident spatial and streamed block ownership, public alias recovery and packed lifecycle subsets.

- [Iris hybrid packed Control numeric continuation](../audits/IRIS_3B_HYBRID_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md) — cross-directory resume versus continuous optimizer/projector/control/RNG state.

- [Iris full-frame hybrid Block Swap](../audits/IRIS_3B_FULLFRAME_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md) — host gradients without regions, inherited Control preflight and matching-inspection recovery UI.

- [Iris accumulated Adafactor](../audits/IRIS_3B_ACCUMULATED_ADAFACTOR_CPU_AUDIT_2026_10.md) — whole-optimizer updates, floating CPU alignment, actual continuation and clipping guidance.

- [Iris patch-only default CPU attention](../audits/IRIS_3B_PATCH_ONLY_DEFAULT_CPU_AUDIT_2026_10.md) — strict continuation and saved RGB samplers after floating Linear alignment, including hybrid Swap.

- [Iris hybrid conventional Swap EMA](../audits/IRIS_3B_HYBRID_SWAP_EMA_CPU_AUDIT_2026_10.md) — applied-update cadence, shadow-backed generation and numeric Control continuation.
