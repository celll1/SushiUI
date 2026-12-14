# Documentation map

This index lists the maintained, tracked documentation. See `docs/README.md`
for the tracking policy and the boundary between public documentation and
machine-local working material.

## Entry points

| Document | Purpose |
|---|---|
| [README.md](../../README.md) | Project overview and setup. |
| [Edge SR upscaler training](UPSCALER_TRAINING.md) | Train on registered images, fine-tune residual weights and upscale to 4K or 8K. |
| [AGENTS.md](../../AGENTS.md) | Repository rules and task router for coding agents. |
| [docs/README.md](../README.md) | Documentation taxonomy, privacy rules, and review checklist. |
| [docs/audits/DOCUMENT_PUBLICATION_AUDIT_2026_11_03.md](../audits/DOCUMENT_PUBLICATION_AUDIT_2026_11_03.md) | Retrospective image/tag evidence audit, private retention, current-tree sanitation and history boundaries. |
| [docs/reference/validation/README.md](../reference/validation/README.md) | Reviewed public schema, inventory, analytical and synthetic test contracts. |
| [docs/reference/validation/moss_training_options_2026-10.md](../reference/validation/moss_training_options_2026-10.md) | Generated MOSS training option inventory derived from current source. |
| [docs/guides/DOC_MAP.md](DOC_MAP.md) | This detailed index. |

## Architecture and development guides

| Document | Purpose |
|---|---|
| [Portable TE identity and reuse](PORTABLE_TE_PROVENANCE.md) | Checkpoint-safe HF origin/hash, local component borrowing, explicit recovery and shared/native ownership. |
| [Portable TE acceptance](../audits/PORTABLE_TE_PROVENANCE_2026_10_28.md) | CPU, frontend and real-Qwen cold/warm hash evidence; unchanged-main H3 failure boundary. |
| [docs/guides/ANIMA_SAMPLING_SHIFT.md](ANIMA_SAMPLING_SHIFT.md) | Official fixed flow shift, live previews and independent training timestep semantics. |
| [Anima Full FT experiments](ANIMA_FULLFT_EXPERIMENTS.md) | Independent MLP radius, teacher-free CFG displacement penalty and input/time jitter comparisons, resume identity and acceptance limits. |
| [Anima DiT training fusion](../audits/ANIMA_DIT_TRAINING_FUSION_20261104.md) | Selectable native/AOT normalization, forward/backward fusion, checkpoint/offload composition and bounded CUDA speed/memory evidence. |
| [Anima shift acceptance](../audits/ANIMA_SAMPLING_SHIFT_2026_10_27.md) | CPU/grid, live CFG5/7 images and one-stop original run185 recovery. |
| [Anima shift plan](../decisions/ANIMA_SAMPLING_SHIFT_PLAN.md) | Shared/native ownership and publication/recovery gates. |
| [Spectrum autocast precision](../audits/SPECTRUM_AUTOCAST_PRECISION_2026_10_28.md) | FP32 shared regression/forecast math under ambient mixed compute. |
| [Anima Generate mixed compute](../audits/ANIMA_GENERATION_AUTOCAST_2026_10_28.md) | FP32-owned model / BF16 inference precision and shared three-route sampler policy. |
| [Generation override visibility](../audits/GENERATION_OVERRIDE_VISIBILITY_2026_10_28.md) | Persistent PiD selection, explicit clear controls and arch/channel filtering. |
| [FLUX.2 / Z-Image flow schedules](FLOW_SAMPLING_SCHEDULES.md) | Shared schedule/config ownership, CPU and bounded GPU/recovery evidence. |
| [Timestep shift cross-architecture audit](../audits/TIMESTEP_SHIFT_CROSS_ARCHITECTURE_2026_10_27.md) | Anima VAE-swap coverage, FLUX.2/Z-Image discrepancies and remaining scheduler/version gates. |
| [docs/guides/ARCHITECTURE_MAP.md](ARCHITECTURE_MAP.md) | Backend/frontend ownership map. |
| [docs/guides/TRAINING_STARTUP.md](TRAINING_STARTUP.md) | Host startup spans, exact concept-count previews, shared/native ownership and grouped GPU restart gates. |
| [docs/guides/STARTUP_PLAN_RESTORE.md](STARTUP_PLAN_RESTORE.md) | Run-local derived count/epoch restoration, strict invalidation, shared/native exclusions, CPU costs and separate physical acceptance. |
| [docs/guides/CONCEPT_SUPPLEMENT.md](CONCEPT_SUPPLEMENT.md) | Danbooru top-up of concepts below a target image count: selection, journal/disposable cache, builder, training registration. |
| [docs/guides/CONCEPT_PREFILL_STARTUP.md](CONCEPT_PREFILL_STARTUP.md) | Exact classification reuse and coordinated initial prefill; shared/native owners, CPU/CUDA evidence and remaining optimization risks. |
| [docs/guides/PRODUCTION_PREFILL_ANALYSIS.md](PRODUCTION_PREFILL_ANALYSIS.md) | Production workload differences, bounded CPU decode/input fingerprint candidates, shared/native ownership and limits. |
| [docs/guides/PRODUCTION_PREFILL_PROBES.md](PRODUCTION_PREFILL_PROBES.md) | Complete baseline binding, five executable profiles, quiet timing, immutable metadata and fail-closed GPU receipt collection. |
| [docs/decisions/PRODUCTION_PREFILL_PROBE_PLAN.md](../decisions/PRODUCTION_PREFILL_PROBE_PLAN.md) | CPU-only implementation and verification plan for the grouped GPU harness. |
| [docs/audits/PRODUCTION_PREFILL_PROBE_PREP_2026_10_25.md](../audits/PRODUCTION_PREFILL_PROBE_PREP_2026_10_25.md) | Probe preparation CPU tests, constructor dry runs, synthetic ownership checks and uninterrupted production evidence. |
| [docs/decisions/PRODUCTION_PREFILL_ANALYSIS_PLAN.md](../decisions/PRODUCTION_PREFILL_ANALYSIS_PLAN.md) | Committed plan and completed CPU-stage scope without production interruption. |
| [docs/audits/PRODUCTION_PREFILL_CPU_2026_10_25.md](../audits/PRODUCTION_PREFILL_CPU_2026_10_25.md) | Retained-log diagnosis, CPU parity/timing, running-production invariants and 12.03 GiB cleanup evidence. |
| [docs/decisions/PRODUCTION_PREFILL_GPU_QUEUE.md](../decisions/PRODUCTION_PREFILL_GPU_QUEUE.md) | Seven proposed CUDA gates plus conditional old/old calibration; complete baseline overlay and recovery requirements. |
| [docs/audits/CONCEPT_PREFILL_STARTUP_2026_10_25.md](../audits/CONCEPT_PREFILL_STARTUP_2026_10_25.md) | CPU timings, parity, running production invariants and the authorized comparison-reference cleanup. |
| [docs/decisions/CONCEPT_PREFILL_GPU_QUEUE.md](../decisions/CONCEPT_PREFILL_GPU_QUEUE.md) | Seven grouped CUDA gates plus one conditional repeat; admission and original-production recovery requirements. |
| [docs/audits/CONCEPT_PREFILL_GPU_2026_10_25.md](../audits/CONCEPT_PREFILL_GPU_2026_10_25.md) | Grouped concept/prefill GPU speed, memory, numerical bounds, main integration and production recovery. |
| [docs/audits/TRAINING_RESUME_STARTUP_2026_10_25.md](../audits/TRAINING_RESUME_STARTUP_2026_10_25.md) | CPU startup bottleneck evidence, exact-plan parity, production continuity and outstanding acceptance limits. |
| [docs/audits/TRAINING_STARTUP_GPU_2026_10_25.md](../audits/TRAINING_STARTUP_GPU_2026_10_25.md) | Full-metadata GPU startup comparison, VRAM, calibrated numerical parity and original run185 recovery evidence. |
| [docs/decisions/TRAINING_SYSTEM_AUDIT_PLAN.md](../decisions/TRAINING_SYSTEM_AUDIT_PLAN.md) | Whole-training audit scope, evidence rules, common/native ownership and grouped GPU/production recovery gates. |
| [docs/guides/TRAINING_SYSTEM_CENSUS.md](TRAINING_SYSTEM_CENSUS.md) | Generated 19-handler methods/features/defaults and standalone training ownership census. |
| [docs/audits/TRAINING_SYSTEM_AUDIT_2026_10_25.md](../audits/TRAINING_SYSTEM_AUDIT_2026_10_25.md) | Shared/native lifecycle audit, import and concept-plan CPU improvements, verified limits and production continuity. |
| [docs/decisions/TRAINING_SYSTEM_GPU_QUEUE.md](../decisions/TRAINING_SYSTEM_GPU_QUEUE.md) | Finite profiling/optimization GPU queue and one-window production protection/resume procedure. |
| [docs/decisions/TRAINING_SYSTEM_GPU_EXECUTION_PLAN.md](../decisions/TRAINING_SYSTEM_GPU_EXECUTION_PLAN.md) | Concrete grouped training profile, exact norm-reuse candidate, subset verification and original-setting recovery plan. |
| [docs/reference/architectures/](../reference/architectures/README.md) | Per-architecture components, load path, tensor contract, and hook points. |
| [docs/guides/REQUEST_LIFECYCLE.md](REQUEST_LIFECYCLE.md) | Generation request flow from frontend to persistence. |
| [docs/guides/FIXED_CONDITION_KV_CACHE.md](FIXED_CONDITION_KV_CACHE.md) | Exact optional SD/Anima cross-KV reuse and existing YuE2 NAR cache controls; shared ownership, defaults, CPU acceptance and future GPU gates. |
| [docs/audits/ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.md](../audits/ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.md) | Actual run185 vs native Anima generation repeats, component/kernel attribution, optimization decisions and original-setting recovery. |
| [docs/audits/FIXED_CONDITION_KV_CACHE_GPU_2026_10_24.md](../audits/FIXED_CONDITION_KV_CACHE_GPU_2026_10_24.md) | Exact-cache GPU timing/VRAM/parity, capacity/transport repairs, defaults, main gates and production recovery. |
| [docs/guides/ANIMA_GENERATION_OPTIMIZATION.md](ANIMA_GENERATION_OPTIMIZATION.md) | Shared/individual ownership, explicit options, admission, precision and allocator lifecycle. |
| [docs/audits/ANIMA_GENERATION_OPTIMIZATION_2026_10_24.md](../audits/ANIMA_GENERATION_OPTIMIZATION_2026_10_24.md) | Real native/run185 GPU timing, VRAM, output parity, default decisions and guarded production recovery. |
| [docs/guides/ADD_A_PARAMETER.md](ADD_A_PARAMETER.md) | End-to-end parameter checklist. |
| [docs/guides/FRONTEND_VERIFICATION.md](FRONTEND_VERIFICATION.md) | Agent-run type-checks, isolated production builds and honest failure reporting. |
| [docs/guides/PROBE_ARTIFACT_LIFECYCLE.md](PROBE_ARTIFACT_LIFECYCLE.md) | Shared probe disk inventory, retention decisions, cleanup proposals and mandatory dry runs. |
| [docs/audits/FRONTEND_VERIFICATION_20261018.md](../audits/FRONTEND_VERIFICATION_20261018.md) | Frontend type/build baseline, successful source-repair acceptance and isolated-runner checks. |
| [docs/guides/ADD_A_MODEL_ARCHITECTURE.md](ADD_A_MODEL_ARCHITECTURE.md) | Architecture integration checklist. |
| [docs/guides/API_TESTING.md](API_TESTING.md) | Safe API verification procedures. |
| [docs/guides/ANIMA_PARTITION_TRAINING_DESIGN.md](ANIMA_PARTITION_TRAINING_DESIGN.md) | Anima partition/global-summary training with residual U-Net and target-native VAE IO, artifact tests and DRAM investigation. |
| [Anima partition halo failure](../audits/ANIMA_PARTITION_HALO_FAILURE_2026_11_04.md) | Historical accumulated-halo failure, corrected halo policy, reproduced geometry and resource/quality acceptance criteria. |
| [Anima partition specification audit](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md) | Current local-input/global-summary contract, live geometry, CPU verification and controlled full-input/two-input GPU time/VRAM A/B including optimizer and MLP updates. |
| [Anima direct position conditioning](../audits/ANIMA_PARTITION_POSITION_20261106.md) | Zero-start absolute coordinates, continuation compatibility and CPU verification. |
| [docs/guides/ANIMA_PARTITION_STAGEWISE_DESIGN.md](ANIMA_PARTITION_STAGEWISE_DESIGN.md) | Fine-only tiling with full-canvas coarse stage, stage-boundary gradient handoff, fixed positions and resource/quality gates; CPU implementation is recorded separately. |
| [Anima stagewise partition handoff](../plans/ANIMA_PARTITION_STAGEWISE_HANDOFF.md) | Implementation handoff for gates G1 onward: owner decisions, restart weights and hashes, code entry points, prohibited operations. |
| [Anima stagewise CPU acceptance](../audits/ANIMA_STAGEWISE_G1_20261107.md) | Retained-entry backward, suffix-only CFG survey, checkpoint/API/frontend and condition-composition CPU evidence; actual full-grid cut and pending GPU/quality gates. |
| [Anima stagewise GPU acceptance](../audits/ANIMA_STAGEWISE_G2_20261108.md) | Matched updater timing, named-moment restoration, bounded 4K capacity, production dispatch and continuation; long-term quality belongs to the owner. |
| [Anima Global-KV speed and backbone hold](../audits/ANIMA_GLOBAL_KV_SPEED_HOLD_20261211.md) | Per-shape cuDNN runtime compilation of the hybrid depthwise conv that slowed Global-KV training, matched stagewise comparison, VRAM phases, and the coupling-only backbone hold. |
| [Anima partition global context](../audits/ANIMA_PARTITION_GLOBAL_CONTEXT_20261207.md) | Per-block cost, VRAM and a generation comparison of global adapter vs stagewise partition; the adapter does not keep one composition across tiles. |
| [Image condition composition](../audits/IMAGE_CONDITION_COMPOSITION_20261106.md) | Shared condition intake, Anima LLLite v2, LoRA/guide/style compositions, CLIP compatibility and MOSS fresh-codec calibration. |
| [docs/audits/CNN_SCALE_EPSILON_COMPARISON_2026_10_25.md](../audits/CNN_SCALE_EPSILON_COMPARISON_2026_10_25.md) | Matched current/epsilon/coarse/combined Full training, canonical image quality, conservative selection and actual run185 restoration. |
| [docs/audits/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.md](../audits/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.md) | CNN input-scale/epsilon/rounding diagnosis, bounded CUDA updates, replay limits and original run185 restoration. |
| [docs/guides/MULTISCALE_CNN_TRAINING_NUMERICS.md](MULTISCALE_CNN_TRAINING_NUMERICS.md) | Scoped opt-in FP32 CNN epsilon, optimizer ownership, named continuation, UI/YAML and acceptance limits. |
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

| [docs/guides/DIT_ADAPTIVE_DETAIL_SKIP.md](DIT_ADAPTIVE_DETAIL_SKIP.md) | Parent-mean-preserving adaptive boundary gains, structural weights and native MOSS adapter ownership. |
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
| [docs/decisions/ANIMA_GUIDANCE_STABILIZATION.md](../decisions/ANIMA_GUIDANCE_STABILIZATION.md) | Advanced CFG implementation review, 38 matched GPU comparisons and ranked generation/training proposals for initial Anima darkening. |
| [docs/audits/ANIMA_CONTINUAL_FULLFT_CALIBRATION_2026_11_03.md](../audits/ANIMA_CONTINUAL_FULLFT_CALIBRATION_2026_11_03.md) | Three 64-update Full FT arms with preserved named moments: multiscale/replay errors, image limits, time/VRAM and no production adoption. |
| [docs/audits/ANIMA_CFG_UPDATE_LIMIT_2026_11_02.md](../audits/ANIMA_CFG_UPDATE_LIMIT_2026_11_02.md) | Opt-in initial CFG update limit, API/UI/sample wiring, CPU/build and matched real-weight acceptance. |
| [docs/audits/RUN185_CHARACTER_RESPONSE_2026_11_02.md](../audits/RUN185_CHARACTER_RESPONSE_2026_11_02.md) | Unchanged original VAE, four-checkpoint traces and early-step/positive-negative branch swaps for character-feature changes. |
| [docs/audits/ANIMA_BORDER_FRAME_COLLAPSE_2026_11_13.md](../audits/ANIMA_BORDER_FRAME_COLLAPSE_2026_11_13.md) | run185 border/frame collapse: checkpoint trend, sigma=1 negative-prior brightening, dataset expansion, guidance-interval/low-frequency probe comparison. |
| [docs/audits/ANIMA_INITIAL_CFG_DARKENING_2026_11_02.md](../audits/ANIMA_INITIAL_CFG_DARKENING_2026_11_02.md) | Pixel-exact traces, DC/early-step controls, checkpoint comparisons and upstream text-padding contracts for Anima darkening. |
| [docs/guides/MODEL_FACTS.md](MODEL_FACTS.md) | Per-architecture generation, training, and adapter facts. |
| [docs/guides/CFG_UNCONDITIONAL_TRAINING.md](CFG_UNCONDITIONAL_TRAINING.md) | CFG and unconditional-training audit. |
| [docs/guides/FBCACHE.md](FBCACHE.md) | FBCache acceptance rules and video safeguards. |
| [docs/guides/NAG.md](NAG.md) | Normalized Attention Guidance behavior and hooks. |
| [docs/guides/NEGATIVE_ATTENTION_ROUTING.md](NEGATIVE_ATTENTION_ROUTING.md) | Negative prompt as null-centered attention subtraction: formula, SD1.5/SDXL/Anima hooks, Qwen-Image 2.1, MOSS-Image, Iris-3B, Krea 2, Ideogram 4, FLUX.2, Lens, Z-Image and MiniT2I log-sum-exp split, composition and refusal boundary. |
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

| [docs/guides/MOSS_IMAGE_DESIGN.md](MOSS_IMAGE_DESIGN.md) | MOSS generation verification and remaining training scope; pinned implementation plan and conversion receipts linked inside. |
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
| [docs/guides/PARTITION_CONDITIONING.md](PARTITION_CONDITIONING.md) | Shared partition coordinates, SD residual ControlNet, post-step Guide, bounded whole-reference Style banks, loop and preview contracts. |
| [docs/audits/PARTITION_CONDITIONING_2026_11_01.md](../audits/PARTITION_CONDITIONING_2026_11_01.md) | CPU, frontend/browser and real-weight GPU execution evidence, measured costs and remaining partition quality limits. |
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
| [docs/audits/CAPTION_FIELD_SELECTION_2026_11_02.md](../audits/CAPTION_FIELD_SELECTION_2026_11_02.md) | Mixed-row caption aggregation, metadata exclusion and shared training/preview selection verification. |
| [docs/plans/DATASET_WORKSPACE_REFACTOR_PLAN_2026-09.md](../plans/DATASET_WORKSPACE_REFACTOR_PLAN_2026-09.md) | Dataset persistence, workspace, preview, and training-snapshot migration plan. |
| [docs/guides/DYNAMIC_CROP_BUCKETING.md](DYNAMIC_CROP_BUCKETING.md) | Epoch-dynamic crop and bucket behavior. |
| [docs/guides/SDXL_REGULARIZATION.md](SDXL_REGULARIZATION.md) | SD/SDXL regularization behavior. |
| [docs/guides/SENSENOVA_TRAINING_DESIGN.md](SENSENOVA_TRAINING_DESIGN.md) | SenseNova training contract and measured validation boundary. |
| [docs/guides/TAGGER.md](TAGGER.md) | Legacy WD and trainable SigLIP2 tagger ownership, safety, and resume contracts. |
| [docs/plans/COMPACT_CAPTIONER_DESIGN_2026-10.md](../plans/COMPACT_CAPTIONER_DESIGN_2026-10.md) | SigLIP2 captioner foundation and remaining training/API/quality gates; FoveaTag integration remains a future plan after main integration. |
| [docs/plans/CONCEPT_BATCH_ORDER_DESIGN_2026-09.md](../plans/CONCEPT_BATCH_ORDER_DESIGN_2026-09.md) | Concept batch ordering over any tag category, caption matching, replay, and resume contract. |
| [docs/plans/CONCEPT_INJECTION_DESIGN_2026-12.md](../plans/CONCEPT_INJECTION_DESIGN_2026-12.md) | On-demand tag-matched batch injection during training: request API, Danbooru fill/mix via the shared supplement cache, vacancy filling, separation from the concept batch order (Japanese). |
| [docs/plans/PROMPT_SYNTAX_FRONTEND_DESIGN_2026-12.md](../plans/PROMPT_SYNTAX_FRONTEND_DESIGN_2026-12.md) | Cross-architecture prompt syntax front-end: step-scheduled prompt editing layered before emphasis/NegPip weights, per-segment conditioning switch, phases (Japanese). |
| [docs/plans/IMPLIED_TAG_DROPOUT_DESIGN_2026-12.md](../plans/IMPLIED_TAG_DROPOUT_DESIGN_2026-12.md) | Run-wide co-occurrence-conditioned tag dropout (stochastic Maruzen method): statistics, probabilities, ordering with per-dataset dropout, phases (Japanese). |
| [CONCEPT_SAMPLE_EXPOSURES.md](CONCEPT_SAMPLE_EXPOSURES.md) | Local sample exposure multipliers, caption/buffer ownership, versioned resume and GAS persistence. |
| [docs/plans/RESUME_DATASET_REBASE_DESIGN_2026-09.md](../plans/RESUME_DATASET_REBASE_DESIGN_2026-09.md) | Proposed mid-epoch batch-plan revision after adding or deselecting training datasets. |
| [docs/plans/TEXT_RENDERING_DESIGN_2026-11.md](../plans/TEXT_RENDERING_DESIGN_2026-11.md) | In-image text rendering: failure causes, measured masked reference-guide injection, training/architecture proposals, text annotation format (Japanese). |
| [docs/plans/STYLE_EMBEDDING_DESIGN_2026-09.md](../plans/STYLE_EMBEDDING_DESIGN_2026-09.md) | Standalone artist-supervised style encoder: training, HSIC comparison, UI, and CPU inference; generation conditioning remains planned. |
| [docs/decisions/TRAINING_RUN_STORAGE_V2.md](../decisions/TRAINING_RUN_STORAGE_V2.md) | Central catalogue and per-run database contract. |
| [docs/guides/INT8_CONVROT_TRAINING_DESIGN.md](INT8_CONVROT_TRAINING_DESIGN.md) | INT8 ConvRot investigation and measurements. |
| [docs/guides/FULL_PARAMETER_CHECKPOINT_EXPORT_DESIGN.md](FULL_PARAMETER_CHECKPOINT_EXPORT_DESIGN.md) | Architecture-neutral separation of exact training checkpoints and optional quantized inference exports. |
| [docs/guides/LR_SCHEDULER_DESIGN.md](LR_SCHEDULER_DESIGN.md) | Learning-rate schedule controls and measured limits. |
| [docs/plans/CPU_IMPROVEMENTS_ROADMAP_2026_10_29.md](../plans/CPU_IMPROVEMENTS_ROADMAP_2026_10_29.md) | CPU-only staged product improvements, commits, evidence and separate external gates. |
| [docs/guides/TRAINING_MONITOR_EPOCHS.md](TRAINING_MONITOR_EPOCHS.md) | Dataset-local versus display epochs, confirmed resets, completed boundaries and coincident resume rendering. |
| [docs/guides/TRAINING_MONITOR_LAYOUT.md](TRAINING_MONITOR_LAYOUT.md) | Metrics-first monitor tabs, saved architecture diagrams, source ownership and read-only verification. |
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

- [MOSS public training / U-Net acceptance](../audits/MOSS_IMAGE_PUBLIC_TRAINING_2026_10.md)
- [MOSS generation acceleration / 17-option table](../audits/MOSS_IMAGE_ACCELERATION_2026_10.md)
- [MOSS REPA / 11-option table](../audits/MOSS_IMAGE_REPA_2026_10.md)
- [MOSS Full Qwen EMA acceptance](../audits/MOSS_IMAGE_FULL_TEXT_EMA_2026_10.md)
- [MOSS Full Qwen CPU acceptance](../audits/MOSS_IMAGE_FULL_TEXT_2026_10.md)
- [MOSS packed ReLoRA materialization](../audits/MOSS_IMAGE_RELORA_MATERIALIZATION_2026_10.md)
- [MOSS Qwen ReLoRA CPU acceptance](../audits/MOSS_IMAGE_RELORA_TEXT_2026_10.md)
- [MOSS training option census](../reference/validation/moss_training_options_2026-10.md)
- [MOSS CPU Control preprocessing](../audits/MOSS_IMAGE_CONTROL_PREPROCESSING_2026_10.md)
- [MOSS TREAD and stochastic training depth](../audits/MOSS_IMAGE_TRAINING_DEPTH_2026_10.md)
- [MOSS PNG/WebP training samples](../audits/MOSS_IMAGE_SAMPLE_FORMAT_2026_10.md)
- [MOSS folded DiT-BlockSkip training](../audits/MOSS_IMAGE_BLOCKSKIP_2026_10.md)
- [MOSS native local-refiner prediction port](../audits/MOSS_IMAGE_LOCAL_REFINER_2026_10.md)
- [MOSS native local-refiner Full training](../audits/MOSS_IMAGE_LOCAL_REFINER_TRAINING_2026_10.md)
- [MOSS local refiner on restored U-Net and codec grids](../audits/MOSS_IMAGE_LOCAL_REFINER_GRID_2026_10.md)
- [MOSS crop-mask Control artifact/input port](../audits/MOSS_IMAGE_OUTPAINT_CONTROL_PORT_2026_10.md)
- [MOSS outpaint Control training and automatic canvas](../audits/MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md)
- [MOSS outpaint edge Control and corner pin acceptance](../audits/MOSS_IMAGE_OUTPAINT_EDGE_PIN_2026_10.md)
- [MOSS refiner REPA/NAG and shared pixel transport](../audits/MOSS_IMAGE_REFINER_REPA_NAG_2026_10.md)
- [MOSS Qwen text LoRA acceptance](../audits/MOSS_IMAGE_TEXT_LORA_2026_10.md)
- [MOSS text-adapter generation windows](../audits/MOSS_IMAGE_TEXT_WINDOWS_2026_10.md)
- [MOSS joint Control and Qwen adapter training](../audits/MOSS_IMAGE_CONTROL_TEXT_2026_10.md)
- [MOSS frozen Control text inheritance and caches](../audits/MOSS_IMAGE_CONTROL_FROZEN_TEXT_2026_10.md)
- MOSS Full topology conversion and strict CPU continuation: [MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md](../audits/MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md)
- MOSS Full partition/refiner and global-summary composition: [MOSS_IMAGE_PARTITION_REFINER_2026_10.md](../audits/MOSS_IMAGE_PARTITION_REFINER_2026_10.md)
- MOSS native flat partition/depth composition and replay RNG: [MOSS_IMAGE_PARTITION_DEPTH_2026_10.md](../audits/MOSS_IMAGE_PARTITION_DEPTH_2026_10.md)
- [MOSS Full refiner / native depth composition](../audits/MOSS_IMAGE_REFINER_DEPTH_2026_10.md): full-frame/partitioned execution, all update modes, CPU numerical/RNG and continuation evidence.
- [MOSS U-Net stochastic depth](../audits/MOSS_IMAGE_UNET_STOCHASTIC_2026_10.md): native-index masks across resolutions/replay, captured checkpoint policy, Full/LoRA/ReLoRA and CPU acceptance.
- [MOSS U-Net TREAD](../audits/MOSS_IMAGE_UNET_ROUTING_2026_10.md): per-grid routing plans, dense structural transport, rotary/text-copy preservation, CPU gradient/continuation acceptance.
- [MOSS U-Net folded BlockSkip CPU acceptance](../audits/MOSS_IMAGE_UNET_FOLDED_2026_10.md): dense teacher, structural gradients, frozen ownership and continuation.
- [MOSS frozen training block streaming](../audits/MOSS_IMAGE_FROZEN_SWAP_2026_10.md): resident adapters, tiled replay scopes and CPU transfer emulation.
- [MOSS Full/ReLoRA partition streaming](../audits/MOSS_IMAGE_PARTITION_STREAMING_2026_10.md): CPU gradient masters, merge refresh and conventional continuation.
- `docs/audits/MOSS_IMAGE_DEPTH_STREAMING_2026_10.md`: MOSS conventional partition streaming with depth transforms and Full refiner update modes.
- `docs/audits/MOSS_IMAGE_FULL_FRAME_STREAMING_2026_10.md`: complete-canvas conventional transfer, depth/refiner composition and full-frame global-summary continuation.
- `docs/audits/MOSS_IMAGE_CONVROT_TRAINING_2026_10.md`: explicit frozen ConvRot forward/backward policies, saved base-function identity, CPU continuation and generation acceptance.
- `docs/audits/MOSS_IMAGE_COMPILE_2026_10.md`: block-granular Full compilation, real CPU AOT gradients, checkpoint early-stop and exact continuation.
- `docs/audits/MOSS_IMAGE_OPTIMIZER_GROUPS_2026_10.md`: physical block bins, component LR/schedule retention, grouped optimizer continuation and empty ReLoRA reset ownership.
- `docs/audits/MOSS_IMAGE_COMPILE_REFINER_2026_10.md`: compiled caption/joint blocks with eager Full refiners, all-mode CPU gradients, conditioning and artifact continuation.
- `docs/audits/MOSS_IMAGE_COMPILE_ADAPTERS_2026_10.md` — resident all-method block compilation, CPU gradient/continuation/merge/export evidence and remaining hardware gates.
- `docs/audits/MOSS_IMAGE_CHECKPOINT_OFFLOAD_2026_10.md` — selected joint/tile checkpoint input CPU storage, pinned restore semantics, gradient/RNG/continuation evidence and GPU transfer gates.
- `docs/audits/MOSS_IMAGE_ASYNC_CHECKPOINT_2026_10.md` — bounded asynchronous checkpoint input leases, OOM/arena-generation contracts, CPU protocol/gradient/training evidence and hardware gates.
- [MOSS activation dispatch CPU acceptance](../audits/MOSS_IMAGE_ACTIVATION_DISPATCH_2026_10.md): policy/gradient/continuation, CPU CUDA guard, schema-owned UI defaults and remaining hardware gates.
- [MOSS learning rates and Control depth](../audits/MOSS_IMAGE_LEARNING_RATES_2026_10.md): corrected native Control depth ownership, independent update/schedule and continuation acceptance, legacy boundary and remaining hardware gates.
- [MOSS learning-rate form and previews](../audits/MOSS_IMAGE_LR_UI_2026_10.md): schema defaults/draft preservation, strict LR input, component details/curves and asynchronous lifecycle acceptance.
- [MOSS epoch crop augmentation](../audits/MOSS_IMAGE_CROP_AUGMENTATION_2026_10.md): actual VAE crop pixels, epoch plans, strict continuation, API/YAML and schema-backed UI; bounded CPU acceptance.
- [MOSS Control epoch crops](../audits/MOSS_IMAGE_CONTROL_CROP_2026_10.md): paired/reference canvas coordinates, detector order, crop-bound condition cache and outpaint known-region alignment.
- [MOSS priority epoch crops](../audits/MOSS_IMAGE_PRIORITY_CROP_2026_10.md): entry/repetition order, exact epoch counts, metadata preservation, Control YAML and marked continuation.
- [MOSS resolution curriculum with epoch crops](../audits/MOSS_IMAGE_CURRICULUM_CROP_2026_10.md): physical two-grid plans, actual cumulative warmup counts, priority/Control and strict phase continuation.
- [MOSS calibrated-codec crop objectives](../audits/MOSS_IMAGE_CODEC_CROP_OBJECTIVES_2026_10.md): inherited codecs, curriculum/REPA/MSE pixel oracles, pending continuation and artifact metadata generation.
- [MOSS concept crop curriculum](../audits/MOSS_IMAGE_CONCEPT_CURRICULUM_2026_10.md): actual focus/replay/multiplier batch counts, early saved-seed planning, per-epoch state counts and strict continuation.
- [MOSS noncrop concept curriculum](../audits/MOSS_IMAGE_CONCEPT_RESOLUTION_2026_10.md): deterministic bucket/area-fit geometry, actual occurrence counts, phase caches, planning progress and strict continuation.
- [MOSS online epoch crops](../audits/MOSS_IMAGE_ONLINE_CROP_2026_10.md): owned compressed inputs, immutable epoch schedules, matching checkpoint proof, retention and bounded CPU continuation/generation acceptance.
- [MOSS online crop curriculum](../audits/MOSS_IMAGE_ONLINE_CURRICULUM_2026_10.md): observed warmup boundaries, cumulative checkpoint proof after pruning, future count forecasts and CPU continuation/generation.
- [MOSS ordinary-geometry online concepts](../audits/MOSS_IMAGE_ONLINE_RESOLUTION_2026_10.md): max/random buckets, area fit, observed epoch totals, canonical latent windows and moved-folder continuation.
- [MOSS online concept plans](../audits/MOSS_IMAGE_ONLINE_CONCEPT_2026_10.md): combined source classification, canonical exposure/caption identity, signed batch deltas and CPU continuation.
- [MOSS online collector RNG](../audits/MOSS_IMAGE_ONLINE_RNG_2026_10.md): private query sampling, real-worker CPU continuation, drawn-seed strict signature restoration and versioned checkpoint compatibility.
- `docs/audits/MOSS_IMAGE_DYNAMIC_CROP_2026_10.md`: MOSS Control encode-time random crop geometry and buffered continuation.
- `docs/audits/MOSS_IMAGE_ORDINARY_CONTROL_FIT_2026_10.md`: ordinary/priority MOSS Control center/random crop and standalone runtime continuation.
- `docs/audits/MOSS_IMAGE_CONTROL_DISK_LATENTS_2026_10.md`: offline native Control disk latents, pixel-specific caches and deterministic regeneration.
- `docs/audits/MOSS_IMAGE_CONTROL_REPA_PIXELS_2026_10.md`: exact REPA teacher pixels for Control random windows/disk latents and scoped continuation contract.
- `docs/audits/MOSS_IMAGE_ONLINE_CONTROL_REPA_2026_10.md`: owned online Control REPA pixels, actual window/epoch replay and ephemeral startup warning/prefill fixes.
- [MOSS native-depth source-state migration](../audits/MOSS_IMAGE_NATIVE_DEPTH_RESUME_2026_10.md): named Full moments, EMA, runtime recipe rebinding and CPU continuation across layer edits.
- [MOSS analytical layer-removal folding](../audits/MOSS_IMAGE_DEPTH_LINEAR_2026_10.md): gated native FFN calibration, selective optimizer/EMA reset, CPU API/cancellation, inherited training and packed export.
- [MOSS Schedule-Free native-depth carry](../audits/MOSS_IMAGE_DEPTH_SCHEDULE_FREE_2026_10.md): training-y/z/variance, averaging clocks, pending/ordinary continuation, source/target validation and CPU evidence.
- [MOSS standalone VAE training](../audits/MOSS_IMAGE_VAE_DECODER_2026_10.md): raw model codec resolution, public config gates, CPU decoder/encoder scopes, official codec update and export boundaries.
- [MOSS single-frame/RGBA VAE training](../audits/MOSS_IMAGE_VAE_FRAME_2026_10.md): Qwen/Qwen2.1 raw frame IO, alpha supervision, KL normalization, spatial alignment and CPU acceptance.
- [MOSS decoder-only codec rebind](../audits/MOSS_IMAGE_VAE_DECODER_REBIND_2026_10.md): frozen latent-producer proof, separate streamed Full publication, bridge/refiner identity, CPU REST/CLI and receipt acceptance.
- [MOSS decoder rebind monitor controls](../audits/MOSS_IMAGE_VAE_DECODER_REBIND_UI_2026_10.md): candidate selection, canonical global job identity, related-run protection, async reconciliation and UI verification.
- [MOSS native/plain clean-head conversion](../audits/MOSS_IMAGE_CLEAN_IO_NATIVE_2026_10.md): native codec preservation, CPU regression and public jobs.
- [MOSS native clean adapters and Parent structure](../audits/MOSS_IMAGE_CLEAN_IO_NATIVE_ADAPTERS_2026_10.md): inherited training, codec-bound hidden grids, main identity contract and CPU acceptance.
- [MOSS clean-head selective optimizer warmstart](../audits/MOSS_IMAGE_CLEAN_OPTIMIZER_WARMSTART_2026_10.md): native/spatial/target/plain shared moments, strict seed binding and fresh run state.
- [MOSS warmstart with a fresh local refiner](../audits/MOSS_IMAGE_WARMSTART_REFINER_2026_10.md): active/parked ownership, neutral first attach and later mode activation.
- [MOSS decoder pair verification](../audits/MOSS_IMAGE_DECODER_PAIR_2026_10.md): independent codec/metadata proof, byte-exact shared readback and publication rollback.
- [MOSS decoder-bound adapter transfer](../audits/MOSS_IMAGE_DECODER_ADAPTER_REBIND_2026_10.md): proven weights-only LoRA/Control conversion, codec/source fingerprint rebinding, REST/CLI and CPU acceptance.
- [MOSS decoder-adapter monitor controls](../audits/MOSS_IMAGE_DECODER_ADAPTER_MONITOR_2026_10.md): explicit pair/candidate selection, global job reconciliation, cancellation and related-run operation guards.
- [MOSS Control initialization after decoder replacement](../audits/MOSS_IMAGE_CONTROL_INITIALIZATION_2026_10.md): weights-only pretrained loading, durable seed provenance, fresh optimizer state and source-independent continuation.
- [MOSS LoRA/ReLoRA weights-only initialization](../audits/MOSS_IMAGE_ADAPTER_INITIALIZATION_2026_10.md): public new-run seed input, strict adapter/base contracts, fresh optimizer and merge history, and seed-independent continuation.
- [MOSS inherited FP32 materialization for ordinary LoRA](../audits/MOSS_IMAGE_MATERIALIZED_LORA_2026_10.md): reconstructing declared ConvRot bases, durable generation execution metadata, explicit API/UI opt-in and seed-independent continuation.
- [MOSS inherited FP32 execution combinations](../audits/MOSS_IMAGE_MATERIALIZED_EXECUTION_2026_10.md): resident-reference optimizer/EMA oracles, checkpoint-input offload, frozen transfer simulation, Parent partitions and actual AOT continuation.
- [MOSS decoder CPU-job recovery](../audits/MOSS_IMAGE_OFFLINE_JOB_RECOVERY_2026_10.md): atomic latest-job journals, terminal restoration, verified interruption, unknown ownership guards and cross-manager start protection.
- [MOSS frozen inherited Qwen in LoRA](../audits/MOSS_IMAGE_LORA_FROZEN_TEXT_2026_10.md): fixed conditioning ownership, payload-bound caches, self-contained adapter generation and seed-independent continuation.
- [MOSS frozen Qwen through ReLoRA merges](../audits/MOSS_IMAGE_RELORA_FROZEN_TEXT_2026_10.md): independent text rank/alpha, unchanged conditioner caches, strict companions and cumulative initializer ownership.
- [MOSS fixed-Qwen BF16 LoRA acceptance](../audits/MOSS_IMAGE_FROZEN_TEXT_BF16_2026_10.md): BF16 base with FP32/BF16 factors, exact generation/continuation, packed Qwen and public precision transport.
- [MOSS fixed-Qwen structural execution](../audits/MOSS_IMAGE_FROZEN_TEXT_EXECUTION_2026_10.md): CPU source/factor alignment, gated/hybrid/Parent learning, offload/stream/AOT and pending continuation.
- [MOSS native-base structural adapters](../audits/MOSS_IMAGE_NATIVE_STRUCTURAL_ADAPTER_2026_10.md): gated/hybrid configure, frozen Qwen and algebra/precision continuation, generation cleanup and rollback.
- [MOSS configured native ReLoRA](../audits/MOSS_IMAGE_NATIVE_RELORA_2026_10.md): new native-grid structures, automatic topology resume, API/YAML method parity and validated MOSS hybrid form saves.
- [MOSS native frozen-structure ReLoRA](../audits/MOSS_IMAGE_NATIVE_FROZEN_STRUCTURE_2026_10.md): fixed residual/gate/hybrid payloads during caption/Qwen-only training, CPU continuation and generation acceptance.
- [MOSS Qwen-only native structures](../audits/MOSS_IMAGE_NATIVE_QWEN_STRUCTURE_2026_10.md): ordinary adapter payload retention, packed/BF16 continuation and fresh LoRA/ReLoRA initialization.
- [MOSS native packed seeds and BF16 DoRA](../audits/MOSS_IMAGE_NATIVE_QWEN_PACKED_2026_10.md): fixed-structure Qwen-only materialization/initialization and exact CPU continuation.
- [MOSS external SigLIP2 training](../audits/MOSS_IMAGE_EXTERNAL_TRAINING_2026_10.md): independent backbone/header ownership, local/inherited sources, LR/routing, four-method primary/EMA/pending continuation, VE-only scopes, public API/YAML/UI and CPU acceptance.
- [MOSS frozen SigLIP2 reference training](../audits/MOSS_IMAGE_EXTERNAL_REFERENCE_2026_10.md): four-method explicit-reference losses, live/cache/swap/prefetch, Qwen language updates, pending continuation and previews; mutable VE ownership remains pending.
- [MOSS frozen external VE assets](../audits/MOSS_IMAGE_EXTERNAL_ASSETS_2026_10.md): four-method primary retention, strict namespace splitting/source identity, selected frozen-asset continuation, owner rollback and automatic generation; mutable VE training remains pending.
- [MOSS external SigLIP2 generation](../audits/MOSS_IMAGE_EXTERNAL_GENERATION_2026_10.md): resident select/clear, local-only processor and explicit embedded VE, four production operations/API/PNG, source updates and cleanup.
- [MOSS external SigLIP2 foundation](../audits/MOSS_IMAGE_EXTERNAL_VISION_2026_10.md): portable processor/state codec, per-row gradients and internal generation timeline; public training wiring remains pending; explicit generation is covered above.
- [MOSS vision/reference feasibility](../audits/MOSS_IMAGE_VISION_FEASIBILITY_2026_10.md): current text-only encoder inputs and requirements for a learned visual-conditioning route.
- [MOSS native vision-conditioning foundation](../audits/MOSS_IMAGE_VISION_CONDITIONING_2026_10.md): strict Qwen image packets, actual DiT-loss visual gradients, state cleanup and local component roundtrip; public integration pending.
- [MOSS native reference generation](../audits/MOSS_IMAGE_REFERENCE_GENERATION_2026_10.md): verified local processor installation, positive-branch image tokens, adapter timelines and HTTP/UI/PNG wiring.
- [MOSS adaptive detail CPU port](../audits/MOSS_IMAGE_ADAPTIVE_DETAIL_2026_10.md)
- [MOSS native reference disk caches](../audits/MOSS_IMAGE_REFERENCE_CACHE_2026_10.md): frozen-Qwen cache identities, corrupt-entry rebuild and CPU/live parity acceptance.
- [MOSS reference swap and CPU prefetch](../audits/MOSS_IMAGE_REFERENCE_BUFFER_2026_10.md): occurrence identity, serialized native-Qwen ownership, worker failures and joined cleanup.
- [MOSS native Full vision training](../audits/MOSS_IMAGE_VISION_FULL_2026_10.md): independent visual ownership/LR, live references, v2 Qwen bundles, frozen INT8 language transport and CPU acceptance.
- [MOSS native visual adapters](../audits/MOSS_IMAGE_VISION_ADAPTER_2026_10.md): shared visual Linear factory, independent LR, LoRA/Control artifacts, reversible packed-base generation and CPU continuation.
- [MOSS native visual ReLoRA](../audits/MOSS_IMAGE_VISION_RELORA_2026_10.md): FP32 visual merges, cumulative inference, exact companion recipes, visual-only public scope and CPU acceptance.
- [MOSS native reference rebase](../audits/MOSS_IMAGE_REFERENCE_REBASE_2026_10.md): ordered RGB reference identities in shared batch/history ledgers, selection changes, epoch reload and CPU acceptance.
- [MOSS native reference online collection](../audits/MOSS_IMAGE_REFERENCE_ONLINE_2026_10.md): static paired references, owned unpaired collected targets, geometry journals and continuation.
- [MOSS Hybrid teacher initialization](../audits/MOSS_IMAGE_HYBRID_INITIALIZATION_2026_10.md): native/ConvRot shard ownership, fitting, CPU job lifecycle, publication and inspection.
- [MOSS execution memory](../audits/MOSS_IMAGE_EXECUTION_MEMORY_2026_10.md): token-grid checkpoint placement, execution-scoped calibration, main port and CPU acceptance.
- [MOSS external vision and U-Net structure](../audits/MOSS_IMAGE_EXTERNAL_STRUCTURE_2026_10.md): VE-only structural carriers, inherited continuation, public scope and partition composition.
- [MOSS Cautious and VE state residency](../audits/MOSS_IMAGE_CAUTIOUS_RESIDENCY_2026_10.md): floating optimizer equations, pending continuation, versioned policy and CPU/GPU acceptance boundaries.
- [MOSS initializer scope](../audits/MOSS_IMAGE_INITIALIZER_SCOPE_2026_10.md): API/YAML architecture guards, required-value enforcement and reproducible training census.
- [MOSS host-state CPU acceptance](../audits/MOSS_IMAGE_HOST_STATE_CPU_2026_10.md): symbolic placement, strict unpinned negatives, unchanged production guards and Control disk-cache table correction.
- [MOSS stochastic seed metadata](../audits/MOSS_IMAGE_SEED_METADATA_2026_10.md): flat PNG/JSON/DB seed parity, zero display, isolated replay and supplied-DB privacy checks.
- [MOSS mean/detail phase regions](../audits/MOSS_IMAGE_PHASE_REGIONS_2026_10.md): mass-preserving joint captions, public conversion, structural Full continuation, frozen adapter inheritance and fine-grid cost boundaries.
- [MOSS seam structure continuity](../audits/MOSS_IMAGE_SEAM_STRUCTURE_2026_10.md): per-image structure preparation, packed native-flow proximal, solver-stage numerical checks, effective edit receipts and quality boundaries.
- [MOSS regional Spatial CFG](../audits/MOSS_IMAGE_REGIONAL_PROMPT_2026_10.md): caption-context append, unchanged-side reuse, stage guidance, bounded masks, effective metadata and the remaining joint-Attention boundary.
- [MOSS in-loop background Flatten](../audits/MOSS_IMAGE_INLOOP_FLATTEN_2026_10.md): active-codec pixel correction, native-flow coefficients, exact tail predictions, history invalidation and per-image effective receipts.
- [MOSS generation block compilation](../audits/MOSS_IMAGE_GENERATION_COMPILE_2026_10.md): request-owned native block compilation, live adapter/offload state, fallback, restored forwards and CPU AOT/Inductor acceptance.
- [MOSS masked content initialization](../audits/MOSS_IMAGE_INPAINT_FILL_2026_10.md): original/blur/noise/erase starting states, immutable source pins, effective metadata and CPU/official-VAE acceptance.
- [MOSS measured VAE DC correction](../audits/MOSS_IMAGE_DRIFT_CORRECTION_2026_10.md): active-codec RGB bias, protected compositing, requested/effective metadata and CPU/official-VAE acceptance.
- [MOSS fixed edit steps](../audits/MOSS_IMAGE_FIXED_STEPS_2026_10.md): exact edit loop counts, native time constraints, independent solver oracles and CPU API/frontend acceptance.
- [MOSS edit input resizing](../audits/MOSS_IMAGE_EDIT_RESIZE_2026_10.md): image/latent filters, physical raw codec interpolation, inpaint API transport, mask protection and CPU/official-VAE acceptance.
- [MOSS CFG and Color Flatten](../audits/MOSS_IMAGE_COLOR_FLATTEN_2026_10.md): capability correction, shared decoded RGB smoothing, protected pixels, effective metadata and scoped CPU/frontend acceptance.
- [MOSS spatial operators](../audits/MOSS_IMAGE_BLOCK_OPERATORS_2026_10.md): packed/CNN/phase CNN joint-caption semantics, calibrated conversion and strict artifact binding.
- [MOSS boundary relaxation](../audits/MOSS_IMAGE_BOUNDARY_RELAXATION_2026_10.md): native-flow soft/noised pins, salient feather preservation, applied receipts and CPU acceptance.
- [MOSS Regional Attention](../audits/MOSS_IMAGE_REGIONAL_ATTENTION_2026_10.md): read-only joint-caption K/V, spatial log-bias, true-length/phase RoPE, query memory bounds and CPU acceptance.
- [MOSS outpaint pixel reconciliation](../audits/MOSS_IMAGE_OUTPAINT_PIXELS_2026_10.md): shared seam/paste controls, native HF reconstruction, effective defaults and CPU/official-VAE acceptance.
- [MOSS outpaint B1 and unpinned preview](../audits/MOSS_IMAGE_OUTPAINT_B1_2026_10.md): native-flow clean projection, generated-side low-frequency collar and display-only preview acceptance.
- [MOSS B2/RePaint](../audits/MOSS_IMAGE_OUTPAINT_B2_2026_10.md): native-flow time travel, logical conditioning replay, solver/cache resets, per-visit progress and CPU acceptance.
- [MOSS Schedule-Free Full transitions](../audits/MOSS_IMAGE_COMPACT_SF_TRANSITIONS_2026_10.md): ordinary/carried training-y sources, averaging clocks, z/variance migration and next-update/replay oracles.
- [MOSS packed Schedule-Free transport](../audits/MOSS_IMAGE_SF_PACKED_TRANSPORT_2026_10.md): CPU real-code migration/restore, mixed dtype evaluation and strict contiguous-state validation; CUDA update acceptance remains separate.
- [MOSS retained refiner topology transitions](../audits/MOSS_IMAGE_RETAINED_REFINER_TRANSITION_2026_10.md): unchanged codec/grid refiner weights and moments, bound source/target manifests, Full training and ordinary continuation.
- [MOSS retained refiner external hidden grid](../audits/MOSS_IMAGE_REFINER_HIDDEN_GRID_2026_10.md): physical-codec-preserving parent/flat transitions, source recipe binding, independent gradient and Full/API acceptance.
- [MOSS combined refiner width/topology](../audits/MOSS_IMAGE_REFINER_COMBINED_RESIZE_2026_10.md): source/intermediate/target declarations, moment resets, mapped EMA, SF averaging and normal continuation.
- [MOSS refiner ownership transitions](../audits/MOSS_IMAGE_REFINER_OWNERSHIP_TRANSITION_2026_10.md): AdamW mode/width/topology continuation, trained parked moments, independent LR, EMA and explicit SF refusal.
- [MOSS Adafactor / truncated refiner transitions](../audits/MOSS_IMAGE_REFINER_ADAFACTOR_2026_10.md): factorized moment validation, strict optimizer dynamics and grow/shrink ownership/topology CPU continuation.
- [MOSS native bnb state transport](../audits/MOSS_IMAGE_BNB_STATE_TRANSPORT_2026_10.md): real CPU bnb state initialization, auxiliary-map-safe validation and retained-refiner topology/name/parked-state transport.
- [MOSS bnb refiner width migration](../audits/MOSS_IMAGE_BNB_REFINER_WIDTH_2026_10.md): source bundle reload, real refiner configuration/ownership ports, grow/truncate and validated branch-moment resets.
- [MOSS standard RingBuffer parameter ages](../audits/MOSS_IMAGE_RINGBUFFER_PARAMETER_AGES_2026_10.md): per-owner AdamW bias correction, legacy/empty-state clock retention and real CPU MOSS width/mode continuation.
- [MOSS packed optimizer age conversion](../audits/MOSS_IMAGE_OPTIMIZER_AGE_CONVERSION_2026_10.md): bnb/RingBuffer owner ages, mixed-state detection and common-loader refusal of failed foreign conversion, verified on CPU.
- [MOSS Lion owner ages](../audits/MOSS_IMAGE_LION_PARAMETER_AGES_2026_10.md): ordinary/fused owner clocks, legacy anchoring and real CPU MOSS width/mode/topology continuation with independent Lion equations.
- [MOSS frontend sampling/replay](../audits/MOSS_IMAGE_FRONTEND_SAMPLING_REPLAY_2026_10.md): mode/depth-aware schema defaults, validated applied metadata, four generation transports and strict isolated frontend acceptance.
- [MOSS host-gradient optimizer warmstart](../audits/MOSS_IMAGE_HOST_WARMSTART_2026_10.md): shared AdamW/Adafactor seed initialization with runtime CPU-master validation, resident parity, pending resume and public API acceptance.
- [MOSS fresh host refiner and parked policy](../audits/MOSS_IMAGE_FRESH_HOST_REFINER_2026_10.md): target decay retention, mutation-free preparation refusal, fresh refiner initialization, host-gradient continuation and joint reactivation.
- [MOSS compact optimizer carry](../audits/MOSS_IMAGE_COMPACT_CARRY_2026_10.md): fresh fine owners, named source state, boundary-bound EMA and immediate Full transitions.
- [MOSS compact Full transitions](../audits/MOSS_IMAGE_COMPACT_TRANSITIONS_2026_10.md): structural optimizer/EMA migration, retained depth topology chain and precise mixed-dtype exports.
- [MOSS compact fine-state stages](../audits/MOSS_IMAGE_MULTISCALE_2026_10.md): coarse joint DiT plus narrow fine image ResNets, public conversion, strict reload and CPU training/continuation acceptance.
- [MOSS outpaint B3](../audits/MOSS_IMAGE_OUTPAINT_B3_2026_10.md): known-image host K/V capture, positive generated-query attention, operator/regional/NAG composition and CPU AOT acceptance.
- [MOSS commitment front](../audits/MOSS_IMAGE_COMMIT_FRONT_2026_10.md): low-frequency native-flow EMA front, B2/stage clock, schema-backed UI and CPU/official-VAE acceptance.
- [MOSS frozen refiner H2D acceptance](../audits/MOSS_IMAGE_FROZEN_REFINER_2026_10.md) — Full refiner-only frozen streaming, CPU parity and resume boundaries.
- [MOSS packed refiner-only acceptance](../audits/MOSS_IMAGE_PACKED_REFINER_2026_10.md) — retained INT8 DiT, decoded function, owned Qwen and CPU continuation.
- [MOSS VAE tiling details](../audits/MOSS_IMAGE_TILING_2026_10.md) — native/normalized codecs, Context/Blend budgets, global GroupNorm, encoder tiling, exact restoration and effective metadata.
- [MOSS queue model residency](../audits/MOSS_IMAGE_KEEP_HOT_2026_10.md) — combined budget, phase reuse, override snapshots, failures and queue-end release.
- [MOSS generation Qwen override](../audits/MOSS_IMAGE_TEXT_OVERRIDE_2026_10.md) — local directory/exact-file/index/ConvRot selection, retained tokenizer, RNG/restore and actual metadata.
- [MOSS generation VAE override](../audits/MOSS_IMAGE_VAE_OVERRIDE_2026_10.md) — native codec selection, exact standalone-file loading, original restoration and bound-codec refusals.
- [MOSS refiner mode/Parent inheritance](../audits/MOSS_IMAGE_REFINER_INHERITANCE_2026_10.md) — source-mode provenance, header admission, edit/YAML parity and unchanged packed structures.
- [Iris / MOSS main integration feature table](../audits/IRIS_MOSS_MAIN_INTEGRATION_2026_10_22.md) — latest main U-Net compatibility, CPU/UI gates, one GPU window and run185 recovery.
- [Architecture feature matrix](ARCHITECTURE_FEATURE_MATRIX.md) — generation/training registries and native U-Net/phase/Control ports across all 20 architectures.

MOSS generation timing: [measurement contract and grouped GPU checklist](MOSS_IMAGE_GENERATION_PERFORMANCE.md), [implementation plan](MOSS_IMAGE_GENERATION_PERFORMANCE_PLAN.md).

| [SHARED_SPARSE_ATTENTION.md](SHARED_SPARSE_ATTENTION.md) | Shared inference sparse policy, per-architecture ownership/census, exact boundaries and acceptance. |

- [MOSS generation performance acceptance](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md): official SFT timings, diagnostic latency correction, shared/individual ownership, actual images, failed cache recipe and original production recovery.

[2026-10-24 main publication and cleanup](../audits/MOSS_MAIN_PUBLICATION_2026_10_24.md) records latest-main compatibility,208 CPU passes, frontend checks, preserved assets and uninterrupted run185.


[ConvRot GEMM tuning](CONVROT_GEMM_TUNING.md): PR2475 assessment, shared ownership and bounded CPU/GPU acceptance.

- [Multiscale CNN scale/epsilon options](CNN_SCALE_EPSILON_OPTIONS.md): shared topology boundary, persistence and matched quality gate.

## Hub checkpoint publication

[非同期Hubチェックポイント](HF_CHECKPOINT_UPLOAD.md) — 共通保存通知、保持と履歴、retryとCPU/GPU受入境界。

[Prefill/planning/Hub GPU監査](../audits/PREFILL_RESTORE_HF_GPU_2026_10_26.md) — quiet計時、数値判定と決定的対照、手動初期uploadと通常保存、本番復旧。

[HF LFS実体保持・5000step再開監査](../audits/HF_LFS_RETENTION_2026_10_26.md) — 退役OID journal、明示実体削除、保持SHA保護、障害注入と本番復旧。

- [Concept history priority and natural-language matching](CONCEPT_HISTORY_PRIORITY.md):
  options, shared/individual ownership, continuation limits and bounded GPU acceptance.
- [CPU audit](../audits/CONCEPT_HISTORY_PRIORITY_CPU_2026_10_28.md): synthetic training,
  online-journal correction, source hashes and CPU/frontend evidence.

- [Concept history GPU acceptance](../audits/CONCEPT_HISTORY_PRIORITY_GPU_2026_10_28.md):
  official Anima and tiny MOSS equivalence, overhead, safe main integration and retained production hold.

- [Concept production resume](../audits/CONCEPT_PRIORITY_PRODUCTION_RESUME_2026_10_28.md): changed-dataset audit, saved sample shift1.0, real history/optimizer continuation and wall performance.

- [CPU改善の実装仕様と保守境界](CPU_IMPROVEMENTS_IMPLEMENTATION.md) — 共通所有権・CPU受入と公開境界。

- [CPU readinessと公開metadata](CPU_READINESS.md) — read-only census、状態の意味、guarded CPU gate。

- [CPU改善17項目の最終受入](../audits/CPU_IMPROVEMENTS_ACCEPTANCE_2026_10_30.md) — source/test/公開後gate対応、計測と制約。
