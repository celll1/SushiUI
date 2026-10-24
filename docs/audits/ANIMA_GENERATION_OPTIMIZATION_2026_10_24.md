# Anima CFG, pointwise fusion and allocator acceptance (2026-10-24)

Plan: [ANIMA_GENERATION_OPTIMIZATION_PLAN.md](../decisions/ANIMA_GENERATION_OPTIMIZATION_PLAN.md). Implementation ownership and exclusions: [ANIMA_GENERATION_OPTIMIZATION.md](../guides/ANIMA_GENERATION_OPTIMIZATION.md). Previous matched topology investigation: [run185 profile](ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.md).

## Scope and protocol

Native Anima and the exact saved run185 checkpoint were tested in one reserved GPU window. The latter retains all 28 inherited blocks, the 6/16/6 fine/coarse/fine grid, CNN256 middle stages, rank64 local/boundary/skip modules and adaptive parent gates. Native text-encoder/VAE companions were validated independently; FP32 training master weights were cast privately to BF16 for generation only. No probe weights or optimizer files were saved.

NVIDIA RTX 6000 Ada, PyTorch 2.10.0+cu130, FA2, BF16, one image, seed 713, 16 Euler steps, CFG 3, KV cache ON, keep-hot ON. Each of five variants has three timed samples at 512/1024/1536, giving 90 primary samples. Variant order alternates. Every timed generation starts after an untimed two-step generation of the same variant, with unused allocator storage cleared before that setup; a preceding variant cannot supply its retained workspace. Initial 16-step calls, including compilation, are recorded separately. CUDA synchronization brackets wall time. Same latent capture is present in every variant.

All successful primary/lifecycle rows use the production DiffusionPipelineManager entry points. The GPU driver invokes that manager directly rather than the HTTP generation routes. CPU contract tests cover the routes/transports and UI state. Clocks/temperature/power are recorded, not fixed. These are local measurements from one prompt/seed; do not compare their absolute latency against a different audit protocol or infer broad quality acceptance.

## Warm total generation time

Median seconds; parentheses are change from the same model/resolution baseline. Raw samples, denoise phases, allocated/reserved memory and numerical differences are retained in the acceptance receipt.

| Model | Pixels | Baseline | CFG batch | Pointwise fusion | Allocator reuse | Combined |
|---|---:|---:|---:|---:|---:|---:|
| native | 512 | 2.517 | 1.463 (-41.9%) | 2.846 (+13.0%) | 2.552 (+1.4%) | 1.426 (-43.4%) |
| native | 1024 | 7.231 | 7.412 (+2.5%) | 7.072 (-2.2%) | 7.214 (-0.2%) | 7.337 (+1.5%) |
| native | 1536 | 18.940 | 20.136 (+6.3%) | 18.855 (-0.4%) | 19.166 (+1.2%) | 19.949 (+5.3%) |
| run185 | 512 | 2.390 | 1.283 (-46.3%) | 2.674 (+11.9%) | 2.396 (+0.3%) | 1.403 (-41.3%) |
| run185 | 1024 | 4.194 | 4.206 (+0.3%) | 4.100 (-2.2%) | 4.168 (-0.6%) | 4.131 (-1.5%) |
| run185 | 1536 | 10.854 | 11.329 (+4.4%) | 10.775 (-0.7%) | 10.936 (+0.8%) | 11.292 (+4.0%) |

End-to-end allocated peaks are dominated by VAE decode here and barely change with CFG batching. They do not measure denoiser-only activation peaks. Reserved workspace after generation and the stage reuse/trim decisions are recorded separately.

## Memory and output differences

| Model | Pixels | Peak allocated baseline / CFG (GiB) | CFG max latent error | CFG relative L2 | Pixel RMSE (0–255) |
|---|---:|---:|---:|---:|---:|
| native | 512 | 6.531 / 6.535 | 0.78125 | 0.028493 | 16.944 |
| native | 1024 | 9.633 / 9.633 | 2.8125 | 0.0709075 | 24.701 |
| native | 1536 | 14.799 / 14.798 | 0.453125 | 0.0511808 | 11.924 |
| run185 | 512 | 6.633 / 6.633 | 2.32031 | 0.119732 | 19.437 |
| run185 | 1024 | 9.728 / 9.728 | 3.97656 | 0.1595 | 26.179 |
| run185 | 1536 | 14.912 / 14.909 | 0.429688 | 0.069527 | 3.406 |

Fusion-only and allocator-only runs match the sequential baseline exactly at the final predecode latent and PNG pixels, for both models at all three resolutions. CFG and combined deliberately use B=2 kernels: they are not bit-identical to sequential B=1. Repeated PNG hashes are stable within each variant. The original CFG formula, FP32 accumulation, scheduler and random noise seed are retained; shape-dependent GEMM/attention rounding can accumulate over denoising. This is not a quality ranking. Representative native/run185 baseline and CFG images were inspected separately; preserved raw images remain available for owner review.

Both models also pass 512px img2img/inpaint baseline+combined smoke cases, cancellation unwinding, regeneration after cancellation and explicit memory release. Cancelled requests clear residency and the fusion ContextVar. Every final probe process reports zero Torch allocated/reserved bytes after release and exits before production resumes. Compiler code caches are not model tensors; CUDA graphs and weight freezing remain disabled.

## Defaults and adoption

| Option | Default | Decision |
|---|---|---|
| `anima_cfg_batch` | OFF | Useful optional low-token fast path. B=2 changes activation geometry and produces nonzero output differences, sometimes changing the fox pose in the inspected 1024px sample. Benefit reverses at larger sizes, preventing universal auto-enablement. Incompatible compositions report sequential fallback. |
| `anima_fuse_pointwise` | OFF | Actual fused kernels execute and exact parity passes. Warm benefit is size-dependent and can reverse because compiler dispatch replaces very small eager launches. First-use compilation also costs time. Keep explicit opt-in rather than claim universal acceleration. |
| `anima_reuse_allocator` | OFF | Exact output and lifecycle pass, but increased reserved workspace and small/variable wall-time changes do not justify a new default. The 2 GiB unused-storage threshold is checked at stage trims; later request-cache teardown can free additional storage. |

The combined switch set is selectable, not a new global preset. The defaults are centrally defined and identical across all four image transports. No training option or saved sample configuration is adopted from a probe.

## Verification and integration gates

CPU: 94 tests  + 12 subtests pass, changed backend files compile and real-import with CUDA initialization guarded; CUDA remains uninitialized. Tests cover branch order/geometry, all samplers, live 28-block multiscale execution in FP32/BF16, FP16/BF16/FP32 eager formulas, gradients/weight immutability, scope restoration, compiler fallback versus device failure, allocator bounds/model mutation, and API/default/metadata census.

Frontend source review covers defaults, types, all multipart transports, queue/loop/dequeue, gallery restore, cancellation/error paths and controls. Type-check and isolated production build exit 0 using installed dependencies. 81 behavioral contracts pass, including omitted/explicit-false option values and schema-driven controls. A later live-browser attempt confirms the Anima section is hidden for the current Ming model. Loading Anima is refused by the active-training lock, so three-option display and persistence remain unverified; see the follow-up below.

Before main integration: confirm both GPU cases/release receipts, current CPU/UI results, unchanged protected production settings, latest-main ancestry and a clean candidate tree. Use ff-only integration while preserving the owner frontend/.package_hash bytes and any concurrent main commits; never reset/stash owner changes. The existing backend is restarted only through its documented API while no training/probe child is live, and the new published defaults plus unchanged production settings are checked before one resume request.

The initial owned probe was interrupted during first-use warmup to correct allocator-state isolation before accepting timed results. Its log/receipt remain preserved. The native 45-row matrix then passed all timing/output checks; release qualification separately exposed 9,569,280 retained bytes. GC identified only scheduler arrays of 36 logical bytes; clearing the cuBLAS pool and offloading those arrays reduced allocated/reserved bytes to 0. The shared explicit release path was repaired and CPU/GPU requalified. Completed native timings are retained by source-receipt SHA rather than repeated; only post-measurement release handling changed. All intermediate release attempts remain preserved. The full run185 matrix uses the repaired release path. An additional device-error guard changes only exceptional unwinding, not the measured successful arithmetic. No failed or interrupted rows are included in the 90 samples.

## Small-operation dispatch diagnostic

A separate bounded diagnostic loads no model weights. It compares 100 modulation/residual pairs per sample, three repeats, B1/B2 and 32/64 token-square grids. All outputs match exactly and allocated/reserved bytes return to 0. The table uses measurements after compilation has been primed. CUDA event intervals include submission gaps; they are not a sum of exclusive kernel durations.

| Batch | Token grid | Shared eager loop (ms) | Compiled loop (ms) |
|---:|---:|---:|---:|
| 1 | 32x32 | 5.007 | 6.071 |
| 2 | 32x32 | 5.388 | 8.606 |
| 1 | 64x64 | 8.983 | 8.170 |
| 2 | 64x64 | 22.927 | 13.919 |

The crossover is visible: compilation dispatch costs outweigh launch savings at the small grid; larger B2 tensors benefit. This supports keeping fusion explicit. The shared eager 32-grid loop also remains close to the inline arithmetic control, so the prior audit and this protocol must not be used as an isolated measurement of a disabled-option regression. Full-model results, not this synthetic loop, determine adoption.

## Production restoration

Original run185 resumed from step53278 and its exact optimizer; actual finite-loss updates reached step53282 (loss 0.17352501). Named optimizer restoration reports942 tensors restored /0 fresh. API params, sample configuration and YAML SHA remain unchanged. The original source model/optimizer/state files were protected by SHA-256, and probe settings/weights were not installed into production.

Sanitized GPU/CPU/resume receipt（非公開証跡） retains samples and precise scope. Machine-local source paths, raw logs, configs, generated PNGs, request guards and all failure history remain in the ignored evidence directories.

Main publication: code commit `4d76b9b06` was integrated by ff-only from the latest main, preserving the owner frontend/.package_hash bytes. The documented API restart was performed once while training/probes were stopped. Published OpenAPI and defaults for all four image transports passed; a fresh trainer import passed with CUDA uninitialized before the single original-setting resume. No backend restart followed that resume.

## Browser attempt and authorized cleanup (2026-10-24)

The owner requested browser display/persistence checks without stopping run185. The live UI initially had Ming Layer loaded. Selecting Anima and clicking Load Model returned `Cannot start model load; blocked by: training run 185.` The safety lock was respected; the original Ming selection was restored, and its loaded source stayed unchanged. No generation or training control request was submitted. Three-option visibility and ON/OFF persistence still require a window where Anima can be loaded. This attempt does not replace that acceptance gate.

The owner-authorized three disposable cache roots were removed after a fresh 351-file dry run and SHA checks. Their source/configuration/text evidence (314 files, 9,645,655 bytes) was copied to protected local evidence first. Removed cache roots contained 331,784,490 logical bytes; all 553 protected outside files retained their hashes. Generated images, original sources/configuration/logs, receipts and production files are preserved. Inventory now marks the three roots cleaned. Observed free-space increase was 321,347,584 bytes; concurrent disk activity can affect this number.

Read-only checks confirm run185 continued from step 53534 to 53588 with finite loss 0.13285449, unchanged params/sample/YAML and the original generation-model source. No backend restart was performed.
