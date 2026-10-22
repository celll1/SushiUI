# MOSS optimized ConvRot with an inherited frozen refiner

The Control override refusal recorded below is superseded by [Control ConvRot acceptance](MOSS_IMAGE_CONVROT_CONTROL_2026_10.md); the original LoRA evidence and other boundaries remain.

Baseline `ebbb57e60`, branch `codex/moss-image`. This supersedes the optimized-mode refusal in the earlier packed/frozen-refiner audits; their other boundaries remain.

## Supported behavior

Explicit LoRA `transient_bf16`, `cached_bf16` and `prefetch_bf16` may retain an equipped refiner in `base_only`. Existing ConvRot checks still require a frozen packed DiT, CUDA and BF16 weights/training. Cached modes refuse Block Swap; transient may select conventional H2D-only streaming. Full/ReLoRA/Control optimized overrides and FP8 plus explicit ConvRot overrides remain refused. Branch creation, resize and updates remain Full contracts.

The equipped source must initially declare decoded ConvRot execution. An explicit optimized override replaces that source execution, preserving the refiner manifest/weights binding. Every refined forward checks the selected optimized record against current packed targets, BF16 compute and fused/cache/prefetch flags before native layers. Mutable or missing execution declarations refuse. The source packed buffers and refiner remain frozen; factors retain normal ownership. The existing `moss_convrot_base_forward` declaration binds the selected base function across saves, pending continuation and generation. Cache storage remains non-persistent and is released by the existing training-finally path. Cache policies can change when they implement the same declared function; changing to decoded arithmetic refuses normal resume.

No API field or default was added. OpenAPI and capability/UI descriptions expose the newly admitted combination. Existing mode selection, source/preset restoration, submission, cancellation and error paths are retained.

## Verification boundary

CPU tests use `moss_image_convrot_cpu_backend.py`: host transfer substitutes and CPU numerical kernels execute the real frozen custom autograd nodes. A deliberate +0.03125 kernel output distinguishes optimized forward from decoded forward, so accidentally selecting decoded arithmetic cannot satisfy the oracle. Independent dense models use decoded BF16 weights plus the same explicit forward term; their ordinary autograd provides the input/time/text/factor/Control reference gradients. This proves algebra, ownership and wiring, not CUDA kernel accuracy, asynchronous transfer, device memory, speed or official-weight quality.

`moss_image_optimized_frozen_refiner_test.py` covers all three modes, Native/Parent-hybrid, LoRA/LoHa/LoKr and Control-conditioned graph oracles; actual LoRA with live Qwen, partitions, EMA, MNT2/GAS3 pending continuation, PNG previews and trained artifact generation; transient H2D-only streaming; changed-function resume refusal; cached/prefetched same-function continuation; valid-input runtime drift; public create/edit/YAML; and complete refined-prediction active-window/zero-strength/unload/failure recovery. Latest per-case reconciliation gives **89 new + 361 existing = 450 passing cases**, zero unresolved failures/skips. The acceptance run first had two Parent fixtures missing topology metadata; the final four generation cases pass after adding it. Three old implicit-dtype refusal cases were obsolete because the default is BF16; explicit-FP32 refusal cases now pass. Product code did not change after acceptance. See machine-readable receipt（非公開証跡） for complete run lineage.

Frontend review: only explanatory text changed; existing API types, SSOT defaults, selectors and operation state transitions are retained. Common and MOSS source contracts, type-check and isolated production build are reported separately from browser operation. Common contracts: **63 passed**; all MOSS frontend contracts: **246 passed**. Type-check: exit 0, zero diagnostics. Isolated production build: exit 0. Initial environment-only failures and npm argument handling are recorded in the receipt. No browser or physical GPU acceptance is claimed.

## Remaining scope

Official-weight CUDA numerics/quality, DMA/overlap/VRAM/speed, browser interaction, optimized Full/ReLoRA/Control execution and unlisted option/dtype/topology combinations remain pending or refused under their respective contracts. The broader integration goal remains active.

## Probe lifecycle

After all verification jobs were terminal, owner-authorized cleanup removed 3,608 synthetic/build files (5,268,476,635 bytes) from the two registered session roots. All 4,572 protected paths still exist; 4,570 protected files retain their exact hashes. Configuration, source, logs and input assets remain. Safetensors headers (2,320) and optimizer non-tensor/scalar metadata (1,140) were preserved with zero unreadable records. The shared local inventory was refreshed and marked cleaned; 35,038,045 logical bytes remain in the probe roots. Evidence and lifecycle scripts are retained under the ignored main-checkout `local/moss-optimized-refiner-20261021/`. Official models, worktrees, shared dependencies and other sessions were excluded. Later probes use explicit retain-all pytest settings to prevent framework pruning while preserving configurations.
