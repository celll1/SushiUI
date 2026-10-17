# MOSS debug and paired diagnostics acceptance

Updated 2026-10-17 on `codex/moss-image`. Existing training options are connected
without adding public parameters or changing default values.

| Existing option | MOSS implementation |
|---|---|
| `debug_latents` | Queue detached first-item packed tensors; save after backward |
| `debug_latents_every` | Existing first-MNT debug cadence; zero never dumps |
| `qwen_debug_latent_view` | `latent` keeps tensor views; `pixel` additionally writes target/noisy/x0 WebP and a selected null-teacher view when available |
| `convergence_diagnostics_enable` | Capture one paired training exposure and compute six shared metrics plus three companion images |
| `convergence_diagnostics_interval` | Evaluate at the first completed MNT batch boundary crossing a due interval; zero disables evaluation |

## Native tensors and debug artifacts

Dumps retain normalized outer2x2-packed BCHW tensors. Velocity is noise-clean;
`x0 = noisy - sigma*prediction`; model time is the actual FP32 time1000*sigma.
Metadata records layout, caption context, actual CFG-null role, selected teacher
status, first-item core loss/reconstruction and batch means. Unselected teacher
rows are not presented as computed zero predictions. Per-item core loss excludes
batch auxiliary terms; the batch total includes them.

Only one first-item snapshot is retained, detached from the training graph. CPU
copies are deferred until after backward and own their storage, including when
the CPU encoding cache reuses its previous buffers. Pixel decode is deferred too,
with ambient autocast disabled and the native or restored target codec in FP32.
The shared exclusive decode-residency scope parks/restores model/optimizer state,
mutable slots and gradients. Module modes and CPU/CUDA RNG state are restored on
success and decoder failure. A residency-restoration failure remains fatal.
Tensor dumps use temporary-file replacement; a pixel decode failure retains the
tensor artifact and reports fallback. Default/inactive paths allocate no snapshot.

## Paired diagnostic semantics

The snapshot holds clean/noisy latents, the actual text embeddings/mask and the
paired Control image from the same first training item. No original-image
re-encoding, random GT VAE sampling, unrelated preview prompt or preview reference
is substituted for that target. Native FLUX.2 BN normalization and restored
NormalizedImageVAE boundaries use the same decode path as generation.

Diagnostics run independently of scheduled or on-demand previews. A due interval
inside an MNT window is evaluated at the completed window boundary: e.g. due3
can produce actual-step4 output. Receipts retain both steps; already processed
intervals are not repeated by a later preview. `sample_steps` is the positive
integer depth of a diagnostic-only conditional Euler trajectory from the cached
noisy exposure and its actual starting sigma to zero. The text/Control condition
is unchanged; this is not the configured preview CFG/NAG/sampler path. Stop is
polled per Euler stage. Shared sampling progress reports diagnostic work and the
trainer restores its training progress afterward; callback failures do not abort
an otherwise healthy run.

The one-step x0 uses training-forward weights before its update. The full
trajectory uses diagnostic-time weights, which may include intervening optimizer
updates. Thus the trajectory-gap metric includes that timing difference; it is
not an isolated solver-quality measurement. Receipts explicitly record both
weight roles and the target identity. Three PNG companions are single_x0,
gt_roundtrip (the decoded actual training target) and rollout. The six metrics
are latent channel mean/std gaps, rollout luminance gap, low-frequency power,
8px cell periodicity and single/rollout luminance-error gap. These observations
are not a convergence, overfitting or generated-image-quality guarantee.

MOSS native Control explicitly declares its x0 producer. Other architectures'
generic Control paths retain their previous refusal/availability boundaries.
The common declaration test now resolves import aliases and token-native
non-dispatch handlers rather than assuming every newer architecture has an ops
module. Missing historical gate-baseline comparisons are skipped explicitly;
current consumer, tensor and runtime checks still execute.

## Verification

CPU and CUDA compare saved packed tensors and native decoded pixels, all model
gradients with debug off/on, and a manually integrated Euler trajectory. Tests
cover CPU-buffer reuse, interval crossing/duplicate suppression, selected/unselected
null teacher metadata, cancellation and decoder-failure restoration, ambient
autocast, five-field API/OpenAPI default parity and malformed preflight settings.
Focused verification passed161 tests (18 skipped) in81.80s; the added integration
matrix passed34 (8 CUDA cases skipped) in38.25s. Final output/progress/precision,
preflight/default and configuration checks passed34 in9.06s (23 other cases
excluded from that narrower run). These suites overlap. The broad run passed1923
plus6 subtests (124 skipped) in503.86s; it also exposed three inherited-codec
cases whose helper wrongly required crop-loss metrics for any auxiliary-options
dictionary. That assertion now requires actual positive crop activation; all
three diagnostic cases and existing active crop checks pass in focused runs.
The full broad suite was not repeated. No unresolved failure remains from it.
Two historical gate checks skip because their baseline commit is absent.
CPU/static receipt（非公開証跡）.

Actual public ASGI create/read/edit and YAML preparation cover LoRA/Full/ReLoRA/
Control. Ordinary and MNT2/GAS4 continuation covers native/parent LoRA/Full and
swapped Full at64px. Native/parent Control is tested without scheduled previews;
inherited swapped LoRA/ReLoRA/Control also train, diagnose, export and generate.

| Actual RTX6000 Ada CUDA scope | Result | Peak allocated |
|---|---|---|
| Tensor/pixel/RNG/Euler oracles and injected decode failure |4 passed on final source;9.391s total|21,176,320 bytes|
| Mutable native/packed/parent/hybrid/swapped Full/LoRA/ReLoRA/Control with debug/diagnostics, preview/save/resume |8 passed;76.078s total|43,324,416 bytes|
| Official packed SFT DiT + Qwen + native VAE,512px rank4 LoRA, BF16 model/FP32 decode |2 updates;85.828s|9,933,031,936 bytes|

The official run disabled ordinary sample generation, enabled both cadences at1
and pixel debug, and used diagnostic depth1. It produced8 debug files (two PT
snapshots and six WebP views),8 diagnostic files (two JSON receipts and six PNGs)
and12 finite metric values. All84 training checkpoint calls completed. Frozen
DiT SHA256 stayed
`60516d41b9443bead40c3ac4eee75f4c902ab64a0e7137251cf3a51c823c6c23`;
frozen VAE SHA256 stayed
`0f7c23d4f709f18b25ad6cfdf76c6099fe5a66f0b08f3c2bb468846e19eae9e8`.
The saved adapter is39,035,388 bytes. The official diagnostic triplet was visually
inspected: the fox/forest/snow scene is preserved and no file/image corruption
was visible. Depth1 and two updates establish integration, not convergence or
image quality. Later bookkeeping/progress refinements are covered by final CPU
and tiny-CUDA checks rather than implying a second official run.

Receipts: CUDA tensor/pixel/RNG oracles（非公開証跡）,
CUDA mutable continuation（非公開証跡）,
official training（非公開証跡）.

All CUDA probes check owner generation/training idle before/after and run as
standalone processes. No server was started, stopped or restarted. Compilation
and real API/trainer imports run with CUDA triggers stubbed and CUDA initialization
asserted absent in CPU verification. Frontend static review covers all five fields,
MOSS pixel-mode visibility, defaults, zero intervals, edit/preset transport,
progress, cancellation and error fallback. Eleven frontend helper checks and TSX
syntax transpilation pass; owner build/type-check and live branch UI acceptance
remain pending.

Main remains `4a5dfd4b`; the Anima-specific refiner/U-Net changes were reviewed in
the preceding regularization audit. No new shared U-Net runtime change was found.
REPA, reference conditioning/caches, latent refiner and broader quality acceptance
remain open. This does not complete the full MOSS integration objective.
