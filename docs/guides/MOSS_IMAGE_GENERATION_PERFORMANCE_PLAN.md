# MOSS generation performance plan

Start:2026-10-23, main99e1957f9. Branch `codex/moss-generation-performance`.
Owner run185 stays running during instrumentation and CPU verification.

## Baseline and purpose

Official1024px/50 Euler/CFG3 runs took Base268.44s and SFT259.52s excluding
loading but including Qwen and VAE. These are acceptance runs, not bottleneck
profiles. Qwen uses reference convolution/GDN kernels, native attention is
selected, compile and inference caches are off. Packed weights do not imply
faster execution. Prior Flash/native single runs showed only a small difference.

## Sequence

1. Commit this plan before implementation; preserve main and its dirty frontend
   package hash. Inventory all new fixture/build roots before creating outputs.
2. Add request-local timing and call counts for conditioning/tokenization/Qwen,
   component stage/park, source VAE encode, denoise, actual CFG branch forwards,
   final VAE decode, postprocessing, cleanup and total generation. Capture first
   versus remaining DiT forwards so lazy compilation cannot masquerade as steady
   state performance. Keep model loading and PNG/receipt saving outside compute.
3. Normal generation records host wall durations without CUDA synchronization.
   A standalone probe flag enables CUDA events only for deliberate GPU profiling,
   resolves events once at request completion, and labels inclusive/nested scopes
   explicitly. Stream elapsed is not kernel-only time; auxiliary-stream work
   requires completion dependencies. Avoid per-step global synchronization.
4. Store the timing report in existing `moss_image_actual` metadata and standalone
   receipts. Reuse existing aggregate generation timing fields where appropriate.
   No new REST/UI setting or default is required. Keep per-request state isolated,
   restore it on failure/cancel, avoid RNG changes and support passthrough/edit
   paths, adapters, caches and CPU conditioning.
5. CPU verify real tiny generation parity, CFG/SLG/solver counts, text/device
   phases, failure/cancellation cleanup, passthrough, request isolation and timing
   aggregation. Fake CUDA events verify bookkeeping only. Compile changed files
   and import the real API/trainer with narrow CUDA stubs; assert no CUDA context.
   Review metadata transport and run relevant existing regressions. Do not
   install packages, touch servers or claim physical CUDA evidence from CPU.
6. Commit the implementation and CPU receipt with a concrete grouped GPU matrix.
   Choose optimization targets from measured stage shares, not guessed speedups.

## Grouped GPU acceptance to prepare

| Item | Required evidence | Current gate |
|---|---|---|
| Timing overhead/parity | Same SFT recipe with wall-only vs events, identical seed/output, whole-request latency and observed kernels; repeat warm samples | Physical CUDA pending |
| Component/compute split | Load, Qwen tokenize/forward, transfers, DiT positive/null, VAE and save; event completion and total/nested accounting | Physical CUDA pending |
| Resident vs packed BF16 math | Same decoded source function and recipe, memory fit, numerical/image delta and kernel/transfer breakdown | Preparation/CPU contracts first; no new large copy yet |
| Compile cold/warm | Compile count/fallbacks, first-call cost, warm DiT timings and unchanged topology/adapter cleanup | Physical CUDA pending |
| Attention | Native/Flash observed dispatch under the same model/residency; warm timings and image deltas | Physical CUDA pending |
| Text fast kernels | Inspect installed availability first; measure Qwen share; any dependency change needs a separate explicit decision | Not installed; no upgrade in this task |
| Cache/fewer steps | FBCache/Spectrum or reduced steps only after an exact baseline; timing plus text/layout/quality checks | Approximate quality gate, separate from exact changes |

When the matrix and scripts are ready, the owner authorizes a consolidated
GPU window that may stop run185. Before any stop: check current ownership,
protect latest production checkpoint/optimizer/config/sample and register probe
outputs. After the bounded batch, resume the original production latest and
verify named optimizer restoration plus finite actual updates. No probe model,
packing policy or optimization default is adopted into production implicitly.
The current CPU/instrumentation stage does not require stopping run185.

## Acceptance report

Record source revision, exact commands/exit codes, CPU test counts, import/CUDA
assertions, metadata contract review, frontend checks where applicable and each
remaining GPU gate. Source-only timing plumbing is not a speedup claim. Any
optimization implementation follows separately once measured evidence supports it.

## Measured completion (2026-10-23)

The [final performance audit](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md)
and [maintained timing contract](MOSS_IMAGE_GENERATION_PERFORMANCE.md) supersede
the preparation-state cells above. They record phase timings, first/subsequent
requests, actual backend/fallbacks, images and original run185 recovery. The
~260-second historical timing included diagnostic callback waits. Existing
native residency has exact-image benefit; QKV fusion has no total gain and the
tested FBCache recipe collapses quality. Scope deferred after measurement is
explicit in the audit, including actual Inductor, broader quality and other
official architecture checkpoints.
