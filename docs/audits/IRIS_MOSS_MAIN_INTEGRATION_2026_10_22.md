# Iris-3B / MOSS-Image main integration — 2026-10-22

This is the joint feature/acceptance table. Detailed architecture tables remain in
[IRIS_3B_DESIGN](../guides/IRIS_3B_DESIGN.md) and
[MOSS_IMAGE_DESIGN](../guides/MOSS_IMAGE_DESIGN.md). A connected option is not a
claim that every precision, optimizer and topology composition has GPU acceptance.

## Inputs and compatibility

Integration starts at main `fbbabd83b`, Iris `d004b245c` and MOSS `a9390d16d`.
Main documentation advances through `4a6d70970`, recording the stopped-run185
diagnostic boundary and completed packing comparison. The candidate was
fast-forwarded into main, including both architecture branch heads. Follow-up
fixes `2c858979a`, `3523d6741` and `cea990cb6` defer the Iris defaults import until
preflight, use the production manager in the MOSS GPU probe and preserve imports
when the production training worker launches the runner as a file. Main is checked again
before every fast-forward; owner uncommitted work is preserved.

The shared U-Net implementation keeps main's native channel basis, guarded
velocity calibration, phase/multiscale contracts, independent-source calibration,
partition input sharing and bounded concept-tail packing. MOSS operator
calibration is isolated behind its architecture port so Anima/Krea keep their
native initializer. Iris checkpoint offload and MOSS image-first caption/RoPE
axes coexist. Phase regions remain Anima/MOSS-only. Control construction dispatches
to each native trainer; shared caption conditioning is MOSS-scoped.

## Feature table

| Function | Iris-3B | MOSS-Image | Acceptance / limit |
|---|---|---|---|
| Deployment / license | Native + INT8 ConvRot; Qwen3-VL; Apache-2.0 | Base/SFT INT8 ConvRot; shared Qwen3.5/FLUX.2 VAE; Apache-2.0 | Pinned source/license manifests retained; no new model downloads |
| RGB / latent representation | RGB, 3 channels, no VAE | VAE 32 channels, H/W 8x; 2x2 packing gives 128-channel DiT tokens at 16x stride | Raw VAE compression and packed token stride are different quantities |
| txt2img / img2img / inpaint / outpaint | Native RGB operations, task-specific depth/upscale artifacts | Native latent image operations, paired/outpaint Control, drift/edit policies | Existing CPU operation/PNG contracts; official generation GPU cases below |
| Samplers / guidance | Native DPM++ / Euler / Heun, CFG, reference/style contracts | Native flow solvers, CFG/SLG, schedule/SNR/NAG and reference/style contracts | Capability tables remain authoritative; unlisted combinations are unaccepted |
| Full training | Native floating/explicitly materialized base; DiT/decoder/Vision scopes | Native floating/materialized merge owners, caption/language/vision/codec scopes | CPU update/save/latest subsets; official Iris Full GPU case below |
| LoRA / adapter families | Shared capability pairs, packed frozen base, optional decoder adapters | Shared capability pairs, packed frozen base; source-bound materialization for supported decomposed pairs | Both adapter capability tables retained; actual update/ownership CPU coverage |
| ReLoRA | Floating merge targets; effective-weight EMA / complete companions | FP32 owners, explicit packed materialization when admitted; exact merge companions | CPU continuation; no new official-weight ReLoRA GPU acceptance claim |
| Control | Native Standard and LLLite; optional dense decoder; reference prefixes | Native image-token LLLite; caption/Qwen/vision components when selected | Both constructor/runner paths tested; MOSS official Control GPU case below |
| U-Net / hybrid | Native residual/hybrid, checkpoint/offload, saved topology and inherited Control | Residual/gated/Parent/hybrid, phase/multiscale and operator/depth ports | CPU numerical and lifecycle tests; tiny real CUDA topology cases below |
| Main shared input / concept packing | Common planner and trainer plumbing retained | Common planner plus MOSS journal/curriculum retained | Main's partition/packing regression cases included; run185 recipe unchanged |
| Checkpoint / resume / export | Native/packed, learned decoder/Vision bundles and auxiliary manifests | Source-bound native/packed/codec/refiner/component artifacts; evaluation/training export variants | Iris bundle ZIP and MOSS evaluation download paths both retained |
| Memory / precision | Checkpointing, selected CPU input offload, physical/region swap under explicit recipe gates | Checkpoint/offload/streaming/group ownership, ConvRot/FP8 under per-run gates | CPU transfer simulation is not physical DMA/VRAM proof |
| VAE swap / local refiner | VAE swap inapplicable; common latent refiner refused | Paired target/native codec and optional common refiner | Iris refusals preserved; MOSS detailed matrix lists accepted subsets |
| Option census | 412 top-level defaults, each assessed, including new foreign options | 412 top-level / 456 nested rows | [Iris census](../guides/IRIS_3B_TRAINING_OPTION_CENSUS.md), [MOSS census](../reference/validation/moss_training_options_2026-10.md); static/shared-only states remain explicit |
| Frontend / REST | Native notices, bounded swap counts, Control geometry, required defaults and save guards | Schema-driven controls, offline jobs, export/materialization/rebind busy guards | 568 contract tests pass; type-check and isolated production build pass; browser interactions not exercised |

## Integration verification

- Backend: changed Python compilation and real API/trainer imports use narrow
  CUDA initialization stubs; the CPU runner asserts CUDA remains uninitialized.
- Existing bridge/component suite: 93 pass, including actual caption updates,
  frozen-base ownership and pending continuation. The stale negative preflight
  expectation is replaced by explicit caption-bridge admission; all remaining
  invalid geometry/preprocessor/topology cases stay refused.
- Final CPU processes:355 structural,251 public-training,163 optimizer, plus93
  caption/bridge tests all pass (862 total; subtests counted separately). Each
  process exits0. Sanitized receipt（非公開証跡）.
- Follow-up cold-import regression: one pass. Standalone MOSS probe owner:
  two passes with actual CPU sampling/decode and tiling off/on, component
  cleanup and restored tiling state. Direct-file worker: two passes covering
  process preflight and SenseNova timestep diagnostics. The preserved run185
  YAML also passes preflight in the package-less worker namespace.
  Total:867 ordinary tests plus19 subtests.
  Compilation and real imports pass without initializing CUDA.
- Frontend: 568/568 contracts, type-check exit 0 and isolated build exit 0.
  Reviewed types/defaults, method/model resets, cancellation/error paths,
  restored parameters and mutually exclusive destructive operations.
- Earlier failed CPU/UI attempts are retained locally. Test fixture scope and
  explicit literal contracts were updated only where the combined source adds
  the other architecture or a stronger operation guard.

## One GPU window and production recovery

The fixed batch contains tiny FP32/BF16 residual/hybrid checks, official Iris
1024px/100-step generation, official MOSS Base/SFT 1024px/50-step generation
(Base uses physical block swap), official Iris Full and packed LoRA two updates
plus latest-to-three continuation, and official MOSS packed LoRA/LLLite two
updates. Fresh processes serialize device ownership. No option cross-product
expansion or convergence claim is part of this batch.

The other task's packing comparison completed before source publication and
GPU ownership changed. Main is published. All eight cases passed on RTX 6000
Ada 48 GB, PyTorch 2.10.0+cu130. Times below exclude initial imports and model
loading; each receipt retains its complete wall time.

| Case | Actual result | GPU measurement |
|---|---|---|
| Tiny structural matrix | 28 CUDA cases: MOSS FP32/BF16 native/Parent hybrid, checkpoint off/on, GPU/CPU/recompute skips; Iris FP32/BF16 residual/hybrid | Real allocations, backward and cleanup; CPU transfer simulation is not used for this receipt |
| Iris official ConvRot generation | 1024px, 100 steps; all predictions finite; PNG inspected | 66.77 s, 8.23 GB peak allocated |
| MOSS official Base generation | 1024px, 50 Euler steps; PNG inspected; swap4/ring2/pinned, 45.58 GB H2D in 1608 submissions | 268.44 s, 9.92 GB peak allocated |
| MOSS official SFT generation | 1024px, 50 Euler steps; PNG inspected, topology/state restored | 259.52 s, 9.92 GB peak allocated |
| Iris official BF16 Full | Two updates, save, exact639 optimizer entries restored at counter2, actual step3; 431 parameter tensors changed after two updates | Finite losses, 30.31 GB peak allocated |
| Iris official packed LoRA | Two updates, save, exact618 optimizer entries restored at counter2, actual step3; all618 adapter tensors changed | Finite losses, 8.21 GB peak allocated |
| MOSS official packed LoRA | 512px, two updates, saved adapter; 84 checkpoint calls, frozen base/VAE hashes unchanged | 61.94 s, 9.93 GB peak allocated; 263 learned up tensors nonzero/finite |
| MOSS official native LLLite | 512px paired condition, two updates, saved Control; 84 checkpoint calls, frozen base/VAE hashes unchanged | 62.25 s, 9.95 GB peak allocated; 42 learned up tensors nonzero/finite |

The original MOSS import failure and the stale standalone probe owner's missing
shared VAE helper failed before sampling. Both were fixed and CPU checked;
only the same four MOSS cases were retried within this GPU window. Their logs
and case histories remain available locally. The first run185 start then found
package-relative imports in the file-launched worker, before model loading or
updates; `cea990cb6` fixes both sites and adds direct-entry CPU regression tests.
The diagnosed retry retains the first failed request and log.

Production recovery is complete from the protected step11148 `latest`:
step11150 has finite loss0.11038525,942 named optimizer entries restored and0
start fresh from the original step011148 optimizer. Production parameters and
sample settings match the protected baseline; no probe weights are adopted.
A later API snapshot confirms continued training at step11238,loss0.06612382.
The sanitized GPU and recovery receipt（非公開証跡）
records all eight final cases, diagnosed failures, learned-payload checks and
the five follow-up CPU tests. The packing comparison's BF16 gradient gate did
not pass; production tail packing stays off. Generation images establish a
functional smoke check. Browser interaction, long-run quality, official-weight
ReLoRA and broader option/precision/topology compositions remain separate gates.

The run185 resume emitted `lr_schedule_total_steps_changed`: checkpoint3801425
versus initially reconstructed3797960, then final3801424 scheduler steps after
the concept plan was rebuilt. The existing scheduler maps the remaining curve
continuously from step11148 to the reconstructed end; configured parameters
and sample settings are unchanged. Both warnings are kept in the recovery
receipt rather than treated as exact remaining-schedule parity.

## Historical diagnostic latency correction (2026-10-23)

The [MOSS performance audit](MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md)
identifies IPv6-first localhost safety GET delays in standalone probe callbacks.
The older SFT50 total259.515s (Base268.437s) included those diagnostic waits.
Corrected native SFT50 is48.575s and has the exact same PNG SHA-256 as the
previous SFT50 run. Preserve the original receipts; their functional image
acceptance stands, but their totals are not pure model or normal UI latency.
