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
fixes `2c858979a` and `3523d6741` defer the Iris defaults import until preflight
and use the production manager in the MOSS GPU probe. Main is checked again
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
| Option census | 412 top-level defaults, each assessed, including new foreign options | 412 top-level / 456 nested rows | [Iris census](../guides/IRIS_3B_TRAINING_OPTION_CENSUS.md), [MOSS census](data/moss_training_options_2026-10.md); static/shared-only states remain explicit |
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
  cleanup and restored tiling state. Total:865 ordinary tests plus19 subtests.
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
GPU ownership changed. Main is published. The fixed GPU window is in progress;
run185 remains stopped until it finishes. Production configuration, source
checkpoint/optimizer/state and sample configuration are preserved. Resume uses
the production `latest`, excludes all probe artifacts and must confirm actual
finite updates plus optimizer restoration. The packing comparison's BF16
gradient gate did not pass; production tail packing stays off.
