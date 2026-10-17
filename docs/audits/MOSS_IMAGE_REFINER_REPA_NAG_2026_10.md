# MOSS refiner REPA/NAG and shared pixel transport

Date: 2026-10-18. Branch `codex/moss-image`; main remains read-only at `20b3bf2c`.

## Implementation table

| Surface | Implemented | Boundary |
|---|---|---|
| Shared MOSS REPA | Prepared target pixels now enter `TrainStepContext.repa_pixels`, enabling the native loss and live projector/backbone gradients | Old shared runs omitted this argument; sidecar equality did not prove an update |
| Local refiner + pixel REPA | Full joint and base_only; existing frozen teacher, FP32 projector, optimizer groups and sidecar contracts retained | refiner_only is refused: the pre-refiner feature tap has no gradient path to the refiner |
| Local refiner + NAG | Generation and scheduled/manual previews; actual positive paired-branch image features feed the refiner | Training-time NAG remains refused, including an eval/frozen backbone with a training refiner |
| Saved mode inheritance | Effective mode checked after reading saved mode and during configuration/execution | An omitted mode cannot bypass refiner_only REPA refusal |
| Exact continuation | REPA runtime recipes include `repa_pixel_transport=moss-shared-pixels-v1` | Affected older REPA optimizer/runtime states are refused as exact continuation; REPA-disabled recipes stay unchanged |
| Public API/UI | Existing request/default vocabulary, Full create/edit/get/YAML, NAG sample options and preset restoration; mode-selection explanation | No new API default; owner build/type-check/live UI acceptance pending |

## Shared REPA correction

The shared trainer assembled clean target pixels and initialized/saved a projector,
but its MOSS dispatch did not include those pixels in the step context. Native
`moss_image_ops.train_step` consequently skipped the auxiliary objective in that
path. The independent direct-step loss/gradient tests supplied pixels explicitly
and were valid; matching saved/resumed projectors alone could not establish that
shared training updated them. This port fixes the missing argument and adds a
positive-update assertion in **LoRA, Full, ReLoRA and Control**, together with
frozen-teacher and per-step pixel delivery assertions.

Affected earlier shared runs saved a projector without this auxiliary update.
Existing model/sidecar tensors retain their loading format, but enabling the
repaired objective is a semantic change for optimizer continuation. The named
runtime recipe now binds the pixel port. Removing that marker to simulate the
old recipe is rejected before an update in all four methods. Disabled REPA
retains the existing None/training-depth recipe exactly. The new ordinary and
MNT2/GAS4 saved/resumed projector, model and optimizer comparisons pass.

## Feature and gradient ownership

NAG performs paired image/text attention internally. The native backbone keeps
the first (positive) image row from each real invocation after U-Net restoration,
before final norm. The refiner consumes that row once per image, along with the
matching raw codec prediction, source and current native time. It does not refine
a padded negative row or reuse a prior branch's features. Existing CFG-null and
SLG calls therefore retain their separate context. No new NAG algebra or refiner
prediction formula is introduced.

REPA taps a backbone image grid before the refiner. Joint and base_only can train
that backbone and the projector; base_only keeps refiner parameters fixed while
still differentiating through it for the primary loss. Refiner-only intentionally
uses a no-grad backbone, so accepting REPA would train only an irrelevant
projector. That combination is rejected in options, saved-mode preflight,
configuration and active capture, including saved-mode-only models.

A frozen refiner-only backbone is in eval mode while its refiner remains in train
mode. The NAG guard checks both, so the backbone's no-grad/eval context cannot hide
a training-time request. Preview eval/no-grad still works and restores component
modes and RNG after success or cancellation.

## CPU evidence

Related regression before the final runtime marker: **276 passed, 12 GPU-only
skipped**, 134.12 seconds. Final focused REPA/combination regression:
**89 passed, 10 GPU-only skipped**, 55.58 seconds; this overlaps the related suite
and includes 37 new combination/transport/runtime cases. All changed Python files
compile and API/trainer modules really import under CUDA initialization stubs;
pre/post assertions keep CUDA uninitialized.

- Exact zero/nonzero refiner feature oracle with NAG across native, residual,
  gated, parent, hybrid, parent hybrid and recomputed hybrid grids in FP32/BF16;
  unequal positive/negative text lengths, padding poisoning and subsequent
  ordinary-forward equality.
- Independent native velocity/REPA loss and **all parameter gradients** for joint
  and base_only, checkpointing off/on; frozen teacher and cleared tap state.
- Real shared LoRA/Full/ReLoRA/Control target-pixel delivery and nonzero projector
  updates, not merely saved-state equality; old runtime marker removal rejected.
- Actual refiner+REPA Full ordinary/MNT2/GAS4 continuation with projector sidecar
  and optimizer/model comparison.
- Real joint/base_only REPA training plus NAG PNG and manual previews; refiner_only
  NAG without REPA. Correct branch ownership, frozen tensors, paired-evaluation
  receipts, mode/RNG restoration and cancellation.
- Paired target-native VAE migrations at scale2/C1 and scale16/C3, residual and
  parent hybrid: trained/refined checkpoint restore, NAG generation effect and
  following ordinary generation equality.
- Real Full HTTP create/edit/get and process YAML for the combined options;
  saved refiner_only preflight/execution rejection.

Frontend: **26 passed** (preset/edit restoration and TSX syntax). Static review
covered existing field types/defaults, combined state selection, API transport,
preview cancellation/errors and ownership explanation. Owner build/type-check
was not run. No servers were changed and no GPU was queried or used.

Machine-readable receipt（非公開証跡）.

## Remaining work

Official-weight GPU/quality/convergence acceptance, the full codec/dtype/teacher/
method cross-product and owner UI acceptance remain pending. Refiner with adapters,
Control, Block Swap, routing/dropout, compile or reuse caches retains its existing
boundary. Text-encoder training still needs its separate trainable ownership,
artifact and inference port; the shared Qwen conditioner remains frozen here.
The complete integration goal and other pending census entries remain active.
