# MOSS native local-refiner Full training

Geometry support was extended by the [restored-grid audit](MOSS_IMAGE_LOCAL_REFINER_GRID_2026_10.md). This document records the `10e9409d` native-codec stage.

Date: 2026-10-17. Experimental native Full training is connected to the public
API/YAML and the existing capability-driven UI. This extends the
[prediction/artifact port](MOSS_IMAGE_LOCAL_REFINER_2026_10.md); the
[common contract](../decisions/LOCAL_LATENT_REFINER_DESIGN.md) remains authoritative.
GPU, long-run quality/performance and owner frontend build acceptance are pending.

## Public options and boundary

| Existing option | MOSS behavior |
|---|---|
| `latent_refiner` | Off/default or detach removes the branch; explicit inherit retains an equipped artifact; attach creates a zero-output branch or continues an existing one |
| `latent_refiner_profile` | Preset 128/256 or custom `image_p2_l4`; first attach needs an explicit preset or positive width |
| `latent_refiner_width` | Zero inherits/preset; positive integers override; odd widths and widths below codec channels are valid low-rank corrections |
| `latent_refiner_resize_policy` | Preserve expands; truncate explicitly permits lossy reduction |
| `latent_refiner_training_mode` | Joint follows the existing DiT/caption scope plus branch; refiner-only freezes all base/caption weights and evaluates the base under no_grad; base-only freezes the branch while retaining the base graph |
| `latent_refiner_lr_factor` | Separate named branch group at `unet_lr * factor`; caption bridge keeps its independent scope/LR |

Native resident floating Full FT with `train_unet=true` and `bundle_vae=true`
is accepted. A packed source requires explicit
`full_finetune_dequantize_int8_base=true`; it is materialized once before attach,
without changing source INT8 bytes. The branch remains FP32 under model/output
casts. The codec and complete manifest are carried by regular/sharded Full
exports; no external VAE locator can silently change its normalization/identity.

LoRA/ReLoRA/Control, codec swaps, U-Net/parent grids, Block Swap, REPA,
TREAD/stochastic depth/BlockSkip, compile, NAG and actual reuse caches remain
refused for equipped execution. These are pending cross-product acceptances,
not declarations that the general technique is impossible on those paths.
`sample_nag_enable` is refused before training begins. Ordinary CFG and eval
skip-layer/SLG guidance use the current call's features and prediction and are
accepted on CPU; training-time explicit layer skipping remains refused.

The API spec was updated before enablement. No new default or parameter was
introduced. All six defaults still come from `backend/api/param_defaults.py`.
Capabilities expose this feature for MOSS Full and keep the other methods
unsupported. Existing request types, parameter pass-through, edit/preset state
and UI controls already contain the six fields. The advisory declares the
native/bundled boundary. Owner build/type-check was not run.

## Optimizer, EMA and continuation

Before mode freezing, the MOSS Full adapter declares its complete selected
parameter ownership by name/component. Fresh single-scope runs retain inactive
ownership with `state=None`, without allocating Adam moments or pretending that
an optimizer update happened. Optional EMA includes those fixed weights from
initialization. This supports starting directly from an equipped artifact in
either single-scope mode, then activating previously unoptimized parameters.

The shared local-refiner lifecycle parks inactive moments, restores them by
name, retains all EMA tensors and maps EMA on width changes. Width migration
resets branch moments only and leaves base moments/counters/scheduler position
intact. Newly active or resized parameters retain fresh-parameter warmup
bookkeeping. Off/detach drops branch tensors, moments and EMA while restoring
base state. Pending-GAS attach/removal/mode/width changes fail before training,
with source artifact hashes unchanged.

The shared stochastic runtime used to remove parameter-name metadata for an
empty pre-first-update optimizer. It now preserves those names for local-refiner
ownership after the existing strict name/class check. The empty-state loader
uses that explicit verification marker only for unchanged ownership, leaving
width/reset warmup bookkeeping intact. Other architectures without a declared
inactive recipe keep their existing behavior.

## CPU evidence

The real tiny native MOSS transformer, Qwen text encoder and FLUX.2 VAE drive
`backend/tests/moss_image_local_refiner_training_test.py`; this is not a mocked
optimizer loop. The focused prediction/training/API batch passed **88 tests**,
including:

- Full joint and refiner-only uninterrupted vs resumed weights, moments,
  LR scheduler/counters and noise draws, ordinary and MNT2/GAS4 batch-boundary
  checkpoints including a checkpoint before the first optimizer update.
- Real joint -> refiner-only -> base-only -> joint continuation with exact frozen
  scope and parked moment equality; optional EMA remains complete and finite.
- Real fresh equipped base-only/refiner-only runs, followed by switching to the
  previously unoptimized scope; its counters start at its own first update and
  fresh warmup ownership is recorded.
- Boundary detach, expansion and explicit truncation, base moment counters,
  branch-only moment reset, EMA shape mapping and strict exported-model reload.
- Pending-GAS mode/removal/width rejection before any source file mutation.
- Actual packed source conversion/materialization/Full updates with unchanged
  INT8 source hash and no quantized trainable modules.
- ASGI POST/GET/PUT plus generated YAML/process preflight for fresh attach and
  equipped inherit/off/detach; omitted mode retains the saved base-only mode.
- Actual decoded PNG previews in all modes restore every module's training flag;
  CFG and eval skip/SLG zero-branch trajectories match the native sampler exactly.

Native FP32 VAE reloading can produce roughly 1e-7 latent differences in this
CPU environment despite exact VAE tensors. These refiner-native bundle
continuation cases check latent inputs within 1e-6, retain exact noise/time
comparisons and compare final model/optimizer tensors within 1e-6. Existing
non-refiner continuation checks retain their prior exact input assertions.
These are integration/numerical bounds, not convergence or quality evidence.

Final related regression passed **316 tests** in **88.09 seconds**. It includes
the shared Anima/refiner API/resume/width suites, MOSS generic Full/LoRA
continuation, checkpoints, sample publication, public API, adapter and training
capability tests, as well as both new MOSS refiner suites. This overlaps the
focused count above and must not be added to it.

A final scheduled PNG publication probe passed **3/3** modes: actual training
loops emitted decodable 32x32 PNG files for joint/refiner-only/base-only.

Frontend helper tests pass **23/23**, including all six refiner fields through
edit/preset/request transport. Static review confirmed SSOT defaults, capability
visibility, method guards and saved-mode handling. Backend changes compile and
really import under the repository CUDA stubs; the harness asserts CUDA stays
uninitialized. No servers were started or restarted.

## Remaining work

The MOSS integration goal is still open. In particular this refiner port needs
explicit swapped-codec and U-Net/parent-grid feature placement and acceptance,
plus the relevant execution cross-products. Official-weight GPU and quality
measurements wait for owner GPU availability; CPU work continues independently.

Machine-readable CPU receipt（非公開証跡）.
