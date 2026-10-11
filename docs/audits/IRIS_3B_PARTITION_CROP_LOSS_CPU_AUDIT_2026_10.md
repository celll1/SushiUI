# Iris full-image region crop loss (2026-10-12)

Region training accepts the existing RGB crop auxiliary loss: MSE, L1, YCbCr DC
and cached VGG LPIPS. One crop is selected from the reconstructed full-image
prediction canvas and the detached target. The existing shifted-sigma SNR band,
crop size, weight, metrics and gradient-norm diagnostic are preserved. RGB crop
sizes are pixels; Iris uses no VAE or decode margin. LPIPS requires a crop/image
at least 32 pixels per side.

Crop derivatives join the full-canvas seam/regularization pass and are replayed
through one resident region graph at a time. Enabled, positive-weight crop loss
adds a second forward per region, shared with seam and regularization when those
are also active. The post-preview RNG snapshot is now captured after crop
selection, so replay restores the state including that selection. Ordinary
disabled/zero-weight crop does not introduce replay; an excluded SNR band avoids
perceptual construction. An enabled positive-weight but excluded band still uses
the region replay path. GPU cost/quality are unmeasured.

## CPU evidence

`iris_3b_partition_crop_loss_test.py` has 65 accepted cases:

- 24 independent full-image crop oracles: 2/4 regions, MSE/L1/YCbCr DC and
  all/high/low/excluded SNR bands. Closed metric formulas and one global random
  rectangle are compared against loss, all parameter/bridge gradients, raw crop
  metric, gradient-norm ratio and final RNG.
- Two real cached LPIPS global-crop oracles on 32×40 RGB, with frozen VGG and
  a random 32×32 rectangle. No perceptual weights are downloaded.
- Twelve Standard/LLLite condition/bridge/branch-gradient cases, three pixel
  metrics, seam off/on and checkpointing enabled.
- Four randomized seam-replay/scaler/input-gradient/failure-restoration cases.
- Six actual Full/LoRA lifecycles on native/residual/hybrid topology, combining
  crop with SNR/Energy: nonzero full-image losses, saved artifacts, generation
  and optimizer/RNG continuation versus uninterrupted training.
- Two actual Full/LoRA global-summary lifecycles with crop, summary updates,
  saved payload generation and continuation.
- Four actual cached LPIPS lifecycles: native Full/LoRA and Standard/LLLite
  outpaint with guidance/seam/MNT2/GAS2/samples/latest. Spies assert whole-image
  inputs, finite nonzero auxiliary loss, no VAE and frozen perceptual parameters.
- Four public request/YAML/runner-admission/restoration cases, both methods and
  canonical/legacy region fields; every crop setting persists.
- Three disabled/zero/excluded LPIPS cases forbid perceptual construction.
- Four shared-dropout cases, including both Control kinds with seam and
  regularization, assert one full-canvas mask draw.

The initial run had 38 passes and 20 reference-test failures in 48.60s. The
reference diagnostic attempted to differentiate per-region main losses through
the subsequently stitched tensor, which was not their graph input. The reference
now calculates the equivalent full-image main loss for that diagnostic; expected
model gradients remain independently aggregated from the region graphs.
No production tolerance was relaxed.

The corrected 61-case crop matrix plus region regularization/stochastic-depth
suites passed **135 cases in 108.17s**. The four added composition cases passed
in **0.98s**. Existing region/Control/full-frame-crop regressions passed
**167 cases in 108.47s**. Across these runs, all 65 new and 241 existing cases pass.

Changed backend files pass py_compile and real API-first imports with CUDA
triggers stubbed; CUDA remains uninitialized. OpenAPI descriptions match Pydantic.
Frontend region and crop-panel help describes whole-image selection and cost.
Static review covered existing defaults, architecture gating, metric/size controls,
SNR strings, hidden RGB margin and checkbox state. TSX syntax passes; owner
build/type-check/browser acceptance remain pending. No server was restarted.

## Limits

Only the region crop refusal is superseded. Region Block Swap, REPA, TREAD and
folded BlockSkip remain pending. Dropout requires native topology. Official-weight
GPU cost/quality, BF16/packed/reference compositions and public worker operation
are unproved by these CPU fixtures. Main stayed read-only at
`7d24f2933e2fbfeb6c39ce16bd625a2d5564e375` with its existing untracked `cache/`.
