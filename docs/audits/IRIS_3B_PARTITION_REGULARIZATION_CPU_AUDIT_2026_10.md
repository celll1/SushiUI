# Iris full-canvas region regularization (2026-10-12)

Region training accepts `regularization_type: snr`, `energy` and `both`. The
existing canonical loss modules operate on reconstructed clean RGB for the entire
image, with the existing penalty modes, timestep adaptation, weights and energy
normalization. Per-region statistical penalties are not substituted.

The full-canvas seam derivative pass is reused. A no-grad region pass constructs
the full prediction canvas, then the main/reconstruction/regularization objective
produces its derivative once. Region graphs are replayed sequentially, using the
recorded RNG and shared dropout mask, and receive that derivative. SNR/Energy
therefore adds a second forward pass per region. If seam loss is also active, the
same pair of passes handles both losses. One region graph stays resident; the
full RGB canvas and derivative add memory. GPU cost is unmeasured.

The returned total loss includes regularization. Per-sample prediction/concept
metrics retain the existing main-loss convention, matching the full-frame path.
No API defaults changed. API/OpenAPI and the region-panel help describe the cost;
existing SNR/Energy controls already use central defaults and support both modes.

## CPU matrix

`iris_3b_partition_regularization_test.py` covers 42 cases:

- Twelve full-canvas loss/all-parameter/bridge-gradient oracles: 2/4 regions,
  SNR/Energy/both, both penalty variants, timestep adaptation off/on and normalized/
  unnormalized energy. An independently stitched prediction keeps all region
  graphs; the implementation replays one at a time. Loss modules see the complete
  16×24 canvas once in the oracle and once in implementation, irrespective of count.
- Eight Standard/LLLite weighted Control condition/bridge/branch gradient oracles,
  checkpointing off/on and seam weight 0/.3.
- Four Control RNG/scaler/input-gradient/failure-restoration probes with seam loss.
- Six actual Full/LoRA lifecycles on native/residual/hybrid topology: nonzero
  regularizers on complete 32×32 images, saved artifacts, generation and optimizer/
  RNG continuation versus uninterrupted training.
- Two actual Standard/LLLite outpaint lifecycles with guidance, seam, MNT2/GAS2,
  samples, frozen RGB base and latest continuation; nonzero regularizer calls checked.
- Four public request/YAML/runner-admission/restoration cases, both methods and
  canonical/legacy region fields. All regularization settings persist.
- Four shared stochastic-depth gradient oracles, including both Control kinds
  without seam loss, exercising regularization-triggered replay and one mask draw.
- Two actual Full/LoRA lifecycles with trainable global summaries and nonzero
  full-image regularizers, summary artifact generation and continuation.

The initial 36-case run passed in 23.61s, but additional spies then exposed that
the eight direct trainer lifecycle fixtures had omitted runner-owned loss setup.
The public runner already performs this setup for LoRA, Full and Control at
`train_runner.py` lines 3602/4026/4461. Fixtures now perform the same setup.
That instrumented combined run had 160 passes and eight fixture failures; the
corrected 36-case matrix passed in 28.52s with nonzero full-image loss calls.
The final four-suite run passed **174 cases in 131.30s**: 42 new regularization
cases and 132 existing region/stochastic-depth/Control regressions.

Changed backend files pass py_compile and real API-first imports with CUDA
triggers stubbed; CUDA remains uninitialized. OpenAPI descriptions match Pydantic.
Frontend help/types/default resolution and independent checkbox→mode transitions
were statically reviewed; TSX syntax parsing passes. Owner build/type-check/browser
acceptance remain pending. No server was started or restarted.

## Remaining limits

This supersedes the region-regularization refusal only. Region Block Swap, TREAD,
REPA, folded BlockSkip and crop decode loss remain pending. Stochastic depth still
requires native topology. Official-weight GPU quality/cost, BF16/packed/reference
compositions and public worker acceptance are not proved by these CPU fixtures.
Main stayed read-only at `7d24f2933e2fbfeb6c39ce16bd625a2d5564e375` with its existing
untracked `cache/`.
