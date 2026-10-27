# FLUX.2 / Z-Image sampling schedules

The shared implementation removes the three discrepancies recorded in the
[cross-architecture audit](../audits/TIMESTEP_SHIFT_CROSS_ARCHITECTURE_2026_10_27.md).
It changes inference and training previews, not the training timestep density,
loss, parameters, optimizer or original checkpoint state.

## Ownership and reuse

| Component | Shared or native | Reason |
|---|---|---|
| `core/inference/flow_schedules.py` | Shared | Deep config clone, positive base grid, supported scheduler dispatch, finite validation and whole-step edit suffix selection have the same contract. Clones discard solver runtime and keep nested calibration independent. |
| `core/models/flux2/sampling_schedule.py` | FLUX.2 native | BFL's piecewise empirical mu depends on packed target-token count and inference steps. The former independent preview formula is removed. References and hybrid coarse tokens are excluded. |
| `core/models/zimage_sampling.py` | Z-Image native | Reads the loaded model's patch-token calibration. Released Turbo keeps fixed shift3/dynamic-off; dynamic packages keep their own endpoints/time_shift_type. |
| Generation and previews | Shared entry points per architecture | txt2img/img2img/inpaint and preview resolve the same grid. Their state resides in a request-local scheduler rather than the loaded/training instance. |
| Z-Image loader | Native loader, full config | `from_config` retains terminal, calibration, sigma conversion and time-shift fields previously dropped by partial construction. |
| Z-Image Heun | Shared grid adapter, native step implementation | A Diffusers Euler boundary grid is mapped to Heun's repeated predictor/corrector evaluations. Constructor-omitted calibration is retained. Stochastic/inverted Heun grids are refused. |
| `core/training/preview_state.py` | Shared training guard for FLUX/Z previews | Existing staged restore moved CPU AdamW step tensors onto CUDA. Preserve each state tensor's original device independently of the model device, including on error. No optimizer values or ownership change. |
| Anima, Qwen, MOSS and inverse-time models | Existing native processing | Their fixed scalar, terminal, snapping or time direction must not be replaced by FLUX/Z rules. No new global schedule default is introduced. |

## Behavior

The base grid is `linspace(1,1/N,N)`. Diffusers applies the model's configured
static/dynamic shift, terminal stretch and selected sigma transform exactly once,
then appends the terminal boundary. FLUX.2 retains the upstream `use_flow_sigmas`
exception. Z-Image no longer forces `sigma_min=0`, so its last Euler call has a
positive sigma and a useful final update. Requested1step with terminal stretching
is refused because it cannot represent both endpoints; nonfinite grids are refused.

Heun uses `2*N-1` evaluations for N integration steps. Edit start indices count
whole integration steps (`start * order`), and at least one active step remains
for positive strength. Inpaint now selects a fresh Z scheduler like the other
routes. Model inputs, edit noising, style and preview conversions use the loaded
`num_train_timesteps`, rather than assuming1000 while preserving a different value.

There are no new REST parameters, frontend controls, YAML keys or defaults.
Existing model configuration remains the authority. Public API/schema/default
tables are unchanged. Existing image metadata may not identify older grids;
historical images are not rewritten or treated as evidence for the corrected grid.

## CPU evidence

The focused suite currently passes142 cases with CUDA uninitialized, including
the pinned BFL golden vectors, static/dynamic/linear/terminal/converted grids,
Heun integration and edits, nested configuration independence, and real tiny
generation loops with native and swapped codec paths. A fixed10-case CLI preflight
also passes real generation, synthetic preview, two actual updates and cancellation.
Frontend type-check exits0 and89 contract tests pass. No UI source changes were made.

The broader quantized-capability suite has14 existing failures (Ming/Iris
manifest/API descriptions) reproduced on unchanged main;27 cases and119 subtests
pass there. Those failures are retained separately and are not claimed fixed.

## GPU and production acceptance

GPU acceptance is pending. The bounded matrix is fixed before stopping run185:
FLUX.2's three production image routes, Z's Euler/Euler-a/Heun loops, each model's
real training preview between two updates, and each model's cancellation path.
The CLI defaults to dry-run, writes fresh output only and preserves failed attempts.

The public model inventory contains no official FLUX.2/Z-Image weights. Unless
the owner supplies an existing path, validation uses tiny real DiTs and synthetic
conditioning/codecs. This verifies numerical/lifecycle execution, not official-weight
visual quality, full-model performance or every adapter/hybrid/solver composition.
Timings and peak allocator VRAM must retain this boundary.

If run185 is stopped, preserve its full original configuration and corresponding
checkpoint/named optimizer state; retain CNN eps1e-10,194 FP32 CNN tensors,
sample shift3.0, save5000 and existing Hub settings. Complete all iterations in
one stop window, integrate safely, then resume once and verify actual finite
updates plus942 named states restored/0fresh. A queued or initializing run is not
proof of recovery. The final audit will link real GPU and recovery receipts.
