# Spectrum autocast precision — 2026-10-28

The previous Anima generation autocast fix (`3fe2d8a8b`) let FP32-owned models
process BF16 inputs, but its denoising span also covered Spectrum's numerical
regression. Explicit `.float()` inputs did not prevent autocast from lowering
`Phi.T @ Phi` and `Phi.T @ H` to BF16. On the owner's CUDA request, `solve` then
failed in `lu_factor_cusolver`, and the BF16 `lstsq` fallback failed as well.
The preceding115-case acceptance did not exercise this Spectrum combination.

## Correction

The shared `SpectrumForecaster._refit` and `forecast` calculations now disable
ambient autocast locally. Ridge matrices, solver/fallback and polynomial forecast
products stay FP32. The original low-precision storage, returned source dtype,
window, physical-time coordinates, anchor schedule, w-mix and delta cap are
preserved. Model compute remains mixed precision and FP32-owned weights remain
unchanged. Numerical scopes restore their caller's autocast state afterward.

This belongs in the architecture-neutral forecaster: all callers require stable
FP32 regression even when generation or training previews use autocast. No global
model cast, API/default/config change, Spectrum disable, or solver replacement is
used to hide the failure.

## Verification

- A CPU reproduction on unchanged main observed BF16 A/B at the solver despite
  the explicit FP32 casts. This reproduces the precision boundary independently
  of CUDA's unsupported BF16 factorization error.
- 26 math cases cover FP32/BF16/FP16 storage, BF16/FP16 ambient compute, index and
  physical-time coordinates, cap0/.05, and forced `lstsq` fallback. Solver inputs
  and coefficients are FP32; output and coefficients match non-autocast operation
  bitwise, and the outer precision scope is preserved.
- 6 actual small28-block Anima samplers cover native/hybrid × txt2img/img2img/
  inpaint, FP32-owned weights, BF16 compute, CFG7/global, developer callbacks,
  Spectrum and requested pointwise fusion. Each20-step run uses11 real anchors
  and9 forecasts with finite FP32 output and bitwise-unchanged FP32 weights.
  CPU does not activate CUDA pointwise compilation, which is not reapproved here.
- Combined related suites: **183 PASS +12 subtests**, plus **one existing Iris
  outpaint fixture failure** (`is_moss_image_model` missing) reproduced unchanged
  on main. The broad command exits1; it is not reported as fully green. The
  outpaint failure is before the forecast path and remains outside this repair.
- Changed backend compile and real imports pass with CUDA uninitialized.
  CUDA numerical probes were deferred twice by the GPU-utilization guard before
  importing Torch or launching CUDA work. No GPU numerical/quality acceptance is
  claimed, and no other job was stopped.

Run185 remains under the owner's testing hold. No production resume or image
inspection is part of this regression repair. Raw logs, source and receipts are
retained in ignored local evidence; no artifacts were deleted.
