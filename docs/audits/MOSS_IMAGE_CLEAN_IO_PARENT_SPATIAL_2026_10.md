# MOSS legacy Parent spatial input and clean-head migration

Date: 2026-10-19. Baseline: `67f9557b` on `codex/moss-image`.

## Delivered contract

The existing CLI, monitor form and run-scoped CPU conversion worker now accept
legacy Parent velocity checkpoints for `output_prediction=sample`. The independent
manifest/validation split, explicit ridge, fresh optimizer and no source velocity
refiner requirements are unchanged. Public request parameters/defaults are unchanged;
OpenAPI and UI describe the expanded source boundary.

Legacy Parent fine features consume the spatially mapped source latent, rather
than the replacement codec coordinates. The new declaration
`moss_parent_input: spatial_v1` adds complete pixel-grid corrections to the
existing target-channel bridge. For the original fine-input matrix F and input
map A, the new native fine-input matrix is F*A_center. Bridge Parameters retain
F*A_off_center, F*A_bias and, where Gaussian alignment exists, F_old*(white-A_noise).
The pixel correction is computed as:

```
local = conv3_halo(x_t) + (1-sigma)*clean_bias
        + sigma*conv3_noise(estimated_noise)
```

It is added before Parent interpolation, phase gain and phase carrier addition.
The learned phase Parameter and all hidden/body/rewiring weights remain unchanged.
Full-canvas corrections are computed before tile slicing, and NAG copies expand
the same per-image correction. The existing Parent forward state carries the
correction only for its active root call; checkpointed block inputs retain the
resulting fine features. No separate process-global sigma state is introduced.

The original Gaussian alignment detaches its estimated noise. New legacy-derived
Parent ports preserve that boundary in input, global and output corrections;
otherwise forward parity would hide a changed input derivative. Existing native
target-channel calibration remains on its previous path and declares no new port.
The extra Parent noise kernel retains FP32 storage during dtype moves/loading.
New halo/bias/noise Parameters belong to the bridge learning-rate factor, while
the native fine-input Linear retains its existing owner.

Conversion fitting still regresses the approximate clean teacher readout. This
input fold preserves source execution; fitted clean MSE does not establish
image quality. Source checkpoints are never overwritten. The existing migration
transaction restores original fine-input modules, Parameters, topology, hooks,
IO state, cache and RNG on failure, including equal-width transformations.

The clean migration receipt declares `source_input_conversion.parent_input` and
binds it to the saved bridge port. Strict loading allocates the declared tensors,
checks the saved Parent topology and fine-input geometry, and rejects malformed
state. Full saves and INT8 ConvRot exports retain the port and initialization
receipt. Plain-codec conversion refuses to silently discard these full spatial
fine-input corrections.

## CPU evidence and remaining scope

Production modules are exercised with small real model/codec packages. The runner
stubs CUDA initialization triggers and asserts CUDA remains uninitialized before
and after real API/trainer imports and test execution. Verification includes:

- Independent pre/post physical velocity and input derivatives at sigma0/.37/1,
  channel growth/shrink/equality, ordinary/Gaussian input, full-canvas biased
  global summaries and Parent factors2/3.
- Teacher/readout/held-out cancellation restores original module and Parameter
  identities/values, topology, five Parent hooks and exact predictions.
- Actual legacy codec scales2/16 with flat/hybrid Parent structure: conversion,
  normal loading/generation, Full updates, saved correction weights, PNG
  provenance and MNT2/GAS2 pending-gradient continuation.
- A real public CPU subprocess completes a Parent clean migration and reports
  CUDA false while retaining the source SHA.
- LoRA, FP32 ReLoRA and native Control train with partition/MNT/GAS settings,
  restore pending state, reload/unload and generate through normal paths.
- A width256 legacy Parent model actually exports INT8 ConvRot linears, keeps
  every floating bridge coefficient and generates on CPU.
- Shared Parent grids, MOSS Parent partition/replay and existing native
  target-channel initialization remain regression-tested. Declaration/receipt,
  destructive-conversion and dtype boundaries have focused tests.

The initial adversarial matrix found the Gaussian input-gradient mismatch and
an accidental attempt to fold an already-preallocated target-channel Parent
initializer. Both were fixed before final acceptance. The invalid Gaussian
shrink fixture was replaced by supported Gaussian growth/equality cases; ordinary
shrink remains covered. No failed check is represented as passing evidence.

Final reports contain **368 passing CPU cases**: 28 new Parent cases and 340 compatibility cases, with no failures or skips. All 17 changed Python files compile; real production API/trainer imports complete with CUDA uninitialized. Frontend contracts pass 27/27, and isolated type-check and build each return exit0. Final test counts, report hashes, checked Python files, frontend source hashes,
and independent type-check/build exit codes are recorded in
data/moss_clean_io_parent_spatial_cpu_2026-10.json（非公開証跡）.
The finite implementation table remains 408 top-level defaults / 448 rows.
Frontend source review covers source-boundary description parity with the API;
request types, served defaults, state transitions, cancellation, busy/error/retry
paths are unchanged. Browser operation and official-weight GPU behavior are not
claimed.

Native-no-bridge/plain clean conversion, velocity-refiner transfer, shared
optimizer warmstart, learned vision/reference training, remaining option
cross-products and official-weight GPU quality/speed/memory remain pending.
GPU tests are deferred under the owner's CPU-only instruction. During verification main advanced to `c2433b28be437e8bc05b4e1a10c6112a9e2d53c7`, adding native layer-count conversion for five image ports. Its new `backend/core/depth/ports.py` does not include MOSS, so MOSS integration with that API/export/optimizer contract remains follow-up work. The other new commit (`c34894a0`) validates an Anima native-channel GPU candidate and does not prove MOSS GPU acceptance. These commits were reviewed read-only; this port extends the previously adapted U-Net/clean-head work without changing the main checkout.

The subsequent [MOSS native depth integration](MOSS_IMAGE_NATIVE_DEPTH_2026_10.md) connects the layer-count conversion described above; its explicit source-run optimizer boundary remains recorded there.
