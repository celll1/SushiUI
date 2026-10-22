# MOSS native/plain clean-head conversion

2026-10-19, `codex/moss-image`. CPU/static verification; no deployed weight
changes, GPU allocation or server lifecycle operation.

## Delivered behavior

The existing native-IO REST/CLI operation with `output_prediction=sample` now
accepts standard MOSS Full checkpoints with an external or embedded FLUX.2 VAE,
and saved plain codec IO, in addition to calibrated spatial/target-channel
sources. Required manifest, independent training/validation splits, ridge and
fresh optimizer policy are unchanged. No API field/default is added. The
OpenAPI eligibility descriptions and existing monitor guidance match the source
preflight and CPU worker. Velocity migration retains its existing bridge gate.

A native/plain source temporarily receives zero input/output corrections under
an identity target-channel declaration. Its teacher velocity, hidden readout,
parent phase projections and global-summary operators therefore retain their
source coordinates. Existing regression fits `[h, sigma*h]` to the teacher's
`x_t - sigma*v` clean estimate. Held-out cases measure initialization agreement;
they do not establish image quality. Only the final readout is overwritten;
new clean/time correction leaves are explicit new-run owners. Cancellation
restores original Parameter objects, tensors, cached identity and native/plain
declarations, and removes capture hooks.

Native FLUX.2 VAE weights and BN buffers are bundled unchanged, including when
the source used external VAE files. `identity_native` stays true. Loading permits
only the corresponding clean target-channel identity declaration: codec hash,
source/target identity, channels, scales, normalization, rank and pixel channels
must match; noise/grid transport cannot be introduced by relabelling a native
bundle. The normal aligned-codec wrapper supplies the same packed BN contract.
FP32 encode comparisons use absolute/relative tolerance 1e-6: native and generic
normalization arithmetic differ by up to about 9e-8 in the initial fixtures.
This is distinct from exact equality of retained VAE/backbone state tensors.

Plain sources retain their declared codec and Parent/hybrid operators. Their
old plain migration receipt is archived in the clean initialization report;
it no longer claims an active bridge-free velocity layout. Prior optimizer
warmstart metadata is removed. Optimizer/RNG/scheduler state is not migrated.
A velocity refiner, active adapters, gradients/offload, mixed-precision resident
weights and a second clean conversion remain refused by the existing contracts.

## Verification scope

`backend/tests/moss_image_clean_io_native_test.py` covers independent FP64 normal
equations, zero-sigma training examples, global summaries, retained owners,
RNG preservation, cancellation at capture/fit/validation, coordinate tampering,
native external/embedded exports and generation, Full updates/resaves, plain
flat/Parent-hybrid MNT2/GAS2 pending continuation, preflight refusals, and actual
ASGI-to-CPU-subprocess native/plain jobs with unchanged source hashes.

The regression includes existing clean math/checkpoints/adapters, native IO,
codec boundaries, native bundle and public job tests. Changed Python modules
compile and load through real API/trainer imports under the CUDA guard.
Frontend source review covers unchanged input/default/state/cancel paths and
updated eligibility text. The native-IO monitor static assertions now include
the previously added decoder-rebind lock alongside the native-IO lock; its
interaction harness is retained. Type-check and production build use isolated
outputs and installed dependencies. Live-browser operation remains unverified.

Final CPU regression: **156 passed**, including **28 new cases**, exit 0
(`tmp/moss_clean_native_regression.xml`). Frontend contracts: **116 passed**,
exit 0 (`tmp/moss_clean_native_ui.log`). Type-check and isolated production build
both exit 0 (`outputs/frontend-verification/moss-clean-native/check-43MPfK/report.json`
on the owner verification volume). The option census remains 408 top-level
entries / 448 rows, with no new defaults. Machine-readable evidence（非公開証跡）
records acceptance scopes and limitations. Existing anyio import-rewrite warning
remains; no failure is suppressed.

## Remaining acceptance

Official-weight conversion/quality, low-precision training and physical GPU
behavior are not established. Native clean inherited-adapter/refiner and Parent structure acceptance is now
recorded in the [follow-up](MOSS_IMAGE_CLEAN_IO_NATIVE_ADAPTERS_2026_10.md).
Other native/plain option cross-products remain separate from earlier
calibrated clean-head acceptance. Source velocity-refiner transfer and exact
source-run continuation remain outside this acceptance. Optional shared-moment
initialization is recorded separately below.


The later [selective clean warmstart](MOSS_IMAGE_CLEAN_OPTIMIZER_WARMSTART_2026_10.md)
adds optional shared moments for matching retained owners. The original fresh
optimizer default remains; this is a separate new run, not source continuation.
