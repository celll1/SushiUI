# MOSS native-grid Parent codec conversion

Date: 2026-10-19. Branch: `codex/moss-image`. Base: `15efddd9`.

## Contract

Offline legacy-to-plain codec conversion now accepts saved native-grid Parent
ports, including residual/hybrid topology and compatible Full local refiners.
The public run-scoped CPU job uses the same implementation. Hidden-grid swaps,
grid transport and target_channels_v1 bridge conversion remain outside this path.
This extends native-grid Parent conversion; it does not claim complete support
for every codec/structure combination or exact source-run continuation.

The learned Parent fine input is composed with the central input-codec matrix.
Its clean bias is multiplied by the existing fixed phase carrier and added to
the phase Parameter. The remaining hidden-space Parameters and Parent lattice
are retained. Existing Parent restrictions still forbid gated teacher replay.
Nonempty residual/hybrid regions have separate output/gradient and saved-refiner
calibration acceptance, in addition to flat lifted Parent cases. Patch projections and Parent hooks are rebound to the converted
modules. The structure receipt distinguishes unchanged hidden weights from
folded fine-input/phase weights; validation binds widths, channel counts, factor,
source/target configs and the exact topology. Existing non-Parent receipts keep
their original schema and semantics.

Like the earlier central seed, this is approximate for real legacy bridges:
spatial halos, output bias and noise correction are discarded. Clean input bias
is folded as a static offset, so it does not preserve `(1-sigma)*bias` at every
noise level. Exact output/gradient oracles therefore use zero bias at noisy
steps and nonzero input bias at the clean step, with central-only kernels.
Full learned halos are exercised by finite calibrated conversion, not claimed
as an exact-function oracle.

## Parent calibration

A synthetic diagonal phase basis passes through the same native Parent readout
selection/averaging as the prediction head. This yields a linear design with
4*hidden-width features per target latent pixel and one output column per codec
channel. FP64 ridge solves all four head phases jointly; the solution is restored
to MOSS channel-outer patch rows. A separate arbitrary-weight projection oracle
checks this design against an independently applied native head.

The input embedding fit remains the existing native packed-grid fit; Parent
fine input uses the central composition. Calibration targets the pre-refiner
base and measures held-out final predictions. The Parent Gram matrix has sixteen
times the entries of the ordinary hidden-width Gram: at hidden width 4096 its
FP64 matrix alone uses 2 GiB, excluding factorization and example tensors.
Fit error can improve or worsen; official-weight visual quality is not accepted.

Failure/cancellation restores original config/topology/refiner declarations,
Parent fine-input and phase Parameter identities and values, ordinary patch
modules and active Parent hooks. The restored model is executed again before
a successful retry. Direct base-only refiner calibration runs within an explicit
Parent call scope because it bypasses root forward hooks; the context token is
reset even when the teacher or readout fails. No additional computational bridge is retained.

## Optimizer and public transport

Fine-input and phase moments reset even for equal channel counts, alongside the
existing patch/global-summary reset set. Shared named AdamW/Adafactor moments
remain optional new-run initialization. Actual Parent source training, seed
export and live optimizer initialization verify fresh folded states. Scheduler,
RNG, dataset position, EMA and pending gradients still start fresh.

The public API still requires a complete run step with optimizer/state companions.
Actual CPU venv workers cover central and calibrated Parent/refiner exports.
UI source review includes served defaults, request policy, status/cancellation,
result paths and revised support boundaries; no new request parameter is added.

## Remaining work

Hidden-grid/grid-transport conversion, complete cross-codec run continuation,
Parent conversion across all adapter/Control/streaming combinations, official
weight GPU quality/performance and live browser acceptance remain pending.
No GPU query, CUDA context, server lifecycle operation or deployment is required
by these CPU checks.

## Verification results

The seven-suite CPU regression passed 264 cases in one invocation.
A separate final nonempty-U-Net suite passed 8 cases: 272 unique
latest cases overall, including 54 new Parent cases. No failures or skips remain
in these final reports. Both guarded runs compile changed Python files, import
the real API/trainer stack and assert CUDA remains uninitialized.

All 90 selected UI contract tests passed. Isolated frontend type-check and
production build both exited 0. UI source review, static/build checks and
browser operation are separate: no browser/live-server validation was run.
OpenAPI parses successfully and `git diff --check` is clean.

Machine-readable acceptance, source hashes and reproduction runner（非公開証跡）.
