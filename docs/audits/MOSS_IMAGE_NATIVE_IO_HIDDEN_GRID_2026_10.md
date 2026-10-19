# MOSS preserve-N/D hidden-grid codec conversion

Date: 2026-10-19. Branch: `codex/moss-image`. Base: `1971f454`.

## Supported boundary

The legacy paired-spatial `hidden_grid` created by `vae_swap_token_policy:
preserve_nd` is a native-codec diffusion grid plus a declared Parent hidden
lattice. It does not invoke the reversible `grid_transport` source-grid codec.
The existing Parent fine-input/phase folding and phase-aware output regression
therefore extend to these sources without an extra computational bridge.

Both offline conversion and the existing run-scoped CPU worker now accept this
boundary. They still refuse reversible source-grid transport, target_channels_v1
sources, uncalibrated bridges, exposed noise, live adapters/gradients and other
existing incompatible source states. This change does not automatically convert
installed model weights or resume the source training run across a codec change.

## Contract and saved provenance

Before mutation or public worker launch, the complete alignment declaration is
validated. Its hidden Parent grid must equal the saved topology, its source
stride must equal the explicit source-token stride (or the native patch2
fallback), and its target stride must equal twice the target codec scale.
Physical ratios remain explicit; neither the latent grid nor the Parent lattice
is silently resized. Equivalent explicit spatial `dimensions: 2` is canonical.

The Parent conversion receipt optionally archives `alignment`: hidden grid,
source-token stride, old codec scale and new codec scale. It validates positive
integral geometry, source-scale divisibility, exact Parent identity and target
patch2 stride. Reload additionally checks the target scale against the live
plain-codec declaration. Existing Parent receipts without this optional member
retain their original interpretation. Current Parent topology remains model
metadata; the migration receipt describes the conversion origin.

Patch projections, learned fine input and phase bias use the previously audited
central conversion; hidden/refiner weights retain their values. Refiner feature
and codec declarations are rebound. Spatial halos, output bias and noise R are
still discarded, and clean bias is static after folding rather than preserving
`(1-sigma)*bias` for every timestep. Calibration measures initialization error;
it does not establish visual quality or convergence. Parent FP64 regression
uses the 4*hidden-width design described in the Parent audit and can require
substantial host memory (2 GiB Gram alone at hidden width 4096).

## CPU acceptance scope

Real Full training creates legacy preserve-N/D checkpoints using target VAEs
with spatial factors 2 and 16. The actual original source VAE is spatial8;
its Parent ratios are therefore 1/4 and 2. Central and calibrated conversion
cover flat lifted Parent, nonempty Hybrid and Hybrid plus local refiner, with
bundled and locator target codecs where supported. The original VAE directory
is moved out of its fixture path before conversion-result reload/generation.
State comparison checks unchanged hidden/refiner tensors, the Parent lattice,
codec geometry, generation provenance and output image size.

Actual CPU venv workers cover both scale directions, including calibrated
Hybrid/refiner export. A contradictory hidden-grid metadata declaration is
rejected before a worker is created. Parameter/config/topology/refiner identities
and tensor values survive cancellation at readout fitting or fitted validation;
Parent context is empty and a subsequent execution and successful retry work.

AdamW and Adafactor source moments seed a new FP32 Full run, with folded Parent
states reset and source pending gradients discarded. Real Qwen/refiner/EMA
MNT2/GAS3 continuation restores from an intermediate pending checkpoint after
the seed file is deleted and matches the uninterrupted new run. This proves
ordinary continuation of the initialized new run, not source-run migration.

A separate inherited-method matrix covers LoRA, FP32 ReLoRA, native Control,
LoHa, LoKr and floating-base DoRA at both target scales, using nonempty Hybrid
Parent structure. It drives actual partitioned MNT2/GAS4 training, intermediate
checkpoint continuation, state equality, artifact loading/unloading and manager
image generation. ReLoRA includes cumulative merges and postmerge continuation.
It does not establish every adapter/Control/refiner/precision/streaming product.

## UI and remaining work

No request field/default is added. Existing conversion controls explain the
validated hidden-grid support and the separate source-grid boundary. Defaults,
request policy, asynchronous state/cancellation and result paths retain the
existing contract. UI source review, contract tests, type-check/build and browser
acceptance are recorded separately below.

Reversible source-grid/folded target-IO conversion, exact cross-codec source-run
continuation, learned vision/reference training, all remaining feature products
and official-weight GPU quality/performance remain pending. Tests use tiny FP32
CPU models and real local CPU subprocesses; they do not claim GPU acceptance.
No GPU query, server lifecycle operation or deployment is performed.

## Verification results

The nine-suite CPU regression passed 307 cases before the explicit-dimensions
comparison correction. After that small correction, the complete Parent/hidden/
adapter subset passed 104 cases, including the three canonical-dimensionality
cases and the twelve inherited-method/variant cases: 322 unique latest passing
cases across the reports, including 50 new cases. This is not a single 322-case
invocation. The acceptance receipt records both source snapshots/hashes and
commands. No final report has failures, errors or skips.

The guarded runner compiles all changed Python files, imports the real API/
trainer stack and asserts CUDA remains uninitialized before and after tests.
All 90 selected UI contracts passed. Type-check and isolated production build
both exited 0. UI source review, static/build results and browser operation are
separate: browser/live-server validation was not performed. OpenAPI parses and
`git diff --check` is clean.

Machine-readable evidence, source hashes and reproduction runner（非公開証跡）.
