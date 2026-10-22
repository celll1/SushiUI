# Iris full-image teacher alignment in sequential regions (2026-10-12)

## Behavior

Region Full/LoRA and Standard/LLLite Control now support REPA on native,
residual and hybrid topology. A frozen teacher encodes the full RGB image once
per full-canvas training pair. The ordinary teacher preprocessing and grid
interpolation produce one complete canvas target. Each restored student tap is
sliced to its supervised core, aligned through the shared pointwise projector,
and weighted by core token area over the full canvas. Halo tokens do not count
twice. Coarse residual/hybrid taps are restored to the region input grid before
core extraction. Local attention still differs from full-frame attention.

The primary gradient-bearing forward captures the tap. Full-image auxiliary
preparation does not capture another tap or evaluate another teacher. With
canvas derivative replay, the RGB derivative and scaled alignment scalar share
one autograd call; the RGB derivative is already scaled. Completed region
outputs and alignment graphs are released before the next region forward.
Per-sample/concept metrics retain their original main-objective definition;
the reported total and REPA metric include the area-weighted alignment once.

Existing projector ownership, learning-rate factor, sidecar, checkpoint and
optimizer restoration are reused. Teacher parameters remain frozen. Individual
region projector event pairs sum into the existing projector timing metric,
without timing intervening model/backward work as projector computation.

REPA tap guards remain: outside TREAD spans, inside folded trainable middle,
and protected from stochastic dropout. Region Block Swap and fused backward
remain refused. Residual/hybrid token/block skipping restrictions remain.
No new parameter or hardcoded default exists.

## CPU evidence

`backend/tests/iris_3b_partition_repa_test.py` independently stitches core student
features and projects the complete canvas once against an analytic whole-image
teacher grid. It compares total and REPA losses, model/image/text/projector
parameter gradients, and Control condition/branch gradients. The matrix covers
native/residual/hybrid, two/four Full regions, four Control regions, depths0/3
(Full) and0 (Control), checkpointing, regularization off/both, and scaler off/x8.
The teacher and on-device preparation are each observed once per pair.

Actual shared Full/LoRA cases cover all three topologies, depths0/3, full-image
crop plus SNR/Energy, projector update/group/LR ownership, sidecar weights,
latest restoration and optimizer loading. Public request/YAML/runner Control
cases cover both kinds and all three topologies with MNT2/GAS2, complete
step2 checkpoint, exact projector restoration, optimizer-state comparison on
load and continuation to step4. Canonical/legacy region aliases retain REPA
settings through request/YAML/checkpoint preflight/edit restoration.
A fake-event oracle checks summed projector time and preserved teacher time.

The corrected first scope passed **104 tests in46.51s** (51 new and53 existing).
The initial Control fixture used total_steps1 with GAS2, correctly refused
before training; using step2 then continuation to4 observes real updates.
Adding scaler cases initially exposed an invalid pytest parameter default,
which was removed before the final run. The final composed scope passed
**442 tests in254.98s**: **95 new and347 existing** cases. Existing cases include
full-frame Iris REPA, ordinary region training, crop, TREAD, folded BlockSkip,
Control REPA continuation/corruption/EMA, shared metric/architecture contracts,
latent-stem and region-teacher behavior. Expected anyio rewrite, TorchVision
legacy weight and SWIG deprecation warnings are retained in the run log.
The new gradient metric oracle uses abs2e-7 for the difference between a global
FP32 reduction and the sum of independently reduced weighted cores; gradient
tolerances are rtol3e-5/atol2e-7.

API/OpenAPI region and inherited-topology descriptions match exactly. Frontend
region help now describes REPA and its tap constraints; REPA profiling help
explains the full-image teacher and summed projector timing. Existing API types,
central defaults, option transport, preset/save state and error paths were
statically reviewed. TS/TSX syntax parses; this does not substitute for owner
build/type-check/browser acceptance. Backend compilation and real API-first
imports complete with CUDA untouched. No server was started or restarted.

These are tiny FP32 fixtures and a frozen synthetic teacher. Official teacher,
BF16/packed compute, CUDA memory/performance/quality, trained summaries,
reference/selected-decoder and extended region routing/folding/dropout/outpaint
compositions are not accepted by this receipt. Existing independent subsystem
receipts retain their own scope. Public worker/live TCP/WebSocket and owner
frontend acceptance remain pending.


## Subsequent evidence correction

The Full oracle body was frozen by the reused Control factory. Prior
image/text/projector and actual-trainer observations retain their scope, but
prior broad Full body-gradient comparison claims are superseded by the
explicitly unfrozen rerun in [region Block Swap audit](IRIS_3B_PARTITION_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
That audit also supersedes region Block Swap refusal for its native/residual
conventional-optimizer scope; hybrid and fused ownership remain refused.

## Common actual-helper auxiliary correction

The shared Full/LoRA projector helper initially forwarded crop/regularization
settings only into the constructor. Its update/sidecar/resume observations remain
valid; active auxiliary execution in that helper was not established. Corrected
runner-equivalent loss initialization and crop forwarding, plus direct loss-call
spies, are recorded in [common REPA auxiliary audit](IRIS_3B_COMMON_REPA_AUXILIARY_CPU_AUDIT_2026_10.md).
The public Control helper now verifies enabled crop/SNR/Energy as well.
Independent gradient oracles and the separate actual MNT/GAS helper retain
their original scope.
