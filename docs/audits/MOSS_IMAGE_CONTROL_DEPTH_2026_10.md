# MOSS Control training depth acceptance

Date: 2026-10-19. Branch: `codex/moss-image`.

## Execution and ownership

Control now accepts the existing TREAD, stochastic-depth and folded BlockSkip
fields. No API defaults or new request fields were introduced. The capability
matrix no longer resets these options when switching to Control, and the MOSS
depth panel remains available for Control. API creation/edit/YAML preflight uses
the same architecture validation as direct trainers.

TREAD adds Control residuals on the full physical H/W grid before each routed
joint DiT block, gathers selected image rows plus all true-length caption rows
and matching rotary coordinates, then scatters back. Dropped backbone tokens
still receive dense Control residuals. This reduces DiT token work, not Control
work. It avoids flattening spatial conditioning against arbitrary sparse rows.
The ordinary flat path without Control retains its gather-once span semantics.
U-Net structural operators always receive dense restored grids.

Stochastic depth uses the same skip decision for a Control/DiT pair and scales
its combined residual by `1/(1-rate)`. Eligible blocks exclude the routed span. If an empty protected span allows every
Control block to drop, a transient input leaf keeps backward valid without
fabricating gradients or optimizer moments for any Control parameter.
Folded BlockSkip applies all Control blocks in the detached dense teacher, then
trains only middle Control blocks and the shared conditioning encoder through
its surrogate. Outer Control block parameters are frozen and absent from the
optimizer; their saved values remain in the artifact for dense generation.
U-Net outer Control and joint-block Jacobians are identity surrogates; structural
operators retain their existing gradients. Folded gradients are approximate.

Resident execution and H2D-only Control streaming use conventional backward.
Control's trainable leaves stay resident. Mutable fused/grouped streaming is
still refused with depth transforms. Other architectures retain their prior
Control BlockSkip refusal. Full/ReLoRA conventional streaming retains its
existing ownership and optimizer requirements.

## Artifact and continuation contract

`moss_control_training_depth` stores `moss-control-depth-v1`, the depth settings
and explicit routing/stochastic/folded policies. Artifact headers validate the
canonical policy and native block range. Resume compares the policy before
loading trained tensors. A depth-enabled run cannot resume a missing, malformed
or changed policy. Ordinary legacy Control artifacts without depth metadata
retain no-depth continuation. Fresh pretrained-Control transfer may choose a new
policy and new optimizer. The optimizer/pending-gradient runtime recipe also
records the Control policy. Generation reads the artifact and executes densely.

## Verification

Final CPU regression: **277 passed, 0 failed/skipped** in one invocation.
All 15 changed/new Python files compiled and real imports completed with CUDA
uninitialized before/after the run. Frontend MOSS contracts **63/63** and shared
contracts **12/12** passed. Isolated TypeScript and production build both exited0
using the installed dependencies and an isolated output on D. Browser/live API
acceptance was not performed.

The machine-readable companion（非公開証跡）
records the runner source, suites, per-run results, source hashes and UI report.
Development failures remain recorded: six old H2D-only Control refusals were
fixed; two API cases used four-layer spans against a two-layer fixture; two
all-dropped U-Net cases initially omitted Control's topology binding. The latter
fixture errors were fixed without relaxing product guards or numerical bounds.
The initial cross-drive Next build and missing-TypeScript-path test invocation
are recorded separately from the final successful checks.
Tests use tiny real models/components and actual training/checkpoint/generation
paths. Numerical oracles independently compute dense conditioning before sparse
DiT execution and combined stochastic residual scaling in FP32/BF16, plus
folded surrogate Jacobians in FP32, each with checkpoint recomputation. Integration tests
cover native plain codec flat/hybrid layouts, live Qwen, pixel REPA with a
synthetic frozen teacher, global summaries, partitions, MNT2/GAS3 pending
continuation, saved Control reapplication and NAG PNG previews/generation.

H2D-only tests mock CUDA transfers/events on CPU; they do not establish physical
CUDA correctness, VRAM savings or speed. CUDA initialization is stubbed for real
imports, and the runner asserts CUDA remains uninitialized before/after tests.
No server was started/restarted and no browser/live deployment was exercised.
Official-weight GPU quality/convergence/performance remain pending, as do the
broader learned vision/reference and codec/topology migration goal items.
