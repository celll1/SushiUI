# Iris packed Control region swap numerical continuation (2026-10-12)

This extends the prior packed Control swap receipt with a separate uninterrupted
shared-trainer oracle and corrects auxiliary-loss coverage in the earlier test.
It does not change production training or frontend code.

## Acceptance scope

`iris_3b_partition_control_swap_continuation_test.py` runs24 cases: INT8,
INT8 ConvRot, FP8 E4M3 and FP8 E5M2 × Standard/LLLite × native, native folded
and residual. Each uses the actual public request/YAML preparation and main
constructor expression with CPU-emulated mutable swap. Six of seven blocks
stream, with existing region REPA, RGB crop MSE, SNR/Energy, MNT2 and GAS2.
The native folded profile skips one leading trunk block and retains REPA depth1.
This is bounded constructor/shared-loop CPU evidence, not full-worker acceptance.

A continuous trainer reaches step4 and retains its step2 model, projector,
training state and optimizer artifacts. A separate trainer explicitly resumes
that step2 checkpoint into another output directory and reaches step4 with the
same loop settings. Optimizer load must return True. The complete Control
bundle is recognized, and frozen base bytes match before/after both runs.

Control weights, REPA projector, full optimizer state and scheduler state
match the continuous oracle. Floating tensors use rtol0/atol3e-7; integer
state, Python random state and PyTorch CPU RNG must match exactly. Conductors
record real CPU-engine acquisitions and leave no active storage ownership.
Both new and earlier packed Control tests now invoke the actual runner
regularizer initializer and forward configured crop-loss arguments to train.
Spies require positive crop, SNR and Energy losses on complete32px RGB canvases,
with absolute penalty modes for this subset. This adds numerical parity and
genuine auxiliary-loss execution to the earlier update/save/latest/generation
receipt; configuration forwarding alone was insufficient evidence.
Older optimizer artifacts are explicitly retained for the test; default
optimizer retention is one generation and can remove an older step2 optimizer
when step4 is saved. A retained model alone does not establish optimizer resume.

NumPy global RNG is not part of Iris's saved stochastic RNG contract and is
not consumed by this training path. It is not included in these equality claims.
The shared occurrence subsystem separately scopes/restores NumPy; that
composition is outside this receipt. No RNG contract was silently broadened.

## Validation

Corrected combined run:48 passed in335.17s (24 independent continuation cases
and24 corrected public packed Control save/latest/generation cases). Eight
native-folded LLLite cases emit PyTorch's output-gradient full-backward-hook
warning; positive auxiliary losses, trained Control/projector state and clean
ownership are asserted. The remaining warning is the existing anyio
assertion-rewrite warning.
Repo-venv Python compiles the changed test and imports the real API/training
stack with CUDA-trigger stubs; CUDA stays uninitialized. Owner frontend
build/type-check/browser acceptance remains pending from the earlier UI change.

Physical CUDA/BF16, official packed weights, reference/summary/decoder-training,
other loss/sampler/optimizer/EMA choices, full workers and arbitrary region
compositions remain outside this bounded acceptance. The prior packed Control
receipt owns generation output equality and the H2D-only UI recovery tests.
Main's checkout remains unchanged.
