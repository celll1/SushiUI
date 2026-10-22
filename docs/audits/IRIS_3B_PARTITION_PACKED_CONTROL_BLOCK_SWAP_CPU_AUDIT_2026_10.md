# Iris packed Control region Block Swap CPU acceptance (2026-10-12)

## Training and artifact scope

`iris_3b_partition_packed_control_swap_test.py` adds24 actual public-constructor
cases: four packed source formats (INT8, INT8 ConvRot, FP8 E4M3/E5M2) ×
Standard/LLLite × native, native folded and residual. The request goes through
Pydantic, generated YAML, runner preparation and the actual main constructor
expression before the real shared training loop. This is not a complete DB
worker or live HTTP training lifecycle test.

Width256 packs trunk linears. Six of seven blocks stream through the actual
mutable CPU engine under emulated CUDA staging requirements. Tests assert the
expected INT8/FP8 planes belong to managed swapped blocks. Standard additionally
streams its independent floating branch and records D2H writeback; LLLite keeps
all managed base planes frozen and correctly records zero D2H bytes. Both retain
every frozen base parameter/buffer byte and release active/backward ownership.

All24 cases combine region REPA, RGB crop MSE and SNR/Energy regularization,
MNT2/GAS2, step2 save and latest continuation to4. Control weights and the REPA
projector update; the projector has exactly one matching optimizer group.
The restored projector and optimizer match saved state before continuation,
and complete Control bundles are recognized at steps2/4. The native folded
cases skip the leading trunk block and align REPA at retained depth1.
These cases prove restoration and continued updates; they do not compare a
separate uninterrupted Control run numerically.

Each initial/resumed trainer reloads the original packed base and its saved
Control artifact for model-forward generation. Learned output matches the
trained model (rtol1e-5/atol1e-6), while generation leaves packed base bytes
unchanged. RNG and module training flags are restored after the check. This
is not sampler, image-quality, cancellation or official-weight GPU acceptance.
No production training implementation change was required.

## Frontend recovery

The Iris Block Swap panel now explains native/residual region restrictions,
conventional CPU-capable optimizer/groups0, additional host RAM/blocking copies,
packed LoRA/Control versus explicit floating Full materialization, and native
folding. Physical CUDA memory/speed remains explicitly unverified.

A carried/restored `block_swap_h2d_only=true` recipe was refused by Iris's
mutable-swap validator but had no visible Iris control to clear it. For Iris
with active swap, the panel now displays a schema-default reset button only
when that invalid flag is enabled. This keeps restoration explicit and changes
only that field. The button waits for defaults and does not mutate a loading
run. Existing request serialization/error handling is unchanged.

`iris-block-swap-recovery.test.cjs` executes the actual TSX visibility,
disabled expression and callback through TypeScript/VM. The existing backend
capability-contract test now supplies real ASGI training defaults and runs the
three recovery cases alongside eight prior capability cases. No parameter,
API schema or default was introduced. Static review covers visibility, restored
state, schema readiness, loading guard and single-field transport. Syntax parsing
passes; owner build/type-check/browser confirmation remains pending.

## Auxiliary-loss coverage correction (2026-10-12)

The initial24/83-test runs at9d9d50af forwarded crop/regularization config into
the constructor but did not apply the runner's regularizer initialization or
crop arguments to the helper's direct train call. Those runs establish REPA,
Control updates, packed-byte preservation and artifact generation; they did
not establish active crop/SNR/Energy execution. The tests now initialize the
real regularizers, forward configured crop arguments and require positive
whole-canvas crop/SNR/Energy calls. Corrected execution and numerical
continuation are owned by
[the continuation receipt](IRIS_3B_PARTITION_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md).
This supersedes the earlier auxiliary-loss claim rather than changing the
production runner, which already wires these arguments.

## Validation and limits

Initial packed Control suite:24 passed in142.68s. Four native-folded LLLite
cases emit PyTorch's output-gradient full-backward-hook warning; tests prove
real Control/projector updates, preserved frozen bytes and clean ownership.
The other warning is the existing anyio assertion-rewrite warning.
Changed Python tests compile and real API/training imports use CUDA-trigger
stubs; CUDA remains uninitialized. Final regression:83 passed in195.09s (24 new packed Control cases,58 existing
folded-swap cases and one ASGI-to-frontend contract test). The nested Node suite
passes11 tests with zero skips, including the three new recovery cases.
TypeScript syntax parsing passes for TrainingConfig, DiTRewiringEditor and api.ts;
this is not owner build/type-check acceptance.

Physical CUDA/BF16 transfer numerics, peak RAM/VRAM, transfer speed, official
packed Control weights, reference/summary/decoder-training compositions,
uninterrupted Control numerical parity and full-worker acceptance remain open.
Hybrid region swap, residual/hybrid folding and fused region updates retain
their existing refusals. Main's checkout is unchanged.
