# Iris inspected Block Swap count and pixel-stage ownership (2026-10-12)

## Behavior

The training panel used a fixed30-layer denominator for Iris. It now derives
the physical layer count from the selected model/method's existing rewiring
inspection response: main plus enabled pixel layers. The input maximum is
count-1, matching the requirement to keep at least one block resident. It shows
X/Y and a block percentage; an invalid restored count has a corrective notice
and no misleading percentage. Counts are not VRAM savings estimates.

Missing, malformed, foreign-architecture or stale path/method metadata produces
no guessed Iris percentage or maximum. Full/LoRA/Control reuse their existing
editor inspection. Methods without that editor use the same header-inspection
API when Block Swap is available. Requests are cancelled logically on model or
method changes, suppressing late success/error callbacks. API errors and invalid
layouts surface a retry action; retry starts a new scoped request. Inspection
updates metadata, without changing training parameters or saved topology.
Other architectures retain their prior display behavior.

Native Iris's pixel.enabled=false constructs no pixel blocks even when the
stored pixel depth is nonzero. The backend previously advertised and counted those
absent blocks. Iris stream declarations, stream widths, native preset selection
and training-memory range validation now honor that flag. Disabled pixel stages
do not select the release preset's pixel regions. Enabled release behavior is
unchanged. Topology identity must match the enabled physical streams; stale
pixel declarations are not silently rewritten.
No API/default fields or endpoints change.

## Evidence

`iris_3b_frontend_block_count_test.py` creates six actual packages: pixel stage
on/off with nonzero stored depth × floating, INT8 ConvRot and FP8 E5M2. Floating
packages are single-file; packed packages are asserted sharded indices. It
checks actual block_layers length, stream widths and valid/invalid swap bounds.
ASGI calls the existing POST models/rewiring/inspect with checkpoint payload
materialization forbidden. The actual returned headers feed the TypeScript
count helper and TSX attributes/effect through Node/VM. This is metadata/range
acceptance; it does not prove patch-only generation/training numerical parity.

Six Node cases verify served counts across Full/LoRA/Control/ReLoRA method
records, strict maximum, stale/invalid records, absent/invalid percentage
suppression, non-editor requests without duplicated editor calls, cancellation,
API/invalid-layout errors and retry. A separate test verifies that disabling
the release-shaped pixel stage omits its stream and default pixel preset, while
re-enabling it keeps the preset available.

Related regression:63 Python tests passed in23.78s, including header inspection,
rewiring, mutable staging/range guards and the previous served capability UI
contract. The final focused rerun passes2 tests in3.46s with the shard assertions,
disabled-preset check and finalized invalid-response recovery. Its nested Node
suite passes6 cases with zero skips. Existing capability/recovery tests retain
their16-case Node acceptance. The only warning is anyio assertion rewriting.

Changed Python files compile; real API/training imports use repo Python with
CUDA triggers stubbed, and CUDA remains uninitialized. Static review covers
existing types, field/default resolution, request ownership, model/method
switches, failure/retry, single-field transport and preserved restored values.
TS/TSX parsing is checked separately. Owner build/type-check/browser acceptance
and physical CUDA/official-weight extended acceptance remain pending.
No servers were started or restarted. Main's checkout is unchanged.
