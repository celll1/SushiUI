# Iris generation Block Swap CPU acceptance (2026-10-11)

Scope: `codex/iris-3b`, main inspected at `7d24f293`. Owner active training
API reports run 176 running; no CUDA allocation, server restart, frontend build
or type-check was performed. Existing original/ConvRot GPU receipts do not
accept this new transport path.

## Implementation and boundaries

The request-owned ModelPlacement validates raw settings, stages the shared
FrozenModuleOffloadConductor over ordered main/pixel blocks, suspends it for
scheduled GPU encoder phases, and releases it before adapter teardown. Shared
cores/rewiring auxiliaries remain resident. Physical CUDA transport, pinned host
allocations, scheduled GPU text-adapter phases, adapters/Control combinations,
peak VRAM/RAM and speed/quality measurements are open acceptance gates.
Generation frozen masters are immutable/H2D-only for either value of the
training-oriented H2D flag. Control's own branch stays resident.

Loaded model metadata supplies max execution units minus one (official 27).
All four panels clamp persisted amounts, hide zero-unit controls and read the
same metadata; OpenAPI and frontend ModelInfo include the optional field.
Owner build/type-check/browser confirmation remains pending.

## Evidence

`backend/tests/iris_3b_generation_memory_test.py` exercises real bundle packing,
shared conductor hooks and FrozenSequentialTransferEngine with only CUDA device
allocation/unmanaged staging boundaries redirected to CPU. It does not prove
physical CUDA transfers. Coverage includes:

- strict preflight, CPU refusal and zero/disabled no-op;
- rings 1/2/3 and both H2D flag values, repeated public generation;
- native/residual/hybrid outputs and exact raw tensor bytes for floating,
  INT8, ConvRot, E4M3 (internal conversion name `fp8`) and E5M2;
- suspend/rebuild, post-registration failure, block-forward failure,
  public cancellation, removed hooks and subsequent request parity.

Final regression: **156 passed**, 26.92 seconds. Modules: generation memory,
generation, quantized GEMM, FBCache, Spectrum and rewiring. Changed backend
files compile and import through the real routes/pipeline stack with CUDA
initialization stubs; CUDA remained uninitialized. OpenAPI parsed.

The embedded actual Node contract passed **8 cases**, including served block
swap capability, actual clamp helper and TSX parsing of all four panels.
Static review covers loaded metadata, persisted settings, generation requests,
cancellation/errors and zero-unit visibility. Outpaint previously had an
unguarded swap group; it now uses capability visibility like the other panels.

Initial run: 114 passed, one frontend-contract failure; Windows cp932 decoding
hid the failing assertion. Explicit UTF-8 subprocess decoding exposed the
Outpaint visibility omission, which was fixed. Next run: 153 passed and three
fixture failures naming E4M3 with its UI spelling instead of conversion's `fp8`;
correcting the fixture yielded the final 156 passed. No production check was
relaxed. One final warning is existing pytest anyio import rewriting.

The 385-option training census passes `--check`. Only reference candidates for
use_pinned_memory, block_swap_h2d_only and block_swap_ring_size changed;
defaults, evaluation text and category counts are unchanged. Generation
consumption is not additional mutable-training acceptance evidence.
