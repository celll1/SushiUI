# Iris native runtime quantization CPU audit — 2026-10-11

Branch: `codex/iris-3b`, based on `b6ea2ea2`. Main was read-only and remained
`7d24f293`. `GET /api/v1/training/active` confirmed owner run 176 remained
running; no CUDA tensors or server lifecycle operations were used.

## Implementation table

| Surface | Implementation | Verification |
|---|---|---|
| Runtime INT8 | Eligible native Linears packed as INT8 with row FP32 scales | Real tiny-model image operations, aliases and export/restore |
| Runtime FP8 E4M3 | Native E4M3 row-scaled converter | Same generation and artifact checks |
| Runtime FP8 E5M2 | Native E5M2 with precision-preserving FP32 scale recovery | Same generation and artifact checks |
| Prepared INT8/ConvRot/FP8 | Storage/function preserved, superseded-request warning | All four packed formats generate without re-quantization |
| Repeated/default requests | Same format reused; None retains packing and warns | Identical seeded repeated outputs and unchanged state |
| Format change | Original model reload required | Rejected before any additional mutation |
| Publication/cancellation | Staged replacements; source/alias/forward rollback | Callback, replacement, timestep publication, nonfinite weight/bias/norm faults; original parameter IDs and RNG retained |
| Progress | Native phase channel, throttled display, cancellation at every stage | Display failure remains nonfatal; cancellation without a display callback retains source |
| Residual/hybrid U-net | Existing topology retained across packing and reload | Both topologies, all three formats, real CPU generation and state reload |
| API/UI | Existing request field, served supported values and runtime-int8 list; all four image panels | Real TypeScript helper/TSX notice/options/value restoration and syntax parsing; owner build/type-check pending |
| GEMM diagnostics | Execution selection remains independent; native/adapter pins named accurately | Resolved path/policy tests and shared warning regression |

The native converter differs deliberately from the generic mixed INT8/E4M3
converter. Iris INT8 stores each eligible Linear in INT8; it does not silently
substitute E4M3. This table covers runtime weight packing, not a fused training
kernel or text-encoder conversion. Integer/FP8 buffers are published alongside
original CPU weights, so peak host memory exceeds the source model alone;
official-weight peak RSS has not been measured under this new runtime path.

## Evidence and limits

The first broad pass found seven warning-spy argument mismatches and two stale
OpenAPI list examples, fixed before acceptance. Numerical image-operation,
cancel/rollback and residual/hybrid cases already passed in that run.

After those corrections: **290 passed, 10 known baseline cases deselected,
108 subtests passed**, 72.10 seconds. This includes the actual frontend Node
contract with five passing cases. The baseline exclusions are the Ming
loader/layout/predicate/runtime-hook coverage and SenseNova exporter predicate
scan already documented by the preceding GEMM audit; no new failing Iris case
was hidden by a skip.

After additional nonfinite bias/norm, RNG/parameter-identity, display failure,
display-independent cancellation and active-wrapper cases: **264 passed**,
71.01 seconds, across Iris generation, packed artifacts, adapter/full training,
Control artifact, teacher initialization, global-summary and full-export suites.
Changed backend files compile and import with CUDA initialization stubbed;
CUDA stayed uninitialized after both runs.

Final focused verification: **102 passed, 65 subtests passed**, 12.43 seconds.
All three runtime formats passed the shared outpaint canvas and exact preserved
pixel checks. Native policy warnings also passed. The initial outpaint fixture
used an incorrect manager class name; correcting it required no production change.
Owner browser/build/type-check, live worktree
API operation, official-weight runtime conversion peak memory and CUDA/image
quality remain pending. Earlier actual-weight native/ConvRot GPU receipts do
not prove acceptance of these new runtime selectors.
