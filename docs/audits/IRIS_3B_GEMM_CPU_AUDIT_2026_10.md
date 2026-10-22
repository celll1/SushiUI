# Iris generation quantized GEMM CPU audit — 2026-10-11

Branch: `codex/iris-3b`, based on `325a0c03`. Main was not modified. Read-only
`GET /api/v1/training/active` still reported run 176 running, so this acceptance
allocated no CUDA tensors and did not start or restart a server.

## Implemented contract

| Artifact | Explicit GEMM selection | Result reporting |
|---|---|---|
| Native float | No quantized operator to select | W8A8 no-effect warning; empty path |
| Plain INT8 | Shared INT8 switch | Actual resolved label, CPU fallback warning |
| FP8 E4M3 | Shared FP8 switch | Actual resolved label, CPU fallback warning |
| FP8 E5M2 | Dequantized operator | W8A8 fallback warning |
| INT8 ConvRot | Fixed Comfy-Kitchen operator | Both explicit modes explain the ignored switch |
| Packed-base adapter policy | Saved dequant function outranks switches | Path captured before flags are restored |

`QUANTIZED_LINEAR_ARCHS` drives the capability endpoint, common UI visibility
and operator reporter. Iris component inspection identifies `transformer`
without enabling the generic exporter; native checkpoint ownership remains in
`iris_3b.loader.save_model`.

## Verification

The new Iris cases exercise real tiny native/packed model generation across all
four packed formats and both modes, process flag/default semantics, packed-base
policy restoration, policy metadata lifetime and repeated-request reset. The
actual TypeScript capability helper and TSX selector consume the current
backend payload in three Node cases: rendering, all selected values/Default
restoration, and unsupported/other-model behavior. This is CPU contract and
static UI acceptance, not a browser or owner build/type-check result.

Changed backend files compile and import with CUDA initialization stubbed.
The combined suite before the final policy-lifetime/UI additions returned
143 passed, one skipped, 177 subtests passed and 11 failures. An exact HEAD
archive in a separate temporary directory reproduced every one of those 11
failures (14 failures, 63 passed, 109 subtests passed). The difference fixes
Iris downstream route classification and two stale OpenAPI example checks.
The remaining failures are Ming loader/layout/predicate/runtime-hook coverage
and SenseNova exporter predicate scan, including the stale shared loader set.
They were not converted into passing skips or architecture capability changes.

Final acceptance after the policy-lifetime and actual-selector cases: **212
passed, one skipped, 11 explicitly deselected baseline cases, 167 subtests
passed**, 34.85 seconds. The selector acceptance includes three passing Node
cases. CUDA W8A8 performance/numerics, official
weights under the new selectors, live worktree API/browser operation and owner
frontend build/type-check remain pending. Existing actual-weight ConvRot GPU
generation receipts establish the earlier basic path only.
