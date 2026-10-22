# Iris-3B completion audit, 2026-10-12

This audit reconciles the initial P0–P8 plan with the current implementation.
The [implementation table](../guides/IRIS_3B_DESIGN.md) and
[current option census](../guides/IRIS_3B_TRAINING_OPTION_CENSUS.md)
remain authoritative for individual capabilities and refusals.
CPU evidence accepts the stated fixtures, not every possible option composition.
The [2026-10-14 main integration re-audit](IRIS_3B_MAIN_INTEGRATION_REAUDIT_2026_10.md)
supersedes the earlier main-merge and test-contract status.

| Phase | Evidence / status |
|---|---|
| P0 | Initial plan committed separately as `ef9ef00e`, branch `codex/iris-3b`. |
| P1 | Pinned Iris code/weights and local Qwen encoder; source and conversion manifests, retained LICENSE/NOTICE. Current source is 11,950,112,680 bytes; ConvRot is 4,773,867,824 bytes in the requested `<PRIVATE_PATH>` directory. Hashes are recorded acquisition evidence, not freshly rehashed by this audit. |
| P2 | Native RGB loader/flow/text, cancellation and CPU reference contracts implemented; bounded official-weight [generation receipt](IRIS_3B_GPU_GENERATION_2026_10.md). |
| P3 | Generation API and four image panels wired; defaults/capabilities and frontend callbacks covered by branch ASGI and Node tests. Owner build/type-check/browser acceptance remains pending. |
| P4 | Shared Full/LoRA trainers, save/export and batch-boundary continuation; official-weight [Full](IRIS_3B_GPU_FULL_2026_10.md) and [ConvRot LoRA](IRIS_3B_GPU_LORA_2026_10.md) receipts. Advanced reference/Control/topology combinations have scoped CPU evidence. |
| P5 | All 387 central training-default fields evaluated. Feasible shared/native options implemented; foreign architecture fields distinguished from Iris options. Native RGB has no VAE; four component requests retain explicit refusal boundaries. |
| P6 | Original source retained; ConvRot export/load and frozen-base gradients implemented. Official generation receipt records error, time and allocated/reserved VRAM without claiming controlled speedup. Advanced physical CUDA swap/offload acceptance remains pending. |
| P7 | Main `7d24f293` is an ancestor of the Iris branch (checked with `git merge-base --is-ancestor`). [U-Net merge evidence](IRIS_3B_MAIN_UNET_MERGE_CPU_AUDIT_2026_10.md) and subsequent topology/continuation receipts cover CPU contracts. |
| P8 | Implementation table, option census and receipts published. Overall acceptance remains open for the finite external gates below. |

## Aggregate frontend contract verification

The durable test `backend/tests/iris_3b_control_capability_contract_test.py`
requests the branch's real ASGI `/api/v1/schema/arch-capabilities` and
`/api/v1/schema/training-defaults`, checks the Iris OpenAPI example against the
served capabilities, then runs all eleven `frontend/tests/iris-*.test.cjs` files
with those fresh fixtures. Result: **125 passed, zero failures, zero skips**.
The aggregate backend test passes. Changed backend code compiles, production
`api.routes` imports, and the verification leaves CUDA uninitialized.

The guidance test now accepts the same explicit TypeScript dependency path as
the other Iris tests, allowing the worktree to use the existing shared install.
The aggregate runner no longer depends on a stale hardcoded pass count.
These are AST/VM callback and API contract tests; they do not constitute a
frontend build, type-check, rendered browser session or live branch server test.

## Remaining acceptance gates

1. Owner runs frontend build/type-check and checks the Iris generation/training,
   inspection/recovery, cancellation and error paths in the branch UI.
2. With the owner's GPU run idle, bounded actual-weight checks of the advanced
   reference and U-Net/region/hybrid swap routes must establish device transfer,
   low-precision behavior and physical memory behavior. CPU tests cannot certify
   these properties. Existing basic GPU receipts remain valid within their scope.
3. Branch live REST/browser lifecycle acceptance needs an owner-started branch
   server. The main server must not be mistaken for the Iris branch.

At this audit the main server reports active training run 176; the RTX 6000 Ada
reports 98% utilization and 13,382 MiB used. No additional GPU probe or server
mutation was performed. Main remains `7d24f293` with its existing untracked
`cache/`; no tracked main changes were introduced. Owner UI/build evidence has
not been supplied. No unrestricted Cartesian option-combination acceptance is
required or claimed; explicit shipped refusals and scoped evidence stay visible.
