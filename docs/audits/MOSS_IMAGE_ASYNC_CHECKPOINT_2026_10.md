# MOSS bounded asynchronous checkpoint-input storage

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `011108e5`.

The existing `async_cpu_offload_checkpointing` flag now uses the shared event-ordered D2H/H2D engine for MOSS joint-block and differentiable partition-checkpoint inputs. Its pinned arena is bounded by the existing `activation_offload_pinned_budget_mb`; no API fields or defaults were added. CPU-only execution bypasses CUDA queries and pinned allocation. The original blocking-save milestone is preserved in [the historical audit](MOSS_IMAGE_CHECKPOINT_OFFLOAD_2026_10.md).

## Implementation table

| Surface | Implemented behavior | Verified scope / remaining gate |
|---|---|---|
| Blocking checkpoint storage | `cpu_offload_checkpointing` retains standard non-reentrant `save_on_cpu` and the v1 recipe | Existing CPU numerical, RNG, boundary and continuation regressions pass |
| Async checkpoint storage | Async flag takes precedence; selected inputs use event-ordered bounded D2H/H2D with synchronous pageable overflow | Host-backed transport protocol and numerical simulations pass; physical CUDA copies and overlap remain unverified |
| Arena ownership | Borrow active async activation-dispatch pool, otherwise own a pool per complete forward/backward attempt | Owned/borrowed lifetimes, generation-expiry refusal and cleanup before OOM retries verified; physical pinned allocation remains unverified |
| Pinned budget | Existing SSOT field, integer 64–16384 MB, shared rather than duplicated | Four budgets and dispatcher modes pass header/schema checks; pool mismatch refuses without takeover |
| Accounting | Checkpoint logical bytes use private counters; shared staging telemetry remains pool-owned | Borrowed checkpoint bytes do not inflate dispatcher's additional activation savings |
| Input layouts | Leaf, integer and Boolean inputs included; dense permutations retain layout; gapped checkpoint inputs restore contiguous for recomputation | Independent gradients and explicit dtype/layout protocol cases pass; ordinary activation eligibility remains unchanged |
| Training methods | Full, LoRA families, conditional FP32 ReLoRA and native Control | Actual packed U-Net/global-summary/live-Qwen updates, pending-state continuation and generation restoration pass on CPU |
| U-Net / local refiner / partition | Existing selected checkpoint calls retained, including native/gated/parent-hybrid and whole/tiled execution | 36 independent FP32/BF16 gradient cases and all three Full refiner modes pass |
| Compilation / REPA | Blocks compile in place; orchestration and projector remain eager | Actual AOT pending continuation, REPA updates and two physical CPU Inductor cases pass |
| Recovery / cleanup | Attempt lease drains before OOM recovery; final drain always removes fused hooks | Actual MOSS microbatch retry and forward/backward/drain failure tests pass |
| Exact continuation | Async v2 binds mode, semantics and budget | Legacy pinned-restore v1 and changed-budget pending states refuse before updates in all four methods; disabled and sync-v1 recipes retain compatibility |
| API / UI | OpenAPI semantics/example updated; existing field exposed next to MOSS checkbox, defaults read from schema | 57 Node contracts and static UI review pass; owner semantic build/type-check remains pending |

Async v2 does not alter parameter names, state keys, model topology, native checkpoint selection, RNG policy or ownership rules. Caption/Qwen/refiner checkpoint policies remain unchanged. Earlier active pinned-v1 checkpoints require an explicit fresh run or weight-only warm start rather than exact continuation. Changing the budget also changes the active runtime recipe.

The pool stays alive through the actual forward/backward attempt, not merely checkpoint construction. Borrowed hooks cannot begin/end that pool, and a generation token rejects delayed backward after arena reuse. OOM recovery and each microchunk receive separate attempt scopes. Default non-MOSS handlers use a no-op context. Training exit clears pool aliases even if drain fails, and fused optimizer hooks are removed in a `finally` block.

## CPU evidence

**333 Python cases passed**, plus **57 Node contracts**, with CUDA initialization stubbed/refused and asserted untouched:

- **124 shared/protocol/contract cases**, including 513 subtests: 18 async protocol cases, 17 MOSS lifecycle/continuation cases, fused partial-step refusal, activation-dispatch configuration/bucket keys and all 18 architecture selection/capability rows. Real shared-engine Python pack/unpack is exercised using a host uint8 arena and mocked CUDA streams/events; it verifies producer → D2H → H2D → compute ordering, version checks, capacity fallback and drain. This is not a hardware DMA test.
- **57 async integration cases:** 36 independent eager-vs-async gradient oracles; 8 all-method packed U-Net/global-summary/live-Qwen continuations; 4 hybrid generation/export cases; 4 real AOT pending continuations; 4 actual REPA projector updates; 1 actual OOM microbatch retry. Gradient tolerances are FP32 atol 3e-6/rtol 2e-4 and BF16 .002/.03. Continuation compares model/Qwen/Control and optimizer state at atol/rtol 1e-6.
- **150 existing checkpoint regressions:** 57 numerical/policy, 3 configuration-default, 50 boundary and 40 integration/API cases. These retain actual CPU storage/CPU bypass behavior without simulating CUDA input eligibility.
- **2 physical CPU Inductor cases:** native-floating and frozen-ConvRot LoRA, compiler errors unsuppressed, independent eager output/all-gradient comparisons inside simulated transfer scopes. Each case reports 120 generated kernels and 12 unique graphs. These are per-case counts. Host MSVC setup occurs in a child process; no GPU kernel executes.

The OOM oracle compares identical eager-retry and async-retry executions: sampled live-Qwen q-projection gradients are bit-exact, and all final weights/optimizer slots agree within 1e-6. Whole-batch versus eager microchunk execution already differs slightly without async storage: this run measured q-projection gradient max difference 5.075708031654358e-08 (gradient max 0.017719822004437447), and AdamW weight max difference 3.6247074604034424e-06. That independent arithmetic effect is not presented as exact whole-vs-split weight parity.

The shared cohort exposed stale tests: the original HEAD recovery fixture also failed because it lacked current trainer attributes; old AST/string expectations omitted the shared microbatch guard and YuE2's native AR exception, and the adapter test omitted five registry additions. Fixtures/oracles now check current semantics, both fused refusal modes, explicit Chimera refusal and all selection rows. Production fused guards and OOM recovery math were not changed. Exploratory failed runs are excluded from accepted counts.

Final explicit `-m py_compile` and real imports pass for changed Python. OpenAPI parses; **62 SSOT/API/spec defaults** agree, and **128 official packed-SFT method/budget/compile/dispatcher combinations** pass schema/header preflight without loading official weights. SSOT default values are unchanged. The census is **406 defaults / 446 rows**, with **86 shared-unexhausted** and **8 pending/refused** rows. The budget row now has conditional checkpoint-budget acceptance.

Frontend static review covers existing request/preset types and restoration, schema defaults before/after loading, integer-budget editing/clearing, enabled-flag clearing after global checkpoint disable, existing cancellation/error paths and TSX syntax. No frontend semantic build or type-check was run, per repository policy.

No GPU was used. Real CUDA transfer/pinning/stream lifetime, physical arena use, hardware Block Swap interactions, peak VRAM, throughput, official-weight output quality and remaining option cross-products remain unaccepted. CPU simulated transport and physical CPU compilation are separate claims. Main was reviewed at `d575c48d`; latest shared rewiring remains `d7f753be`. Current main working changes concern Anima probes/docs, with no new shared rewiring diff.

Machine receipt with source/log SHA256 and accepted-suite counts: moss_async_checkpoint_cpu_2026-10.json（非公開証跡）. The broader implementation census remains [the option table](../reference/validation/moss_training_options_2026-10.md).
