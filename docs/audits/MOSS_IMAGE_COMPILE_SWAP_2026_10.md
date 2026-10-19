# MOSS block compilation with eager residency

This removes the blanket `torch.compile` / Block Swap refusal. It preserves
resident v1 recipes and adds a streamed v2 recipe; it does not compile transfer
hooks, optimizer updates, host ownership or root topology orchestration.

| Surface | Contract / evidence |
|---|---|
| Host gradients | Compile the original native block forward through the conductor's functional-call proxy. Replace both its math callback and cleanup original together. Removing/re-registering hooks and cleanup preserve the selected pure math forward. Fallback resolves the current matching conductor after teardown/recreation, avoiding a stale owner callback. |
| Other swap modes | Native forward compilation stays inside eager acquire/recompute/release and optimizer fences. H2D-only adapters stay resident. Conventional ReLoRA merge/reset and grouped/fused updates stay outside compiled math. |
| Modes | Resolve the requested installed Inductor mode options, then explicitly set `triton.cudagraphs=false` and `freezing=false`. This applies to every streamed mode, including reduce-overhead/max-autotune; tuning flags otherwise survive. Reports store effective options and startup logs explain the override. Slots and merged/updated weights must remain live. |
| Recipes | Resident `moss-block-compile-v1` is unchanged. Streamed v2 binds eager residency, disabled graphs/freezing, requested mode, dynamic policy and forward/backward failure behavior. A missing/closed/foreign/count-mismatched conductor refuses before compilation. |
| Failure | Setup and forward failures restore only the affected math callback. Checkpoint early-stop is rethrown. Backward compiler errors propagate and slot cleanup remains possible; no backward retry is presented as success. |
| Training | Actual Full/ReLoRA/LoRA/Control runs check native/packed source ownership, Qwen, U-Net/partitions, EMA where allowed, pending continuation, PNG previews and saved generation. Additional grouped/fused hooks, FP8 and eager refiner modes have bounded CPU coverage. |
| API / UI | Public create/edit/YAML retains the existing mode/dynamic/default settings with swap. Existing defaults do not change. The UI describes streamed graph disabling; the grouped-optimizer capability advisory now follows the implementation. |

## Verification

**126 distinct CPU cases passed:** 123 main-regression cases, 2 disjoint
lifecycle/dynamic-shape cases and 1 physical Inductor case. Six targeted host
gradient/fallback cases were repeated after the callback fix. **62 Node
contracts passed**; 8 changed Python files compile explicitly and 6 production
modules import with CUDA uninitialized. OpenAPI/defaults match; frontend
type-check and isolated production build both exit 0. Case IDs and source/log
hashes are recorded in `data/moss_compile_swap_cpu_2026-10.json`.
CPU AOT graph tests compare resident outputs, all input/parameter gradients,
updates, identities and unprefixed state keys, with FP32/BF16 host coverage.
A separate dynamic-shape case changes image/text lengths through the host proxy;
a recreation regression checks that fallback retains the new host proxy.
Transfer substitutes move CPU tensors; they do not exercise CUDA asynchrony,
pinned copies, hardware slot lifetime or device memory usage.

The opt-in physical CPU Inductor check uses the existing MSVC x64 environment
only in a child process. It starts with global CUDA-graph and weight-freezing
flags enabled, checks that streamed per-call options disable both, then compares
streamed Full outputs/gradients/updates with eager residency. Generated-kernel
and graph counters are recorded separately from AOT. CUDA property queries are
refused and initialization stays false. This native FP32/static/default case
is not evidence for all Inductor modes, FP8/BF16 kernels or CUDA performance.

Node contracts, schema/default checks, type-check and isolated production build
are distinct from browser operation, which was not performed. Source review
covers schema-backed mode/dynamic restoration, presets/requests, null values,
error handling and the effective streamed policy explanation. No servers start.

## Remaining work

Physical CUDA transfer/compile/optimizer composition, performance, VRAM and
quality remain pending. Broader algorithm/dtype/optimizer/topology products,
physical Inductor beyond the tested domain, optimized ConvRot kernels and
compiler-version differences require their own acceptance. Existing restrictions
on grouped partitions/depth, refiner ownership, Sage backward and optimizer
residency remain in force. This milestone does not close the MOSS objective.
