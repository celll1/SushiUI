# MOSS optimizer options and numerical CPU acceptance

Date: 2026-10-19. Branch: `codex/moss-image`.

## Implementation table

| Surface | Implemented behavior | Verification / boundary |
|---|---|---|
| `optimizer_beta1`, `optimizer_beta2` | Effective constructor values validated as finite numbers in [0,1) before component loading | Defaults and .65/.85 actual AdamW equations across Full/LoRA/ReLoRA/Control; invalid values and constructor/config disagreements use the actual constructor value |
| `optimizer_epsilon` | Finite nonnegative; explicit null inherits SSOT | Default and .03 actual AdamW denominator/moments; zero accepted as by PyTorch, without promising numerical safety for every zero-gradient configuration |
| `optimizer_weight_decay` | Finite nonnegative; explicit null inherits SSOT | Default and .17 decoupled weight decay, all component groups |
| `max_grad_norm` | Existing shared global clip across every optimizer group on conventional backward paths | Bound 0, .0001 and 1; independent global norm/scale oracle before actual updates; bound 0 disables this clip |
| Effective defaults | `_resolved_optimizer_hyperparameters` and four API field defaults read `TRAINING_DEFAULTS`; OpenAPI publishes matching values | The effective numerical defaults are unchanged; omitted API values now publish SSOT numbers rather than null. Explicit null is still valid and inherits the same defaults |
| Optimizer creation failure | MOSS raises a descriptive error preserving the original exception | Actual all-method factory ValueError/ImportError cases abort; no implicit replacement by default AdamW. Other architecture fallback policy is unchanged |
| Pending continuation | Existing exact runtime/optimizer restoration | Actual MNT4/GAS3 step4 checkpoint with pending gradients; all-method default/custom hyperparameters and three clipping bounds; noise/time exact, weights and optimizer states within 1e-6 |
| Public transport | Existing API fields, config/YAML and actual worker branches | Four methods reach two CPU optimizer updates with custom hyperparameters; actual resolver values are inspected |
| UI | Optimizer initialization guidance and method-specific MOSS Block Swap notes | Corrected legacy claims that Block Swap excludes LoRA and accepts any grouped optimizer; syntax/contract and static API/restore/error/cancel review, owner build/typecheck pending |

The focused suite has 64 CPU cases: 23 value/default guards, 24 independent
numerical-and-continuation cases, eight creation-failure cases, four effective
constructor/pre-load cases, four public worker cases and one API schema-default
case. Each numerical case performs five baseline and four restored optimizer
updates. FP64 reference equations compare all gradient-bearing AdamW parameters
and both moments, using the previous moments and current group LR. A separate
pre-update oracle computes one global norm across all participating groups and
checks the clipped gradients. These are behavioral checks, not comparisons to
another invocation of the same optimizer.

The run uses FP32 tiny components, live Qwen, independent MNT noise and the
production shared trainer. It does not establish 8-bit or GPU optimizer-kernel
quality, physical host-pinned residency, stochastic rounding, throughput or
all precision/topology/objective combinations.

## Optimizer-specific applicability

| Options / algorithm | Assessment |
|---|---|
| Adam family beta/epsilon/decay | Existing factory consumes all four; resident PyTorch AdamW has the numerical acceptance above. 8-bit/paged kernels retain their separate acceptance requirements |
| Lion beta/decay | Existing factory uses `lion_betas`; Lion has no epsilon. No new Lion CPU kernel claim |
| Shared Adafactor | Existing factory fixes beta1=None, decay rate, epsilon pair and internal clip threshold; user beta/epsilon fields do not change that policy. Weight decay is forwarded. MOSS retains the shared algorithm |
| `optimizer_cautious`, `optimizer_schedule_free`, `optimizer_schedule_free_r`, `optimizer_schedule_free_weight_lr_power`, `optimizer_use_radam` | Shared ring-buffer-only kwargs remain wired; other optimizers report unsupported requested values. Lion Schedule-Free remains refused for the known position/momentum-sequence defect. No MOSS-specific mathematical obstacle, but CUDA kernels are outside this CPU acceptance |
| `optimizer_stochastic_rounding` | Shared supported per-parameter seams only; conventional PyTorch AdamW has no such seam. FP32 oracle runs do not validate BF16 rounding |
| `optimizer_state_host_resident` | Shared ring-buffer allocator/host-residency contract; an option or a factory spy is not proof of actual pinned host moments and DMA |
| `fused_grad_clip_*`, `per_parameter_grad_probe`, `grad_spike_log_factor` | Existing adaptive per-parameter fused clip/probe machinery; this is distinct from conventional `max_grad_norm`. MOSS group/swap and shared fused regressions are recorded separately |

No unsupported algorithm or kernel is replaced with a nominally successful
AdamW run for MOSS. Failures leave the selected request visible so the owner can
correct its dependency/configuration and retry.

## Verification and limits

See the CPU receipt（非公開証跡） for accepted
logs, module counts, source hashes and the final regression result. Python
`-m py_compile` and real imports include the changed routes, BaseTrainer,
MOSS helpers and test module. The static check also constructs a real Pydantic
request with explicit null hyperparameters and confirms null preservation,
OpenAPI nullability and SSOT defaults with CUDA uninitialized.

Static UI review covers the existing optional numerical API types, schema-fed
state, restored edits, optimizer selection, submissions, backend initialization
errors and cancellation. No new operation/request field was introduced. TSX
syntax and existing Node contract tests do not replace owner semantic
build/typecheck/browser acceptance. No server was started or restarted.

The full option census remains 406 top-level defaults / 446 rows, with five
conditional optimizer-numerical rows, 43 shared rows whose full cross-products
remain unexhausted, and eight pending/refused controls. The complete MOSS goal
remains active; official-weight GPU acceptance and remaining options are not
claimed complete.

## Final CPU acceptance

The focused suite passed 64 cases and regression passed 201, with no skips:
265 distinct CPU cases. Both process handles returned exit code 0. Regression
covers MOSS grouped optimizer hooks, native/packed/equipped and Adafactor
continuation, component LR policies, shared fused clipping, group restore/MNT
semantics and all-method MNT sampling. These scope-specific results do not
establish CUDA optimizer kernels or real block-transfer performance.

Six changed/new Python files pass explicit `-m py_compile` and real imports.
The final static check confirms exact API/OpenAPI/SSOT numerical defaults,
explicit-null preservation and CUDA uninitialized. The epsilon OpenAPI literal
was normalized after the functional runs to `1.0e-8` so YAML parsers also read
it as a number; final static validation compares values without coercion.
Ten Node contract cases and TSX syntax pass. Owner semantic build/typecheck,
browser acceptance and GPU acceptance remain pending. Main remains `b6d643fe`.
