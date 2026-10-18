# MOSS Schedule-Free training mode and preview acceptance — 2026-10

The native shared optimizer starts with `train_mode=False`. MOSS now calls its
training-mode initializer before the first update, after final optimizer setup.
The initializer accepts fresh state only; it cannot reinterpret an existing
x/evaluation sequence as training y.

| Surface | Implemented and verified | Remaining |
|---|---|---|
| Training start | Actual AdamW RingBuffer Schedule-Free CPU updates through MOSS Full/LoRA/Control. | Real CUDA 8-bit updates and host-state transfer. |
| Preview weights | MOSS handler converts y to evaluation x, then calls the real native sampler. Independent FP64 equations verify x. Full/LoRA/Control produce 32px PNGs with the tiny local fixture. | Official-weight image quality, CUDA and streamed preview matrix. |
| Rollback | Existing disk-backed parameter stash restores original bytes, not an inverse interpolation. Pending gradient objects/values, optimizer state and torch RNG survive unchanged; nested previews convert once. Partial eval and sampler failures restore y. Disk-capture failure occurs before any mutation. | Large-model disk throughput and CUDA failure-path acceptance. |
| Continuation | Native and parent-hybrid Full/LoRA/Control, live Qwen, MNT4/GAS3 pending checkpoints retain bit-identical owned weights, pending gradients, optimizer state and Schedule-Free counters. | Quantized CUDA state and broader dtype/residency matrix. |
| Runtime recipe | Versioned `moss-sf-group-average-train-y-preview-x-v2` binds effective beta1/beta2, exponents, RAdam, warmup and rounding. Missing legacy active policy and changed settings refuse; inactive recipes remain absent. | Cross-mode migration is not provided. |
| Checkpoint export | Primary checkpoints retain training y, preserving exact optimizer continuation. | Standalone inference/evaluation-x export still needs a paired export/resume design. |
| EMA / ReLoRA | Refuse before loading weights because those trajectories need a separate composition contract. | A verified composition algorithm. |

The CPU factory substitutes `use_8bit=False` and a stub extension loader while
using the real `AdamW8bit_RingBuffer` class and real MOSS trainer/adapter/dataset
paths. This proves the floating CPU path, not the 8-bit CUDA kernels. The native
and parent-hybrid end-to-end continuation tests also compare all named owned
parameters and pending gradients exactly, beyond the older helper's tolerance
checks. Root `k`, `step_count`, `weight_sum`, `lr_max` and `train_mode` agree.

The shared optimizer updates global `weight_sum`/`lr_max` inside its parameter-
group loop, coupling components with different learning rates. MOSS now wraps
updates with independently serialized averaging state for each group. Shared
step counters advance once, the group list is restored even on failure, and a
closure runs once. FP32/FP64 trajectories match independent FP64 equations for
ordinary Schedule-Free and RAdam, reversed group order, distinct component
learning rates, a zero-LR start, warmup and subsequent LR decay. This correction
is MOSS-owned; other architectures retain their existing shared implementation.

Before optimizer restoration, the optional architecture payload hook validates
named ownership, class, train-y mode, counters, group averaging state and group
algorithm/dtype flags. Missing/invalid/negative/nonfinite state, counter mismatch
and changed owners or hyperparameters refuse instead of silently restarting an
average. The CPU continuation matrix exercises this hook on actual checkpoints.

The preview rollback temporarily stores optimizer-owned parameters on disk and
requires free temporary space for those tensors plus the shared stash reserve.
It does not allocate a persistent FP32 model master. No backend/frontend server
or GPU was started, queried or restarted.

## Verification

- CPU: **198 passed**, **11 subtests passed** (not added to the distinct total).
  The new Schedule-Free suite has 71 cases. Other suites cover the advanced
  optimizer contract, inactive runtime compatibility and shared optimizer wiring.
- Node: **28 passed** for optimizer selection and existing gradient form contracts.
- Explicit `-m py_compile`: 7 changed Python files; real imports: 5 production
  modules plus API routes. API/OpenAPI defaults still agree with SSOT for the
  seven advanced controls. The full training-default dictionary is unchanged.
- Frontend: isolated type-check and production build both exit 0. There are no
  frontend source changes in this milestone. Browser interaction was not run.
- CUDA remains uninitialized. Model weights and image quality were not validated
  on GPU.

The initial integration run found that the public `lr_warmup_steps` name differs
from the trainer's internal `optimizer_warmup_steps`. The recipe now maps those
names explicitly using the public SSOT value. That failed exploratory run is
excluded from accepted totals. The first group-equation run also used the
constructor input list rather than the optimizer-owned list for its identity
assertion; this fixture was corrected before the numerical matrix passed. A
later exploratory test passed EMA as a nonexistent
constructor argument; the final test uses its actual config channel and checks
all four methods refuse before model loading. Final source/log/build hashes and CPU PNG
receipts are saved in `data/moss_schedule_free_cpu_2026-10.json`.

All seven advanced optimizer census entries remain `shared_unexhausted`; this
milestone does not convert CPU evidence into CUDA/export acceptance.
