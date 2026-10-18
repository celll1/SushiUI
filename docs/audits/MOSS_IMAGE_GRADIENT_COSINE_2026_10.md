# MOSS incoming-gradient timestep cosine

Date: 2026-10-19. Branch: `codex/moss-image`.

## Implementation table

| Surface | Implemented behavior | CPU evidence / boundary |
|---|---|---|
| `grad_timestep_cosine_probe` | MOSS incoming-gradient hooks support conventional and fused/grouped backward | All-method native and packed parent-hybrid MNT4/GAS3 pending continuation; observer-disabled baseline versus enabled resume preserves training |
| `grad_timestep_cosine_sketch_dim` | Positive integer from SSOT; bilinear k-by-k sketches | Strict preload guards, existing sketch accuracy/RNG tests and independent two-sided energy oracle; cost grows with width |
| Fresh contributions | Hooks see each pass's new gradient before leaf accumulation | Identity-projection exact oracle starts with nonzero old `.grad`, uses four passes and changing scales, and verifies the final accumulated gradients unchanged |
| GradScaler | Capture one scale per pass; normalize the small sketch after projection | Fake changing scales 16/64/32/128 match independently accumulated unscaled gradients; real CUDA AMP is unaccepted |
| Components | Every optimizer-owned 2D leaf; Qwen uses `te1`, other leaves use `unet` | Actual grouped Full/Control and Control Outpaint + REPA projector; nonmatrix norms/biases/convolution leaves are skipped |
| Median | Follow the current sampler; dynamic median methods remain live, static-law tables cache by object identity | Beta deterministic empirical median, sampler-law replacement and shared morph regressions; Beta fallback is approximate |
| Lifecycle | Remove hooks and release projection/sketch tensors on success/failure and partial installation | Four actual forward-failure cases, double close, partial hook-install failure, native/packed/grouped/compiled continuation; invalid scale drops a diagnostic window |
| Compilation | Hooks run on the leaf's incoming gradient outside compiled block math | Actual CPU AOT LoRA and Control, completed graph execution and pending continuation; other compile/backend combinations remain unaccepted |
| Public API / YAML / worker | Existing request fields reach all four real worker branches | Actual temporary-SQLite API create/edit/YAML tests, MNT2, width4 and emitted window metrics |
| Extra metrics / UI | Existing `grad_cos_t_*` contract, Qwen-compatible TE1 label, schema-owned checkbox/width and MOSS eligibility hint | 76 existing Node contracts and changed TSX syntax; owner semantic build/typecheck/browser pending |

Configured batch size1 and MNT>1 are required. A mixed-item backward has no
single timestep bucket; supporting per-item Jacobians would be a different
mechanism. Ineligible windows log a disabled notice. Single-bucket, invalid-scale
or unusable windows emit no cosine; zero-norm components are omitted. Runtime
observer failures cost diagnostics rather than changing gradients or aborting
training. Invalid request/config option types are rejected before loading.

The observer uses incoming gradients rather than `param.grad`, so existing GAS
or earlier MNT contributions do not contaminate the current pass. Multiple
contributions to a leaf add in sketch space. It does not modify a gradient or
optimizer, add a loss, persist a model tensor, or change generation/checkpoint
formats. Diagnostics may be enabled on resume without requiring an identical
observer configuration. Noise/time, model weights and optimizer continuation
are covered by existing exact-noise and 1e-6 weight/moment oracles.

## Shared numerical and RNG corrections

The existing fused observer entry point now delegates to the same explicit
incoming-gradient sketch operation. Other architectures retain their fused-only
arming policy. Their diagnostic values can change because the shared sketch
now uses independent seed domains for left and right projections: formerly a
square matrix reused one projection for both sides, contradicting the
independent-projection inner-product argument.

The accepted Monte Carlo witness uses 700 seeds on a square identity gradient
and checks the expected sketch energy against its true Frobenius energy. The
fresh-gradient/scaler oracle separately uses identity projections, making its
cosines exact rather than relying on a noisy random sketch. Existing similarity,
orthogonality, conflict, dimension and private-projection RNG tests also pass.
Historical and corrected diagnostic series are not numerically identical.
These are approximate gradient diagnostics, not evidence of learned quality or
a reason by themselves to alter training objectives.

A Beta or other law without an inverse CDF uses the existing deterministic
1025-point empirical quantile table (262,144 CPU samples). Its fallback now seeds
only `torch.random.default_generator`, restoring CPU RNG state afterward,
rather than calling `torch.manual_seed`, which also seeds CUDA generators.
The fallback's CPU draws are unchanged and CUDA seeding is prohibited by the
new CPU spy test. This proves preservation at the call boundary, not concurrent
CPU-thread RNG isolation. Projection matrices use separate private CPU generators.

## Verification and remaining limits

The focused suite passed 61 cases: 40 MOSS cases and 21 shared probe cases.
Broader regression passed 166, with no overlap or skips: 227 distinct CPU cases.
Both process handles returned exit code0. Regression covers timestep morphing,
MOSS parameter tracking, MNT sampling and optimizer grouping boundaries. The
CPU receipt（非公開証跡） records module counts,
accepted logs and final source hashes. A grouped-test fixture initially did not
forward the diagnostic flags; its test setup was corrected without relaxing
production eligibility or numerical checks.

Nine changed/new Python files pass explicit `-m py_compile` and real imports,
including the shared probe/sampler, MOSS helper, registry and test module. Static
checks confirm API/OpenAPI/SSOT defaults, the TE1 label and CUDA uninitialized.
Seventy-six Node MOSS/edit/preset/configuration contracts and both changed TSX
syntax checks pass. Static UI review covers optional API fields, schema loading,
controlled input state, edit/preset/request transport, existing extra-metric
aliases, submission/error/cancellation and the MOSS-specific eligibility text.
No server was started or restarted.

Tiny fixtures use CPU FP32; grouped transfer slots and teacher inputs are CPU
fixtures. Real GPU AMP, physical swap/pinned transfer, CUDA or Inductor performance,
other objectives/codecs/precisions, full diagnostic DB/browser delivery and learned
quality remain unaccepted. Extra metrics keep the shared deferred publication
path; this change does not promise a separately flushed row for a final window.
Owner build/typecheck and browser acceptance remain pending.

The census remains 406 top-level defaults / 446 rows, with two conditional
gradient-cosine rows, 39 shared rows whose complete cross-products are unexhausted
and eight pending/refused controls. Main remains `b6d643fe`. The complete MOSS
integration goal remains active.
