# Anima DiT training fusion — 2026-11-04

DiT forward/backward fusion is implemented for Anima Full FT.
The rounded `fused_norm` mode reduced warmed, matched forward/backward time
by about 5%. Allocated peak savings were 1.1–1.4 GiB with shared full-image
inputs and about 0.08 GiB with the current cropped partition plan. The earlier
15–25% estimate was not achieved. Production continuation is healthy after
the specialization repair, but its initial mixed-bucket results do not establish
an overall speed or memory improvement; the measurements below distinguish
the controlled A/B from the concurrent partition-policy change.

## Execution contract

- New Anima Full FT runs default to `anima_fuse_pointwise=true` with
  `anima_fusion_mode=fused_norm`, following owner acceptance of the measured
  speed/memory and rounding tradeoff. `ANIMA_FULL_FUSION_DEFAULTS` in
  `param_defaults.py` owns the scoped defaults, served by the training schema.
  Explicit false/mode settings win; restored YAML retains its saved settings
  and uses the common false/native fallback for missing fields. Other
  architectures and training methods keep their common defaults.
- Enabling fusion covers DiT modulation and gated residuals plus the existing
  CNN helpers. `anima_fusion_mode=native_norm` retains native LayerNorm and broadcast
  gradient sums, compiling pure elementwise forward/backward functions.
  A cast shared by multiple linears is deliberately excluded: sharing it
  moves branch-gradient accumulation from FP32 to BF16.
- `fused_norm` uses AOTAutograd for LayerNorm/modulation/casts and gated
  residuals, including backward reductions. BF16 Q/K/V cast sharing and
  normalization/reduction rounding differences are accepted explicitly.
- Only ordinary, unmodified Linear consumers permit cast movement.
  Hooks, overridden forwards, affine/custom normalization and packed MLP
  pooling retain their required native boundaries.
- Compiled functions own no weights. CUDA graphs and freezing are disabled;
  intermediate precision casts are emulated. Whole-model compilation must
  stay off. Only first-order training backward is supported.
- AOT backward is configured outside autocast, with buffer donation off
  across the complete logical forward/backward scope. Retained conditioning
  graphs and gradient accumulation are supported.
- Checkpoint callbacks capture the fusion ContextVars for autograd worker
  replay. Without this, CUDA checkpoint recomputation selected eager math
  and failed saved-tensor metadata validation. Standard, blocking CPU and
  asynchronous CPU checkpoint paths use the same callback wrapper.
- Each compiled helper has an isolated Dynamo code object, so native and
  AOT variants do not share a specialization budget. No global cache limit
  is increased. A compiler failure before first successful DiT helper use
  permits sticky eager fallback. Later specialization errors, backward
  failures, CUDA errors and OOM propagate; changing a saved-tensor contract
  midway through checkpoint replay is unsafe.
- Execution mode separates activation-admission calibration scopes for
  full-frame and partition training. Disabled fusion keeps the old scope.
  Checkpoint counts, batch size, optimizer identities and offload settings
  are not changed by the option.

Defaults are centralized in `backend/api/param_defaults.py`; OpenAPI,
Pydantic admission, generated YAML, edit restoration, presets and the training
form carry the enum. Existing metric plumbing exposes total/DiT forward
calls, DiT backward calls and disabled-helper counts alongside loss metrics.

## Bounded numerical and composition evidence

All probes used synthetic inputs; no dataset images or prompts were inspected.
Raw measurement receipts, exact checkpoint paths and compiler caches remain
in ignored local evidence.

Real CUDA region probes covered FP32/BF16 inputs, BF16 autocast, D2048,
small grids and batch 4 at 8,892 tokens, including two backward calls on a
retained graph. Native-normalization region outputs and all input gradients
were exact in these cases. In the rounded FP32 large-grid normalization case,
output relative L2 difference was 1.16e-5; the two accumulated backward calls
had input-gradient relative L2 difference 5.90e-8. Individual BF16 output
differences can be one representable step or larger near rounding boundaries.

A separate 28-block model used 6 fine / 16 coarse / 6 fine blocks, CNN detail
paths, nonzero global summaries, paired CFG penalty, mismatch jitter, two
accumulated logical batches, AdamW updates and projection of all 32 selected
MLP matrices. There were 767 parameter gradients. The ordinary checkpoint
count restored to 24 after each partition scope used 28.

| Mode | Checkpoint path | All-gradient relative L2 difference | Updated-weight relative L2 difference | Loss maximum absolute difference |
|---|---|---:|---:|---:|
| native_norm | Standard | 0 | 0 | 0 |
| native_norm | Async CPU offload | 0 in final repeat | 0 | 0 |
| fused_norm | Standard | 0.00392047 | 0.0000330597 | 0.000349998 |
| fused_norm | Async CPU offload | 0.00416586 | 0.0000332086 | 0.000349998 |

An earlier native async repeat had a 1.86e-9 maximum gradient difference,
with identical updated weights. This is bounded numerical evidence, not a
general bitwise-identity guarantee. All gradients were finite, projections
executed, CFG/jitter RNG counters matched, no helper fell back, and CUDA
OOM/allocator-retry counts were zero. Long-run quality is unmeasured.

## Full-width timing and memory

Latest owner-stopped weights were read without modification. The model was
D2048, 28 blocks with 6F/16C/6F and CNN256, FP32 parameter ownership, BF16
compute, flash attention, batch 4 and 8,892 image tokens, using PyTorch
2.10.0+cu130 on RTX 6000 Ada. Synthetic text had
512 tokens. The selected ordinary checkpoint policy used 24 blocks and the
partition scope used 28. External GPU power limit remained 285 W; no power
control was added to SushiUI. Current application/startup source inspection
found no power-limit writer; existing GPU status queries are read-only.

For comparability with the supplied profile, the source baseline was
`b2633498d` plus the fusion changes. Concurrent partition-policy edits were
excluded from this timing snapshot. Two loss cores shared one full-image
input with the original halo setting. CFG penalty and mismatch jitter were
active; deterministic draws selected either zero or one paired row.
The original experiment settings, checkpoint and optimizer state were not
rewritten. Optimizer updates, MLP projection, data loading and activation
offload are excluded from the following timings.

Each mode warmed before measurement. The timing order was eager → native →
fused → fused → native → eager, two steps per entry (four samples per mode).
Values are synchronized wall-time medians and maximum allocated peaks.

| CFG paired rows | Eager seconds | Native seconds | Fused seconds | Fused time reduction | Eager allocated GiB | Fused allocated GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.82156 | 5.71051 | 5.52890 | 5.03% | 24.9777 | 23.8947 |
| 1 | 7.63546 | 7.48761 | 7.22408 | 5.39% | 28.7546 | 27.3950 |

Native peaks were 25.0724 / 28.8927 GiB: slightly higher than eager for a
roughly 2% timing difference. The rounded mode has the clearer resource
benefit in this bounded comparison. The pooled allocator retained the common
high-water reservation (28.3281 / 32.0137 GiB), so lower allocated peaks must
not be described as an equal immediate `nvidia-smi` memory reduction.

With the probe's existing compiler cache, first large-grid steps took
7.24 / 8.89 / 16.86 seconds for eager/native/fused; these are not fresh-cache
compile-time guarantees. Native first-step allocated peak reached 26.1581 GiB.
Do not size a run solely from steady-state peaks. All full-width probe steps
finished without OOM or allocator retries, and no helper fell back.

## Verification and remaining boundary

CPU checks cover dtype/gradient parity, real AOT graphs with retained backward,
hook behavior, cross-thread checkpoint replay, failure propagation, default
admission, YAML restoration and independent activation-calibration scopes.
Backend syntax and real imports complete with CUDA initialization stubbed;
143 CPU tests and three subtests passed, with six CUDA-only tests skipped.
Frontend source review covers served defaults, enum transport, restored
false values, presets and incompatible-architecture disable paths; the new
option has no asynchronous action or cancellation lifecycle.

Frontend type-check and isolated production build passed; all 151 contract
tests passed. Stale backend defaults disable enabling the new option while
still allowing a restored option to be cleared. Browser operation of the
new selector was not performed. Long-run quality acceptance remains outstanding.
The initial defaults change affected new Anima Full FT runs; the later
owner-authorized production configuration change is recorded below.

## Production continuation and specialization repair

After owner authorization, the saved production configuration changed only
`anima_fuse_pointwise=true` and `anima_fusion_mode=fused_norm`. All 942 named
optimizer tensors restored, with zero newly initialized states. The first
attempt made five finite updates, then hit Dynamo's eight-specialization
limit. Emergency saving preserved the last complete update and optimizer;
the failure was a compiler-budget error, not CUDA OOM.

The earlier per-helper code isolation still combined dtype, gradient-mode,
input `requires_grad`, singleton batch and layout variants within one budget.
The repair adds bounded structural-family isolation (64 weight-free cached
functions) and canonicalizes image-grid inputs to `[B,N,D]`. Image height and
width are not cache keys. Each family retains normal dynamic-shape compilation
and the original global Dynamo limit; checkpoint callbacks still use the same
family in forward and replay. Activation calibration advances its fusion
execution version to invalidate earlier layouts.

The old implementation reproduces the failure after 33 CUDA region cases;
the repaired version completes all 40, including retained-graph backward.
A separate full-width latest-checkpoint sequence covers CFG paired rows 0–4,
batch 1/2/4 and multiple rectangular resolutions with the current halo-zero
partition path. All ten cases and all parameter gradients were finite, no
fusion helper fell back, and the bounded cache used 12 families. CUDA OOM was
zero; two allocator cache-release retries occurred, without repeating a
training iteration. Updated CPU coverage passes 145 tests and three subtests,
with six CUDA-only tests skipped.

A new matched A/B check isolates fusion from the concurrent partition-halo
correction: the same current two-region plan, full canvas of 8,568 tokens,
batch 4, FP32 ownership, BF16 compute and checkpoint count 28. The optimizer
and activation offload remain excluded. Four timed samples per mode follow
warmup in OFF → ON → ON → OFF order.

| CFG paired rows | OFF seconds | ON seconds | OFF peak GiB | ON peak GiB |
|---:|---:|---:|---:|---:|
| 0 | 5.01674 | 4.76141 | 26.34455 | 26.26337 |
| 1 | 7.16885 | 6.80879 | 28.02784 | 27.94842 |

Time falls about 5% again. In this current partition geometry the allocated
peak benefit is about 0.08 GiB, smaller than the earlier 1.1–1.4 GiB result
with two loss cores sharing one full-image input. Peak memory is dominated
by different operations in the two plans. Do not transfer the earlier memory
number directly to this production path.

## Production verification after repair

Production resumed from the emergency checkpoint with all 942 named optimizer
tensors restored and zero fresh states. The complete original dataset
configuration, AdamW8bit, MLP constraint, CFG penalty and input jitter were
preserved. Only the two saved fusion fields changed. The ordinary checkpoint
count remains 24; all 73 recorded partition updates use 28. The external
285 W power limit was left unchanged.

The first 100 updates after repair completed, at steps 251594–251693, in
resume sequence 28. All 100 losses, learning rates and recorded gradient norms
are finite; LR is 7.5e-7. Every update records DiT forward/replay calls
(at least 288) and backward calls (at least 168), with zero disabled fusion
kernels and zero OOM iteration retries. Activation offload and D2H/H2D traffic
are zero in these updates. Allocated peaks range from 22.50 to 36.74 GiB;
these are per-update allocated peaks, not process reservation or device-wide
usage. MLP projection continues to update all 32 selected matrices.

Historical comparison uses the 2,000 updates immediately before the original
stop and excludes the first five repaired updates. Rows match actual primary
batch, full-canvas image-token count and CFG paired-row count. For the old
shared-input path, full-canvas size is the one executed input; for the current
halo-zero path it is the sum of the two non-overlapping inputs. The largest
matched groups are batch 4 and 8,424 image tokens:

| CFG paired rows | Before / after samples | Before seconds | After seconds | Time change | Before allocated GiB | After allocated GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 47 / 15 | 5.78318 | 5.15979 | −10.78% | 30.54904 | 32.27745 |
| 1 | 63 / 12 | 7.39029 | 8.41520 | +13.87% | 33.88096 | 33.48759 |
| 2 | 24 / 2 | 9.61631 | 11.25883 | +17.08% | 31.22500 | 35.46721 |

Times and peaks are medians. Time is `anima_partition_wall_ms`: host wall time
inside partition forward/backward, including survey forwards and any compiler
work, excluding the later optimizer update and MLP projection. The third row
has only two new samples and its old offload median is one, versus zero now;
it is especially unsuitable for attributing a fusion effect.

TensorBoard scalar wall times independently establish actual update intervals.
Through step 251715, after excluding the first five updates, their mixed-bucket
median is 6.61 seconds (117 intervals); the last 30 median is 7.15 seconds.
Batch sizes and CFG pairs vary, so these values are not a matched speedup ratio.
DB timestamps are unsuitable for per-iteration timing because writes and
gradient merges are buffered.

The production before/after comparison includes committed partition-halo
correction `9ee145c53`: saved halo zero now produces two separate cropped
inputs instead of one shared full-image input. This changes forward counts,
CFG survey work, attention geometry and the lifetime of parameter gradients.
Five global warmup updates also do not guarantee that every later structural
variant has compiled. Compiler latency was not instrumented separately, so
the observed regressions cannot be assigned to compilation or fusion alone.
The controlled current-plan A/B above still isolates an approximately 5%
fusion benefit, but overall production speed and VRAM improvement are not
accepted on these initial results. Training remains running without another
stop or configuration change; no additional GPU probe competed with it.

Raw run history, scalar timings, startup logs and configuration comparisons
remain in ignored local evidence. Only aggregate measurements are published.

The later [controlled partition A/B](ANIMA_PARTITION_SPEC_AUDIT_20261104.md#後続検証-分割だけを切り替えたgpu-ab)
holds fusion, global summaries, checkpoint count and saved optimizer state
constant. It measures full spatial input versus two cropped inputs with
optimizer/clip/MLP updates included. Those results isolate partition execution;
they do not replace the fusion-only A/B above or establish a mixed-dataset
production throughput ratio.

## Follow-up: shape guards after buffer refill

The later stagewise production continuation stops after 271 successful updates,
shortly after a swap-buffer refill. Dynamo reaches its normal eight-entry
recompile limit in `_norm_modulate`; the final reported guard compares token
length with twice the channel width. The checkpoint-replay safety guard refuses
an eager fallback after fusion has already succeeded. This is a compiler
specialization failure, not an OOM or an image-quality judgment. The earlier
54-update production check did not cover the refill boundary.

Compiler families now fix the known batch and channel dimensions and distinguish
normalized strides, scalar options, gradient/leaf state and input aliases.
Token length remains dynamic, so ordinary resolution changes can reuse kernels.
The LRU remains bounded at 64 and the global Dynamo budget is not increased.
The protection against changing saved tensors during replay is retained.

The selected CPU suite passes 68 cases with CUDA uninitialized. An initial CPU
invocation has four CUDA-discovery infrastructure failures; isolating discovery
corrects the invocation without changing test expectations. Against the exact
pre-fix modules, the five added cases fail and the other 63 pass. Real Inductor checks
pass 96 mixed-grid/dtype/gradient/checkpoint cases and 84 layout/scalar cases,
both with the process-local recompile limit lowered to two. These synthetic
sets also pass the old implementation at its original budget; they do not
reproduce the entire production call history. A real-model extension completes
eight native/full-frame and stagewise updates from the emergency bundle, with
all 942 moments restored, zero new entries, and no OOM, allocator retry or fusion
failure. Production verification must cross a refill, rather than stop at a
small initial update count.

The emergency bundle contains 1,139 finite tensors and finite optimizer state.
Exactly 937 active moment ages advance by 271; five unused legacy ages remain
unchanged. Experiment counters and all 32 projection counts also equal 271.
However, the saved next-batch cursor is 272. The emergency handler advances the
cursor even when the current iteration has not completed; normal interruption
already handles this distinction. Both handlers now use the same boundary rule.
The recovery preserves complete original state and changes only that cursor to
271; weights, moments, exposure history and epoch order remain intact.

Live continuation after these repairs is pending. Long-term quality remains
the owner's responsibility and is not a restart gate.

### Singleton backward correction

The first repaired restart fails in its first backward with a singleton
conditioner gradient: the compiled function returns a vector of 2,048 values
where autograd expects shape `[1, 1, 2048]`. The untrained-resume guard preserves
the source bundle; no new optimizer update or overwrite occurs. A separate CUDA
reproducer using modulation views of a two-dimensional projection triggers the
same error after moving from 3,744 to 4,096 tokens at batch one. The earlier
stress cases omitted that combination.

Broadcast coefficient vectors now enter compiled fused normalization and gated
residual functions as independent flat tensors. Their broadcast shape is restored
inside the pure function; ordinary reshape autograd restores the original input
gradient shape afterward. Small coefficient copies cost O(batch × channels),
without cloning the full token activation. Values and the training objective
are unchanged. The repaired reproducer passes 48 checkpointed FP32/BF16 cases
at batch sizes one through eight. The selected CPU suite, including exact output
and projection-gradient comparisons, passes 70 cases with CUDA uninitialized.
The real-model batch-one extension completes eight updates; batch four completes
12, including CFG counts zero, one and three, on native 1,024-square and
stagewise 1,280-by-2,048 canvases. All named moments restore, with no OOM,
allocator retry or fusion failure. These measured cases select the fast dispatch
path; they do not establish async-offload coverage. Production continuation
across a buffer refill remains pending.

### View-root guard correction

The next continuation completes 228 updates, then reaches the normal eight-entry
budget again. This time the reported guard depends on `x._base` strides and
sizes. The visible input signature does not describe that hidden root geometry.
Emergency saving preserves a complete bundle with all 1,139 finite tensors and
942 finite named optimizer entries. Active ages and experiment/projection counts
have advanced by 499 since the original source; the five bypassed legacy ages
remain unchanged. The repaired emergency cursor correctly equals 499, so this
bundle needs no manual cursor change.

Compiler inputs now strip view-root metadata through a storage-sharing autograd
identity. The identity copies no activation data and returns incoming gradients
to the original view. Duplicate inputs keep their alias relationship. The
compiler still sees the actual visible sizes, strides, dtype and gradient state;
the global budget and bounded 64-family cache remain unchanged.

Three new CPU contracts check unchanged pointers/strides, input aliasing and
base/projection gradients. They fail against the preceding implementation while
the other 70 cases pass; all 73 pass after the correction, with CUDA uninitialized.
The expanded real-Inductor stress changes root-axis permutations, batch sizes
one through eight, FP32/BF16 and token lengths 512–10,240. At the normal budget
eight, the preceding implementation fails after 124 cases with a view-root
guard; the repaired implementation passes all 864, reusing 32 compiler families.
A reduced-budget reference
also reproduces the same root-stride guard reported by production. An early
isolated-module reference instead hits a wrapper-code guard and is excluded.
The repaired expanded stress needs a third legitimate token-range specialization
at an artificial budget of two; the accepted comparison uses the unchanged
production budget of eight. The artificially 14 GiB-capped stress records no
OOM or iteration retry and one allocator cache retry.

The real-model extension completes 20 updates from the latest complete bundle,
with batch sizes one/four, CFG counts zero/one/three, native and stagewise paths,
all 942 moments restored, and no OOM, allocator retry or fusion failure. Eight
additional checkpoint cases exercise physical async offload: outputs, root
gradients and projection gradients match the non-offloaded references exactly.
The bounded pinned arena also exercises its ordinary pageable transfer fallback;
this is distinct from a fusion fallback, of which there are none.

The repaired production continuation completes 296 consecutive finite updates,
including 40 after both encoder/latent swap buffers refill. Main LR remains
7e-7; every update records 32 MLP targets and at least 168 fused backward calls.
No OOM retry or disabled fusion is recorded. Peak training allocation is
36.995 GiB. The planned 300-update cohort is not completed: the private
available-RAM monitor requests a normal stop at the latest completed update.
This is distinct from another training exception or compiler failure.

The complete normal-save read-back has 1,139 finite tensors and 942 finite named
optimizer entries. The 937 active ages and experiment/projection counters have
advanced by 795 since the original source; five bypassed legacy ages remain
unchanged. Cursor 795, epoch order and exposure history are preserved. The private
RAM-triggered automatic stop is removed at the owner's request; memory remains
recorded rather than used as an acceptance gate. A final continuation uses this
latest complete bundle and emergency-retention correction `a2cecc577`.
The first 54 stored updates, steps 242970–243023, pass finite loss/LR/gradient
checks, with 942 restored entries and zero fresh entries, 32 MLP targets and at
least 168 fused backward calls each. OOM retries and disabled fusion remain zero.
Both full-frame and two-region updates, and CFG counts zero through three, are
observed. Peak recorded allocation is 37.522 GiB. The run is running at step
243027 at this check. The diagnostic monitor ends after acceptance and issues no
RAM-based stop requests. This is not another saved-weight read-back or a new
speedup estimate. Long-term quality remains the owner's responsibility.
