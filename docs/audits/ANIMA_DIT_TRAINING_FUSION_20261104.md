# Anima DiT training fusion — 2026-11-04

DiT forward/backward fusion is implemented for Anima Full FT.
The rounded `fused_norm` mode reduced measured forward/backward time by
about 5% and allocated peak memory by 1.1–1.4 GiB. The earlier 15–25%
estimate was not achieved. Production training was not resumed or edited.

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
new selector was not performed. Production training and long-run quality
acceptance remain outstanding. Only the new-run Anima Full FT defaults were
changed; the saved production run remains unchanged.
