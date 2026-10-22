# MOSS Schedule-Free state carry across native depth edits

Date: 2026-10-19. Baseline: `ecd79829a`. Branch: `codex/moss-image`.
All new verification is CPU-only. Official-weight/GPU acceptance is separate.

## Implemented contract

Native layer conversion now accepts named Full Schedule-Free training-y sources.
The selected model must carry the current MOSS SF artifact policy; its optimizer
and state JSON must belong to that exact checkpoint at a completed optimizer
boundary. The source SF `k` and `step_count` must equal the JSON optimizer-update
axis. Evaluation-x weights, missing/incompatible policies and SF+EMA refuse.

| State | Behavior | CPU evidence |
|---|---|---|
| Retained owners | Rename and preserve z, variance and any quantization metadata | Exact source-state comparison, then independent FP64 y/z/variance update |
| Added native layers | Inherit donor averaging-group ownership; empty state until first gradient update | Real Full insertion and lazy initialization |
| Fitted tensors | Reset z/variance state by default; explicit retention remains supported | Neighbor and analytical removal, reset/retain policies |
| New/reset z sequence | Initialize from converted training y, with zero variance, at the existing global SF clock | Independent next-update equations use source k+1, not a new per-parameter clock |
| Averaging groups | Reorder names/IDs to live native groups without splitting/merging averaging histories | Distinct body/bridge LRs, preserved weight_sum/lr_max and exact continuation |
| Global SF history | Preserve k, step_count, global average summaries and train_mode | RAdam and ordinary SF Full sources |
| Runtime and RNG | Reuse the bound native-depth recipe/source-sidecar receipt | Existing MNT/GAS, topology/refiner and normal continuation checks |
| Qwen/refiner/Parent | Preserve non-layer state; rebind native topology/final refiner tap | Joint Qwen/hybrid/refiner and actual clean scale2 Parent/refiner Full carry |
| Public API | Existing sidecar fields select SF source carry | Real ASGI CPU worker from FP32/BF16 inference loads followed by FP32 Full resume/update |
| Sharded Full source | Same-state sidecars bind the actual source index | Real multi-shard source, native edit, independent next update and exact normal continuation |
| Evaluation | Preserve training y/z and RNG through temporary evaluation-x switches | Independent x=(y-(1-beta1)z)/beta1 and exact rollback after migration |
| Packed SF state | Validate uint8 z/variance and FP32 scales; byte-preserving remap/publication | Synthetic packed-state schema/transport only; no CUDA update claim |

Global averaging history is retained when adding or resetting parameter state.
This is an explicit warm start at the source clock; it is not equivalent to a
fresh SF run for those leaves. Group membership outside the declared native edit
and policy must remain compatible. The existing rewarmup-on-optimizer-reset
policy remains available; numerical oracles explicitly disable it.

Source validation checks shapes without equating saved state precision to an
inference-only BF16 cast. Exact source weights are reloaded for conversion; live
training parameters still undergo strict state dtype validation at adoption.

Source parsing rejects invalid policy schemas, foreign optimizer classes,
evaluation mode, inconsistent counters, invalid averaging histories, mismatched
z/variance geometry, nonfinite floating state and invalid packed scales. Target
adoption rechecks ownership/counters, group policy and parameter-state geometry
before loading. The previous stat/SHA source-change and atomic-publication checks
remain in force. Shape/stat/hash consistency does not prove independently edited
source files came from one training process.

## Normal continuation fixes

The generic named loader reconstructs groups from current optimizer options.
MOSS now restores validated SF averaging clocks into those groups before named
state loading, so source averaging histories are not replaced by fresh zeros.
Other architectures' loader behavior is unchanged.

The first GAS update may not have happened at checkpoint time. SF keeps its named
ownership metadata for empty state, and restores an empty optimizer without
losing its global counters. This covers both normal pending-gradient continuation
and an explicit source with empty moments but a nonzero SF clock.

CPU checkpoint mappings can have different storage alignment from the original
modules. Native SF model loads and fresh SF setup align CPU body/text/VAE storage
without changing values or Parameter identities. In the epoch-boundary test,
body-only alignment left a maximum 3.725e-9 difference; including the bundled VAE
restored bit-exact continuation. No tolerance was relaxed. CPU placement and
floating operation order are separate from GPU kernel acceptance.

## Verification

Tests use production trainers/models with small synthetic weights and the actual
RingBuffer optimizer's unquantized CPU SF branch. The factory stubs extension
loading and sets use_8bit=false; this must not be described as an actual CUDA or
8-bit numerical update test. RAdam's rectified branch is exercised after source
clock 6. Packed-state checks use synthetic codes/scales and validate transport only.

**384 distinct CPU cases pass**, including 35 new SF cases, 100 existing SF
cases and 249 compatibility cases; zero failures/errors/skips. GPU-specific
compatibility cases are explicitly deselected. All 10 changed Python files compile; production API/trainer imports run with CUDA
initialization triggers stubbed. CUDA remains uninitialized before/after tests.
Reports, source hashes and frontend results are recorded in
data/moss_depth_schedule_free_cpu_2026-10.json（非公開証跡）.

Frontend source review covers unchanged sidecar JSON transport/defaults, the
training-y/evaluation-x selection guidance, busy/error/cancellation and model
switch handling. Contracts pass 71/71. Isolated type checking and production build
each exit 0. Browser operation is not claimed; serving outputs are untouched.

## Remaining scope

CUDA SF kernels/state placement, BF16 stochastic updates after conversion,
large official weights, remaining sharded/dtype cross-products and quality/memory/
throughput remain unaccepted by these CPU cases. Averaging-group splitting or
merging, SF+EMA and SF+ReLoRA remain refused. Source-run LoRA/Control factor state
migration across native layer edits is separate; normal SF LoRA/Control checkpoint
continuation remains supported and regression-tested.

Learned vision/reference training and other codec/option cross-products remain
open. The overall integration goal remains active; GPU use remains deferred at
the owner's request.
