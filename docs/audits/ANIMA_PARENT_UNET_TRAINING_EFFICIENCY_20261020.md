# Anima parent U-Net training efficiency

2026-10-20. Read-only investigation of run184's approximately5s effective
batch4 updates after N preservation and6F16C6F+SDXL-like conversion. No GPU
probe, model/configuration change or training interruption is performed.
The owner cancels the preceding middle-delta matrix investigation and its
scheduled follow-up. Its decoder has exited and is not restarted.

## Observations

Current settings retain Anima28/D2048, internal80 channels, Qwen2.1 native64
latent state, spatial bridge/R, velocity prediction, parent token lift,
6F16C6F+SDXL-like, adaptive detail gate and no latent refiner. Batch target4,
1024/1280/1536 multi-resolution bucketing, Flash attention, FP32 weights/BF16
autocast,24 checkpointed prefix blocks, automatic async activation dispatch,
2GiB pinned staging and no Block Swap remain configured. High-area buckets can
have a smaller actual batch, so not every update is literally four images.

The newly resumed process is still initializing when inspected. Timings below
come from the preceding attempt with the same structure. A501-record window,
steps140200–140700, spans09:50:35–10:32:41 JST, before the concurrent diagnostic
begins. Its elapsed mean is5.05s per update including normal input/refill/debug
work.228/501 records have two-region backward. Those region paths have median
wall time3.682s and p90 16.715s; peak allocated is median27.87GiB/max33.03GiB.
Region wall time is not a synchronized CUDA forward/backward decomposition.

Saved configurations establish that automatic activation offload was already
enabled with async transfers and a2048MiB pinned budget on October15, before
this N-preserving conversion. The October17 low-N restoration and October19
pre/post-conversion snapshots retain these settings. Explicit CPU-offload
checkpointing remains false and Block Swap0. This investigation does not
establish who originally enabled automatic offload. Its current API default
is false; run184's persisted opt-in is distinct from that default.

Representative already-recorded batch4 activation dispatch events:

| External latent W x H | CPU transfer GiB | H2D GiB | Pack CPU wait s | Restore CPU wait s | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
|40 x100|17.711|19.681|1.597|1.085|22.64|
|60 x64|17.089|18.995|1.725|1.079|22.51|
|96 x90|51.935|57.557|5.453|3.399|25.89|

These are individual bucket events, not averages or additive components of
the5.05s aggregate. CPU wait counters need not equal all GPU idle time.
They do establish substantial transfer/staging waits. Low displayed VRAM is
consistent with offloading; it does not prove that offloading was unnecessary.
Windows Task Manager's3D graph alone does not identify a CUDA bottleneck.

## Necessary compute versus avoidable overhead

At1024square, the previous low-N swap runs N1024 through28 blocks; the current
model runs N4096 through12 blocks and N1024 through16. At fixed D2048:

- Token-linear image work grows by `(12*4+16)/28 = 2.286`.
- The image self-attention quadratic term grows by
  `(12*16+16)/28 = 7.429` before partitioning.

These are operation-count terms, not an iteration-time prediction. Text work,
optimizer, actual kernels, recomputation and region overlap also contribute.
The new model remains lighter than all28 blocks at fine N: its linear term is
57.1% and quadratic term46.4% of that reference. It is more expensive than the
previous all-low-N swap. The earlier performance audit measures2F24C2F, not
the present6F16C6F, and must not be presented as the latter's benchmark.

`anima/partition_training.py:region_count` accounts for the token lift when
checking the4096-token threshold. Larger buckets now enter two sequential
region forward/backward passes where the low-N model stayed full-frame.
SDXL-like convolutions require a halo even with configured halo0; coverage
and alignment can duplicate work. The current convolution path has a15-token
fine-grid context radius. This does not imply all its attention is local.

Recorded region counts before/after the N expansion are:

| Attempt/window | Records | Full frame | Two regions | Four regions |
|---|---:|---:|---:|---:|
|Pre-expansion velocity, steps132840–133847|1008|1008|0|0|
|N-preserved, steps133853–137847|3995|2103|1892 (47.4%)|0|
|Adaptive gate, steps137854–141325|3472|1944|1528 (44.0%)|0|
|Pre-probe window140200–140700|501|273|228 (45.5%)|0|

The records are from different attempts/data positions, not a matched training
benchmark. At1024square, fine N4096 stays full-frame;1280square has N6400 and
1536square N9216, both selecting two regions. The four-region trigger is
fine N16384. The4096 threshold starts partitioning; it does not cap each
halo-expanded region at4096 tokens.

A CPU-only geometry inspection uses the saved declarations without loading
DiT weights. Codec radius is2 native patch tokens, giving a resolved halo10
on each side. At epoch0/occurrence53109, the resulting plans are:

| Pixels | Largest tile /full area | Sum input tokens /full | Sum image-attention N² terms /full |
|---|---:|---:|---:|
|1280square|90.0%|1.500|1.170|
|1536square|83.3%|1.417|1.035|
|1472x896|87.0%|1.435|1.076|

These ratios exclude fixed text/global work and are geometric examples, not
live per-bucket timing or whole-dataset averages. They show why two regions
can save little peak memory while increasing both token-linear work and even
the summed image-attention quadratic term. A memory-aware partition policy
must account for halo and cut imbalance. Reducing the required halo or assuming
that changed region attention/global-adapter application is exactly equivalent
to full-frame execution is not an acceptable shortcut.

## Concrete dispatch mismatch

The trainer's pre-dispatch view is reduced to the largest region for Qwen2.1,
but Anima still passes the complete canvas. Both full-frame and partitioned
Anima measurements share the image-family predictor rather than distinct
execution keys.

More directly, `_activation_dispatch_end` disables
`recover_base_from_offload` only for the Qwen2.1 family. Anima region backward
is also sequential, but its whole-step CPU traffic enters `record` with that
flag true. The estimate becomes

`activation = measured_peak - resident_at_dispatch + cumulative_packed_bytes`.

Packed bytes from both tiles describe traffic across time; they are not all
simultaneously live. Adding them to a peak is invalid for this execution.
Qwen's existing exclusion and the dispatcher's documented false-flag path
already distinguish this case. This is a concrete integration gap for Anima,
not a demonstrated amount of wasted memory in the live run.

A CPU witness using the actual `ActivationDispatcher` illustrates the effect:
two serial regions each need8GiB activation and each offloads4GiB. With12GiB
resident weights, the offloaded peak is16GiB and total traffic8GiB. Starting
from a measured8GiB non-offloaded base, current Anima-style feedback changes
the estimate to12GiB. With10GiB headroom, it chooses `offload`; the existing
sequential-safe feedback retains8GiB and chooses `fast`. No CUDA context or
production step is used in this synthetic witness.

## Checkpoint placement and next implementation boundary

The prefix24 policy checkpoints6 early fine blocks,16 coarse blocks and2 late
fine blocks. The last4 fine blocks have no block checkpointing. This retains
expensive fine-grid activations while recomputing all coarse blocks. It is
not a topology-aware allocation of recomputation. Automatic dispatch can then
offload saved tensors even though explicit CPU-offload checkpointing is false;
the two settings control different mechanisms.

The first implementation targets are execution-aware region memory keys,
largest-region views and peak-safe calibration, followed by fine-block-priority
checkpoint placement under a fixed memory budget. This preserves model
structure and loss. Do not simply disable activation dispatch or remove its
WDDM margin; high-area buckets can genuinely require memory protection.
How much transfer can be removed, the best checkpoint mask and the resulting
iteration speed require later controlled validation. No speedup is claimed.

Private raw SQL aggregates, logs and the CPU witness are retained under
`local/measurements/run184_speed_*_20261020.*` and
`local/measurements/run184_dispatch_repro_20261020.*`; no image, latent, weight,
teacher reconstruction or machine-specific event dump is committed.

## Implementation and the earlier activation-dispatch paper

The owner supplied the earlier ActivationDispatcher paper and benchmark notes.
Its measured Anima forced-offload grid used synchronous pageable copies,
checkpointing, host-resident 8-bit moments and fused backward, with synthetic
conditioning and no VAE/TE residency. At1024square/batch4 it packed2.230GiB,
and iteration time rose4.959s to5.386s (+9%). Across the grid the reported cost
was2–10%. The near-zero dispatch overhead in the separate fast grid meant
offload was not selected there. The paper explicitly left asynchronous pinned
DMA for future work. These findings support the owner's recollection; they
do not establish the overhead of today's async staging and conventional
AdamW8bit FP32-master6F16C6F workload, whose recorded traffic is much larger.

Implemented execution scopes now separate Anima full/serial-region predictors,
use largest halo-expanded scalar geometry, and exclude cumulative serial
traffic from base-peak reconstruction. Lower-threshold retries and OOM
sentinels cannot masquerade as measurements of default-threshold savings.
The common checkpoint selector adds opt-in `token_grid` placement to Anima,
Qwen2.1 and Ming while retaining prefix as the API default. The selector
understands declared nested grids; it does not encode6F16C6F block numbers.
Step metrics expose peak/prediction, transfers and CPU waits without adding
CUDA synchronization. See `docs/guides/DIT_EXECUTION_MEMORY.md`.

Static verification: changed backend files compile and really import with
only CUDA initialization triggers stubbed; CUDA remained uninitialized.
Frontend source review covered API types/default retrieval, the save/restore
whitelist, submission and architecture gating. The isolated type-check had
zero diagnostics, production build exited0, and12 frontend contract tests
passed. Browser operation has not been tested. GPU performance/precision and
production adoption are separate pending acceptance stages; no speedup is
claimed by these static checks.

The consolidated CPU suite passed96 tests and356 subtests; additional Qwen
native/nested-grid all-gradient checks, combined Anima artifact continuation
and dispatch-probe helper checks passed29 tests (overlapping suite membership).
One older LoRA-rejection assertion was updated to accept the earlier adaptive
detail-skip full-parameter refusal as well as the global-adapter refusal.
Both reject the same unsupported request; production validation was not relaxed.
