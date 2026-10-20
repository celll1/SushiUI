# Anima parent U-Net training efficiency

2026-10-20. Investigation and execution-memory improvements for run184's
approximately5s effective batch4 updates after N preservation and6F16C6F+
SDXL-like conversion. The initial observations below were read-only; later
sections record the consolidated GPU comparison and checkpoint-policy adoption.
The owner cancels the preceding middle-delta matrix investigation and its
scheduled follow-up. Its decoder has exited and is not restarted.

## Initial observations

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

## Concrete dispatch mismatch before the fix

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

## Consolidated GPU acceptance

The run was normally stopped at141307. The complete checkpoint/optimizer/resume
family was hash-verified into a protected comparison copy. Every successful
cell restored all757 named AdamW8bit states. Each cell used a fresh, normally
exiting process while training was inactive, with a40GiB allocator cap. Two
warmups were discarded and three updates timed. Inputs were fixed synthetic
target-native64ch latents/noise and128-token conditioning, seed414141, FP32
master/BF16 compute, real Anima/LLM adapter and unchanged partition halo/cuts.
The benchmark includes global clip1 and optimizer update; it excludes TE/VAE,
cache refill and the production per-parameter clip. These are matched compute
measurements, not production end-to-end iteration averages.

| Pixels / execution | Placement / checkpoints | Transfers | Median s/update | Peak GiB | D2H GiB/update |
|---|---|---|---:|---:|---:|
|1024square / full|prefix24|async|5.038|22.948|16.643|
|1024square / full|prefix24|none|2.308|31.814|0|
|1024square / full|token_grid24|async|3.053|22.946|7.455|
|1024square / full|token_grid24|none|2.444|23.350|0|
|1024square / full|token_grid16|none|2.399|30.536|0|
|1024square / full|all28|none|2.500|23.152|0|
|1536square / two regions|prefix24|async|15.968|26.179|52.219|
|1536square / two regions|prefix24|none|OOM at40GiB|—|—|
|1536square / two regions|token_grid24|async|10.007|26.103|22.934|
|1536square / two regions|token_grid24|none|8.137|33.704|0|
|1536square / two regions|token_grid16|none|OOM at40GiB|—|—|
|1536square / two regions|all28|none|8.228|29.136|0|

Synchronous transfers were slower: prefix24 measured6.629/20.300s at1024/1536;
token_grid24 measured4.244/13.564s. Thus the current async path improved over
sync here. The large avoidable cost came from selecting transfers and retaining
fine-grid activations, not evidence that async itself regressed versus sync.
With token_grid24 the fine12 and coarse12 blocks are recomputed, rather than
fine8/coarse16. Its mask is0–17 and22–27; all28 still execute.

Full-frame token_grid24 controls measured1280square4.090s/28.428GiB,
896x1472 3.217s/25.689GiB and1536square6.172s/35.018GiB. The last is faster
than two-region8.137s while using more memory. These controls change attention
context and partition-only global-adapter application; they are not gradient
parity checks and are not adopted. Automatic memory-aware partition selection
remains a later stage. Production retains threshold4096, seed, ratios and halo.

### Precision controls and limits

Eight256square/batch1 cells compared the752 active gradient tensors at the same
source weights. All first-forward losses matched exactly. FP32 relative-L2
gradient differences were8.57e-7–1.13e-6, below the initial1e-5 target.
BF16 differences were0.4387–0.4480%, exceeding the provisional0.3% absolute
target. That target did not pass and was not silently reported as passed.

An additional unchanged-prefix repeat produced0.44821% difference against its
own original gradients, cosine0.99998999 and identical loss. A new-placement
repeat produced0.40987%, cosine0.99999160, also identical loss. The largest
repeat contribution was the timestep embedder, with input/LLM-adapter gradients
also differing. This demonstrates a BF16 run-to-run backward variation in the
unchanged reference; it does not establish a unique low-level cause. Acceptance
uses the measured unchanged-repeat control: every tested new-placement BF16
aggregate difference was no greater than that control. No precision/kernel
code or model weights were altered to obtain this result. BF16 gradients and
subsequent quantized-optimizer trajectories are not bit-identical; the largest
observed1024 five-update loss deviation versus resident prefix was about0.115%.
This short test does not establish long-term quality equivalence.

Separately,18 CUDA activation-offload/stride/staging tests passed in an
unstubbed process after all benchmark workers exited. The selected policy is
token_grid24 for full and partition execution:16 offers little1024 benefit
and cannot fit the large two-region cell;28 adds recomputation. Automatic
dispatch stays enabled with async2GiB and all safety margins. The model remains
velocity80/bridge/R, N-preserved6F16C6F+SDXL-like+adaptive detail, no refiner.
Only checkpoint placement is selected; no benchmark update is promoted.

Raw case receipts and gradient references remain ignored probe artifacts.
Source/optimizer hashes, precision decisions and the production request are
recorded separately. Production resume is not complete until a new finite
update beyond141307 and the named-state/mask restore are observed.

The API backend was refreshed through its restart endpoint after verifying all
training and generation idle. Source-family hashes still matched the protected
copy. The run's full params map then matched its accepted target exactly; the
only changed parameter was `dit_gradient_checkpointing_policy=token_grid`.
Both checkpoint counts remain24 and samples are unchanged. Resume from the
regular141307/latest family was accepted at2026-10-20 13:10 JST. At the first
check the new process was normally reading dataset19; no new update had yet
occurred. A bounded startup confirmation owns the remaining restore/finite-loss
gate. The start request alone is not recorded as completed training recovery.

### Production recovery and authorized cleanup

Recovery is complete. The live status passed141307 at141340 with finite
loss0.5821375847; a later read-only database snapshot of resume attempt19
contained109 new updates through141416, loss0.3318428993. The entire live
parameter map still equals the accepted target. The new production log confirms
757 named optimizer tensors restored,0 fresh, and the token_grid24 mask
0–17/22–27. Structure, head/loss, data, samples and all other parameters remain
as described above. The startup follow-up is paused; no additional start or
server restart was issued during confirmation.

The109-update snapshot records dispatch peaks20.353–37.545GiB. Four updates
selected offload, totaling26.046GiB D2H; the latest update selected no offload.
Different buckets/partition layouts occur in this small sample. These values
confirm that dispatch is active and selective, not a matched end-to-end speedup
measurement or a guarantee about future buckets.

With owner authorization and a freshly verified deletion manifest, the two raw
gradient references and the isolated frontend build were removed:15.914338GiB
of measured physical capacity. Build reports, numerical acceptance receipts
and reproducing scripts remain. The13.041607GiB source/optimizer/resume backup
is protected and retained. The build's dependency junction was removed without
traversal; protected source/dependency hashes were unchanged. The local ledger
records all three targets cleaned. No other artifact was deleted.
