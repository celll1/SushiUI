# Anima stagewise GPU acceptance — 2026-11-08

This extends [CPU G1 acceptance](ANIMA_STAGEWISE_G1_20261107.md).
The owner authorized real-weight G0/G2 within the stated memory budget and
waived repeated GPU permission requests for this implementation. Later sections
record production continuation and supersede early pending checks. Long-term
quality is the owner's responsibility and is not a production restart gate.

## Source and comparison

All three source-bundle SHA256 values match the handoff. The comparison restores
942 named optimizer states with no fresh state. Both sides use FP32 owners,
BF16 compute, checkpoint28, fused normalization, AdamW8bit, the same MLP/CFG/jitter
settings and clipping, zero fixed positions and no global-summary application.
All 32 constrained matrices receive one projection check per optimizer update.
Source model, optimizer and training-state files are read-only.

The full-frame reference uses the ordinary native forward, not a one-tile
handoff graph. The candidate uses retained fine entries and a full-canvas
middle. Inputs are synthetic with batch four and zero/one extra CFG row.
Each timed sample restores original weights and moments first; reset I/O is
excluded. Timing includes forward, CFG survey, backward/handoff, gradient
clipping, optimizer, MLP checks and zeroing. Data, VAE/text encoding, DB and
checkpoint writes are excluded. Four samples per mode follow warmup.
The external 285 W limit is unchanged.

## Initial measurements before early buffer release

These measurements use implementation `48fe9386e`. Time is the median update
time; memory is maximum allocated GPU memory across the four samples. They are
bounded updater comparisons, not production iteration measurements.

| Canvas | Extra CFG rows | Full / stagewise seconds | Full / stagewise GiB |
|---|---:|---:|---:|
| 1024 × 1024 | 0 | 2.351 / 2.289 | 25.594 / 25.690 |
| 1024 × 1024 | 1 | 3.043 / 2.953 | 26.738 / 26.621 |
| 1728 × 1248 | 0 | 5.145 / 4.871 | 29.498 / 28.889 |
| 1728 × 1248 | 1 | 6.726 / 6.438 | 32.488 / 31.066 |
| 1280 × 2048 | 0 | 6.881 / 6.346 | 31.678 / 29.937 |

No OOM, optimizer retry or fusion fallback occurred. At the subsequent larger
CFG bucket, one allocator cache-flush/reallocation retry triggered the probe's
strict guard, which stopped that process. This is not a successful zero-retry
acceptance for the whole batch. Previous reserved memory was 38.50 GiB versus
31.68 GiB maximum allocated under a 41 GiB allocator ceiling; changing shapes
can exhaust the remaining pool without the live tensors reaching the ceiling.
Further probes trim unused allocator cache at bucket boundaries before warmup,
with the same maintenance on both comparison sides.

## Buffer lifetime correction

After middle backward, the completed middle output and its detached gradient
owner were unnecessarily retained throughout prefix backward. They are now
released before the prefixes, and consumed entry outputs/skips are released
after each prefix. This changes lifetime only; no forward is recomputed and no
gradient is approximated. The focused CPU regression passes 87 cases, including
a weak-reference lifetime check and retained-graph gradient comparisons.
Physical peak/time remeasurement follows; the table above must not be attributed
to this later lifetime change.

The remeasurement uses `11377db7f`, with current component rates reapplied after
moment restoration: DiT/CNN groups at `7e-7` and the LLM adapter at `2e-7`.
The first table retained source optimizer rates (`7.5e-7` and `2e-7`) equally
on both sides. This does not change the comparison's paired control, but is
distinct from the current run's DiT rate. With early release:

| Canvas | Extra CFG rows | Full / stagewise seconds | Full / stagewise GiB |
|---|---:|---:|---:|
| 1728 × 1248 | 0 | 5.248 / 4.946 | 29.498 / 28.236 |
| 1728 × 1248 | 1 | 6.784 / 6.556 | 32.496 / 31.069 |
| 1280 × 2048 | 0 | 6.904 / 6.341 | 31.679 / 29.506 |
| 1280 × 2048 | 1 | 8.663 / 8.196 | 36.024 / 32.922 |

The next larger bucket again triggered the allocator-retry guard during warmup,
with zero OOMs. No timed result is accepted for that bucket. Subsequent probes
reserve an additional 4 GiB for allocator layout growth, informed by the
3.123 GiB reserved/allocated gap in the completed largest full-frame case.
Budget refusal is recorded separately from an actual OOM or a measured capacity
failure. Both stopped probe batches and their allocator-retry counts remain
part of the evidence.

## Physical gradients and offload lifetime

Real-source CUDA comparison uses FP32 owners, BF16 compute, checkpoint28 and
fused normalization. All 937 active parameter gradients plus shared text and
timestep gradients were compared against an independently retained stage graph.
Losses agree exactly. Each gradient error must satisfy
`L2(error) <= max(1e-5, 0.02 * L2(reference))`, and all values must be finite.
The comparison passes with zero OOM, allocator retry and fusion fallback.
The largest raw relative error is 0.613 for a small gradient governed by the
absolute floor; this is not a uniform less-than-2% relative-error claim.
A preceding condition-only check had frozen parameters and is retained
separately; it is not the basis of parameter-gradient acceptance.

Fixed-offload preparation exposed unnecessary saved-copy retention in the
shared offloader. Its weakref callback closes over the deduplication dictionary,
so completed CPU copies could remain in a cycle while the source tensor stays
live. Two CPU autograd lifetime cases fail before the correction. The dictionary
is now cleared when its context ends, after managed transfers drain; actual
autograd-owned payloads remain valid. This changes ownership, not saved values.
CPU dispatcher/allocator/staging regression passes 61 cases and 356 subtests;
13 physical CUDA offload/stride/reuse tests also pass. Compilation and real
imports succeed with CUDA uninitialized in the separate CPU check.

The corrected resource probe reuses the production-sized offloader arena,
warms each mode after trimming inactive cache at comparison boundaries, and
projects host RAM as well as GPU allocation before larger cases. Earlier
one-arena-per-step preparation data are retained separately and do not establish
production offload acceptance. The initial 4-tile async preparation also stopped
at its strict allocator-retry guard, with zero OOMs; it is not reported as a
completed larger-canvas comparison.

## Fixed-offload large-canvas extension

A separate batch-one extension fixes four tiles, async offload with the same
reused 2 GiB pinned arena, checkpoint28 and all updater settings on both sides.
It complements the batch-four comparison; it does not change production batch
size. Original weights and all 942 moments are restored before every sample.
The probe verifies their bitwise restoration after a real optimizer update.

| Canvas | Extra CFG rows | Full / stagewise seconds | Full / stagewise GiB |
|---|---:|---:|---:|
| 2048 × 2048 | 0 | 3.340 / 2.820 | 24.315 / 23.856 |
| 2048 × 2048 | 1 | 6.763 / 6.128 | 26.886 / 24.978 |
| 2560 × 2560 | 0 | 6.079 / 4.608 | 25.835 / 24.597 |
| 2560 × 2560 | 1 | 12.286 / 10.078 | 29.970 / 26.367 |

These completed comparisons have zero OOM, allocator retry and fusion fallback.
RAM guards refuse later buckets in that multi-shape process before execution;
those refusals are not capacity failures. An independent process estimates RAM
from its own resident setup plus measured live CPU payload, rather than treating
the terminated process's cached CPU heap as live memory.

At 4096 × 4096, batch one and zero extra CFG rows, the full-frame warmup fails
during checkpoint recomputation of the MLP GELU. A 1 GiB allocation is refused
under the agreed 41 GiB allocator ceiling, with 38.65 GiB allocated and
1.54 GiB reserved but unused. The probe records one OOM and two internal
allocator retries, then exits; it does not retry the failed update. Smaller-case
projection had underestimated this peak. This is a bounded-budget capacity
failure, not a claim that full-frame execution can never fit a larger budget.

The independently restored stagewise side completes one warmup and four timed
updates at that same canvas, batch, CFG count, offload setting and ceiling:

- Median updater time: 14.290 seconds; no full-frame timing ratio is available.
- Timed maximum allocated: 27.538 GiB; warmup maximum: 30.175 GiB.
- Maximum reserved across these updates: 33.518 GiB.
- Sampled maximum process RSS: 31.356 GiB; minimum host available: 22.967 GiB.
- The added-host 35 GiB and free-host 12 GiB guards pass every update.
- OOM, allocator retry and fusion fallback are zero; MLP checks run once for
  all 32 matrices per update and fused backward executes.

This establishes a 4K capacity benefit under the tested budget for zero extra
CFG rows at batch one. It does not establish 4K batch four or a 4K CFG-pair
capacity result. Full-grid stage cuts remain in use; no quarter-grid estimate
is substituted for the measured memory. Completed paired cases show faster
updates and lower allocated peaks, with a larger separation at higher token
counts; production dispatch efficiency remains a separate check.

Async transfer totals are cumulative traffic, not simultaneous live memory:

| Canvas / extra CFG rows | Full / stagewise D2H GiB | Full / stagewise H2D GiB |
|---|---:|---:|
| 2560 × 2560 / 1 | 14.202 / 14.161 | 15.153 / 15.246 |
| 4096 × 4096 / 0 | unavailable / 17.595 | unavailable / 18.872 |

For the completed 2560-square pair case, sampled maximum process RSS is
33.461 / 30.884 GiB and minimum host available is 20.907 / 23.510 GiB.
All completed updater times include these transfers. Transfer volume barely
changes, so the measured benefit is not attributed to lower total traffic.

## Remaining gates

A subsequent external CPU audit correctly identified excessive high-frequency
position features in the initial encoding. Sixteen preliminary G0 images from
that encoding are retained privately as superseded evidence and are not used
to choose the production coefficient. New declarations use
`fixed_normalized_fourier_v2`, capped at 16 cycles per full axis and strictly
below that axis's Nyquist limit on smaller lattices. Legacy saved declarations
retain their meaning; the coefficient-zero G2 control is unchanged.

The initial G2 comparisons already bypass automatic dispatch and fix offload
settings on both sides. Thus conservative production admission cannot select
different offload/microbatch policies in these measurements. Production cold
admission remains conservative and needs separate calibration before activation;
these primitive benchmarks alone do not validate production dispatch efficiency.
The frontend lists both new keys explicitly as server-owned unset values, then
loads their actual defaults from the schema endpoint without duplicating API
default literals.

The frequency/lattice and legacy-encoding CPU regression passes 98 cases.
Backend compilation and real imports pass with CUDA uninitialized. Frontend
contracts pass 153 cases; isolated type-check and production build exit zero.
Browser interaction is untested. The legacy admission estimate is not replaced
by an unvalidated optimistic factor to make the benchmarks pass.

Cold retained-cut reservation now uses the larger of compute and floating-owner
element sizes. A native FP32-owner/BF16-compute check observes FP32 stage cuts;
using BF16 size alone would underreserve those full-grid tensors. The scope
version changes with this rule so old dispatch observations are not reused.
The focused admission regression checks the mixed-dtype case.

The fixed-offload extension verifies the bounded 4K capacity case and larger
CFG-pair comparison above; production admission calibration remains open.
Revised G0 comparisons have been generated; coefficient selection and G3 owner
quality judgment remain pending. No production configuration, learning rate or
source bundle has been changed or resumed by these probes.

## Subsequent regression and G3 startup

An independent 22-file comparison reports 734 passes / 53 failures / 16 errors
at the pre-G1 revision and 733 / 54 / 16 at the measured HEAD. The additional
failure was a complete-dictionary assertion missing the intended geometry
field `execution='local'`; `fbb506cba` updates that expectation. Failure and
error identities otherwise match the baseline. This file was omitted from
the author's earlier selected suite. Its local recheck has 10 passes and four
pre-existing CUDA-initialization teardown errors; this is not a green whole-suite
claim.

G3 uses two dedicated runs with fixed coefficients zero and 0.01, each planned
for 256 updates from the same immutable earlier bundle, named moments and
explicit saved data-order seed. The owner subsequently approves a fresh data
epoch for both G3 and later production; historical exposure counts remain intact.
Production remains untouched. Both
probes use the production dispatcher implementation with a 7 GiB reserve to
bound its allocator ceiling by 41 GiB on the 48 GiB device. The production
3 GiB reserve is a separate acceptance condition. Trial outputs are isolated
from production; uploads and periodic samples are disabled for both arms.

The first G3 attempt fails before backward because the generic sidecar resolver
looks for the source state under the new run's filename. The source state exists.
The same resolver also serves optimizer and EMA state, so merely ignoring the
missing-state error could silently lose moments. It now follows the checkpoint
actually loaded, including single-file, indexed and directory entries; later
saves still belong to the destination. Existing admission guards are unchanged.

Thirteen of fourteen new CPU cases fail before the fix. The corrected 129-case
state/snapshot/optimizer/Anima-experiment suite passes. A separate 15-case run
includes the existing Iris Control cross-run continuation case and passes.
Compilation and real imports pass with CUDA uninitialized. A real-source CPU
preflight reads the original state at its saved cursor, finds all 942 named
optimizer entries with positive ages, and passes the existing immutable-reference
check for first activation of experiments. It does not claim GPU restoration;
that remains part of the next G3 attempt. No epoch restart or state reset is
used to admit this source.

CPU planner inspection also distinguishes the training threshold from the
generation per-input ceiling. At a value of 4096, training uses two regions for
1280 × 2048 while generation Auto uses four; at 4096 square they use four and
sixteen respectively. G3 therefore needs generation matching the training
partition policy as well as current Auto, small full-frame, large full-frame
and pre-adaptation references. No global generation default was changed.

The corrected G3 startup subsequently restores all 942 named optimizer states,
with zero fresh entries and the intended component learning rates. It also
detects a changed dataset pool and batch count. The saved `existing` policy
would begin a fresh data epoch, so the trial is normally stopped before its
first backward pending the owner's data-order decision. No training update or
source-bundle overwrite occurs. Historical raw caches reproduce the old image
pool's count and path hash, but the current classification hash differs;
this does not prove portability of the old priority permutation. Those caches
are retained as protected continuation evidence.

After that approval, the trial performs two finite updates before a private
resource guard requests a normal stop and complete save. The guard reserves
10 GiB for checkpoint export and triggers at 26.4 GiB process RSS, below the
35 GiB trial budget. Its synchronous stop request also interrupts RAM sampling
during the save; the reported peak therefore does not cover checkpoint export.
These two updates do not complete G3 or establish a quality result.

Anima export previously collects an entire CPU copy of the approximately
8.45 GiB model before writing. It now opts into the existing streaming writer
with transfers bounded to 16 MiB, retaining original dtypes, values, metadata
and shard planning. Each file is replaced atomically after its complete write;
a failed transfer preserves the previous file. Optimizer export already
serializes storages individually. Other architectures retain their existing
writer path. The private guard now samples during an asynchronous normal-stop
request and reserves 2 GiB, with soft thresholds of 33 GiB process RSS and
14 GiB host free memory. These are monitoring thresholds, not an allocator
limit on host memory.

The selected CPU save/restoration suite passes 52 cases, covering exact
single-file and shard read-back, scalars, empty and noncontiguous tensors,
bounded chunks, failed-overwrite preservation, native Anima loading and named
optimizer restoration. Compilation and real imports pass without initializing
CUDA. A separate physical CUDA save/read-back probe writes 136 MiB with a
16 MiB maximum transfer, no additional GPU allocation and exact restored
values. Full-model final-save RAM and paired adaptation quality remain to be
measured. Both adaptation arms will restart from the original source rather
than use the interrupted two-update branch.

The next attempt completes 27 finite updates with all 942 states restored,
zero fresh entries and no recorded OOM retry or fusion fallback. A 33 GiB RSS
guard again requests a normal stop. Continuous sampling now measures a
41.22 GiB total process-tree peak and 10.37 GiB minimum host free memory over
the interval containing deferred pixel debug decode, the following update and
checkpoint export. These measurements do not isolate checkpoint export as the
cause or establish a saving defect. The debug residency path explicitly parks
parameters, gradients and optimizer tensors on the host for VAE decode.

The owner clarifies that resource acceptance is relative to the previous
implementation under matched conditions. The private 35 GiB RSS acceptance
gate is therefore withdrawn. RSS remains recorded; normal-stop protection
instead uses actual host free memory below 6 GiB. The existing 41 GiB CUDA cap
and equal G3 reserves remain sufficient for the measured shapes. Further save
investigation is deferred so adaptation and quality comparison can proceed.
The 27-update diagnostic is excluded from the paired 256-update result.

An additional four-file CPU comparison loads the exact parent implementations
of the three changed save modules in an isolated process. Both parent and HEAD
have 44 passes and the same 13 failure identities, with CUDA uninitialized.
This establishes no added failures in that selection, not a green whole suite.

## G3 adaptation and implementation verification

The subsequent zero-coefficient cohort completes and saves 227 updates before
the 6 GiB free-memory monitor requests a normal stop at 5.63 GiB available.
There is no recorded OOM retry, fusion fallback or saving error. The trial
length is matched to that complete saved cohort for both coefficients, before
reviewing generated images; neither result is described as 256 completed
updates. The private critical-free-memory threshold is reduced to 2 GiB.
This is operational protection, not a fixed RSS acceptance budget.

Both coefficients complete the numerical checks: 942 named optimizer entries
are restored with zero fresh entries, 937 active ages advance by 227 and five
unused legacy-summary ages are retained. All 1,139 exported tensors are finite,
representative blocks in all three stages change, MLP counters advance 227
times, and historical exposure counts remain intact. Full data-plan,
fingerprint, exposure-history and recorded timestep/CFG/batch/geometry checks
match between the cohorts. Maximum recorded training allocations are 30.206
and 30.193 GiB respectively under the equal 7 GiB dispatch reserves.

Forty synthetic general-rated images cover two cases, five inference paths,
both coefficients and pre/post-adaptation weights. Exact paths, hashes and PNG
metadata are checked privately before inspection. In one 1024 full-frame case,
a previously complete subject becomes a partial lower-body view after 227
adaptation updates. Large manual and Auto generations still show separated
compositions across tiles; the nonzero coefficient does not resolve these
examples. These are observations from the short cohorts, not an established
cause or a forecast of long-term training. The owner subsequently
clarifies that image quality after 227 updates is not an implementation
acceptance gate: long-term training and quality judgment belong to the owner.
These samples remain observational evidence, not a reason for the agent to
withhold production continuation. Finite losses and correct gradient handoff
also do not establish successful composition learning.

Header inspection finds only the step and stagewise declaration changed;
native configuration, tensor names, shapes and dtypes match. All frozen VAE
weights are bitwise unchanged. A real-model CUDA diagnostic, on both original
and adapted weights, finds exact output equality between native full-frame and
single-tile stagewise execution. For two tiles, blocks 6–21 each run once on
the complete 64 × 40 coarse grid of a 1280 × 2048 canvas, while outer blocks
run per tile. Perturbing only the bottom input changes far-top predictions
(mean absolute changes approximately 0.00225 and 0.00218). These prove
mechanical global coupling for this diagnostic, not adequate semantic use.

The optional native-full adaptation control is normally stopped after the
owner's clarification, and its queued image generations are cancelled.
It does not produce a matched 227-update result, so these observations cannot
separate partition effects from the new data epoch or other shared adaptation
effects. The observations remain recorded even though they are not a restart
gate.
The original source bundle and production run are untouched by that control.
Remaining agent acceptance covers stage execution, gradients, optimizer/state
continuity, resources under matched conditions, production dispatch and finite
production updates. Production admission with the original 3 GiB reserve is
still pending. The fixed position coefficient retains its shipped default of
zero; the full-canvas middle remains active at that value. Nonzero coefficient
selection and long-term quality evaluation remain owner decisions.

## Retention when replaying an earlier checkpoint

An existing output directory can contain higher-step bundles from the abandoned
continuation. With retention one, the original numeric sort deletes a newly
completed lower-step bundle and retains that old higher step. A CPU reproduction
fails three of four new cases before the fix. This concerns rollback retention;
it is not evidence of a serialization defect in the original training run.

Retention now gives priority to the completed continuation head. Before its first
new save, the loaded source in the same output directory takes that priority.
The head advances only after a complete bundle, including a normal interrupted
save. Other retained entries keep their numeric ordering, and an external source
does not change destination retention. The four new cases plus the existing
space/partial-save selections pass 55 CPU cases with CUDA uninitialized.

## Production dispatch calibration

The saved production seed coefficient is 0.00013. With the original 3 GiB
reserve, it admits full-frame execution but needlessly offloads the stagewise
case at 8,424 tokens without CFG pairs: 5.212 versus 6.165 seconds, with peaks
33.841 versus 26.127 GiB. These operational measurements use the saved full24 /
partition28 checkpoint policies; they are not the isolated partition-only A/B
above. An initial private harness mistakenly reapplied the already-filtered
full-frame checkpoint mask; those samples are excluded, and the corrected
harness checks that partition execution uses all 28 blocks.

Calibrating the stagewise cold seed to 0.00006, while retaining gradient/cut
reservations, the 3 GiB margin and allocator protection, completes 18 finite
updates across nine production-envelope cases. Batch four with CFG pair counts
0, 1 and 3 is checked at 1024 square, 1728 × 1248 and 1280 × 2048. Every case
restores the original weights and all 942 named moments; no OOM, allocator
retry, fusion fallback or batch reduction occurs. The source resets are checked
bitwise. This calibration changes dispatch decisions, not the training objective.

At 8,424 tokens, the calibrated candidate takes 4.927 seconds / 28.228 GiB
without CFG pairs and 6.364 seconds / 31.069 GiB with one pair. At 10,240 tokens,
the corresponding observations are 6.172 seconds / 29.512 GiB and 8.073 seconds /
32.893 GiB. The largest three-pair case deliberately retains offload and takes
14.842 seconds / 29.802 GiB. Each figure is one timed observation after a warmup,
not a new median estimate. The prepared-update boundary still excludes data,
encoders, pixel debug decode and checkpoint export.

## Production continuation

The existing production run resumes from the owner-selected earlier bundle,
with the approved fresh data epoch. The short-trial checkpoints are not used as
the production source. All three source hashes match before dispatch, the raw
source and previous-head state are preserved, and the runtime verifies its
complete source-state snapshot. The source's 942 named optimizer entries restore
with zero fresh entries. Historical exposure priority retains its original
history start.

The configuration differs in six training fields: stagewise execution, fixed
position scale zero, disabling the previous learned position branch, the explicit
source checkpoint, its saved data-order seed, and the calibrated dispatch seed.
Learning rates, all original datasets, the declared epoch budget, MLP/CFG/jitter,
fused normalization, checkpoint policies, debug and save settings remain intact.
The external power setting is untouched. No new trainable parameter is introduced.

The first 54 stored production updates, steps 242175–242228 in the new metrics
branch, pass finite loss, learning-rate and gradient checks. Effective main LR
is 7e-7; every update records 32 MLP targets and nonzero fused backward calls.
Recorded OOM retries and disabled fusion kernels are zero. Full-frame and two-
region updates and CFG pair counts zero through two are observed; partitioned
updates use all 28 checkpoints. The maximum recorded training allocation is
34.984 GiB. The run is still running at step 242230 at this verification.

These are live-update and continuation checks, not a new production checkpoint
read-back or an image-quality judgment. Complete saved-tensor and optimizer-age
checks are provided by the matched 227-update trials above. Training continues
without an additional interruption for this verification.

The subsequent run stops after 271 updates at the fusion compiler's shape-guard
limit, after a swap-buffer refill. The initial 54-update check therefore does
not establish stability across that boundary. Repair and continuation evidence
are recorded in the [fusion follow-up](ANIMA_DIT_TRAINING_FUSION_20261104.md#follow-up-shape-guards-after-buffer-refill).

## Emergency retention and catalog follow-up

The audit identifies two catalog defects: a failed primary-file deletion still
removes its DB row, and ordinary interrupted/emergency saves bypass checkpoint
registration. The live catalog is empty while two verified physical bundles
exist. There is no retained pre-deletion catalog proving that the older source
row existed immediately beforehand, so its absence alone does not establish
that deletion caused this particular missing row.

Complete interrupted bundles now register in the catalog. Emergency saves keep
every previous generation; normal configured retention remains unchanged.
Failed primary deletion preserves sidecars and the DB row, and the independent
optimizer pass respects that refusal. ControlNet directory/single-file cleanup
uses the same refusal policy. Quarantined and provisional weights are excluded
from recovery registration. The targeted CPU suite passes 152 cases, with real
backend imports leaving CUDA uninitialized; changed modules compile.

The two verified existing model entries are registered through the normal
catalog helper, and the official checkpoint-list API returns both. No weights,
optimizer, continuation state or training configuration change during this
metadata repair.

## Repaired fusion and diagnostic RAM policy

The [fusion follow-up](ANIMA_DIT_TRAINING_FUSION_20261104.md#view-root-guard-correction)
records the hidden-view guard repair, including its before/after CUDA proof.
Production then completes 296 consecutive finite updates with zero OOM retries
and disabled fusion. Both swap buffers refill, followed by 40 more updates.
The original 300-update target is not claimed complete. The private diagnostic
monitor instead requests a normal save when available RAM falls below 2 GiB.
Its interval records a 47.994 GiB process-tree RSS peak and 0.984 GiB minimum
host availability, including normal-stop/save work; these are not isolated
checkpoint-save or memory-leak measurements.

Windows available physical memory includes reusable standby, free and zero
lists, per [Microsoft's specification](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/ns-sysinfoapi-memorystatusex).
These observations do not establish that cache alone caused the pressure, or
that allocation would have failed. The owner rejects a fixed available-RAM
value as a production stop gate. That automatic stop is removed from the private
verification script; memory is recorded only. No SushiUI memory setting, external
power limit or OS configuration changes.

Read-back of the complete normal save verifies all 1,139 finite tensors, all
942 named states, 937 active ages advanced by 795 and five unchanged legacy
ages. All 32 projection counts and both experiment counters equal 795. The
cursor correctly equals 795, with the original epoch order and exposure history.
The final continuation advances only the resume-source path to this latest
complete bundle and includes retention correction `a2cecc577`. Its first 54
stored updates, steps 242970–243023, restore all 942 states with no fresh entries
and preserve the same epoch-order digest. Loss, LR and gradients are finite;
each update records 32 MLP targets and at least 168 fused backward calls. OOM
retries and disabled fusion remain zero. Full-frame and two-region updates and
CFG counts zero through three are observed, with a 37.522 GiB peak allocation.
The run is running at step 243027 at this check and remains running. The private
monitor ends after acceptance, with no RAM-triggered automatic stop. These
checks establish continuation and the observed refill coverage, not lifetime
stability, another saved-weight read-back or an image-quality conclusion.

## Subsequent buffer refill and probe cleanup

The owner requests continued observation without stopping production for RAM
usage. From the request's baseline at step 243422, the same process and metrics
branch continue through the next text/latent refill at step 243481. The logged
batch range 512–768 is relative to the resumed cohort, so its start maps to
242969 + 512. Both completions are conservatively observed at step 243487;
40 subsequent stored updates through 243527 are finite, with 32 MLP targets,
at least 168 fused backward calls, zero disabled fusion and zero OOM retries.
All 105 updates after the request baseline are checked. This observer only reads
status/logs/metrics and records RAM; it has no training start/stop call or CUDA
model load. Production configuration and process identity remain unchanged.

The owner also authorizes removing unused later test probes. A fresh deletion
manifest and dependency check confirm that the three completed/cancelled G3
trials are not active, loaded for generation, exporting, or referenced by other
saved run configurations or the production continuation state. Only their six
model/optimizer files are deleted: 37.501 GiB allocated, with a measured 37.499
GiB increase in drive free space. File identity, size, modification time,
single-link ownership, exclusive access and resolved probe-directory boundaries
are checked again before deletion. Deletion is file-only, without recursion or
link traversal.

Source/configuration/state, cached input metadata, logs, comparison media and
run histories remain. Metric-row hashes match before and after for all three
trials; the deleted checkpoint's single catalog row is removed, with the former
catalog retained in a private DB snapshot. The trial weight payloads are no
longer available on disk. Original/reference bundles, production checkpoints,
shared caches and code remain intact. Production remains running throughout.
