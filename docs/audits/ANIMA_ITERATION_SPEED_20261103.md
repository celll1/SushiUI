# Anima iteration speed investigation (2026-11-03)

## Scope and comparison method

The investigated composition uses FP32 trainable weights, BF16 compute,
AdamW8bit, a Hybrid U-Net/CNN topology and learned global summaries. All new GPU
probes use synthetic tensors and restored named optimizer state. No dataset
images, captions or generated media are published here.

Historical progress-bar elapsed times, debug batch counts and scalar metrics
were inspected separately. Database timestamps are bulk-flush timestamps, and
the partition timer is unsynchronized and excludes optimizer/data-loading work.
Neither is a substitute for synchronized end-to-end timing.

The largest common partition geometry represented approximately 44.6% of the
earlier experiment session and 95.1% of the subsequent session. Its own offload
share was about 87.7% versus 92.5%. The much larger change in aggregate offload
share cannot isolate the two-GiB reference cache: workload composition and the
admission estimate also changed. The cache's allocator cost is real, but the
aggregate rates alone do not establish it as the sole cause.

## When speed changed

| Historical interval | Approximate wall seconds/iteration | Interpretation |
|---|---:|---|
| Earlier mixed batches | 3.1 | Many primary batches contain one or two images |
| Before the calibration experiments | 4.7–5.1 | Full primary batches become more frequent |
| Initial paired experiment implementation | 8.4 | Additional paired work, surveys and offload |
| Subsequent conservative dispatch setting | 11.0 | Predominantly full batches and frequent offload |

The partition backward AST is identical between commits `bab4a8dc0`,
`60475e744`, `d8bf70bed` and `012a1d367^`. Checkpoint placement policy is
unchanged across those revisions. Other Anima changes were reviewed for their
training guards. The allocator-cap fix is retained; bypassing a failed memory
cap is not a valid performance optimization.

The actual pre-experiment function from `60475e744` was also executed against
the same current weights and synthetic input geometry. Warm measurements were:

| Primary batch | Historical function (s) | Current experiment-disabled function (s) |
|---:|---:|---:|
| 1 | 1.397 | 1.413 |
| 2 | 2.854 | 2.860 |
| 4 | 5.769 | 5.787 |

These measurements do not reproduce a substantial regression in the baseline
partition function. They do not reconstruct every historical caption, driver
condition or data-loading path. The monitor's session average also includes
initialization after a resume request; its recent rate uses wall-clock progress.

## Corrected execution costs

* Admission previously reserved `2B` rows whenever pairing was enabled. It now
  uses the deterministic draw's actual `B+K` rows, with separate memory scopes
  for different K. Admission does not advance an additional RNG stream.
* Identical partition inputs now use one direct full-canvas paired objective.
  They need neither the `2K`-row survey nor a composition of per-core backward
  contributions. Distinct-input execution retains its full-canvas RMS survey.
* A logical batch owns its pair/jitter draws across same-batch OOM retries and
  microbatch slices. Aborted calls restore the private counters.
* Distinct-input cold estimates reserve pending parameter gradients, which may
  coexist with a later forward. Those bytes are not treated as offloadable.
  Small full-frame buckets also reserve the complete pending gradient set;
  image area alone does not represent that fixed cost.
* Memory scopes include conditioning geometry and ordered partition input
  shapes. Anima's full-frame cold reserve is retained until an exact bucket
  measurement replaces it; cross-bucket fitting cannot discard the reserve.
* Admission keeps a process-level high-water reserve for allocator overhead,
  measured from reserved versus allocated peaks. Near a fast-path boundary it
  trims reusable cache and rereads driver capacity before setting the cap.
* The primary batch count is now recorded as `anima_partition_batch_size`.

The measured operating configuration uses 28 checkpointed partition blocks,
3 GiB dispatch margin and a cold coefficient of 0.00013. Full-frame checkpoint
count, objective settings, optimizer, learning rates and data selection are
unchanged. These are composition-specific measurements, not new API defaults.

Twelve GPU cases (eleven first admissions and one measured-bucket revisit)
covered pair counts 0–4, transposed/aspect variants, distinct inputs and the
below-threshold full-frame path. They
completed without OOM or retry. The known unsafe seven-row condition is admitted
with offload rather than discovered by a failed forward. A deliberately tested
unsafe boundary in the earlier diagnostic sweep did OOM; it is not counted as
a passing admission case.

Pending-gradient reserves and exact pair scopes prevent the observed causes of
underprediction. Existing overflow markers and the prohibition against deriving
simultaneous memory from cumulative sequential transfer bytes remain in place.
There is no automatic unsafe fast-mode re-probe to clear an overflow marker.

## Relation to the earlier activation-dispatch benchmark

The original native-Anima benchmark was rerun at its synthetic 1024-square,
batch-four cell. It measured 4.938 s without offload and 5.420 s with synchronous
offload, transferring 2.230 GiB: approximately 9.8% overhead. This reproduces the
earlier result.

That benchmark uses native DiT execution, BF16 owner weights, a fused host-state
optimizer, all 28 checkpointed blocks and 128-token conditioning. The current
composition has a different ratio of computation to saved activations. Its
24-checkpoint, zero-pair cell transfers about 17.2 GiB. Measured current-cell
times were approximately 9.88 s with synchronous transfer and 7.02 s with
asynchronous transfer. Reverting to synchronous transfer would worsen this case.

Increasing partition checkpoint coverage reduced the six-row non-offloaded
peak to about 38.9 GiB. Higher-pair and distinct-input cases still use offload
where required. A two-GiB GPU reference cache is retained: ordinary optimizer
time was approximately 0.105 s, optimizer plus cached MLP projection 0.102–0.108 s,
and projection with CPU references 0.225 s in the bounded comparison.

## Numerical verification and limits

The first production continuation failed the admission acceptance gate: two
same-batch OOM retries occurred during 45 finite updates. The run was gracefully
stopped again with model, optimizer and experiment state saved. The preceding
twelve isolated cells cleared the CUDA cache between cases; they did not cover
continuous allocator history and therefore were insufficient production evidence.
A subsequent continuous probe reproduced an allocator-cap OOM with 34.42 GiB
allocated and 3.74 GiB reserved but unallocated under a 38.27 GiB cap. Corrected
partition admission then passed 26 consecutive cases before exposing a separate
small full-frame cold-estimation hole. Neither failed probe is a passing gate.

After both corrections, 30 consecutive GPU updates passed with no CUDA OOM,
same-batch retry or allocator-internal allocation retry. This sequence retains
allocator history and steps the restored optimizer on every iteration. It
covers a small full-frame first update, repeated pair counts 0–4, aspect and
orientation changes, distinct partition inputs and return transitions. Warm
primary-batch-four medians at the largest common partition geometry were
approximately 6.32, 8.05 and 10.91 seconds for zero, one and two CFG pairs,
respectively, including the bounded probe's optimizer work. Production
acceptance is recorded below.

## Production continuation

The corrected continuation restored all 942 named optimizer states with none
fresh and the original 294,572-item dataset configuration. MLP constraints,
CFG penalty, input jitter, learning rates and optimizer settings remain enabled
with their original values. The execution settings changed only partition
checkpoint coverage to 28, margin to 3 GiB and the cold coefficient to 0.00013.

Acceptance observed 73 finite metric rows through step 244625, including 72
committed optimizer updates reporting all 32 constrained matrices. CFG pair
counts 0–4 occurred in production. There were no OOM retries or error lines.
The production run remains running after acceptance.

Progress-bar elapsed time measured approximately 7.96 seconds per update over
77 intervals, excluding initialization. At the common largest geometry and
primary batch four, partition-timer medians were 6.24, 7.97 and 10.69 seconds for
zero, one and two pairs. These component timers exclude optimizer/data work.
The session-average UI rate includes restart initialization and should not be
compared directly to that steady training measurement.

A post-resume debug save also recorded `physical_input_sigma`. Only its scalar
metadata was inspected, without viewing a dataset image.

CPU verification passed 168 Anima/shared tests and 356 subtests, with real
backend imports and no CUDA initialization in that test process. A further 96
Iris/MOSS dispatch cases passed. Existing stale test doubles were corrected to
accept the CUDA telemetry device argument and provide the trainer's CPU device;
the existing public schema-description drift was synchronized with runtime.

A separate GPU oracle directly differentiated the full-canvas paired loss with
an active, deliberately tightened diagnostic cap. In deterministic CUDA and
FlashAttention-backward controls, both FP32 and BF16 loss and all 942 parameter
gradients matched exactly. Ordinary CUDA backward comparison initially showed
differences; it was not accepted as an exact-gradient result. The deterministic
control distinguishes execution noise from an objective change. Production
determinism settings were not changed.

Earlier frontend type/build checks remain separately recorded; these execution
changes do not edit frontend code. Browser acceptance is not claimed. Finite
production continuation is verified separately against the original full data
and saved optimizer/experiment state. The earlier failed continuation is not a
successful acceptance result. These bounded probes cannot guarantee
zero OOM under arbitrary future co-located GPU workloads or unmeasured model
compositions.
