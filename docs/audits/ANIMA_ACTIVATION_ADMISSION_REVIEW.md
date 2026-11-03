# Anima activation-admission review follow-up

This follows the [iteration-speed audit](ANIMA_ITERATION_SPEED_20261103.md).
The original implementation and evidence were preserved in separate execution,
monitoring, contract-fixture and audit commits before these follow-up changes.
Raw traces and test output remain private. No dataset images were inspected.

## Boundary cache trimming

Constant driver capacity would make `free + reserved` invariant under cache
release. That assumption did not hold for every captured Windows CUDA reading.
In the original thirty-case continuous trace, five admissions entered the
boundary condition. Three gained approximately 4.73 GiB of reported capacity
after trimming and executed in fast mode while retaining the allocator reserve.
Two reported no capacity change and executed with offload.

The new guard skips a boundary trim when predicted activation plus allocator
reserve exceeds total device capacity minus resident allocations and the safety
margin. Such a trim cannot admit fast mode while retaining the reserve. Replaying
the captured counters retains the three useful trims and skips the other two.
This is a replay of previous GPU measurements, not a new CUDA execution or a
measured iteration-speed improvement. Aggregate predicted/offload metrics alone
do not reveal whether this branch ran or changed capacity.

## Failed attempts and diagnostics

The existing offload-retry context already reset peak statistics; the review's
claim that peaks reset only at initial admission was incomplete. The reset now
explicitly targets the training device. A separate logical-batch OOM flag
survives a successful retry, so neither failed nor recovered OOM batches raise
the process-wide allocator reserve. Existing overflow protection and successful
offload calibration remain in place.

Successful observations retain the rounded high-water reserve. There is no
automatic decay or unsafe non-offloaded re-probe. New optional metrics expose:

| Metric suffix after `activation_dispatch_` | Meaning |
|---|---|
| `allocator_slack_gib` | Reserve used for this admission |
| `allocator_slack_next_gib` | Reserve for the next admission |
| `peak_reserved_gib` | Allocator reserved peak |
| `reserved_gap_gib` | Reserved peak minus allocated peak |
| `allocator_observed_gib` | Peak overhead excluding the previous cache floor |
| `headroom_gib` | Activation headroom after reserves |
| `allocator_cap_gib` | CUDA allocator cap |
| `cache_trimmed` | Whether the boundary trim ran |
| `trim_capacity_delta_gib` | Signed change in reported capacity across trimming |
| `cache_trim_s` | Host time spent releasing the cache |
| `oom_retried` | Whether the logical batch encountered an OOM |
| `primary_batch_size` | Number of original samples in the logical batch |
| `microbatch_primary_size` | Original samples per executed chunk |
| `microbatch_model_rows` | Maximum expanded model rows per executed chunk |

The two peak statistics need not occur simultaneously. Their difference is an
indicator, not a direct measurement of fragmentation at the live-allocation
peak. Capacity deltas retain negative values and historical absent measurements
are not backfilled. The metrics use the existing database and dynamic chart
metadata contract; they do not add API parameters or defaults.

## Architecture scope and conservative admission

Allocator reserves now require the explicit `ActivationWorkload` opt-in flag.
Anima enables it for full-frame and partition execution. MOSS does not opt in;
its sequential-workload flag controls transfer calibration and no longer
implicitly enables an additional reserve or boundary trimming. CPU telemetry
tests use a real small MOSS partition workload to check this boundary.

An unmeasured sequential bucket can remain offloaded. Cumulative transfers
across regions cannot establish the simultaneous non-offloaded peak. Pending
gradients also remain non-offloadable. The follow-up retains that conservative
boundary rather than discovering capacity by deliberately provoking an OOM.

## Primary samples and expanded CFG rows

Admission predicts B+K model rows, while the execution helper slices the B
original samples. A per-sample row map now records which originals need a
second CFG branch. The planner converts its model-row limit to the largest
fixed original-sample chunk that fits every actual chunk. Using an average
expansion ratio would miss clustered pairs: `(2, 2, 1, 1)` needs one original
sample per chunk at a three-row limit, because two originals can require four
model rows.

Pending parameter-gradient storage is fixed when estimating smaller chunks;
it does not shrink with the model-row count. One original sample remains the
minimum. When its pair exceeds the row limit, admission lowers the activation
offload threshold rather than dropping a branch. This does not establish that
every possible workload fits available memory.

Measured peak calibration uses the largest executed model-row chunk. A
successful full-batch retry clears an earlier proactive split size, and a
reactive split records its actual original-sample size. The effective batch,
loss normalization, CFG probability, jitter settings and private random draws
are preserved. Runs with automatic batch reduction disabled do not use the
proactive conversion path.

## Verification and application boundary

CPU tests exercise unchanged-capacity and increased-capacity trims, the physical
upper bound, recovered OOM gradients and reserve preservation, device-specific
peak resets, MOSS opt-out, and signed diagnostics through both metrics stores.
Compilation and real backend imports use CUDA initialization stubs.
The allocator follow-up passed 257 CPU cases and 356 subtests, including the
Iris/MOSS regression paths, without initializing CUDA.
The expanded-row follow-up adds exhaustive pair-placement checks through six
original samples, clustered-pair admission and peak calibration, fixed-gradient
storage, retry accounting, and actual partition backward comparisons. These
comparisons exercise shared and distinct inputs with CFG and jitter enabled,
checking losses, gradients and one draw per logical batch.
The combined regression passed 281 CPU cases and 356 subtests. Five frontend
constraint-chart tests also passed; no frontend source changed in the follow-up.

The running production child is not hot-patched. These follow-up source changes
require a new training process to become active. Previous thirty-case CUDA and
production continuation results remain evidence for the earlier implementation;
they are not claimed as new GPU validation of this follow-up.
