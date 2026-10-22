# Run185 batch utilization

The owner requested the actual BS distribution, the role of concept/bucket
remainders and their effect on training efficiency, without stopping run185.
No production configuration, model, optimizer or server was changed.

## Evidence and reconstruction

Run185 uses configured BS4, gradient accumulation1, MNT1, character concept
ordering, minimum8 items/concept,8 base batches/focus segment, and uniformly
drawn total exposures3-5 per focused image. Background is interleaved every8
focus batches; explicit replay is off. Bucketing uses1024/1280/1536 families,
maximum fitting resolution and32-pixel alignment. Activation dispatch permits
offload but disables batch reduction. These are planned short batches, not
BS4 updates reduced to BS1 by the optimization introduced in the prior audit.

CPU reconstruction uses existing raw dataset indexes and the production
`build_concept_batch_plan`/image bucketing logic, epoch0 and saved seed1305666193.
The accepted result exactly matches every saved plan-state field, including
classification hash, sample counts,189969 batches and digest
`529023a19d55d707e33aed540ee486a4ab4fba9601862dd49b7b49b77c70cd2f`.
The same digest is present before and after the shared-partition resume.

The first private reconstruction omitted the training Gelbooru tag supplement
and failed the identity gate; its distribution was not accepted. Loading the
same supplement as caption preprocessing restores exact identity. The accepted
analysis bypasses the API/trainer package initializers and asserts CUDA remains
uninitialized. No image is opened, no tensor/model is loaded onto a GPU and no
training work is launched. Output contains aggregates and per-batch geometry,
not images, captions, image paths, model weights or teacher reconstructions.

The exact plan maps global step1-7681 to zero-based batch0-7680. The interrupted
batch7681 was passed by the saved next-batch cursor7682, so resumed step7682
maps to batch7682. The mapping also agrees with the later saved8000 cursor8001.
All702 independent saved spike-batch records agree in dimensions and BS, with
zero mismatches. This permits distribution/timing analysis over all recorded
steps rather than only gradient-spike-selected steps. The read-only observation
found run185 running/training at8876, finite loss0.1535229385; params still
exactly match the pre-stop snapshot.

## Distribution

The observed resumed interval is7682-8876,1195 updates. The full epoch is a
deterministic plan, not a completed epoch or a stochastic forecast.

| Actual BS | Observed resumed updates | Observed share | Full-epoch planned updates | Planned share |
|---|---:|---:|---:|---:|
| 1 | 651 | 54.48% | 86480 | 45.52% |
| 2 | 192 | 16.07% | 30594 | 16.10% |
| 3 | 63 | 5.27% | 14962 | 7.88% |
| 4 | 289 | 24.18% | 57933 | 30.50% |

Mean actual BS is1.9916 in the resumed interval and2.0561 in the initial7681
updates. Full-epoch mean BS is2.2334:424286 image exposures over189969 updates.
Of these,154304 are base occurrences and269982 are additional focused exposures;
these are not424286 unique images.132036 updates (69.50%) are short. Planned
capacity utilization is55.84% of four slots/update, leaving335590 slots unused.
This is a batching statistic, not a claim of55.84% GPU compute utilization.

| Cohort | Image exposures | Updates | Mean BS | BS1 updates |
|---|---:|---:|---:|---:|
| Focused characters, base pass | 89980 | 41076 | 2.1906 | 19047 |
| Focused characters, added exposures | 269982 | 132763 | 2.0336 | 67402 |
| Background | 64324 | 16130 | 3.9878 | 31 |

Background packing fills99.70% of slots, versus54.76% for focused base and50.84%
for added exposures. Ordinary spatial bucketing alone is therefore a small
source of underfill here; character grouping and exposure subdivision dominate.

| Resolution family | Planned updates | Mean BS | Slot utilization |
|---|---:|---:|---:|
| 1024 | 94804 | 2.3109 | 57.77% |
| 1280 | 30415 | 1.9375 | 48.44% |
| 1536 | 64750 | 2.2590 | 56.47% |

## Why remainders proliferate

`concept_batch_order._make_batches` first separates a character's items by
`concept_batch_key`: spatial dimensions, reference status and any architecture
signature. Each group is sliced into at most4 items and its remainder is
retained. Remainders are neither dropped, padded nor pooled across characters.
`min_items_per_concept=8` is tested across the character, not within every
spatial bucket, so it does not ensure four compatible images/batch.

There are4209 eligible character concepts and119 spatial/reference buckets.
The realized concept/bucket-or-background groups number31637;17584 (55.58%)
contain only one distinct source image. Those cells account for70126 exposures.
If the same source is forbidden twice within one batch and concepts/buckets
cannot mix, those exposures cannot be filled with other compatible images.

The multiplier also operates within each8-base-batch segment. It makes separate
compatible batches for each exposure index rather than concatenating all
exposures and packing once. All focused images get indices0-2, about two thirds
get index3, and one third get index4. As these later rounds become sparse,
mean BS falls to1.9081 at index3 and1.5658 at index4. The latter has12587 BS1
updates among19132 updates. Total exposure count is3-5, meaning2-4 additional
exposures beyond the base occurrence.

## Measured efficiency effect

The exact reconstruction removes the geometry-selection limitation of the
previous spike-only speed analysis. Existing TensorBoard loss-event wall times
are used, with SQLite extras for per-step F/B peak allocated memory. Initial200
and first50 resumed updates,100-step debug/save boundary residues0/1 and gaps
over30 seconds are excluded. Conditional-only examples are selected, and
exact shapes are chosen by the largest minimum BS1/BS4 sample count in each
family, not by the largest speedup.

| Exact shape, resumed run | BS1 s/update | BS4 s/update | BS1 s/image | BS4 s/image | Image throughput ratio | Sample counts BS1/BS4 |
|---|---:|---:|---:|---:|---:|---:|
| 832x1152 | 1.0832 | 2.7608 | 1.0832 | 0.6902 | 1.569x | 43 / 34 |
| 1024x1440 | 1.3792 | 4.1147 | 1.3792 | 1.0287 | 1.341x | 16 / 9 |
| 1248x1728 | 1.8730 | 6.1006 | 1.8730 | 1.5251 | 1.228x | 33 / 29 |

Short updates are faster per update but slower per image. Weights, optimizer
state and loop/conditioning overhead still exist for each BS1 update. Lower
peak memory by itself is not evidence of better throughput. These are
observational event-interval medians with different images/noise/captions;
they do not establish a controlled speedup from changing the batching policy.
An interval includes the previous optimizer/loop tail and the current
preparation/conditioning/F-B, not exact full-update boundary timestamps.

BS1 is not gradient accumulation toward an effective BS4 here: accumulation1
and MNT1 apply an update for each short batch. Batch-mean losses give each
image coefficient1/BS within its update. Consequently remainders affect
per-image weighting, gradient noise and optimizer/LR progress per image as well
as runtime. Repacking into full batches would change update counts and training
semantics; preserving exposures alone does not preserve the optimizer trajectory.

## Bounds on improving packing

For each compatible group with source multiplicities `c_i`, a lower bound on
updates without duplicating a source within a batch is
`max(ceil(sum(c_i)/4), max(c_i))`. Summing these bounds preserves all424286
exposures and distinguishes spatial grouping from concept/segment constraints:

| Retained grouping constraint | Lower-bound updates | Maximum update-count reduction vs189969 |
|---|---:|---:|
| Concept + segment + bucket | 184928 | 2.65% |
| Concept + bucket | 179717 | 5.40% |
| Bucket only, concepts may mix | 106138 | 44.13% |

These are packing bounds, not measured wall-time savings or accepted conversion
plans. They relax ordering and may not retain current focus/background cadence.
They count source identity as `(dataset_unique_id,image_path)`, not image-content
deduplication. If repeated occurrences of the same source are allowed together,
the capacity-only concept/bucket bound is116827, but such a policy changes
within-update diversity and optimizer semantics. It is a separate design choice.

Pooling tails solely inside the existing character/segment does not recover
most empty slots. Larger gains require relaxing concept separation, accepting
multiple differently conditioned/noised exposures of the same image together,
or redesigning accumulation/update accounting. None was enabled by this audit.
Run185 continues with its existing settings; the prior completed monitor remains
paused. The private CPU reports are inventory-accounted and retained for review.

The owner subsequently requested a design for mixing only compatible remainders
while preserving concept focus. The [bounded tail-packing design](../decisions/CONCEPT_TAIL_PACKING_DESIGN.md)
contains an eight-condition CPU comparison on this exact plan, exposure/order
invariants, loss/schedule tradeoffs and future validation gates. It is not enabled
in run185 and does not replace the measurements or constraints above.
