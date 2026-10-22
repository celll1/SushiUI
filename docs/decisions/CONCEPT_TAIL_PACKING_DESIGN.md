# Bounded packing of concept-batch remainders

Status: common implementation added; GPU learning/performance acceptance and
conditional run185 adoption pending. The owner requested preserving concept-focused
order as far as possible while combining compatible remainders across concepts.

## Recommended first candidate

Build the existing occurrence plan first, then pack only its short focused
batches within fixed windows of64 original batches, crossing at most4 original
focus-label boundaries. Keep every original full batch and every background
batch intact and in their original relative order. Prefer the anchor's concept
when filling a remainder, then take the oldest compatible other concepts.
Do not duplicate a source within one batch or reverse a source's occurrence order.

This is a conservative first candidate for later GPU/learning validation, not a
claim that BS4 can be reached everywhere. On the exact run185 epoch0 plan it
reduces updates6.09%, from189969 to178403, with all424286 exposures retained.
Mean BS increases2.2334->2.3782; substantial singleton groups still remain.
The full-epoch [utilization audit](../audits/RUN185_BATCH_UTILIZATION_20261022.md)
records why unrestricted same-bucket packing and strictly local concept order
are competing constraints.

## Placement and invariants

The architecture-neutral flow is:

```text
existing concept classification / focus segments / multiplier / replay / background
    -> immutable source occurrence plan
    -> bounded remainder packing
    -> execution plan with per-member provenance
    -> existing conditioning, forward, loss and optimizer owners
```

The packer does not redraw multiplicities or add new sample occurrences. An
occurrence retains its source identity, epoch, kind, index, segment, stable ID,
seed, assigned concept and caption-processing configuration. Source multiset
equality, including base/multiplier/replay distinctions, is mandatory. A short
residual at the window/epoch end stays short; no padding, extra repetition,
drop-last or cross-epoch borrowing is allowed.

Compatibility is the full native `concept_batch_key`, not only width/height:
reference status, `_concept_batch_signature`, native Ming signatures and other
architecture-declared semantic constraints remain binding. A new architecture
must declare any batch-wide task, conditioning or loss constraint before it is
eligible. Existing image-path support/refusals remain authoritative; this design
does not add video/audio/native-loop support by omission.

## Deterministic algorithm

1. Number original batches and their occurrence members. Partition the original
   batch axis into fixed windows of W entries; W counts source batches, never
   already-packed batches. CPU metadata is buffered, not W batches of GPU pixels.
2. Put only focused batches smaller than target B into compatibility-keyed queues.
   Full batches and all background batches are protected anchors, including short
   background batches. Never take a member out of a protected batch.
3. Scan the original window in order. Emit protected anchors unchanged. For a
   remaining short batch, anchor at its oldest unconsumed member. Fill first from
   the same concept and then from FIFO-compatible remainders in this window.
4. Reject a candidate if its source is already in the new batch, its preceding
   occurrence has not yet been emitted, or it crosses more than the configured
   focus-boundary limit. Background entries do not increment the boundary count.
   A boundary is a change between non-background labels in the source plan;
   a limit4 means at most4 such transitions, not necessarily4 distinct concepts.
5. Emit that batch at the anchor's source position, then continue. At the end of
   the window flush any remaining partials without looking into the next window.
   All ties use original member order and canonical keys, not set iteration.

No member moves earlier by more than W-1 source-batch positions. Members may be
pulled forward; original full/background anchors retain their relative order.
This does not preserve the original optimized-update number, since some source
batches disappear after merging. Source occurrence order is checked across
protected anchors too: a later repeat must not jump ahead of its earlier copy in
an untouched full batch. A per-source predecessor check is necessary for this.

Keep original background placement as a source-plan property. Do not reapply
`background_interval` to the shorter execution plan, which would change cadence
again or introduce/drop background exposures. Some relative focus/background
timing within the bounded window necessarily changes.

## Offline comparison on run185

The private CPU prototype rebuilds the same saved epoch0 plan, seed1305666193,
with full state/digest equality. Each candidate checks all424286 occurrence IDs
exactly once, compatible members, no repeated source in a batch, per-source
exposure order, unchanged full anchors and unchanged background anchors.
All8 candidates pass. No image is decoded and CUDA remains uninitialized.

| Candidate | Updates | Mean BS | BS1 share | Update reduction | Focused exposures in mixed-concept batches | All exposures moved |
|---|---:|---:|---:|---:|---:|---:|
| Existing plan | 189969 | 2.233 | 45.52% | -- | 0% | 0% |
| W16, no boundary cap | 186010 | 2.281 | 44.16% | 2.08% | 2.62% | 2.06% |
| W32, no boundary cap | 183075 | 2.318 | 43.04% | 3.63% | 5.17% | 3.32% |
| W64, no boundary cap | 177654 | 2.388 | 40.78% | 6.48% | 9.87% | 5.45% |
| W64, boundary cap2 | 182469 | 2.325 | 42.85% | 3.95% | 5.65% | 3.59% |
| **W64, boundary cap4** | **178403** | **2.378** | **41.08%** | **6.09%** | **9.25%** | **5.17%** |
| W128, no boundary cap | 168201 | 2.522 | 36.45% | 11.46% | 17.20% | 8.86% |
| W256, no boundary cap | 155321 | 2.732 | 29.96% | 18.24% | 26.20% | 13.30% |

For the recommended candidate, moved occurrences advance a median17 source
batches, p9546, maximum63; crossed focus boundaries have median1, p954 and
maximum4. All57933 original full batches remain intact, as do all16130 background
batches. These counts overlap:16034 background batches were already full.

Removing same-concept preference in uncapped W64 changes the result by only3
updates (177651 versus177654), so retaining that preference costs little in this
dataset. Larger windows provide more packing but visibly weaken temporal focus.
Mixed-batch share or dominant-label concentration is not a quality-retention
measurement. The table measures planner arithmetic, not GPU runtime or learning.

## Exposure counts and learning semantics

Explicit per-image exposure counts remain unchanged, including the total3-5
focused exposures and single-pass background. Caption occurrence identity/seeds
can remain unchanged too. A mixed batch must have each member's own caption,
conditioning, reference and loss mask; the anchor's concept must never replace
other members' tags or conditioning.

Current noise/timestep/CFG RNG isolation is batch-scoped through
`occurrence_batches`. Regrouping changes that batch key, so the current mechanism
does not preserve bitwise noise/timestep/null draws per occurrence. The sampler's
distribution, stratification and MNT contracts must remain valid. Exactly
preserving individual draws would require a separate per-occurrence trace/seed
design, with explicit handling of batch stratification; caption determinism alone
must not be described as full stochastic parity.

The initial implementation candidate should retain normal per-image loss and
batch-mean reduction, without automatically increasing LR or multiplying loss
to compensate for fewer updates. This reduces the incidental extra influence
of old BS1 tails and mixes concept gradients in some updates. Both effects may
weaken acquisition of rare concepts despite identical occurrence counts. Explicit
concept priority through multiplicities and mostly intact temporal focus remains,
but learning equivalence is not promised.

For a private control, store each occurrence's original batch size n_i. At fixed
parameters, `L'_k = sum(loss_i / n_i for i in packed_batch_k)` preserves the summed
old-batch objective and unclipped gradient mass across an epoch, including when
an old remainder is split across new batches. A synthetic linear-gradient check
using exact integer weights12/n_i passes for every CPU candidate. This is an
accounting identity, not a real-model gradient/quality test.

That control can sum up to4 old batch means into one new update, increasing
gradient scale and changing clipping. Dividing each new batch by its own weight
sum does not preserve the old epoch objective. Multiplying the summed control by
U_new/U_old preserves the epoch-average objective instead of its sum. None of
these restores sequential Adam updates at different parameter values. Legacy
weighting is therefore an experimental A/B control, not an untested default.

Run185 uses accumulation1/MNT1, so the candidate makes6.09% fewer optimizer
updates for the same epoch exposures. Adam moments, clipping and parameter
trajectory change; do not invent moment-state transformations or automatic
linear LR scaling. For its current constant LR the displayed LR value can stay
unchanged. Nonconstant LR, warmup, sample/save frequency and stop criteria must
explicitly distinguish optimizer updates from cumulative exposures/source
progress. Never silently reinterpret existing step-valued settings.

## Shared implementation surface

Proposed settings under `concept_batch_order` are `tail_packing_mode`
(`off`/`bounded_window`), `tail_packing_window_batches`, and nullable
`tail_packing_max_focus_boundaries` (null unbounded;0 crosses no focus boundary).
The first validation candidate is64/4. Future actual defaults must live only in
`TRAINING_DEFAULTS`; off must keep the current v1/v2 plan, config fingerprint and
stochastic behavior unchanged even when inactive values are retained.

Enabled packing requires a versioned plan/ledger with both source-plan digest
and execution-plan digest, packer version/parameters and per-member provenance:
original batch, assigned concept, segment, source order and original BS. Current
`ConceptBatchPlan.labels` has one label per batch and cannot truthfully represent
a mixed batch. Replace downstream homogeneous-label assumptions with explicit
member labels; do not create a synthetic "mixed" concept or relabel members.
Replay selection stays upstream on the source plan. Exposure counters continue
to count original per-item concept memberships and successful passes.

Use the existing capability owner and architecture signatures. API changes are
OpenAPI-first, with defaults/schema/YAML/copy/edit/frontend types and capability
refusals updated together. The UI should show before/after planned updates,
mean BS, moved exposures, mixed-concept share and the two progress axes. It must
state that counts are preserved while optimization order/updates can change.
No API/frontend/backend production changes are made by this design study.

The follow-on implementation adds these controls to the API, defaults, YAML and
training panel. `tail_packing_resume_policy` defaults to `epoch_boundary`;
`remaining` explicitly enables only an unchanged, unprocessed source suffix at a
completed GAS1 boundary. Plan v3 records both source state and execution digest,
member labels/replay/original BS/source ordinal and the fixed migration boundary.
Off still produces the exact saved v1/v2 run185 source state. The
[acceptance protocol](CONCEPT_TAIL_PACKING_VALIDATION_PROTOCOL.md) owns the GPU
gates and finite-comparison limitations. The historical prototype table above
remains a CPU measurement, not a measured learning or wall-time result.

## Resume, validation and rollout gates

An existing run must not silently apply a new plan version to its old batch
cursor. Safest initial enablement is a new run or an explicit epoch boundary.
For a future owner-authorized mid-epoch transition, protect the completed source
prefix, convert only the unprocessed occurrence ledger, carry named optimizer
state unchanged and save the transition mapping/digests. Pending gradients require
a compatible completed accumulation boundary; never drop them to enable packing.
Persist the new execution cursor and occurrence ledger so lookahead cannot
duplicate a pulled-forward exposure on resume. No live mutation of run185 is
authorized or performed here.

Required checks before implementation acceptance:

- Deterministic CPU plans for W boundaries, source repeats, partial3+3 splitting,
  expired queues, sparse buckets, background anchors, signatures and mid-window
  save/resume. Preserve source order across protected full batches and assert the
  exact source multiset, not just total item count.
- Mixed-label caption/reference routing, occurrence caption seeds, CFG/timestep
  contracts, weighted-control gradient identities and exposure/replay accounting.
  Non-independent batch operators or unsupported native loops need explicit
  behavior, not assumed per-image forward equivalence.
- Real GPU memory/speed for newly formed BS4 shapes, particularly rare aspect
  buckets that previously only ran BS1, with actual global adapters, activation
  dispatch and clipping. Fewer updates is not a measured wall-time speedup.
- Equal-exposure-budget learning controls: existing plan, W64/cap4 normal loss,
  and private legacy-weighting control. Compare concept acquisition, general
  samples, loss, gradient statistics and peak memory; report both images/s and
  optimizer updates. Equal-update comparisons have a different exposure budget.

The CPU study does not satisfy GPU or learning acceptance. At the final read
(2026-10-22 20:28 JST), run185 continued at9140/loss0.089937225 with unchanged
params. No stop, new training, server restart, candidate promotion or automation
was requested. Only this design and text links enter Git; private source indexes,
reports and scripts remain ignored and inventory-accounted.
