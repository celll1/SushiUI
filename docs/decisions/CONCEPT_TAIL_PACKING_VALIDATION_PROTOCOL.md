# Bounded concept tail packing acceptance

The owner authorized the common W64/max4-transition implementation, equal-exposure
quality/performance comparison, and conditional adoption on run185. Run184 stays
stopped. No private comparison update is promoted. See the
[design](CONCEPT_TAIL_PACKING_DESIGN.md) for the ordering and loss semantics.

## Before GPU work

Preserve an immutable stopped run185 checkpoint, named optimizer and training
state with hashes, params and sample configuration. Use one cooperative stop and
one comparison supervisor. Never stop another GPU job or restart a server directly.
Register probe outputs before creating weights. CPU tests must preserve the exact
source occurrence multiset, caption identity, per-source order, full/background
anchors, compatibility signatures, window/boundary bounds and deterministic resume.
Off retains v1/v2 behavior and fingerprints. A mid-epoch enablement requires explicit
`remaining`, GAS1, unchanged MNT/source plan and no pending gradients or ledger/crop
transition. Subsequent resumes retain the original completed-prefix boundary.

## Private equal-exposure comparison

Use 44 real run185 training images with categorized raw caption token `general`:
eight selected character concepts and background, all native 1024-square buckets.
The small plan uses the same multiplier/focus/background rules with an explicit
include list and minimum1. It has152 occurrences,54 source batches and39 packed
batches. Four identical passes give608 exposures:216 versus156 updates. This is
a remainder-heavy stress control, not the6.09% reduction of the full dataset.

All arms start at the same production checkpoint **and saved named AdamW8bit
moments**, native Anima16ch/stride8 velocity, D2048,6F16C6F+SDXL-like+CNN256+
adaptive_parent_v1. Body LR7.5e-7, LLM adapter enabled at2e-7, FP32 masters/BF16
compute, Flash and token_grid24 stay fixed. No optimizer duplicates are allowed.
The private running per-parameter clip scale is initialized identically with20
warmup updates because production does not serialize that scale. Global clip1
and factor8 apply. This is a controlled comparison with a stated clip-history
limitation, not an exact replay of the production optimizer trajectory.

The three arms are existing batch means, packed batch means (candidate), and
packed sum(loss_i/original_BS_i) (private diagnostic only). Caption/teacher
posterior/noise/sigma are matched per occurrence in this experiment. Production
continues to use its batch-scoped RNG; regrouping changes individual draws while
preserving the sampler distribution. No teacher/reference enters pure T2I sampling.

Evaluate all44 training images on fixed noise not used for updates at sigma
.125/.5/.875. Candidate mean velocity-MSE must be <=1.05 times the reference and
each image's mean <=1.10 times reference. All losses, updates and adapter gradients
must be finite, with actual adapter updates. Generate two trained prompts and
separate general portrait/full-body prompts with identical seed611809507, Euler40,
shift3,CFG3.5. Actually inspect the matrix for new collapse/block artifacts or lost
concepts before accepting. Numerical gates do not override a visual failure.
Retain raw final weights; never select initialization or a best state as trained
success. These short controls cannot establish convergence, rare-concept retention
or generalization over the full training dataset.

At fixed parameters, six matched1280-square inputs compare two original BS3
means against packed BS4/BS2 with scales4/3 and2/3. Loss difference must be <1e-4
and all/global-adapter gradient relative L2 <=1%, with matching gradient presence
and positive global reference norm. This verifies batch-weight accounting and
the existing trained partition adapter; ordinary candidate optimization is
deliberately a different sequence of Adam updates.

Report full update time, images/s and allocated/reserved peaks for the608-exposure
1024 comparison. Also compare closed equal-exposure16-source-batch traces at1280,
1536 and2304x960, using the production dispatcher/async2GiB/no batch reduction,
trained global adapter and identical input draws. The extremes are taken from
newly formed full batches in the actual run185 plan. Keep cold-start/short-trace
limitations explicit; do not call plan-count reduction a measured wall-time gain.

## Production boundary

After all GPU children exit and actual numerical/visual acceptance, change only
the nested packing options in run185's saved YAML. Preserve model, optimizer,
source cursor, datasets, sample config, LR, head, topology and all other settings.
Use the API backend restart once while all training/generation is idle if its
loaded schema is stale. New Python training processes load the checked code.
The common transition checks the rebuilt entire source state before slicing the
completed prefix. Global steps remain update counts; no automatic LR or moment
rescaling is performed. Planned future counts may change.

If comparisons fail, keep packing off and resume the pristine source. Start
acceptance alone is not completion: require new finite top-level updates beyond
the stopped step, named optimizer restoration without fresh tensors, intended
packing receipt and unchanged other settings/samples. Preserve an explicit owner
cancel/stop instruction. Yield long waits to a verified scheduled follow-up.

Only code/text enter Git. Selection, captions/paths, teachers, renders, latent,
weights, optimizer and inventory remain ignored and disk-accounted.
