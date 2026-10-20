# MOSS simultaneous topology and local-refiner width migration

Explicit Full structure transitions can now grow or truncate an equipped local
refiner at the same optimizer boundary. Physical codec contracts remain fixed;
external hidden-grid rebinding uses the existing port. Shrinking still requires
latent_refiner_resize_policy=truncate before module mutation.

Three manifests remain distinct: the original checkpoint, the topology-rebound
old-width branch and the final resized branch. The source runtime view uses the
original declaration; target validation uses the final declaration. Resize
history links both events, preserving earlier lineage and RMS/clock dimensions.
The branch's mapped weight slices and EMA slices survive; all resized-refiner
optimizer moments restart, including parameters whose own shape did not change.
Compatible body/structural moments and cadence remain available by name.

Generic structure state validation checks a resized refiner entry against its
source geometry before discarding it. Structure EMA cleanup leaves these source
shapes for the existing refiner mapper, rather than seeding or deleting the
branch. Missing EMA and invalid source moments remain fatal.

Schedule-Free source z/variance validates against the original refiner shapes.
Its group clocks survive while refiner moments reset. Fresh active structural
owners may have only empty current-shape records; parked source records still
validate before retirement. Ordinary reload can change module registration order:
the saved optimizer is reordered by exact name ownership and bijective averaging
groups before validation. Group split/merge/count changes and unrelated runtime
recipe changes remain refused.

CPU proof uses tiny local components. The Schedule-Free CPU path substitutes
nonquantized optimizer storage; it does not establish packed CUDA updates or
physical transfers. A topology change or truncation may alter the learned
function. Official-weight quality/performance, GPU/offload, other optimizer and
precision products and browser acceptance remain separate.

No new API parameter/default or frontend code is introduced. Existing Full,
refiner width/profile/policy and topology controls are reused. No server is
started/restarted and no package installation is performed.

## CPU results and scope

**179 distinct CPU cases passed**: 23 migration/mode/refusal/API cases in
138.37 seconds and a disjoint 156-case shared regression in 155.27 seconds.
There are 30 new cases including seven ordinary SF group invariants. Existing
Full/LoRA/Control SF, compact Full transitions, native retained-refiner, common
resume, Anima and MOSS partition lifecycle suites pass. The initial four SF
failures and their correction remain in the machine receipt（非公開証跡）.

Actual migration covers native/external codecs, expansion/truncation and
flat/parent targets. All three same-mode Full scopes are checked; source joint
to another ownership mode at this same boundary is not accepted by this matrix.
SF uses the existing nonquantized CPU optimizer substitution in joint mode,
with independent next-update math. Raw training-y reload is distinct from
Schedule-Free evaluation-x generation acceptance.

Backend syntax checks and actual API/trainer/Control imports pass with CUDA
triggers stubbed; CUDA remains uninitialized. The census is regenerated at
410 top-level defaults /450 rows. Frontend controls/defaults/transport were
source-reviewed; no new semantic type-check, build or browser run is claimed.
Main was read through 4d9cb6b64: only the Anima six-arm comparison/protected
production recovery audit changed. Main, its runs and its artifacts were not
modified, and no new GPU work was performed.

All probe jobs exited before inventory refresh. A measured dry run proposes
2,443 synthetic payload files /1,839,176,293 logical bytes; 3,654 configuration,
source, input and log files are protected. No deletion occurred. The ignored
shared ledger and local/moss-refiner-resize-20261021/cleanup-proposal.json retain
the proposal.

Follow-up: [refiner ownership transitions](MOSS_IMAGE_REFINER_OWNERSHIP_TRANSITION_2026_10.md) extends AdamW CPU acceptance to all six directed mode changes with width growth and topology conversion; SF ownership changes remain refused.
