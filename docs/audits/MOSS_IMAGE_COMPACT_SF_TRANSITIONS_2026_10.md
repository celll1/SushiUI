# MOSS Schedule-Free Full structure transitions

Schedule-Free can resume a training-y Full checkpoint while explicitly removing
or resizing compact fine-state regions. Both ordinary source checkpoints and
paired depth-carried checkpoints use the same averaging-history checks. Existing
API controls are used; no new defaults or frontend code are introduced.

## State migration

Before discarding any structural slot, validate its original z/variance layout,
finite values, precision policy and source tensor geometry. The Full transition
receipt captures structural shapes before modules are rebuilt. Carried sources
also retain their bound source shapes and recipe. Source global counters must
match the saved optimizer-update boundary; group/global averages must be finite
and nonnegative and the source must remain in training-y mode.

The existing Full named-state classifier retains compatible native/structural
slots, removes retired owners and clears resized/fresh structural moments.
Current optimizer IDs and ordered names are rebuilt afterwards. Each live group
must map to exactly one source averaging group, with no source group reused.
Group count changes, merging, splitting or inventing averaging histories refuse.
All group policies are then checked by the existing Schedule-Free validator.

Keep k, step_count, each group's weight_sum/lr_max and surviving z/variance
exactly. New structural slots start empty and join their established group's
clock; they do not reset its averaging history. The migration receipt separately
records group correspondence, removed records and reset/fresh moments. Original
source state files are never rewritten.

Legacy carried markers without structural_shapes use geometry captured from the
actual loaded source. New markers must agree with that geometry. Four carried
positive cases and one legacy fixture pass the final compatibility rerun; its
first fixture rewrite dropped embedded VAE tensors and was corrected to retain
every original tensor. Both diagnostic and successful logs remain recorded.

## CPU acceptance

The CPU receipt（非公開証跡） records tests,
source corrections and hashes. Actual Full runs cover ordinary and carried
sources, compact flatten/width changes and RAdam off/on. RAdam sources advance
far enough to exercise nonzero rectification. Immediately after restore, compare
surviving slots and averaging clocks; independently compute every next y, z and
variance update. Saved ordinary continuation requires exact model/group-clock
agreement without the transition flag.

Negative cases exercise nonfinite/negative averages, counter mismatch, malformed
or nonfinite source fine slots (including branches about to be removed), and
unsupported group split/merge/count changes. Existing compact AdamW/Adafactor
carry, ordinary Schedule-Free depth carry and Full structural transitions are
regression checked. Backend files pass py_compile and real API/trainer imports
with CUDA triggers stubbed; CUDA stays uninitialized.

These checks use the established CPU nonquantized optimizer substitution. They
do not establish physical CUDA, packed optimizer-state behavior, official MOSS
quality, VRAM or speed. Other grid/codec/precision/offload combinations and browser
acceptance remain pending. No server lifecycle action, package installation,
frontend rebuild or official-weight mutation is performed by this change.

## Windows export durability

A combined regression exposed a transient WinError 5 while publishing the
Schedule-Free evaluation bundle. Training correctly reported a failed periodic
save and continued, but the requested intermediate checkpoint had only weights,
so strict later resume refused the missing optimizer. Directory publication,
backup and rollback now retry Windows access/share/lock errors 5/32/33 only,
with four attempts and a total 0.35-second backoff. Other failures still raise
immediately. Deterministic transient/persistent/rollback tests preserve weights,
RNG and the old bundle through the existing rollback path. The intermediate
replay test requires both state and optimizer sidecars before copying them;
it does not silently substitute a later checkpoint.

Latest distinct acceptance outcomes: 90 passed, including 17 new transition
cases and 4 new export-lock cases. The final targeted regression has 52 passed.
The initial four-case carried-only diagnostic was expanded to eight ordinary/
carried positive cases; its refusals and the later transient-save failure remain
in the receipt. No failed current acceptance case is omitted.

New probe proposal: 2,073 synthetic payload files / 2,546,677,573 logical bytes;
3,124 source/configuration/log files protected. The shared ignored ledger and
`local/moss-compact-sf-20261021/cleanup-proposal.json` retain the measured dry run.
No new probe deletion occurred.
