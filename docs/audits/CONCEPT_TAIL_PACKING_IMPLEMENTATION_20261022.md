# Bounded concept tail packing implementation

Owner request: implement the recommended64-source-batch/max4-focus-transition
packing as a common option, verify exposures/order/resume, compare equal-exposure
quality/time/VRAM, then conditionally adopt on run185 with pristine recovery.

## Implemented contract

`concept_tail_packing.py` operates after classification, multiplicity, replay and
background placement. Only compatible focused short batches can contribute.
It prefers the anchor concept, bounds lookahead by original slots/label changes,
checks source predecessors across protected anchors and never duplicates a source
inside a batch. Full/background batches stay intact. Each occurrence keeps its
lazy caption view and original occurrence seed/configuration. Provenance records
original batch/member/BS, assigned label, replay status and source ordinal.
Mixed labels remain explicit per member. Replay/base exposure accounting reads
member provenance rather than a homogeneous batch flag.

Off retains v1/v2 fingerprints and exact plans, including inactive saved values.
Enabled plans use v3 with source state, execution/provenance digest, summary
counts and migration boundary. Batch ledger v3 serializes member provenance.
`remaining` is an explicit, narrow old-to-new transition: only matching source
settings, unchanged dataset/crop/MNT and completed GAS1 without pending gradients
or ledger transition. The entire rebuilt source state is checked before slicing;
completed prefix and named optimizer state remain. A normal v3 restart rebuilds
the saved packing boundary before applying its execution cursor. Other config
changes remain guarded. Existing enabled v3 GAS/ledger continuation is tested.

The four nested options are declared in API defaults, OpenAPI/Pydantic,
TypeScript and the shared training form. YAML/edit/copy preserve the nested
dictionary. Imported inactive options are retained. The form validates integers,
nullable caps and live-caption mode; unsupported architecture refusals continue
through `concept_support.py`. No architecture-specific packer was introduced.

Batch-mean loss, LR, clipping and optimizer ownership are unchanged. Packed
updates are fewer; per-occurrence captions are stable but production batch RNG
draws change. This is exposure preservation, not equivalent sequential Adam.
Logs expose source/execution counts, mean BS, mixed/moved exposures and digests;
the UI explains the two progress axes. No live progress widget or browser
interaction was added or tested.

## CPU and static verification

- The exact saved run185 epoch0 source state (seed1305666193, digest529023a19d55)
  rebuilds unchanged:189969 batches,424286 occurrences. W64/cap4 yields178403
  updates, meanBS2.37824476,21932 moved occurrences and10825 mixed batches.
  Source multiplicities/caption occurrence identities match exactly. Protected
  prefix checks at source cursors7682 and10754 also pass, retaining all remaining
  occurrences without redrawing multiplicities.
- CPU regressions cover source order/predecessors, split3+3 tails, signatures,
  windows/transitions/background anchors, disabled compatibility, public recipe
  roundtrip, explicit suffix guards and exact CPU optimizer/RNG continuation.
  The actual Ming shared loop additionally checks packed ledger/MNT2/GAS3 resume
  for swap and CPU-prefetch encoding. Existing image architecture contracts
  remain covered; this is not official-weight GPU acceptance for every model.
- Original120-regression run passed after repairing two stale test fixtures
  (minimal guidance config; new optional concept properties). Final additions
  include public validation and actual trainer suffix guard. The initially
  expanded Ming checks failed only on hardcoded expected ledger2; updated
  expectations distinguish2/3, and all four Ming runs pass. The final consolidated
  suite passes124 tests, including both packed actual-loop continuations.
- All changed backend modules compile and import without CUDA initialization.
  OpenAPI/default parity passes. Initial sandbox atomic-renames and frontend
  dependency symlink setup were denied; the identical checks passed with the
  required execution permission. No package was installed or compiler weakened.
- Isolated frontend type-check and full Next build exit0. Defaults merging,
  capability gates, disable/restore/edit/copy/submit and validation paths were
  reviewed statically. Browser operations were not exercised.

## GPU and production boundary

**Pending.** The [preregistered protocol](../decisions/CONCEPT_TAIL_PACKING_VALIDATION_PROTOCOL.md)
defines the44-general-image/608-exposure comparison, fixed-parameter partition
gradient test and equal-exposure geometry traces. The44-image selection produces
54 source versus39 packed batches, a deliberately tail-heavy small control.
It must not be presented as the full dataset's6.09% update reduction.

The latest owner instruction limits the remaining work to private comparisons
with run185 stopped. The replacement supervisor owns serialized unstubbed GPU
children and cannot publish comparison weights, change configuration or restart
production. Packing remains off. Source-suffix acceptance alone is not adoption
or learning-quality acceptance. Run184 stays stopped.

Private source, selection/captions, image/latent/weight/optimizer/gradient/build
outputs and inventory remain ignored. No teacher/reproduction material enters
Git. Existing unrelated `frontend/.package_hash` is untouched.

## Owner steering and first GPU diagnostic

The owner subsequently requested leaving run185 stopped after validation to
allow further work. Automatic recovery/adoption/start is cancelled. The first
controller had already accepted an OFF recovery at22:30:51JST after its parity
child failed; a single normal stop was requested at22:32:35JST during initialization
at11148. The HTTP client timed out while the cooperative flag remained pending;
no second stop or forced termination was sent. Stopped/idle/unchanged params and
samples were confirmed at22:42JST. The validation-only continuation has no
run/config/server write API. Run184 remains stopped, and no candidate was adopted.

Source11148 weights,942 named optimizer states and cursor11150 are protected with
hashes. The stopped-source suffix check passes, yielding179394 execution batches
for this migrated epoch while retaining its11150-entry prefix and every remaining
occurrence. Preparation of44 general images/152 occurrence captions completed.

Initial fixed-theta BF16 diagnostics exposed a private scalar-accounting bug:
the partition backward correctly applied `backward_scale`, but its returned
unscaled diagnostic mean was compared without that multiplier. The fixture is
corrected; initial reports are preserved. Separately, the measured all/global
gradient differences were2.40%/5.51%, exceeding the preregistered1% limits with
matching presence. This is **not a pass** and is not explained away by the scalar
fixture. Corrected per-image/scalar BF16 measurements and a separate FP32 control
are being collected before the quality/performance controls. No threshold has
been relaxed and no loss/gradient or quality retention claim is made yet.

## Corrected fixed-parameter diagnosis

Both precision diagnostics completed using the same protected source and942
restored named optimizer states, with no fresh state. At1280-square, corrected
BF16/Flash loss sums are10.2278332710 and10.2280292511: absolute difference
0.0001959801 exceeds the1e-4 limit. All/global gradient relative L2 differences
are2.38838%/5.51056%, also exceeding1%. Gradient presence matches throughout.
Per-image loss changes are small (maximum relative change about0.00011), which
does not satisfy or replace the gradient gate.

The separate FP32/native-SDPA control passes: summed losses10.245001792907715
and10.245001792907713, all/global gradient relative L2 differences0.000703%/
0.001774%, with942 matching gradient tensors and positive global reference
squared norm0.01550918. This supports the intended fixed-parameter batch-weight
identity. Precision and attention backend changed together, so the comparison
does not isolate BF16 rounding from Flash/kernel selection. It does not turn
the failed production-precision gate into a pass, nor imply identical sequential
Adam updates after regrouping.

The first quality child exited before any training update because its private
adapter-content check passed GPU tensors to a CPU-only hash helper. The fixture
now copies detached state to CPU for hashing, preserving parameter residency and
optimizer ownership. Its failure reports and both parity diagnostics are retained.
Only unstarted quality/geometry/decode cells are being continued. Equal-exposure
quality, measured speed/VRAM and actual visual acceptance remain pending; run185
remains stopped11148 with unchanged parameters and samples.
