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

**Comparison complete; overall acceptance withheld.** The
[preregistered protocol](../decisions/CONCEPT_TAIL_PACKING_VALIDATION_PROTOCOL.md)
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
were collected before the quality/performance controls. No threshold was relaxed.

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
Only unstarted quality/geometry/decode cells were continued; completed arms and
the failed parity diagnostics were not overwritten or retrained.

## Completed equal-exposure quality comparison

All10 comparison children (three quality arms, six geometry traces, decode)
exited0. The validation-only controller finished on2026-10-23 at00:09:36JST,
confirming run185 stopped11148, unchanged params/sample and protected source
hashes. Every arm restored942 named optimizer states with0 fresh, retained the
same topology/precision/LRs, and had positive LLM-adapter gradients and an actual
adapter-content change. All reported training losses and evaluation values are
finite. Each quality arm consumed608 identical occurrence exposures:216 original
updates versus156 packed updates. Ordinary packed batch means are the candidate;
the legacy-weighted arm remains a private diagnostic.

All44 trained images were evaluated at three fixed-noise sigmas. Mean velocity
MSE was0.117177663 for the original,0.117155631 for packed and0.117378697 for
legacy-weighted. Packed/reference ratio0.999811970 and worst per-image mean
ratio1.037463616 meet the preregistered1.05/1.10 quality limits. Legacy-weighted
ratios are1.001715630/1.020071095. These are trained-image denoising controls,
not a claim of long-run convergence, memorization or unseen-image generalization.

The consolidated matrix and all12 original-resolution PNGs were actually viewed:
two trained prompts, a separate portrait and a separate full-body prompt,
seed611809507, Euler40/shift3/CFG3.5. Packed results retain the chibi scene,
framed line drawing, portrait and full-body scene without a visible new systematic
block pattern or collapse. Hair/ribbons, face, pose, framing and background
geometry change between trajectories; pixel identity is not claimed. Thin line
detail remains legible in the framed drawing. Full-body face/hand imperfections
remain in all arms. Four samples from one seed do not establish universal visual
equivalence. The visual smoke gate passes; the failed BF16 gradient gate remains
failed, so **overall rollout acceptance does not pass**.

Saved private raw finals retain the source's native architecture metadata and
inherited11148 header step; their actual216/156 probe updates are in the private
reports. They are not production checkpoints. Generations used the live final
parameters; a fresh-process reload parity check of these private finals was not
performed and is not claimed. No extra GPU cases were added for it.

## Measured update cost and memory

Each row compares equal exposures from the same source and saved moments.
The1024 row is the608-exposure real-image quality run; larger geometries use a
closed48-exposure trace with synthetic spatial inputs and matched per-occurrence
draws. Full forward/backward/optimizer/clipping and the production activation
dispatcher/async2GiB are included. TE/VAE encoding, cache/data IO and sample
generation are excluded. These are single cold, short measurements, not a
production wall-time benchmark or a statistical confidence estimate.

| Geometry | Updates original→packed | Mean s/update | Equal-exposure seconds | Time reduction | Images/s |
|---|---:|---:|---:|---:|---:|
|1024×1024|216→156|2.329→2.980|502.97→464.95|7.56%|1.209→1.308|
|1280×1280|16→13|3.766→4.393|60.25→57.11|5.22%|0.797→0.841|
|1536×1536|16→13|5.288→6.278|84.60→81.61|3.53%|0.567→0.588|
|2304×960|16→13|4.983→5.833|79.72→75.83|4.89%|0.602→0.633|

| Geometry | Peak allocated GiB original→packed | Peak reserved GiB original→packed |
|---|---:|---:|
|1024×1024|24.633→24.635|27.535→26.148|
|1280×1280|29.373→29.376|32.598→31.852|
|1536×1536|35.723→35.714|39.471→38.238|
|2304×960|34.412→34.441|38.289→36.967|

Packed updates are individually slower because they carry more images. Equal
exposure time improves in these traces, with effectively unchanged allocated
peaks; lower reserved peaks depend on allocator history and are not a guaranteed
physical-VRAM saving. The1024 diagnostic legacy-weighted arm took453.24s,
1.341images/s, peak allocated/reserved24.635/26.148GiB; its different loss weights
and a single trace do not make it a preferred production optimizer.

The small quality plan reduces updates27.78%, whereas the full epoch plan reduces
only6.09%. Do not extrapolate the measured7.56% time saving to the whole dataset.
Private clipping history resets identically for20 warmup updates; production
does not persist its running clip scales. Private caption/posterior/noise/sigma
draws are matched per occurrence; production regrouping changes batch RNG draws.
Fewer Adam updates and changed batch means deliberately change the trajectory.

## GPU handoff and final scope

Comparison GPU work was completed before the separate Iris/MOSS main update.
The workers read the live checkout, so main was held until all children exited;
source fingerprints and release criteria are retained privately. This chat has
no remaining GPU work and does not restart any old controller or stop monitor.
Another chat reports separate owner authorization for its own GPU window and
production recovery; this chat does not perform or claim that recovery.

Packing remains unadopted by this work. The BF16/Flash strict parity failure
requires an explicit future decision or further isolated numerical diagnosis;
the FP32 and short quality passes must not silently waive it. No run settings,
production weights or probe updates were published. The scheduled packing-only
follow-up is stopped after final review. Protected source/raw comparisons and
corrected gradient references remain retained for owner review. Superseded
initial gradient output and completed isolated builds are cleanup proposals,
with measured capacity in the private ledger; no file was deleted.
