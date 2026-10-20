# MOSS refiner mode migration with Adafactor and explicit truncate

Full continuation reuses the existing width/topology transport for AdamW and
Transformers Adafactor. The CPU matrix changes joint/refiner_only/base_only in
all six directed combinations, grows width6 to8 or explicitly truncates it to4,
and converts topology on native and calibrated external codecs. External
physical codec C/H/W stays fixed while the hidden parent grid is rebound.

Sources first train joint moments. Refiner-only and base-only sources then
train without geometry changes, retaining nonempty parked body/branch history.
The final conversion compares compatible active and parked moments exactly,
resets resized-branch moments, keeps frozen weights unchanged, checks independent
LR groups at every update, and compares complete model/EMA ordinary replay.
A refiner LR factor of0.37 distinguishes the two rate policies. Truncate is
lossy and explicit; these checks do not imply unchanged prediction quality.

Adafactor continuation now validates its algorithm-specific group policy before
state relocation: beta1, clipping threshold, decay rate, parameter scaling,
relative steps, warmup and implementation-specific keys must match. Missing
or foreign keys refuse rather than silently borrowing the current optimizer's
policy. Transformer and torch Adafactor remain distinct state recipes.
Declared component-only slots with no moments have no prior optimizer dynamics;
they adopt the current policy on first activation. This is decided before a
resized branch discards its trained moments, so resizing cannot disguise a
trained source as a history-free slot.

The shared shape preflight requires both row/column factors for a matrix and
a correctly shaped optional first moment. Named full-size moment buffers are
checked individually; one valid first moment cannot hide a damaged second
moment. Negative integration cases cover
both a parked body record and a resized active-refiner record before its
moments would be cleared. Failure checks require no model weight mutation and
an empty destination optimizer state. Public ASGI create/read/edit/YAML uses
existing optimizer, mode, width and truncate fields; no API field/default or
frontend source changes are introduced.

All checks use small local CPU components. CUDA triggers are stubbed and CUDA
must remain uninitialized before and after pytest. CPU Schedule-Free ownership
changes remain explicitly refused. This work does not establish GPU/packed
optimizer behavior, physical offload, BF16/cross-optimizer conversions, official
model quality/performance or browser acceptance. Same-mode SF width/topology
acceptance remains documented in the earlier combined migration audit.

The machine receipt records final XML/log hashes, repeated/failed experiments,
source hashes, distinct accepted case counts and probe capacity:
data/moss_refiner_adafactor_cpu_2026-10.json（非公開証跡）.
The generic EMA dry-run now avoids querying the parameter-name map when no
refiner width migration exists. The census is regenerated after final backend
line changes, since its consumer candidates include source line numbers.

The training census remains410 top-level defaults /450 rows, regenerated from
current sources. UI source review confirms existing Adafactor selection,
shared-schema mode/width/truncate controls and request transport. No new
frontend type-check, production build or browser result is claimed.

Main was read through `f88332a61`. Its delta is the Anima protected production
recovery audit: new finite progress and full named-state restoration were
accepted. No runtime code port is needed, and no owner run, GPU job, monitor,
server or main-checkout source is modified by this work.

Synthetic weights and optimizer payloads are registered before creation in the
shared ignored probe ledger. Settings, source, inputs, logs, XML and reports
remain protected. Newly generated payloads are proposed separately for cleanup;
no fresh deletion authorization is inferred from earlier cleanup approval.
## Accepted CPU evidence

**481 distinct CPU cases passed**: 168 targeted cases in261.55 seconds and
313 shared regression cases in269.61 seconds. The two final runs use disjoint
node IDs; all earlier repeats and failed trials are excluded from that count.
Targeted evidence includes48 learning/replay combinations,8 first activations,
54 moment-shape cases,16 API/YAML cases and42 refusal cases. Shared evidence
covers named/fused optimizer restoration, common and Anima refiners, structural
EMA/depth conversion, existing MOSS migrations, compact/Schedule-Free histories
and census reproducibility. CUDA remained uninitialized in both final runs.

The initial14 red failures established missing factor/first-moment and dynamics
checks. The next two failures exposed partial AdamW moment corruption; the
shared run then exposed eager name-map access in a generic EMA dry run and stale
census source references. History-free first-activation setup preserved the
existing ban on a new zero-branch base-only attach and then exercised actual
component-only slots. All corrections and the intermediate logs/XML remain in
the machine receipt; the final runs have no failed or skipped cases.

After all jobs exited, the fresh cleanup dry run measured7,618 synthetic payload
files /4,816,871,813 logical bytes. It protects9,806 settings, source, input,
log and report files. No deletion was performed. The main checkout retains the
ignored ledger and `local/moss-refiner-adafactor-20261021/cleanup-proposal.json`;
new payload deletion requires owner authorization and another fresh dry run.
