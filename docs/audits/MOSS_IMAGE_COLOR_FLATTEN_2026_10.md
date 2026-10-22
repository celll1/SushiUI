# MOSS CFG contract and decoded Color Flatten

## Implemented behavior

MOSS ordinary CFG was already consumed by the native flow sampler, but the
architecture feature loop omitted `cfg` from its supported set. Consequently
the API could warn that guidance was ignored and capability-driven frontend
controls could be hidden. The table now agrees with the existing math. HTTP
schema checks, nondefault-warning checks and different actual CFG predictions
verify the positive contract; no guidance equation or default changes.

Existing `color_flatten_strength` is now connected to MOSS's decoded RGB through
the shared `flatten_chroma` implementation. MOSS validates an integer in
[0,100] before decode. Processing occurs before mask composition/outpaint source
paste, so protected pixels remain exact. Zero retains the old quantization
expression without filtering. A synthetic RGBA decoder case verifies untouched
alpha and reset-to-zero behavior; it does not establish every RGBA codec's GPU
acceptance. No sampler, model weight or training objective changes.

`moss_image_actual.postprocessing.color_flatten` records requested `strength`
and actual `applied`. Zero-strength edits and black-mask passthrough keep the
original pixels without decoding/filtering and record false. JSON/DB retain
requested strength for replay, while the flat PNG compatibility chunk is omitted
when MOSS explicitly did not apply it. Gallery shows `(not applied)` in that
case. Its parser accepts structured/JSON-string receipts, preserves requests
and treats malformed/legacy status as unknown rather than inventing a result.
Existing saved files and warning histories are not rewritten.

OpenAPI documents the operation order, requested versus effective metadata and
positive CFG capability. Its two stale quantization schema-list examples and
one sample unsupported reason are synchronized with the served values. This
makes no new MOSS runtime-INT8/quantized-GEMM claim.

## Evidence

The initial 17 new CPU cases all fail on the old implementation. The first
implemented regression passes 85; adding four actual POST image-mode checks and
filter-exception recovery yields **90 passed**, including 22 new cases. It
covers one/two-image batches in all four native manager modes, the shared RGB
pixel oracle, protected pixels, synthetic alpha, strict bad strengths,
passthrough, PNG requested/effective metadata, schema/CFG behavior and recovery.
Public edit/outpaint HTTP routes retain their existing single-output boundary.
The Ming shared-filter and prior seed/results regressions also pass.

An additional capability/privacy run reports **87 passed / 12 failed**, plus
109 passing subtests. A separate archive of unchanged HEAD `4bfb0b473` reproduces
all 12 shared quantization failures with identical names and messages. Syncing
OpenAPI examples resolves two; the final shared command reports **31 passed /
10 failed**, plus 109 passing subtests. Its ten remaining messages exactly match
the baseline subset: Ming loader/layout/adapter/runtime-hook coverage and a
SenseNova Linear-site scan. These broader commands exit nonzero and are not
reported as successful full-suite checks. This patch neither suppresses nor
repairs those unrelated checks.

The additional command's 34 privacy/cost cases all pass against an explicit
read-only supplied DB: 34 saved test PNG metadata records including applied and
passthrough states, plus one synthetic path/prompt/warning row. The DB hash is
unchanged after testing; no production gallery is read or modified. Training's
410-default / 450-row census remains byte-equivalent after current CLI
regeneration, including assessments and consumer references.

Changed Python compiles and actual API/trainer imports run under CUDA guards;
CUDA remains uninitialized. Frontend contracts report **18 passed**; isolated
no-emit type-check and production build both exit 0 using existing dependencies.
Frontend source review covers all image panels' shared CFG capability reader,
slider range, request/reset behavior, masks, errors and requested/effective
metadata display. No browser operation, server lifecycle, GPU compute, model
download or package installation is performed. Official-weight GPU quality and
remaining combinations stay unaccepted. Counts and hashes are in the
receipt（非公開証跡）.
After all parent/CPU worker processes ended, six existing fixture/archive/data roots were inventoried as literal workspace tmp children, checked for reparse points and removed (about 0.6 GB); two other named pytest roots were absent. Logs/XML, privacy fixture provenance, baseline comparison and isolated frontend reports remain. No deployed model or original gallery data was removed.
