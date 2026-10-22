# MOSS frontend sampling defaults and metadata replay

Shortened MOSS models previously inherited unconditional skip layer22 from the
42-layer schema default. The API expands omitted options before model dispatch,
so both absent options and a client-serialized default object failed depth
validation. The backend now intersects schema-default lists with actual depth;
nondefault out-of-range lists remain errors. This includes explicitly serialized
lists equal to the schema default, because API expansion has erased omission.
The rule is documented in OpenAPI. No numeric API defaults were changed.
Invalid model-depth overrides now raise the shared client ValidationError.

Sampling controls use each operation's served defaults and the same depth rule
for display, edits and reset. Requests accept partial option objects, while the
schema response has complete defaults; the TypeScript types reflect that
existing OpenAPI contract. No invented defaults are added. Existing non-MOSS
reset effects now also observe late metadata/preset updates, so a known foreign
model cannot retain hidden MOSS-only settings simply because its type did not
change during restoration. Unknown model state still waits for a known type.

External metadata was previously JSON-parsed without validating member types;
a null layer list could crash .join() in the controls. A shared parser now
validates known members, finite numbers, ranges, window ordering and unique
safe integer layer lists, including sparse-array holes. Arrays are copied.
Gallery replay prefers valid moss_image_actual.options and falls back to valid
historical requested options. Invalid optional metadata is discarded. Controls
render safely for malformed legacy local state and expose a reset action.
All four multipart generation helpers reject malformed stored options before
posting, preserve partial/zero/empty-list values and omit unspecified objects.
The standard queue catch clears the busy flag, reports the error, fails the item
and schedules the next; its outer finally remains intact. No cancellation or
server lifecycle behavior was changed.

The baseline isolated type-check/build and44 existing contracts passed. New
runtime tests then reproduced two frontend failures and four backend failures,
showing why compiler success alone did not prove these restored-data paths.
An intermediate build exposed two request-vs-default type errors; separating
partial request types from complete schema defaults resolves them. The existing
12-case component harness initially lacked the new utility import and mode
property; it now loads the real parser, exercises callbacks with served defaults
and checks the new delegation without removing its behavioral assertions.

CPU acceptance covers native short-model txt2img/img2img/inpaint/outpaint,
effective metadata, explicit invalid-depth rejection, native layer conversion,
Full updates/reload and all four real ASGI POST routes with options omitted.
PNG/gallery receipts record the effective empty skip list. Existing atomic save,
thumbnail/DB failure, cancellation and batch-result contracts are included.
The Node contracts exercise real component handlers and actual API helpers with
an isolated HTTP stub; they do not claim a live browser or GPU execution.

Strict standalone TypeScript and the full isolated Next production build run
with installed dependencies, normal lint/type gates and two workers. Outputs
are on the dependency drive; serving .next, ignored environment files, packages
and running servers are not changed. Browser interaction, official GPU
quality/performance and previously unaccepted combinations remain pending.
The machine receipt（非公開証跡） retains
run counts, diagnostic/final log hashes, build reports and cleanup evidence.
Main was read at f88332a61; its unrelated frontend dependency hash was untouched.

## Final acceptance

**67 CPU tests passed with no skips** in the final19.39-second run. Earlier43-
and34-case runs overlap and are excluded from that total. All changed Python
files compile and real API/trainer/Control/changed-test imports pass with CUDA
uninitialized. The unchanged training census remains410 top-level defaults /
450 rows and reproduces from the current source. Strict list type/uniqueness
validation runs before default clipping, so invalid float/Boolean entries cannot
be hidden by value equality with an out-of-depth default.

**49 frontend contract cases and12 dedicated component cases pass.** The final
isolated TypeScript check reports zero diagnostics and exit0; the full Next
production build, including normal lint/type validation, also exits0. Changed
frontend source hashes exactly match the final isolated build snapshot. The
intermediate failed type/build attempt is retained as failure evidence, not
reported as acceptance. Browser operation remains pending.

All verification jobs exited before cleanup. Existing owner authorization was
used for two fresh, hash-checked cleanup batches:1154 synthetic weight/isolated
build files totaling1,727,748,414 logical bytes were removed. The final batch
verifies2292 protected files by before/after hash and preserves all2296 protected
entries, including four dependency junctions.26,717,732 logical bytes remain in
the registered probe roots. Source/configuration/input/log/report evidence,
serving outputs, shared dependencies and main source remain intact; full paths
and both cleanup manifests/results are retained under ignored local storage.
