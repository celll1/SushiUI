# MOSS packed optimizer age conversion

Shared bitsandbytes/RingBuffer AdamW8bit and Lion8bit conversion now copies
recorded per-owner update ages into either packed destination layout. Missing
legacy ages use an available saved step_count; the RingBuffer result carries a
global fallback alongside individual ages. Existing ages are preserved as saved,
without reconstructing unknown or previously incorrect history. A bitsandbytes
checkpoint does not preserve a separate idle global clock, so a later round trip
cannot promise that historical global count.

Known optimizer identities search beyond a floating small-parameter prefix for
a packed record. Small floating owners retain the existing fresh-init policy;
this change does not quantize or transfer their floating moments. Invalid ages
(negative, fractional, Boolean, nonfinite, string or nonscalar tensor) and missing
required Adam second moments refuse conversion. The common trainer detects a
required foreign layout even when all records float, so failure cannot fall
through into the wrong native loader. Ordinary restore returns its existing
fresh-state outcome; structural continuation raises its existing reset-refusal
error. Native same-format loading and optimizer algorithm-change policy remain
separate.

CPU fixtures exercise both directions, AdamW/Lion, mixed floating prefixes,
explicit and missing legacy ages, exact primary/secondary codes and scales,
metadata and source immutability. Lion has no native global step_count; its
legacy-global fixture injects an explicit synthetic hint. No Lion runtime age
progression change is claimed. Actual tiny-MOSS parameters exercise the real
BaseTrainer named loader with reversed live owner order and native optimizer
load_state_dict. Only RingBuffer CUDA scale placement and extension constant-map
upload are substituted; CUDA stays uninitialized. This proves state transport
and owner mapping, not packed update arithmetic, paging or device transfers.

Retained-refiner preparation still requires the same optimizer class. These
shared loader tests do not relax its recipe or ownership contract, or establish
cross-class Full refiner continuation. Schedule-Free/RAdam format conversion,
physical GPU quality/performance and owner UI acceptance remain pending.

No API field/default or frontend source changes. The implementation census keeps
410 top-level defaults /450 rows. Real API/trainer/Control imports and backend
syntax checks run with CUDA trigger stubs. Frontend semantic review finds no
changed contract/default/state/cancellation/error path; frontend type-check,
build and browser execution are not claimed. Main was read at f88332a61, with
its unrelated frontend dependency hash left untouched; no new U-Net runtime port
was required. Servers, packages and owner GPU runs were not touched.

The first red run predates two fixture corrections: explicit synthetic Lion
global metadata and nonzero differing code patterns. Its failures are diagnostic,
not a count of independently confirmed production defects. The expanded first
regression also asserted the inner ValueError rather than the existing outer
RuntimeError for structural refusal; that test expectation is corrected without
changing the established error contract. Final evidence and retained log/XML
hashes are recorded in the machine receipt（非公開証跡）.

## Final CPU evidence

**283 distinct cases plus13 subtests passed**, with one existing CUDA-only
uint8 native round-trip skipped, in30.76 seconds. The final run includes42 new
conversion/loader/refusal cases, existing Torch AdamW-to-bnb conversion, named
and fused groups, symbolic host-state placement, ordinary/fused RingBuffer
bias correction and legacy ages, MOSS Schedule-Free/packed structural transport,
API initialization boundaries and census reproducibility. Prior diagnostic and
repeated runs are excluded from this total. CUDA stayed uninitialized.

All jobs exited before the inventory refresh and fresh dry run. Under the user's
explicit cleanup instruction,446 synthetic payloads /667,680,664 logical bytes
were removed after validating paths, metadata and hashes. All560 protected
source/config/input/log/report files passed before/after hash verification;
4,755,456 logical bytes remain. The shared ignored ledger marks these roots
cleaned and retains the local proposal/result manifests with full paths and hashes.
The earlier owner-authorized cleanup remains recorded separately:26,632,768,574
bytes removed while preserving configuration/source/log evidence. No new source,
worktree, shared cache or model installation is marked disposable.
