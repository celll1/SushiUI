# Iris ordered reference generation API/UI CPU audit (2026-10-11)

> The later [selective-source audit](IRIS_3B_SELECTIVE_REFERENCE_SOURCE_CPU_AUDIT_2026_10.md) supersedes the duplicate full-decoder promotion cost below. Old PyTorch fallback and official resource/UI gates remain open.

Iris now consumes the existing ordered multipart ref_images field in ordinary
Txt2Img, Img2Img, Inpaint and spatial Outpaint. Positive Qwen image-prefix
conditioning is separate from RGB Reference Guide and diagnostic GT. CFG/NAG
negative branches remain native text-only. This supersedes earlier public
image-prefix generation transport refusal notes.

## Native and learned sources

A native or learned-decoder encoder is promoted to the strict multimodal local
Qwen encoder when nonempty images are requested. Local source/context and native
semantic decoder/tokenizer geometry are validated before owner publication.
The existing decoder module is reused, preserving learned dense weights, runtime
FP8 modules, parameter identity and decoder artifact identity. The discarded
new-source language module is not installed over those weights. Existing learned
Vision bundles retain their fixed processor and token budget.

Promotion is transactional with respect to component/config/tokenizer references;
cancellation after construction leaves the live native owner unchanged. It
currently constructs an extra full Qwen parent before retaining only its Vision
with the existing language module. Peak CPU RAM therefore exceeds steady-state
RAM; official 4B source memory/performance acceptance is pending. The promoted
encoder remains loaded until an override or model reload changes it.

Generation creates owned RGB copies for each conditioning call and closes them
on success/failure/cancellation. Caller images remain usable. Image conditioning
bypasses prompt embedding cache; ordinary native text caching remains. Token
budget/source errors return iris_reference_invalid (422) and do not publish a
PNG/gallery row. Staged models and encoder return to CPU through existing
placement cleanup. No independent external VE path is introduced.

## Public transport and metadata

All four routes already decoded ref_images and passed the ordered PIL list to
the pipeline. Their File defaults now read GENERATION_DEFAULTS['ref_images'];
the OpenAPI inherited binary-array field has the same empty default and updated
Iris semantics. Existing frontend API functions append File objects in order.
Existing prepare_params_for_db and sushi_parameters PNG JSON retain ordered
reference SHA-256 hashes, avoiding raw pixels in metadata. Image/source hashes
are identities, not a complete reference-asset restoration mechanism.

## Frontend static review

All three image panels expose the ordered Iris reference control, including the
Inpaint panel's spatial Outpaint operation. Upload, thumbnail, move/remove and
per-panel temp-reference persistence use the existing image store. The shared
hook reconstructs ordered File snapshots before queueing, reports missing
saved assets and blocks queue creation while upload/reconstruction is pending.
Generation chooses Iris files after fresh modality resolution. A retained empty
Iris snapshot prevents loop steps from inheriting another architecture's legacy
references. Existing useMainRefImages controls decide loop inclusion.

Unique upload tokens, latest rebuild revision, mounted state and an authoritative
error ref prevent stale loads from publishing files or clearing another upload's
busy state. The shared image control preserves its training defaults while
allowing generation labels. No frontend build/type-check or browser acceptance
was run; those are owner gates. Syntax-only TypeScript parsing passed for the
three panels, shared control and new hook. Static review also covered API types,
all four FormData append paths, image queue/loop snapshots and error handling.

## Verification

134 combined CPU cases passed in 33.19 seconds: ordered public generation,
reference bundle loading, training reference preview, native generation,
RGB Reference Guide and text-encoder overrides. Compilation and real API/changed
module imports passed; CUDA remained uninitialized. One existing anyio rewrite
warning was emitted. Eight new API cases span native/learned-decoder and learned
Vision bundles across all four operations, with actual Qwen DeepStack, RGB
sampling, SQLite/gallery, PNG hash-order parity, text-only negative encoding,
order-sensitive embeddings and closed owned copies. Additional cases cover
budget refusal/no publication, learned/native runtime-FP8 decoder identity,
plain-text equality, source cancellation and shared defaults/OpenAPI signatures.

The first eight API failures were a test assumption about the PNG metadata key;
the canonical sushi_parameters key was used for the final receipt. A read-only
tool request encountered automatic-review timeout; its one allowed retry passed.
No server was started/stopped/restarted and the main checkout was not edited.

## Open gates

Official full-size GPU precision/quality/memory, owner UI/build/type-check,
reference-plus-Control/adapter/style/U-net/acceleration compositions, interrupted
reference dataset windows and complete byte manifests remain unverified.
Other-method Vision/reference training, independent Vision source and gradient
routing remain refused. The whole Iris parity goal is still active.
