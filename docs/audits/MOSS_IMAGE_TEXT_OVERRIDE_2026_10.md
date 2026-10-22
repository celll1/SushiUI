# MOSS per-generation Qwen override

The existing `text_encoder_path` API and shared model workspace selector now
reach MOSS Qwen3.5. A local encoder directory, exact standalone safetensors file
or selected safetensors shard index is supported with adjacent config.json.
The existing strict MOSS text loader handles floating and INT8 ConvRot tensors;
selected files are passed directly instead of silently loading canonical sibling
weights. No remote code, downloads, new API parameters or defaults are added.

Preflight compares the actual original conditioner with the candidate config.
Hidden width must match the MOSS caption projection, vocabulary size must match
the loaded conditioner, native processor visual geometry and image/video special
token IDs must agree. The loaded tokenizer object is retained. If a candidate
also provides tokenizer assets, their complete digest must match the original
source. Missing supplied tokenizer fields do not imply an interchangeable new
tokenizer: this operation exchanges weights only. Matching shape does not prove
that new weights produce the conditioning distribution expected by the DiT or
its adapters; quality still needs evaluation.

The replacement is staged locally on CPU at the original encoder's floating
compute dtype and frozen in eval mode. Loading runs inside a CPU-only RNG fork:
Qwen initialization otherwise advances global CPU RNG even when final weights
are assigned from saved state. Strict state loading rejects missing/unexpected
keys and nonfinite floating tensors. Validated replacement tensors are aligned
using the existing MOSS CPU alignment helper. Only a completed replacement is
published. First original ownership survives A-to-B-to-index selections;
clearing restores the same original object. A second load failure restores the
original before the existing warning fallback continues. Other architectures'
TE restoration branches retain their behavior.

All four operations record requested/effective path, applied component selection,
model type, hidden/vocabulary sizes, precision and tokenizer_replaced=false in
`moss_image_actual.text_encoder_override`. Applied describes selection, including
passthrough operations that need no encoding. Existing PNG redaction hides local
paths while local gallery DB parameters preserve full restoration paths. The
original model's training provenance stays original; this receipt identifies the
active conditioning override.

Native image references use the selected Qwen and the original matching processor
and tokenizer. The actual generation adapter session receives the selected Qwen
object; its existing shape, source-identity, ownership and asset checks remain in
place. Saved Full/Qwen and packed adapter regressions provide bounded compatibility
evidence, not acceptance of every trained-source/precision/adapter combination.

The candidate endpoint recognizes actual Qwen3.5 config geometry for directories,
standalone files and shard indexes. Its TE-only scan reaches shared/text_encoder
and indexes without changing the VAE scan surface. Parts belonging to a multi-file
index are not advertised as standalone complete encoders. Candidate listing is
configuration discovery; strict runtime loading remains authoritative.

The shared selector allows MOSS in its parent enable gate and recognizes Qwen3.5
candidates across shared architecture labels. Selected values remain visible
while scanning, missing or filtered out. Failed candidate fetching is distinct
from an empty successful scan. Clearing submits null explicitly; no transient
fetch result silently resets parent state. Component handler tests cover these
states. Source review, node contracts, isolated type/build and browser evidence
are recorded separately.

Deployed Base/SFT Qwen configs (hidden width 4096, vocabulary 248320) also pass
the real preflight gate without loading official tensors. This is config-only
evidence and does not accept full official-weight generation.

CPU tests use real small Qwen/MOSS/Flux2 components, native references, actual
four-operation managers, real ASGI endpoints, SQLite and PNG persistence.
They compare selected tensor bytes and conditioning results, independent direct
encoder generation, original-image restoration, repeated selection, malformed
config/state, nonfinite data, tokenizer identity, cancellation and
HTTP 400 refusal before output persistence. Floating comparisons use FP32
atol/rtol 1e-5 and at most one uint8 code difference, with exact source/selected
state and restored original output checked separately. No prior test's numerical
tolerance or compiler settings are relaxed.

The machine receipt（非公開証跡） records final CPU,
frontend and artifact evidence. Py_compile and actual API/trainer imports run
with CUDA initialization stubbed and assert it remains uninitialized. GPU
quality/VRAM/speed, browser operation, official-weight full generation and remaining
conditioning/adapter/source cross-products remain pending. Main is inspected
read-only at f88332a61, preserving its pre-existing frontend/.package_hash change.

Final acceptance totals 246 distinct CPU cases, including 44 new override
cases, a 210-case broad generation/reference/adapter/Full regression, an 80-case
candidate/component-switching regression and final HTTP/census reruns (overlap
counted once). The initial three RNG-isolation failures remain in diagnostic
logs. Frontend contracts pass 54 cases, final type-check has zero diagnostics,
and the final isolated production build exits 0. Browser operation was not run.

Owner-authorized cleanup removed 1,558 synthetic-weight/build files totaling
2,936,564,407 logical bytes. All 3,130 protected paths remain; 3,128 regular file
hashes match. The six roots retain 18,517,009 bytes of configuration, source,
inputs and logs/reports. Metadata from 1,187 weight headers/fixtures is retained
under the ignored main local audit directory. Nine intentionally malformed H3/
SD/SDXL dummy candidate fixtures have explicit header-read errors recorded instead
of fabricated metadata. Fresh dry-run and removal manifests, source hashes and
shared ledger/CSV measurements are preserved. Deployed weights, worktrees,
shared dependencies and main source were preserved.
