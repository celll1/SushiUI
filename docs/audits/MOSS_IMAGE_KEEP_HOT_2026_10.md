# MOSS keep-models-hot generation

The existing keep_models_hot option now reaches MOSS DiT/Qwen/VAE phase
placement through the shared residency budget and bookkeeping. Default false
keeps normal offload. Eligible successful queue items retain components for the
next item; the last dispatched item releases them. The common queue records a
fresh next-item flag at dispatch. The outpaint processor applies it only when
the live model is MOSS; other architectures and legacy items retain their original
parameters. Its existing request builder sends that flag.
No API parameter or default is added.

Admission checks the combined bytes of eligible components that are not already
resident under the exact current key, using the shared CUDA free-memory/headroom
guard. CPU inference and active block-swap streaming keep nothing. CPU text
encoding excludes Qwen. Active adapter or Control rollback excludes DiT and Qwen
because releasing an adapter session can restore different underlying objects;
the read-only VAE remains eligible when the guard permits. Auxiliary Control and
external VE modules still offload normally. Retention is an optimization and does
not reuse prompt embeddings, sampler state or adapter factors across requests.

The identity extends the shared model/LoRA/quantization key with actual component
objects, Qwen override and target device. Bare cuda targets resolve through the staging .to() operation;
indexed CUDA tensor placement is checked without querying CUDA in CPU probes.
Changed objects or override paths evict
both current and previous retained module objects before staging. Previous
objects use weak references: a restored/replaced snapshot can be moved to CPU
without becoming an extra owner after model unload. Generic GPU release also
enumerates retained objects no longer in active slots, so a VAE/Qwen override
cannot hide its old GPU snapshot from training admission or explicit release.

Text timeline and encode/denoise/decode phases honor the admitted placements.
The outer generation boundary handles validation and early-return failures as
well as normal sampler errors: every exception/cancellation forces full offload
and clears residency, even if adapter/compile cleanup itself failed. A successful
passthrough retains only valid existing residents. Compilers/conductors and
adapter rollback finish before the final residency record is committed. Pending
CUDA allocator cleanup happens after the final keep/offload decision.

`moss_image_actual.keep_hot` records requested/enabled status, retained, reused and
staged component names, invalidation, budget, exclusions and the effective reason.
Final state is written before the caller saves PNGs and gallery rows. This is
component placement metadata, not a promise of faster generation or measured
physical VRAM savings.

CPU acceptance uses actual small MOSS/Qwen/VAE generation and live HTTP/SQLite/
PNG persistence. A narrow policy seam substitutes CUDA eligibility and explicit
free-memory values while tensors and operations remain on CPU; tests compare
cold/warm/repeated/queue-end image bytes, component state, budget and ownership.
Native modes, VAE/Qwen swaps, LoRA/Control, validation, cancellation, cleanup
failure, passthrough and force-release paths are covered. Bare/indexed CUDA
placement uses device-tagged fake modules without CUDA API calls; native gated,
Parent, hybrid, Parent-hybrid and ConvRot models also reproduce cold image bytes.
Outpaint preparation errors, post-decode reconciliation errors and cancellation
after decode have their own full-offload boundary. Existing reference,
packed/adapted streaming and override regressions run separately. Physical GPU
transfers, official-weight residency speed/memory and browser operation remain
unverified.

Current free system RAM was approximately 9 GiB while inspecting the official
Base/SFT 42-block dim3072 models and shared Qwen conditioner. A full official
CPU model load was therefore not attempted. This resource observation does not
substitute for official-weight acceptance; existing native GPU evidence remains
in its own earlier audit. No GPU, server lifecycle or deployed weights are changed.

Final machine evidence（非公開証跡） records tests,
frontend checks and owner-authorized probe cleanup. Main remains read-only.

Final acceptance totals 234 distinct CPU cases, including 36 new keep-hot
cases. The 222-case broad regression and 40-case final boundary/census run overlap;
counts are deduplicated. The final source has py_compile plus real API/trainer
imports, with CUDA remaining uninitialized. UI contracts pass 56 cases, final
type-check reports zero diagnostics and the isolated production build exits 0.
Source review, type/build and browser status are separate; browser was not run.

Owner-authorized cleanup removed 1,470 synthetic-weight/build files totaling
2,036,096,015 logical bytes. All 2,833 protected paths remain with 2,831 regular
file hashes verified. Six roots retain 18,943,369 bytes of configuration, source,
inputs and logs/reports. Metadata from 1,170 valid weight headers is preserved
under the ignored main local audit directory, alongside fresh dry-run/removal
manifests. Shared ledger and CSV measurements are refreshed. Deployed weights,
worktrees, shared dependencies and main source were preserved. Main remains at
f88332a61 with its pre-existing frontend/.package_hash modification untouched.
