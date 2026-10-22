# MOSS VAE tiling details

MOSS now consumes all four existing VAE tiling fields: vae_tiling,
vae_tile_threshold, vae_tile_mode and vae_tile_global_norm. It uses the canonical
PipelineManager tiling setup and shared context-margin/global-GroupNorm kernels.
No API parameter or default is added. Unknown modes, nonboolean flags and invalid
thresholds refuse before codec execution.

The settings apply to the actual inner codec, including NormalizedImageVAE
boundaries. Channel packing, learned codec alignment, affine normalization and
frame adaptation remain outside the inner decode and are applied once. A context
window uses 16 native latent cells of real neighboring context. Budgets that
cannot accommodate a useful full margin use native blend with the existing
warning; the new metadata reports actual blend fallback rather than treating
an installed context wrapper as proof that a context-tiled decode ran.

Square Diffusers codecs couple a 25-percent blend band to their tile size. If the
latent tile width is not divisible by four, integer rounding can make the decode
row limit disagree with the tile advance. MOSS rounds square budgets down to
four native latent cells, preserving output geometry without exceeding the
requested decode budget. Positive budgets below that minimum refuse. Auto uses
the same per-family default recipe, then the same alignment. Height/width API
codecs retain the shared whole-cell minimum/stride rules. Requested and resolved
budgets are recorded separately.

Context decode requires native use_tiling off to avoid tiling each padded window
a second time. MOSS temporarily enables native tiling for encoder calls and
restores decode flags afterward. Decoder calls also restore their flags after
small-budget fallback, so one fallback cannot poison later context decodes.
Global GroupNorm uses the existing exactly-two-pass kernel only when tiling is
engaged and GroupNorm exists; real Qwen RMSNorm codecs remain single-pass. Batch
statistics remain independent per image under the common kernel's own split.

The request transaction snapshots relevant flags, thresholds, methods and prior
shared wrapper attributes on each underlying codec. It restores exact objects
and attributes after success, errors or cancellation, including preinstalled
Context/global-norm wrappers. Decoder instrumentation hooks are removed. This
occurs before final keep-hot admission, so a retained VAE does not retain a
request's patched methods. The outer normalized boundary and state_dict tensor
values are preserved.

moss_image_actual.vae_tiling records requested settings, configuration/restoration
status and actual inner codec targets. Each target reports resolved budget,
spatial scale, applicability/installation, logical encode/decode attempts,
successful decodes, engaged tiling/global-norm invocations, native blend calls,
context fallback and actual decoder-forward calls. Forward counts include
batch slicing and both global-norm passes. These are request/batch counters, not
independent counts to sum across each saved gallery image. PNG and SQLite retain
the same receipt; effective_warnings is the existing saved warning field.

CPU evidence uses real small Flux2, AutoencoderKL and Qwen VAE modules, FP32/BF16
native codec math, normalized scales 2/8/16, independent explicit common-kernel
oracles and four actual generation operations. The full-context test budget is
384px on an 8x codec; 128px deliberately exercises blend fallback. Separate
below-threshold tests prove exact single-pass identity. The FP32 oracle reuses
identical weight storage before and after wrapper installation: cloning a VAE
can change CPU reduction order through safetensors alignment (one of 998,400
values differed by 1.55e-5 in an earlier independent-copy diagnostic). This keeps
alignment fixed without relaxing numerical tolerance or changing production
weights. Native FP32 uses atol/rtol 1e-5; native BF16 uses .016. There is no claim
that Context and Blend images are equivalent.

Composition includes actual HTTP/PNG/DB results, fallback warnings, drift
reference plus final decode, preinstalled wrappers, hot VAE mode changes and
selected LoRA/Control rollback. Existing generation/drift/override/residency
regressions remain separate evidence. GroupNorm counts and encoder flags are
observed from actual module calls; CPU simulations for GPU keep-hot admission
are explicitly separate from physical CUDA acceptance.

All four frontend panels already send the existing fields; their state,
checkbox/dropdown/number paths, API contracts and queue forwarding were reviewed.
They now explain MOSS rounding and small-budget fallback. Type-check/build,
contract tests and browser status are recorded separately in the
machine receipt（非公開証跡）.

Official-weight GPU memory/speed/quality, browser use and further codec/structural/
precision products remain pending. No GPU or server lifecycle was used. Deployed
weights and main source remain unchanged.


Main 97108ad9e (doc-only native-initialization clarification) was also read.
No executable delta exists beyond the previously inspected f88332a61. The
repeated-parent/native-pooling preservation boundary is recorded in the MOSS
implementation table; these VAE tests do not provide official coarsened-model
output-preservation acceptance. Parallel main work and its existing package
hash modification were preserved.

Final acceptance totals 238 distinct CPU cases, including 65 new tiling cases.
The final source run passes all 154 cases. The earlier 144-case regression has
140 successful cases and four assertions that used warnings instead of the
existing effective_warnings save field; those corrected cases pass in the final
run. Counts deduplicate successful individual IDs, and diagnostic failures stay
recorded. No numerical tolerance or compiler gate was relaxed. Final py_compile
and actual API/trainer imports pass with CUDA uninitialized. UI contracts pass
56 cases, type-check has zero diagnostics and the isolated production build
exits 0. The final formatting-only panel edit emits identical JavaScript to the
verified copy; all four panel comparisons are recorded. Browser was not run.

Owner-authorized cleanup removed 1,366 synthetic-weight/build files totaling
1,624,664,583 logical bytes. All 2,779 protected paths remain, with 2,778 regular
file hashes verified. Five roots retain 10,475,883 bytes of configuration, source,
inputs and logs/reports. Metadata from 1,218 valid weight headers is preserved
in the ignored main local audit directory. Fresh dry-run/removal manifests and
shared ledger/CSV measurements are retained. Deployed weights, worktrees,
shared dependencies and parallel main work were preserved.
