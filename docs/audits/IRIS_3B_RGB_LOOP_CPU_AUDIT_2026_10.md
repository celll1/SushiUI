# Iris native float RGB loop CPU audit (2026-10-11)

Scope: dedicated `codex/iris-3b` worktree. Main read-only at `7d24f293`, with
its pre-existing untracked cache unchanged. Owner active-training GET reported
run 176 running. All backend regression/import processes installed CUDA trigger
stubs before API imports and asserted CUDA uninitialized. No servers were
started/restarted, no GPU allocation was performed and no owner frontend
build/type-check or browser acceptance was run.

## Implementation and boundaries

Iris Txt2Img/Img2Img loop_decode none returns the shared opaque latent_id shape,
carrying clean floating RGB rather than a VAE latent. Typed `iris_rgb_v1` metadata
identifies the RGB namespace and geometry. Store/load own CPU FP32 copies;
same-size input hand-offs retain exact float values, including values between
8-bit levels. Resizing uses PIL float channels (nearest/bilinear/bicubic/lanczos)
and clamps to [-1,1]. Full/cheap both publish ordinary RGB images. Input RGB is
model independent and may be used with another Iris model/adapter; it is not a
weight-bound latent representation. Inpaint/input-ID/none refusals and Outpaint
image publication remain unchanged.

The shared 32-entry LRU now also limits retained tensor bytes to 256 MiB.
Oversized single tensors are refused before cache transfer; Iris none requests
preflight their RGB byte requirement before encoding/model execution. Byte
pressure evicts oldest entries. The cache is volatile across restart/eviction,
not a durable artifact or authorization boundary. Cache copies add CPU memory
and GPU-to-CPU transfer cost; the byte limit is not a peak-RSS/VRAM guarantee.

Missing/foreign/damaged Iris IDs return HTTP422 iris_loop_invalid before model
mutation. VAE generation refuses Iris RGB before creating its img2img pipeline.
Actual native solver source pixels retain float precision and strength-zero
identity. API none results skip intermediate output files/thumbnail/gallery;
the final full request creates the ordinary image row. Existing metadata,
progress/cancellation and quantized-GEMM outcome paths are retained.

Cached RGB also supplies prepared-input Control/Guide. RGB Control may reuse
it directly; RGBA mask Control still requires explicit alpha/known-region input.
No mask channel is invented from cached RGB. Style reference capture remains
separate. Packed and residual/hybrid topology use the same target solver.

## Frontend

Txt2Img/Img2Img pass current architecture into LoopGenerationPanel, show the
RGB precision notice, and label Iris float-RGB resize/publication behavior.
A shared pure helper maps native useLoopImage conditions to use_input_image and
clears stale Base64. Native Control/Guide and static style references may use
float chaining. Style Transfer reusing the prior loop image still needs that
image; main and preceding-step lookahead retain cheap/skip-gallery publication.
Legacy architectures retain their previous condition/resize behavior. Existing
queue response handling passes opaque IDs, suppresses image-path lookup for
ID-only responses, and calls Img2Img with exactly one cache ID or image.

Static review covered helper/param types, default inheritance, queue hand-off,
scale/input-mode state, temporary condition-image loading, response narrowing,
missing-cache errors and existing stop/progress/error paths. This does not
prove browser execution. The shared loop dimensions still round/compound
independently of loaded Iris patch geometry; geometry-aware loop dimension
handling remains required work. Training-preview endpoints retain their own
image-only input boundary.

## Verification

Broad CUDA-stubbed CPU regression: **384 passed**, one pre-existing pytest
plugin-rewrite warning, 65.91 seconds. Suites: iris_3b_loop_pixels, generation,
quantized_gemm, reference_guide, style_generation, control_job_api,
generation_memory, fbcache, spectrum and nag. This receipt preceded the final
frontend helper/lookahead update and backend comment cleanup. The numerical
backend source is unchanged after that pass.

Final source: changed backend files/tests passed py_compile and real API,
pipeline, loop/cache imports; OpenAPI parsed with root paths/examples intact.
**44 passed**, 7.67 seconds: all 43 RGB-loop cases plus the frontend Node wrapper.
Actual Node: **12 passed, zero skipped**, including helper nonmutation/source
reuse, stale Base64 removal, next-style image fallback, decode directives, Iris
labels and both panel paths. Both regression processes printed CUDA initialized
False. Training census --check remains 385 options with unchanged classifications.

Evidence includes exact float/alias/storage ownership, independent resize
oracles, malformed/foreign/missing/range/dtype/metadata refusal before model
mutation, byte/entry LRU ordering and oversize preflight, three actual solver
chains, actual public None→None→full PNG/gallery lifecycle, RGB/RGBA Standard/
LLLite + Style + Guide requests, legacy VAE pre-pipeline RGB refusal, packed
floating/INT8/ConvRot/E4M3/E5M2 × native/residual/hybrid storage/repeat-output
parity, actual CPU frozen conductor with Style/NAG, and cancellation without
new cache publication or existing pixel mutation.

## Remaining acceptance

Official-weight GPU quality/performance, physical transfer/full-size memory,
scheduled text-adapter/Control decoder and browser loop acceptance remain open.
Owner frontend build/type-check is pending. Loaded-patch-aware loop dimension
handling and other remaining generation/training parity work remain in
IRIS_3B_DESIGN.md and IRIS_3B_IMPLEMENTATION_PLAN.md; full-task completion is
not claimed by this receipt.
