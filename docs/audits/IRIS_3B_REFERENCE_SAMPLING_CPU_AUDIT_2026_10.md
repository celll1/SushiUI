# Iris reference-conditioned internal previews (2026-10-11)

> Current public Full reference/Vision admission supersedes historical refusal notes below; see [the public Full audit](IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md). Other-method, generation and GPU gates remain open.

## Implemented path

Ordered internal reference_image_paths now pass through SampleContext and shared
preview dispatch into actual Qwen Vision prefix conditioning and the native RGB
sampler. Both scheduled and step-zero previews forward the field and publish its
ordered paths plus iris_reference_recipe_sha256 in PNG metadata. The existing
singular reference_image_path retains its diagnostic GT meaning; it is not
implicitly reused as an image prefix. SampleContext's new field is appended to
preserve existing positional image arguments.

The shared [conditioning helper](../../backend/core/models/iris_3b/conditioning.py)
can now own local reference images through the existing validated load_rows
scope, propagate cancellation into the real reference encoder and keep CFG/NAG
negative conditions text-only. Image conditions bypass the text-only generation
cache, including same-path image replacement and reordered images; native
text-only cache behavior remains in place. Preview explicitly disables the cache
because training changes component weights. The helper returns the encoder to
CPU; the preview owner restores its original parent/decoder/Vision modes,
residency and denoiser mode on success or failure.

The source path is
[SampleContext](../../backend/core/training/arch/base_arch.py),
[shared dispatch/publication](../../backend/core/training/base_trainer.py) and
[Iris preview ops](../../backend/core/training/ops/iris_3b_ops.py).
The common helper is reusable by future public generation admission, but the
public generation mixin currently supplies no reference prefix paths.

## Bounded verification

[iris_3b_reference_sampling_test.py](../../backend/tests/iris_3b_reference_sampling_test.py)
uses the real local source loader, real Qwen Vision/decoder, RGB sampler and Full
shared training loop. Only public training admission is substituted. The tests
compare exact positive embeddings to a manual retained-parent reference encoding,
prove order and same-path replacement affect conditioning, compare CFG/NAG
negatives to native text-only encoding, and fail if references access the text
cache. Direct shared dispatch ignores a missing diagnostic GT path while using
separate prefix images. Real scheduled and step-zero previews publish ordered
metadata. Failure cases cover image-token overflow, missing images, cancellation,
Qwen forward failure and sampler failure; independent modes, requires_grad,
parameters, rope_deltas identity, residency and absence of preview gradients
are checked. Existing positional SampleContext arguments remain compatible.

The first combined run passed71 cases in34.24 seconds with CUDA uninitialized.
Expanded verification passed **135 cases in44.15 seconds**, adding Full semantic
resume, generation, scheduled conditioning and text runtime quantization
regressions. All changed backend/test files compiled; real API/BaseTrainer/arch/
ops/conditioning imports completed with CUDA uninitialized. The only warning
was the existing anyio assertion-rewrite warning. After the final PNG Path normalization, the targeted suite passed **10 cases
in5.07 seconds**, including real string/Path scheduled and step-zero publication.
Changed files compiled and real imports again left CUDA uninitialized.

## Public boundary and remaining work

reference_image_paths is currently an internal sample/context field, not a new
REST parameter. No API/default/OpenAPI/frontend change is made in this slice.
Current public sample_prompts remain List[Dict[str,str]], live sample validation
only permits singular image keys, and run-owned upload resolution only handles
those keys. Extending these contracts and frontend controls together is required
before exposing ordered prefix samples. No API/UI acceptance is claimed.

Public reference/Vision training flags, compatible external Vision path/routing,
reference-prefix generation transport/model selection and complete dataset/content
or interrupted-window receipts remain open. LoRA/ReLoRA/Control Vision ownership,
reference/swap/compile/quantized compositions, official-weight GPU quality/memory
and owner build/browser acceptance remain in scope. The full goal remains active.

## Later transport update

The [sample transport audit](IRIS_3B_SAMPLE_REFERENCE_TRANSPORT_CPU_AUDIT_2026_10.md)
supersedes the string-only/singular-only request and upload restrictions above.
Typed ordered arrays, run-owned create/edit/live uploads and frontend preservation
are implemented; public Full admission and new upload/reorder controls remain open.
