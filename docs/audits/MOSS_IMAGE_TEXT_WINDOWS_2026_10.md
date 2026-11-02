# MOSS text-adapter generation windows (2026-10-18)

The existing LoRA `step_range` now applies to MOSS text-encoder branches as well
as DiT branches. It supersedes the full-step-only generation boundary in the
[text LoRA audit](MOSS_IMAGE_TEXT_LORA_2026_10.md). No new request fields or defaults
were added; OpenAPI describes the existing window's MOSS behavior.

## Execution contract

`AdapterSession` exposes a component-filtered execution signature. Before DiT
residency, `ConditioningTimeline` visits the executed step grid, sets the shared
adapter activity and encodes each distinct text-component state once. Positive,
CFG-negative and NAG-negative embeddings and true-length masks are stored on CPU.
Only the active state's rows are transferred for denoising. Repeated states reuse
their CPU rows; DiT-only transitions do not cause another text encoding.

The shared window rule remains integer-rounded, inclusive bounds on a 0–1000
scale over executed steps. Img2img/inpaint/outpaint use the remaining schedule
after strength truncation. Native snapping, Karras/exponential snapping and
strength offsets share the same schedule preparation/start calculation as the
sampler. A mismatch between precomputed and executed lengths is refused.

The sampler selects conditioning after the session's step transition and before
its model evaluations. Heun's corrector uses the same step state as its predictor.
The full session signature still invalidates Spectrum/FBCache banks, including
text-only transitions. Existing DiT and Control activity is preserved. Training
previews continue using their live, always-active training branches; this change
does not introduce a separate training-preview adapter-window setting.

All text forwards finish before the first denoiser forward. This avoids loading
the encoder beside the resident/swapped denoiser at transition boundaries. Host
storage scales with distinct text states, prompt roles, batch and token length.
No absolute paths or object IDs are written to metadata: `text_conditioning`
records a version, profile count, executed count and per-step profile indices.
The normal saved PNG metadata transport includes this receipt.

## CPU evidence

`backend/tests/moss_image_text_timeline_test.py` covers:

- Independent per-step actual Qwen encoder oracles for LoRA/LoHa/LoKr/DoRA,
  overlapping files, negative strengths, repeated inactive states, ragged batches
  and all three prompt roles.
- Packed Qwen LoRA/LoHa/LoKr transitions and frozen-weight restoration.
- Actual txt2img/img2img/inpaint/outpaint, uniform/Karras/exponential schedules,
  Euler/Heun, direct context oracles and text-before-denoiser phase ordering.
- CFG and NAG switch together; text-only transitions invalidate all three
  existing acceleration modes; DiT-only transitions retain one text profile.
- Cancellation/encoder failure restores adapters and CPU residency; a subsequent
  clean generation succeeds.
- All six flow solvers consume each step's conditional and null rows, including
  Heun's corrector evaluations.

The regression matrix also includes the 65 text-training cases, native runtime,
samplers, production dispatch/PNG metadata, cache lifecycle and architecture-neutral
adapter-session tests. Backend compilation and real imports use the repository
venv with CUDA initialization stubbed, and assert CUDA remains uninitialized.
The regression passed **495 cases**, with **42 CUDA cases skipped**. Supplemental
all-solver (6) and overlapping-window (4) cases passed, for **505 CPU passes**
across these runs. The dedicated timeline suite now has 36 cases. See the
structured receipt（非公開証跡）.

Frontend static review: the existing step-range slider remains available for
TE-only files, component flags and QTE weights retain their existing transport,
and errors/cancellation use the normal generation path. No frontend source or
new UI state was introduced. Owner build/type-check and interactive acceptance,
official-weight GPU memory/performance and quality remain pending.

Full/ReLoRA/Control text-encoder training ownership is still a separate pending
port. Other unsupported MOSS options remain recorded in the implementation table
and [default census](../reference/validation/moss_training_options_2026-10.md).


The later [joint Control/text acceptance](MOSS_IMAGE_CONTROL_TEXT_2026_10.md)
supersedes the Control text-ownership refusal recorded here. Full/ReLoRA text
ownership remains pending.
