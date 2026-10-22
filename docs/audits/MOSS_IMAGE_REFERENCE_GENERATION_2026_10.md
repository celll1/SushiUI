# MOSS native Qwen reference-image generation

Follow-up: [native Full vision training](MOSS_IMAGE_VISION_FULL_2026_10.md) now implements visual ownership through live references. Any visual-update refusal below records this audit's original scope; visual adapters and external VE routing remain open.

This wires the [internal native image encoder](MOSS_IMAGE_VISION_CONDITIONING_2026_10.md)
into standalone txt2img, img2img, inpaint and outpaint. It uses the existing
`ref_images` multipart input and adds no request field or API default. Reference
quality is experimental: the released MOSS checkpoint is text-to-image, and this
is a local extension using its Qwen visual/language stack, not an upstream
reference-quality claim. Public vision/reference training remains outstanding.

Follow-up: [live native reference training](MOSS_IMAGE_REFERENCE_TRAINING_2026_10.md) now connects frozen-vision dataset conditioning; vision updates and reference caches remain pending.

## Conditioning and lifecycle

All uploaded references are snapshotted as RGB and applied in order to each
positive prompt in the batch. Negative and NAG-negative branches stay text-only.
The existing token budget includes complete image placeholder blocks; excess
budgets refuse instead of truncating image tokens. Text-adapter execution states
are encoded separately before DiT residency, so TE step windows also re-encode
the image-conditioned context. Existing CFG/NAG and Control paths are reused.

`moss_image_actual.native_references` records ordered pixel hashes/dimensions,
processor file/effective identities and provenance, positive-only branch scope,
and whether encoding executed. Zero-strength/black-mask edit shortcuts report
`encoded=false`. The text timeline records per-row reference counts. Existing
HTTP persistence hashes uploaded inputs and retains native receipts in PNG and
replay JSON; raw image objects are not serialized into metadata.

Failure/cancellation uses existing adapter/residency cleanup, while the native
encoder restores temporary M-RoPE state. Requests without references do not load
processor assets. Missing/corrupt/incompatible assets cause a validation error
for a reference request; subsequent plain-text generation remains usable.

## Local processor assets

`tools/install_moss_reference_processor.py` consumes only a local Qwen
`config.json` and `preprocessor_config.json`. It compares the complete declared
visual geometry, binds active tokenizer special tokens, saves resolved image
processing settings with SHA256/provenance, validates the result and atomically
publishes an immutable two-file bundle. Identical repeats are idempotent;
different existing bundles refuse replacement. There are no downloads in the
runtime loader or installer. The library's required video-processor object is
constructed for type compatibility; input packets still reject video data.

The default destination is `reference_processor/` beside the active tokenizer
directory. The loader is lazy and uses that current path each request. Native
component resolution moved to the existing lightweight locator module, preserving
its loader import interface, so the configuration CLI avoids importing the
pipeline/model implementation. A cold subprocess forbids CUDA calls and proves
that native installation neither imports those modules nor creates a context.

Example, using compatible local config files:

```powershell
venv/Scripts/python.exe tools/install_moss_reference_processor.py --model <PRIVATE_PATH> --source <local-config-directory> --source-info <source.json>
```

The supplied deployment uses Qwen/Qwen3.5-9B revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, whose visual config matches the
installed MOSS conditioner. Only its
[model config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)
and [image processor config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/preprocessor_config.json)
were fetched; pinned model-card metadata verifies Apache-2.0. No additional model
weights were fetched or loaded. The two-file **1,315-byte** bundle is installed at
`<PRIVATE_PATH>`, shared by Base and SFT. The
processor SHA256 is
`5468e4f9141be072610c778e4b5f920ce0bfbd764bc60ed233905d32283ecf28`.
Deployment checks inspect configs/hashes only, with CUDA forbidden.

## Verification scope

New CPU tests cover installation/hash/idempotence/refusal and staging cleanup,
all four operations under cfg1/ordinary CFG/NAG, native-Qwen context equality,
metadata/residency/state cleanup, missing assets/budget/cancel recovery,
floating/packed-Qwen TE step windows, native Control composition, the cold CLI
and skipped-encoding metadata. Eight real ASGI upload cases exercise all four
routes with gallery and skip-gallery persistence, checking each saved PNG.

The initial run failed because Transformers requires a video-processor instance
even for image-only calls. The constructor was fixed without permitting videos.
A negative fixture was corrected to mutate the active model/tokenizer contract,
rather than an irrelevant token ID in the source preprocessing config. Earlier
exploratory runs are excluded from final counts. No tolerance was relaxed.
Final acceptance: **143 CPU passed, 0 failed, 0 skipped**, including **33 new**
cases. Frontend contracts: **203 passed**; standalone type-check and isolated
production build both exited 0. Existing pytest/NumPy/SWIG warnings remain.
Commands, source hashes, deployment receipts and separate frontend
results are in data（非公開証跡）.

Four UI panels expose native reference selection. Existing first-three-panel
upload/clear/persistence/loop paths are reused; Outpaint freezes its own File list
at enqueue and uses the existing multipart serializer. Source review covers model
visibility, typed file transport, queue capture, cancellation, error display and
schema defaults. Type-check and isolated production build are separate from the
Node contract suite. Live browser checks are not claimed.

## Outstanding work

Reference/vision training still needs per-item dataset pairing/augmentation and
dropout semantics, optimizer/adapter/materialization ownership, exact trainer
continuation, conditioner-cache recipes, scheduled previews and UI/API enablement.
Its flags remain refused and the seven corresponding census entries remain
pending. Official-weight reference quality, physical GPU memory/speed/transfers,
live browser and unlisted style/cache/codec/Full/structure combinations remain
unaccepted. Main remains `bd1c3f094`; no server lifecycle action occurred.
