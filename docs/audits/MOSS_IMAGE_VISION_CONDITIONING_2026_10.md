# MOSS native vision-conditioning foundation

> Standalone generation wiring and local processor installation were subsequently
> added in the [reference-generation follow-up](MOSS_IMAGE_REFERENCE_GENERATION_2026_10.md). Training integration remains outstanding.

This implements the first native image-input/gradient path identified in the
[feasibility assessment](MOSS_IMAGE_VISION_FEASIBILITY_2026_10.md). It is an
internal extension of the shared `conditioning.encode_prompts`, not a released
reference-conditioned training or generation API. Public flags remain refused.

## Internal contract

Callers provide an explicit per-prompt list of PIL images and a Qwen processor
sharing the active tokenizer. No target-image fallback, file/URL fetch, external
encoder or new learned projector is introduced. Image/text messages use the
active tokenizer's thinking-enabled chat template. The processor produces native
patches, grids and modality types; Qwen3.5 consumes them through its own visual
and language stack. No custom rotary or visual-token embedding is substituted.

Processor geometry and special-token IDs must match the model. Every image
packet is validated before any Qwen forward: batch/sequence shape and budget,
static positive divisible image grids, finite pixel-patch geometry, exact image
placeholder blocks, all-valid unpadded masks and matching `mm_token_type_ids`.
Reserved vision tokens in user text and video packets refuse. Image packets
exceeding the budget refuse instead of truncating a visual placeholder block.
Text-only rows retain the original tokenizer truncation behavior and encode
individually; mixed batches preserve true lengths and zero padding.

`requires_grad` controls the same shared gradient context. Qwen's temporary
`rope_deltas` state is restored by identity on success or failure, including when
image and plain-text calls alternate. No model training modes or parameter
ownership are changed by the encoder helper.

## CPU evidence

A real small Qwen3.5 visual/GDN/full-attention stack and a real MOSS DiT are used.
FP32/BF16 reference outputs match direct native Qwen packet execution bit for bit.
Changed reference pixels change conditioning; all-empty reference lists reproduce
the old text-only path exactly. Image/text mixed batches verify padding and masks.

A zero-target MSE probe on the actual frozen DiT output differentiates through
Qwen. Visual-only, language-only and joint ownership independently produce finite
nonzero gradients and update only selected Qwen parameters; DiT parameters remain
frozen. Selected frozen ConvRot language, BF16 and non-reentrant checkpointed
language cases verify visual gradients across the deployed type of conditioner.
These are loss-graph probes, not new shared-trainer job acceptance.

The processor and encoder save/reload through native local component formats.
After one visual update, restoring optimizer moments and taking the next update
produces bit-exact encoder tensors and optimizer state. This does not claim
shared training checkpoint, EMA, RNG or batch-plan restoration for vision jobs.
Malformed/late packets refuse before any model forward; injected forward failure
restores position state. Public vision/reference settings still refuse before
component loading.

The first run had 13 failures because an independently constructed processor had
no chat template (eight refusals passed). Formatting through the existing active
tokenizer removed that duplicate template dependency. The next 21-case and
30-case runs passed before the final packed/checkpoint regression extension.
Final CPU regression: **128 passed, 0 failed, 0 skipped**, including **34 new**
cases. Existing pytest/Pydantic/SWIG warnings remain. No tolerance was relaxed.
Commands, source hashes and logs are in
data（非公開証跡）. Changed backend sources
receive py_compile and real API/trainer imports under CUDA initialization guards.
CUDA remains uninitialized. No server lifecycle or model deployment action occurs.

No frontend or REST field/default changed; frontend checks are not repeated for
this internal path. Existing UI/API source contracts remain unchanged.

## Next integration work

The original objective remains open: paired reference dataset transport and
identity/crop/dropout semantics, local processor assets in the loader, job/API/UI
wiring, visual optimizer/adapter/materialization ownership, exact full training
checkpoint recipes, conditioner caches, matching inference/previews/metadata,
cancellation, Control/guidance composition and official-weight GPU quality are
not implemented by this milestone. The seven corresponding census entries stay
`pending_or_refused`; their evidence now distinguishes the internal foundation
from the missing public pipeline.
