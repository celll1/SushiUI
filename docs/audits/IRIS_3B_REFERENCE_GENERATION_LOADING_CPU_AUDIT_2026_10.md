# Iris reference bundle generation loading CPU audit (2026-10-11)

> The later [public API/UI audit](IRIS_3B_REFERENCE_GENERATION_API_CPU_AUDIT_2026_10.md) supersedes this receipt's image-prefix transport/native opt-in pending notes. Official GPU and owner UI acceptance remain open.

Ordinary Iris load_components now selects the existing strict reference-capable
loader when a Sushi bundle declares has_vision_encoder=true. Native and learned
text-only checkpoints retain their native path. Single and sharded bundles
restore both dense decoder and learned Vision, processor/tokenizer recipe and
immutable token budget. This supersedes the earlier ordinary-loader refusal.

## Implementation and evidence

The existing reference loader checks the recipe/context, dense Vision/decoder
components and model-conditioning geometry, stages restoration and returns
frozen eval components on CPU. ModelLoader's file and directory Iris branches
already call this public loader. No new API/default or weight format is added.

Generation TE overrides construct a multimodal replacement when the active
encoder is reference-capable. The replacement must match the original semantic
processor/tokenizer/Vision recipe and fixed budget, then receives the learned
Vision plus its own selected dense language decoder. Components/config/default
restore bookkeeping change only after success. Incompatible processor or source
failure leaves the live bundle untouched. Compatible overrides retain the
reference_recipe and default restore returns the exact original encoder.
This requires temporarily holding the old and new dense Qwen components; it is
not a low-memory in-place source switch.

iris_3b_reference_generation_loading_test uses real tiny local Qwen with
DeepStack, actual shared flow optimizer updates to decoder and Vision, complete
single/sharded exports and the public generation loader. Txt2Img/Img2Img/Inpaint
pixels and seed receipts match the pre-save trained owner. It verifies frozen
Vision/decoder, CPU residency, compatible source-switch Vision equality/new
language weights, request generation/default restoration, and mismatched
processor refusal with all owner references/config/bookkeeping preserved.

The first import verification used pipeline before api.routes and encountered
the existing package import cycle; the canonical API-first real import passes.
An initial negative test assumed a legacy processor filename and was corrected
to use AutoProcessor.save_pretrained. Neither production loading nor recipe
validation was replaced by a fixture.

## UI/static boundary and remaining gates

The existing model loader returns type iris_3b and the frontend ModelLoadSection
allows its existing TE control. Pipeline retains the component dictionary, and
TE apply errors become structured Iris request failures. Static review confirms
those paths; no frontend syntax/build/type-check or browser execution was needed
for this backend-only change, and owner browser acceptance remains open.

These operation tests use ordinary text prompts. Ordered image-prefix generation
transport, operation-specific API/UI controls and native-source opt-in remain
pending. Internal reference encoder/shared preview evidence does not prove those
public generation paths. Official full-size GPU, precision/quantization, memory,
quality and wider Control/adapter/U-net combinations remain separate gates.

## Verification receipt

Final combined artifact/loading/native-override/public-generation run:
102 cases passed in 48.12 seconds (one existing anyio rewrite warning).
Compilation and real API/pipeline/changed-module imports run with CUDA stubbed;
CUDA remains uninitialized. Tests use only the repository virtualenv.
