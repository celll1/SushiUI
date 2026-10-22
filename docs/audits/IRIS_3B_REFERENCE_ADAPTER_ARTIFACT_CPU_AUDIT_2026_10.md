# Iris image-prefix adapter artifact CPU audit (2026-10-11)

## Implementation and release boundary

Image-prefix LoRA export now has an optional strict
`sushi.iris.reference_adapter` v1 declaration. Reference-enabled adapter owners
record the exact image processor/tokenizer/Vision recipe, token budget, frozen
Vision parameter precision and a SHA-256 fingerprint of Vision tensors at that
recorded precision. Frozen Vision is required to be in eval mode; trainable or
training-mode Vision cannot be silently omitted from an adapter artifact.

The existing adapter save path adds this metadata before writing the file.
LoRATrainer validates it before base/topology/adapter restoration. A reference
resume cannot discard or introduce reference selection, omit the declaration,
change precision, or swap Vision/processor/tokenizer/budget. Legacy native runs
retain their existing metadata and resume behavior.

Generation's actual Iris mixin now passes its conditioning encoder to the shared
adapter session. Reference declarations are checked before installing branches.
Multimodal encoders must match the full recipe and frozen Vision fingerprint.
Native text-only encoders need the same native caption/tokenizer contract; there
is no Vision computation in that request. Image-prefix requests promote the
native encoder before adapter installation and therefore take the full check.

Vision fingerprints normalize candidate storage to the recorded FP32/FP16/BF16
precision. This permits precision-equivalent frozen tensors to be recognized,
but does not promise numerically identical execution at a different compute dtype.
Vision is hashed without changing weights or modules. It is not copied into the
adapter file. An adapter trained on a learned Vision base therefore requires that
matching base for image-prefix generation; an unrelated native Vision is refused.
Dense Vision training remains a Full-only capability at this stage.

**Public reference-image LoRA admission remains pending.** The API capability
surface, pre-load method guard and frontend still refuse reference-image LoRA.
This commit supplies the artifact/identity foundation, not a public training
completion claim. Next work must connect actual shared LoRA training/sample/latest
continuation, semantic state receipts, native generation budget negotiation,
API/default/OpenAPI admission and frontend paths before removing that guard.

## Implementation table

| Surface | Implemented and bounded CPU evidence | Remaining acceptance |
| --- | --- | --- |
| Frozen Vision image-prefix LoRA artifacts | Six algorithm/decompose pairs, transformer-only/text-only/mixed component ownership, actual tiny Qwen/DeepStack image-prefix flow updates, export and exact frozen Vision preservation. | Public shared trainer lifecycle/admission/UI and official-weight GPU. |
| Generation from exported adapters | Exported branch application matches an independently trained model's two-step Euler/CFG-3 RGB tensors within 3e-5 relative/3e-6 absolute tolerance, with original decoder modules restored. | Public multipart API recipes, native custom-budget negotiation, all sampler/style/Control/U-net/accelerator compositions. |
| LoRA weight/moment continuation | Real LoRATrainer.load_checkpoint plus copied optimizer moments yields an exactly matching next image-prefix loss and branch update for all 18 component/family combinations. | Full runner latest/batch/RNG/pending-GAS receipts and process interruption. |
| Admission of mismatched artifacts | Changed Vision, processor or budget refuses generation/resume before branch installation or weight mutation. Missing metadata or reference-selection changes refuse resume. Strict version/hash/dtype/duplicate/extra keys are rejected. | More malformed/source error cases, all stacked adapters and legacy migrations. |
| Vision precision and ownership | FP16/BF16 fingerprints survive equivalent FP32 storage; trainable or training-mode Vision is rejected at capture. | All precision combinations and actual GPU memory/performance. |

No endpoint parameters/defaults or frontend behavior change in this foundation.
Existing defaults remain in param_defaults.py. Training option census counts and
public reference-LoRA refusal are unchanged. No server was started/restarted.
Main was not edited; official GPU, frontend owner build/type-check/browser
acceptance and the wider integration goal remain open.

## Verification

Related regression: **140 passed in 76.92 seconds**, including 32 new artifact
cases plus lora_text_training, text_adapter, reference_composition and
relora_artifacts. A final additional native text-only reference-adapter boundary
case passed in 0.80 seconds (32 deselected): matching caption contract executes
without Vision and changed prefix IDs refuse installation. The changed test passed
py_compile and real import again. All changed backend modules passed py_compile
and API-first real import; CUDA initialized: false. The only warning is the
existing anyio pytest assertion rewrite warning from API-first imports. The initial run had 28 passes and one fixture
failure: the processor mean was a tuple, so the test needed assignment of a
modified list instead of in-place tuple mutation. No production recipe check was
weakened. Repository-venv CPU checks include py_compile and API-first real imports;
CUDA trigger stubs protect the owner's GPU context.
