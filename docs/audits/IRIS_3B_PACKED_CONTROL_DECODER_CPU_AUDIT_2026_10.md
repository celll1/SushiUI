# Iris FP8 Control decoder CPU audit (2026-10-11)

## Defect and implementation

The public pipeline packs the active text decoder before entering the Control
context. A Control checkpoint with a dense trained decoder companion previously
failed strict tensor-key restoration against that packed decoder. The first new
E4M3/Standard/ordered-prefix regression reproduced this failure before the fix.

Packed active decoders now use a private request-scoped companion. Its Qwen
language model is constructed on meta, strict dense artifact tensors are copied
into private CPU storage, and original nonpersistent rotary buffers are copied.
The companion is cast to the original compute dtype, frozen, then packed with
the original runtime selection and pinned dequantized text execution policy.
The companion's source decoder identity comes from strict artifact restoration.

Only after construction and conversion succeed are encoder.decoder and, for
references, reference_model.language_model temporarily changed. A finally block
restores the exact original decoder and decoder artifact identity. Borrowed
Vision and original runtime reports/modules/packed storage are not mutated.
Native dense decoders keep the existing disk-backed weight-stash behavior.
Control construction/packing observes request cancellation before publication.
Strict config, multi-Control companion equality and tokenizer contracts remain.

The private companion has no ReLoRA base identity inherited from the old decoder;
that prevents an unrelated ReLoRA adapter from claiming that dense companion as
its recorded base. All construction is CPU-side and meta initialization preserves
CPU RNG. The private companion copies dense tensors before packing, so it still
requires temporary dense decoder RAM. There is no low-peak-RAM or physical GPU
acceptance claim; official-weight RSS/GPU measurement remains pending.

## Implementation table

| Surface | Implemented and bounded CPU evidence | Remaining acceptance |
| --- | --- | --- |
| Runtime FP8 E4M3/E5M2 + dense Standard/LLLite decoder companion | Actual production Txt2Img with native text-only or ordered Qwen prefixes, style and RGB Reference Guide. Exact learned-encoding oracle for both formats. | Official weights/GPU, other operations, all prompts/geometry/topologies/accelerators. |
| Return, cancellation and denoiser failure | Exact original decoder object, packed bytes and identity restored; retained reference parent points back to it; Vision unchanged and baseline encodings reproduced. | Other failure sites, process interruption, all stacked Control/adapters. |
| Prepublication failure | Invalid artifact and cancellation during real conversion leave original decoder, parent, bytes, identity and CPU RNG untouched. | Resource exhaustion and other source/device errors. |
| FP16/BF16 compute with both FP8 formats | Real text encoding matches independently packed learned decoder exactly; nonpersistent rotary buffer values/dtypes match borrowed decoder. | Half-precision ordered-image-prefix combinations and official GPU execution. |

No API parameters, defaults or frontend contracts change. The existing text
encoder quantization selector now works for this Control-companion composition.
The previous frontend static-review receipt still applies; owner build/type-check
and browser acceptance are pending. No server was started/restarted. Main is
untouched. This supersedes only the packed-decoder Control-companion pending gate
in the earlier composition audit, within the subset above.

## Verification

Final related regression: **151 passed in 60.18 seconds**, including 56
composition cases and the existing control_text_artifacts, control_generation,
text_runtime_quantization and reference_generation_api suites. All changed
backend files passed py_compile and API-first real imports. CUDA initialized:
false. The only warning is the existing anyio pytest assertion rewrite warning
from API-first imports. The initial fix passed all 12 ordered
prefix/Control/FP8 success-cancel-error cases. The expanded run passed 40 cases;
12 native-text fixture cases then failed because that fixture directly used the
vendored base encoder, bypassing the product IrisTextEncoder null-cache override.
The fixture now uses the actual product encoder. This was a fixture correction,
not a weakening of runtime behavior or an additional production change.
