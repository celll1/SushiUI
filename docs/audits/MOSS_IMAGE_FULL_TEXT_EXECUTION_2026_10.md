# MOSS Full Qwen packed-backbone execution (2026-10-18)

This extends Full Qwen/EMA acceptance to a frozen packed DiT. CPU verification only; the GPU was neither polled nor used.

| Surface | Implementation / evidence | Boundary |
|---|---|---|
| Training arithmetic | Full TE fixes remaining frozen ConvRot DiT/caption layers to activation-dtype decoded-weight matmul in both grad and no-grad forwards; independent physically materialized-weight oracle | INT8 quantization loss remains; no activation-quantized W8A8 equivalence claim |
| Export / load | `moss_dit_execution`, format `convrot-decoded-weight-v1`, binds every remaining ConvRot path; validated before any execution flag changes | Missing marker preserves legacy native inference; existing files are not silently upgraded by generation |
| Precision | FP32/BF16 live and EMA artifacts reload with identical corresponding forward outputs and text features; packed codes and FP32 scales retained | Precision-matched comparisons; changing output precision is explicit rounding |
| Continuation | Execution policy is part of the strict runtime recipe; ordinary and MNT2/GAS4 checkpointed Full TE/EMA continuation | Saved optimizer/runtime/settings required; old recipe without the policy cannot claim exact continuation under the new teacher computation |
| Inheritance | Loaded policy persists into frozen-Qwen derivative training; Full physical materialization removes the now-redundant declaration | Source checkpoint still defines the execution policy; ordinary unmarked Base/SFT inference is unchanged |
| Generation | `moss_image_actual.checkpoint_execution` records native or decoded-weight policy; txt2img/img2img/inpaint/outpaint use the loaded policy | Dynamic ReLoRA adapter execution receipts remain separate; official-size GPU/quality pending |
| Validation | Malformed JSON/schema, unknown/duplicate/empty target lists, and changed execution flags refuse; single-file and sharded load covered | No new API flag or default |

The pre-fix CPU reproducer used the same frozen packed DiT, Qwen features and input under grad/no-grad. All 48 output elements differed, with maximum absolute difference **0.0014935135841369629**. `ConvRotInt8Linear.forward` previously decoded weights when inputs required gradients but used activation-quantized W8A8 for no-grad generation/teacher/preview. New Full TE runs choose one static decoded-weight policy, including the stop-gradient teacher, and serialize it. The policy retains packed storage; weights are decoded transiently at execution.

BF16 testing also exposed an independent storage defect: ordinary module dtype moves converted ConvRot `weight_scale` buffers to BF16. The Full writer preserved the live scale dtype, producing an artifact rejected by the strict FP32 scale loader. `ConvRotInt8Linear._apply` now moves scales to the requested device while preserving their original FP32 bits, including nested dtype moves. Casting an already-rounded BF16 scale back to FP32 would not repair it. Other buffers/parameters follow the requested transform. This shared correction does not select a different quantized forward policy for other architectures.

Generation metadata is appended to the existing actual-execution record and displayed by the existing image-detail JSON view. Frontend API types, metadata transport and viewer were statically reviewed; no new UI state, input, cancellation or default was added. Owner build/type-check and live UI acceptance remain separate.

No server was started or restarted. The main checkout was left untouched. Overall MOSS integration remains active: official-weight GPU acceptance, memory/throughput, convergence/quality, owner UI/build and remaining option cross-products are still pending.


Verification covers **202 distinct passing CPU cases**, including **31 dedicated packed-execution cases**, and 53 CUDA-only skips. The first regression run passed 198 cases with two new fixture failures: LoRA/Control incorrectly requested the Full/ReLoRA-only materialization flag. The option was restricted in those fixtures, without relaxing production validation. Targeted follow-up passed all six derivative/preview/legacy-recipe cases, including the two corrected failures and two newly added cases; two successful derivative cases overlap the first run. No unresolved failure remains in this acceptance scope.

Changed Python compiled and all changed production modules plus API/BaseTrainer imported with CUDA initialization stubbed and verified untouched. OpenAPI parsed, existing SSOT defaults matched, and `git diff --check` passed. See the machine-readable receipt（非公開証跡） and [405-default / 445-row implementation table](../reference/validation/moss_training_options_2026-10.md).
