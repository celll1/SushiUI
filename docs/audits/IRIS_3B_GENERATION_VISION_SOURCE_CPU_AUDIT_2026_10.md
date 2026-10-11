# Iris request-scoped generation Vision source CPU acceptance

Date: 2026-10-12. Public txt2img, img2img, inpaint and outpaint accept a compatible local dense Qwen3-VL directory through vision_encoder_path. Only Vision weights are selected; the loaded decoder, tokenizer and conditioning recipe are retained. Selection applies to one request. Success, preparation failure, sampling failure and cancellation restore the original encoder/config/tokenizer and reference-recipe presence. Empty selection uses the loaded native or learned bundle Vision.

## Implementation and ownership

The image routes pass the directory to the Iris backend instead of the generic SigLIP2 loader. Central generation defaults and the OpenAPI description agree with all four Form fields. Adapter/control reference budgets are resolved before source promotion. Selection validates configuration before allocation and checks the full processor/DeepStack recipe before publication. Staging ValueErrors become iris_reference_invalid; errors raised by sampling retain their existing handling.

A native first request currently constructs baseline and selected Vision modules separately; performance and peak memory are unmeasured. Safetensors selection does not install the alternate language weights. The existing PyTorch fallback reads its whole storage. This does not change the separately implemented decoder quantization policy or claim a transactional undo of decoder runtime conversion.

## CPU receipts

The initial source/API regression passes26 in20.30s. Expanded source/generation/training-source regression passes43 in36.70s. After strengthening learned-bundle clear behavior, the source suite passes18 in14.30s. Final strengthened source suite passes18 in14.70s. These are separate receipts, not one combined final run.

Eight real ASGI requests cover native and learned-Vision bundles across all four image operations, ordered reference encoding, PNG/gallery output and source metadata. Alternate language tensors differ by.4 while the original decoder remains exact. Learned bundle Vision differs by.002, and clearing the request source observes that learned state again. Preparation and cancellation rollback preserve identity and missing recipe state. Actual sampler failures and cancellations restore the native owner and return the decoder to CPU.

A real two-step mixed reference LoRA is trained on the selected Vision, saved and used by txt2img. Its RGB lora_up weights are nonzero and adapter-covered modules are observed during sampler forwards. Selecting a different compatible Vision rejects the frozen-weight identity and still restores the owner. These fixtures use tiny actual Iris/Qwen modules; they do not establish official-weight image quality or every adapter family.

Five changed Python files compile. API-first real imports of all changed production modules and the test pass with CUDA uninitialized. Evidence: backend/tests/iris_3b_generation_vision_source_test.py. Final test log: iris_generation_vision_source_adapter_proof.tmp.log (local ignored receipt).

## Frontend review and remaining gates

ModelLoadSection exposes a request source directory on Iris in all four image panels. Training help points adapter generation to the same directory or a matching base bundle. Txt2Img/Img2Img/Inpaint suppress the generic SigLIP reference panel for Iris. Outpaint now uses the shared ordered-reference upload/reload hook, snapshots files after a fresh modality read, refuses pending/error uploads, and queues the files explicitly. Clearing persists an empty ordered list. API types, all four multipart transports and the queue dispatcher retain source and references; cancellation uses the existing generation path.

Seven changed TS/TSX files parse successfully. This is syntax and static contract/state review, not the owner build/type-check/browser receipt. No server was started, stopped or restarted. Real worker selection, packed decoder/dtypes and source-plus-U-Net/swap compositions, official-weight GPU cost/quality and owner UI remain pending. Earlier generation source-selection gaps in the training-source audit are superseded only by this bounded public generation receipt.

Worker successor: [IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md](IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md) verifies frozen-Vision Full/LoRA/ReLoRA/Standard/LLLite public stop/latest paths. It supersedes the real worker selection gap above for that bounded matrix; dense Vision, source tamper/GPU/compositions and owner UI remain open.
