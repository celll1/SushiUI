# Iris frozen Vision source recovery through public workers

Date: 2026-10-12. Follow-up to the source-change refusal receipt.

## Verified recovery

Four real CPU worker cases cover LoRA, ReLoRA and native Standard/LLLite Control.
Each case launches four subprocesses through the actual process manager and
public ASGI/SQL API paths:

1. Complete the first two updates and save the complete reference bundle.
2. Mutate frozen Vision tensors in the same source file; latest resume fails
   with the precise identity diagnostic, unchanged step-2 artifact hashes and
   loss history [1,2], no step-4 checkpoint and no live process/coordinator lease.
3. Restore the original source file bytes and start the same run without editing
   configuration. Start and status responses clear error_message. The original
   checkpoint artifacts remain unchanged; training resumes and the public stop
   endpoint stops at step 4 with its complete saved bundle.
4. Start latest again and finish at step 6. Detail/status report completed with
   null error_message, resumed_from_step=4 and loss steps [1,2,3,4,5,6].

The existing shared helper also verifies priority pixels, MNT2/GAS2, decoder
routing (frozen priority updates and normal decoder recovery), component
parameter metrics, final artifact ownership, ordered-reference preview PNGs,
Control schema-v4 receipts and ReLoRA's single step-6 merge/base companion.
Each successful worker runs the existing frozen-Vision/RGB ownership assertions.
The bootstrap receives the actual expected checkpoint step rather than deriving
it from launch count, since a rejected launch does not advance that checkpoint.

## Result and UI review

iris_3b_control_training_api_lifecycle_test.py selected restored_source_retry_worker:
**4 passed, 29 deselected, 5 warnings in 208.37s** (16 subprocess launches).
The changed backend test compiles and genuinely imports after API routes with
CUDA triggers stubbed; no CUDA context was initialized.

TrainingMonitor's start handler replaces its current run and calls the parent's
onStatusChange with the start response. Status polling propagates nullable
error_message to both monitor and list; failed-only display hides the prior
message after starting, stopped or completed. The training page updates its
run list by id. This is static review of the actual operation paths, not a
browser/build/type-check receipt; those remain owner-run.

## Bounds

Tiny CPU FP32 fixtures with local tiny Qwen, AdamW and frozen Vision, optional
decoder training and batch routing. The original source file is restored exactly.
No claim for a different source recipe, CUDA/official-weight recovery, live TCP,
WebSocket delivery, uninterrupted numerical equivalence or every optimizer,
precision, quantization, swap/U-Net and ownership combination.
