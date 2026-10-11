# Iris Vision source changes at worker resume

Date: 2026-10-12. Tiny CPU FP32 fixtures; actual public ASGI routes, SQL database,
process manager and train_runner subprocesses. No server was started.

## Behavior

Full reference checkpoints own both frozen and learned Vision weights. Full
resume now keeps these checkpoint tensors rather than reloading initialization
weights from vision_encoder_path. Source metadata, tokenizer and conditioning
recipe compatibility remain validated. The source path is an initializer.

LoRA, ReLoRA and native Standard/LLLite Control bundles require matching frozen
Vision identity. Mutating Vision tensors at the same source path causes latest
resume to fail before further training. The failure leaves step-2 artifact
hashes and loss steps [1,2] unchanged, creates no step-4 checkpoint and releases
the process/coordinator activity.

The API process monitor preserves the worker diagnostic, falling back to a
generic error only when none was stored. Control latest selection includes the
newest rejected bundle reason when all candidates fail; falling back to an
earlier valid candidate is unchanged. A new start clears the previous error.
Both ordinary run detail and status polling expose nullable error_message.
The actual TrainingList and TrainingMonitor render it for failed runs; polling
propagates it to the list. OpenAPI and frontend types agree.

## Receipts

- Before the Full fix, the frozen Full source-change worker failed checkpoint
  tensor restoration: 1 failed, 28 deselected (26.62s).
- The five-method follow-up passed Full stop/latest (three workers, checkpoint
  Vision restored at steps 2/4 and continuation to 6), but four adapter cases
  exposed the process monitor replacing the refusal with a generic message:
  1 passed, 4 failed, 24 deselected (147.82s).
- Shared Vision-source, dense-Vision and public-reference regressions:
  70 passed (62.86s).
- training_start_route_test.py: 25 passed (0.39s), including precise/generic
  failure handling, stopped-run preservation and stale-attempt clearing.
- Final LoRA/ReLoRA source-change workers: 2 passed; Control still failed the
  diagnostic assertion because candidate selection discarded its cause
  (2 failed, 25 deselected, 105.10s). These failures prompted the final fix.
- Final Standard/LLLite source-change workers plus Control bundle regressions:
  10 passed, 28 deselected (76.74s). Exact API detail/status diagnostic,
  immutable step-2 artifacts, no new loss/update checkpoint and cleanup passed.
  These are separate bounded runs, not one combined final matrix.

Backend files were compiled and genuinely imported with CUDA triggers stubbed.
Frontend syntax parsing/static review covered nullable types, status propagation,
failed-only display, start/reset, operation buttons and escaped/long diagnostics.
Owner frontend build/type-check/browser verification remain pending.

## Bounds

No official-weight GPU source-change acceptance, live TCP/WebSocket receipt,
source restore-and-retry acceptance or numerical uninterrupted-equivalence claim.
Other precision, quantization, swap, U-Net and scope combinations remain pending.

## License reconfirmation

Official GitHub LICENSE is Apache License 2.0. The official Iris weight card and
Qwen3-VL-4B-Instruct publisher card both declare apache-2.0, reconfirmed on this
date. Existing vendored LICENSE/NOTICE and pinned provenance are retained.

- https://github.com/speridlabs/iris-3b/blob/main/LICENSE
- https://huggingface.co/speridlabs/iris-3b#license
- https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
