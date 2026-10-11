# Iris separate training Vision source CPU acceptance

Date: 2026-10-12. Public Full/LoRA/ReLoRA/native Control now accept vision_encoder_path with use_reference_images=true. The source is a local dense Qwen3-VL directory, not an SD SigLIP2 file. Configuration, tokenizer, special IDs, processor and DeepStack conditioning recipe must remain compatible; only Vision weights are selected. Full may train Vision; adapters/Control retain frozen Vision.

## Ownership and implementation

The selective Vision loader promotes the prepared encoder with an optional source directory while retaining the exact decoder and tokenizer objects. Alternate language weights are not read or installed. The original text config/source remains the decoder's identity. Selection is staged: a failed source or changed processor recipe leaves the original encoder unchanged. Construction requires an eval/frozen decoder; switching during gradient-enabled training is rejected.

The source flows through the public request/YAML/edit path, native reference loader and shared training loop. The loop checks the selected normalized path before updates, inherits constructor selection, records it for strict/rebase batch-plan signatures and avoids the shared SigLIP2 loader. Non-reference paths and mismatched runtime selection fail explicitly. Existing adapter semantic receipts hash frozen Vision weights and reject changed ownership on resume; no receipt version changed. Full checkpoint bundles retain their learned Vision and decoder.

## Evidence

Initial promotion plus selective generation-source regression:18 passed in7.02s. Public source/component matrix initially passes141 and fails4 in25.91s solely because the new YAML edit fixture omitted its required job argument. Corrected source/component/selective-generation/routing combined matrix passes175 in75.28s. Additional changed-weight receipt and runtime-selection guard cases pass5 in3.08s. After moving normalization ahead of batch-plan receipt creation, current source/component matrix passes150 in32.68s. These are separate receipts, not a claim that all suites ran together on final source.

Actual tiny Qwen/Iris shared loops cover Full/LoRA/ReLoRA/Standard/LLLite with a source whose Vision weights change by.002 and language weights by.4. Vision initializes from the alternative tensors, decoder stays with its original weights, routing retains it, and save/latest reaches4. ReLoRA stops2 within fixed total4. Full's learned Vision bundle reloads through the ordinary reference generation loader exactly. Four public request/YAML/edit round trips retain the path and verify the OpenAPI description/default against Pydantic and central defaults. Invalid config, changed processor recipe and promotion during trainable decoder use are checked atomically. Frozen Vision receipt checks cover four adapter/Control methods; Full's complete checkpoint policy is different.

## Frontend and remaining gates

TrainingConfig has an Iris Qwen source directory input gated by reference conditioning. Submit/restore retains the path and does not route it to SigLIP2. The existing text/global/Vision LR rules and Full-only dense Vision rule stay intact. Static review covers the input, method switching, loaded YAML preservation and submission with references disabled; the path is omitted while disabled. Cross-family selection may retain an incompatible prior path until edited; backend compatibility checks reject it. TrainingConfig/api.ts TS/TSX syntax passes; owner build/type-check/browser is pending.

Public generation Vision-directory selection is not yet wired. Adapter generation needs a base bundle containing the selected Vision source; Full and Control complete artifacts have their existing bundle paths, and ReLoRA has complete base companions. This audit does not claim the public adapter source-selection workflow is complete. Real worker source selection, live transport, all formats/dtypes/compositions, official GPU memory/quality and owner UI remain pending. No server was started, stopped or restarted. Imports/tests use the repository virtualenv and leave CUDA uninitialized.

Evidence: backend/tests/iris_3b_training_vision_source_test.py, with backend/tests/iris_3b_reference_source_test.py and backend/tests/iris_3b_component_contract_test.py for bounded regression. All changed Python files compile; actual API-first imports and git diff --check pass.

Generation successor: [IRIS_3B_GENERATION_VISION_SOURCE_CPU_AUDIT_2026_10.md](IRIS_3B_GENERATION_VISION_SOURCE_CPU_AUDIT_2026_10.md) supersedes the public generation source-selection gap above with bounded CPU/API and frontend static evidence. Worker/GPU/owner UI gates remain.

Worker successor: [IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md](IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md) verifies frozen-Vision Full/LoRA/ReLoRA/Standard/LLLite public stop/latest paths. It supersedes the real worker selection gap above for that bounded matrix; dense Vision, source tamper/GPU/compositions and owner UI remain open.
