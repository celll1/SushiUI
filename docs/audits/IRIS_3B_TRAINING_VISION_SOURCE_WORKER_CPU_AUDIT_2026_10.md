# Iris separate Vision source worker CPU acceptance

Date: 2026-10-12. Separate compatible Qwen Vision source selection now has real public process-manager/worker evidence for Full, LoRA, ReLoRA, Standard Control and LLLite Control. This acceptance keeps Vision frozen and uses FP32 tiny actual Iris/Qwen modules; it does not accept dense Vision workers or official-weight GPU behavior.

## Scope and invariants

The public ASGI CRUD/start/stop routes use the real TrainingProcessManager, reporter and isolated SQL databases. The test substitutes the CPU fixture bootstrap entrypoint and CPU device, not the trainer, checkpoint restoration or shared loop. Every method starts an initial run to step2, edits to latest/total6, stops the next worker through the public API at step4 and resumes a third worker to step6. The existing priority suffix, gradient routing, EMA, ordered sample images and parameter-tracking paths stay active. ReLoRA merges at step6.

A copied Qwen source changes Vision tensors by.002 and language tensors by.4. Each of the15 worker constructors checks the selected normalized path and every selected Vision tensor against the alternate source. The first worker checks native decoder token embeddings exactly and refuses the alternate-language values. Existing reference hooks verify real dataset reference encoding and frozen Vision equality through each run. Routing checks the whole decoder state remains unchanged during reference-only steps2/4 and becomes updated in the ordinary-image suffix at6. This does not claim all decoder tensors were independently compared to source files at initial construction, or numerical equivalence with an uninterrupted worker.

Three stage receipts per method prove the path survives public configuration, saved state and latest restart. Existing assertions check exact priority pixels, complete SQL step histories, positive denoiser/Control updates, decoder0/0/positive tracking, artifacts and ordered reference metadata in PNG previews. The coordinator is released and the monitor/process handles are terminal at each boundary. Control RGB bases remain frozen; other methods update their denoisers.

## Receipt and boundaries

Final selected-source matrix:5 passed,17 deselected,6 warnings in201.88s. No production patch was needed. Evidence: backend/tests/iris_3b_control_training_api_lifecycle_test.py::test_public_selected_vision_stop_resume_worker and backend/tests/iris_3b_control_worker_bootstrap.py. Both changed Python files compile; API-first real import of the lifecycle test succeeds and the bootstrap executes in all15 workers with CUDA uninitialized. Local log: iris_selected_vision_worker.tmp.log (ignored).

Source selection in real frozen-Vision workers supersedes the pending worker gap in the earlier training/generation source audits only for these configurations. Dense Vision workers, source-tamper failures through the worker API, live TCP/WebSocket, every packed/dtype/U-Net/swap composition, official-weight GPU memory/quality and owner frontend build/type-check/browser remain pending. There are no frontend changes in this increment and no new UI acceptance claim. No server was started, stopped or restarted. Main remains7d24f293 with its preexisting untracked cache directory untouched.

Dense worker successor: [IRIS_3B_DENSE_VISION_RESUME_WORKER_CPU_AUDIT_2026_10.md](IRIS_3B_DENSE_VISION_RESUME_WORKER_CPU_AUDIT_2026_10.md) fixes learned Vision reset on resume and missing ve parameter metrics. It verifies the mixed Full dense configuration with separate regression/worker receipts; broader scopes and GPU/UI gates remain.
