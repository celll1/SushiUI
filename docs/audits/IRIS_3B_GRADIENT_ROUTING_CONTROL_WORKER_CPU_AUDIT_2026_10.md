# Iris reference routing: native Control worker CPU acceptance

Date: 2026-10-12. Scope: Standard/LLLite, frozen Vision/RGB base, dense Qwen decoder, reference-conditioned priority data followed by ordinary data, MNT2/GAS2 and EMA. Tiny real local Qwen/Iris components run through public ASGI create/edit/start/stop/resume endpoints, the real process manager, repo-venv subprocess runner and isolated SQLite databases. No server was started, stopped or restarted.

## Results

`test_public_reference_routing_priority_stop_resume_worker` passes both Control kinds: 2 passed, 12 deselected in 82.40s, six real workers. Routing-disabled reference/decoder regression (`manager and True-True`) passes 2 cases in 81.46s, another six workers. Parent and worker imports leave CUDA uninitialized.

Each case finishes at step2, edits total_steps from2 to6 with latest continuation, stops via the public stop endpoint at step4 and resumes to step6. Priority batches retain references at steps2/4; the normal batches at step6 have none. Decoder state is exactly unchanged across each priority worker and changes in the normal worker. Persisted TE update metrics are exactly0 at steps2/4 and positive at step6. This checks that routing suppresses decoder updates and ordinary data restores them across real worker restarts.

Existing assertions also verify duplicate-start refusal, live process/coordinator cleanup, DB status and loss steps1..6, Control branch updates, frozen RGB and Vision state, ordered references, samples and complete checkpoint bundles. The final semantic receipt records schema_version2 and gradient_routing_ve=true; latest resume consumes the saved policy.

## Boundaries

This supersedes the native Control worker gap in the preceding public routing audit only for this bounded matrix. Public ASGI transport is not live TCP/WebSocket delivery. It does not establish continuous-versus-resumed final-weight equivalence, routing plus crop/curriculum transforms, Full/LoRA/ReLoRA worker routing, official-weight GPU memory or quality, or owner UI/build/type-check acceptance. Existing shared-loop numerical continuation evidence remains separately scoped.

Evidence: `backend/tests/iris_3b_control_training_api_lifecycle_test.py` and `backend/tests/iris_3b_control_worker_bootstrap.py`. Shared fixtures were regression-tested with routing disabled. Both changed Python files compile; API-first actual imports and subprocess imports execute with the CUDA initialization guard. Frontend static review confirms numeric zero TE metrics survive upsert/display; no frontend files changed.

Later [all-method worker receipt](IRIS_3B_GRADIENT_ROUTING_ALL_WORKER_CPU_AUDIT_2026_10.md) supersedes the bounded Full/LoRA/ReLoRA worker gap. Live transport, dense Vision, official GPU, numerical worker parity and owner UI remain unaccepted.
