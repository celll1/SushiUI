# Iris Vision-only public Full worker CPU acceptance

Date: 2026-10-12. Public Full now accepts train_unet=false, train_text_encoder=false, train_adapter=false and train_vision_encoder=true with reference conditioning. The shared trainer already supported this scope; its public adapter-only admission rule incorrectly rejected the explicit frozen bridge. The rule now recognizes Iris decoder-only and reference-enabled Full Vision ownership. Empty ownership and invalid reference/method combinations remain refused.

## Contract and frontend

The public train_adapter description and OpenAPI agree on frozen-bridge conditioner scopes. A Vision-only request example explicitly freezes denoiser, decoder and bridge, enables references/Vision and sets CFG unconditional drop to0. Every Vision-only update needs a non-null reference-conditioned gradient path; mixed Full can update other components on text-only items. Existing runtime conditioning checks enforce that requirement.

TrainingConfig already includes Vision in its nonempty-scope validation and submits it only for reference-enabled Full. Static review checks its reference toggle, Vision checkbox/LR/source gates, explicit frozen component submission and disabled method transitions. Help now distinguishes Vision-only requirements from mixed Full. Its TSX syntax passes. No owner build/type-check/browser execution is claimed.

## Real worker evidence

Vision-only and mixed Full use actual tiny Iris/Qwen, CPU process manager/train_runner/shared loop, real public CRUD/start/edit/stop/latest routes and isolated SQL databases. Each launches3 workers: completed step2, public stop at4 and latest continuation to6. Vision-only attaches ordered references to every dataset item, retains priority ordering, checkpointing, MNT2/GAS2, gradient routing, EMA and parameter tracking. The alternate Vision initialization differs by.002 and alternate language weights by.4.

All denoiser parameters remain frozen with no gradients and exact state across Vision-only workers. The decoder also remains exact. Initial Vision comes from the selected source; each resumed constructor exactly matches its prior learned checkpoint. Vision updates at2/4/6, and SQL update/drift is positive for ve while frozen unet/te1 is zero. The step6 Vision differs from step4 and from initial tensors. Ordinary complete-bundle loading and actual reference-conditioned txt2img sampling use it and return32x32 output. Existing assertions also verify saved artifacts, ordered sample PNG metadata, step histories and coordinator release.

The mixed Full regression preserves the text-only suffix: Vision remains exact after4, ve metrics are zero at6, and the decoder updates there. This does not accept all possible Full scope/option combinations or worker numerical parity with an uninterrupted run.

## Receipts and failure history

Initial pair:1 passed,1 failed in41.59s; the Vision-only request receives400 from the production adapter-only rule. After the rule fix, the joint worker/public-contract suite passes32 and fails2 in90.06s. Both worker cases pass; the failures are new negative fixtures expecting the later adapter check even though Pydantic correctly refuses the requests earlier. Corrected public-contract suite passes32 in10.78s, including six explicit frozen-bridge accept/refuse cases and exact schema description/default plus Vision-only example validation. The two worker receipts and final32 contract cases are separate runs, not one all-green combined final suite.

Evidence: backend/tests/iris_3b_control_training_api_lifecycle_test.py::test_public_vision_only_selected_source_stop_resume_worker, its mixed Full sibling, backend/tests/iris_3b_control_worker_bootstrap.py and backend/tests/iris_3b_public_reference_training_test.py. Four changed Python files compile; API-first real imports and actual bootstrap workers leave CUDA uninitialized. Local ignored logs: iris_vision_only_worker.tmp.log, iris_vision_only_worker_fixed.tmp.log, iris_vision_only_admission_final.tmp.log. git diff --check passes.

Vision-only public worker acceptance supersedes its gap in the dense resume audit for this positive-LR reference-only configuration. Zero-LR workers, other scope/options, source-tamper worker failures, live TCP/WebSocket, official-weight GPU cost/quality and owner UI remain open. No server was started, stopped or restarted.
