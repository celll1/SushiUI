# Iris Control priority transforms and constructor resume — CPU receipt (2026-10-11)

Native Control loaded checkpoint weights in its constructor but did not forward
that request into train(). With no repeated train argument, BaseTrainer started
at step0 with fresh optimizer state. Full/LoRA already inherited the constructor
request. Iris3BControlTrainer now forwards it only when the bound train call
omits resume_from_checkpoint, preserving explicit keyword/positional overrides.
The public runner already passes its resume request; this fixes the direct
trainer lifecycle rather than replacing the runner contract.

| Surface | Implementation / observed acceptance |
| --- | --- |
| Standard / LLLite priority | Both real Control branches update while every frozen RGB transformer state tensor remains identical, including after restore. |
| Crop and ordinary bucket plans | Eight cases: two Control types × crop on/off × epoch/step bound. MNT2/GAS2, priority repeat2 and normal tail. Each executes12 passes, restores step4 with the remaining8 RGB inputs and retains complete checkpoints. |
| Crop conditioning | Encode checks declared RGB crop windows against a PIL/LANCZOS oracle. Every Control forward checks the four-channel condition against the actual target RGB: RGB × soft known mask + gray × unknown mask. Both repeated prefix and normal tail are covered. |
| Resolution curriculum | Sixteen cases: two Control types × two bounds × max warmup/boundary/normal cuts4/6/10 and random normal cut10. Per-phase counts and RGB canvases agree with the selected plan. |
| Numerical continuation | Updated Control state after restore matches uninterrupted training at atol3e-8, rtol0. Condition tensors align with actual RGB at atol2e-7, rtol0. Frozen base state stays exact. |
| Constructor continuation | Tests specify the checkpoint only in the fresh trainer constructor; train() restores its step, optimizer and epoch cursor, rather than processing a fresh full plan. Explicit train overrides are preserved by signature binding; override variants are source-reviewed here, not independently measured. |
| Frontend | Existing Iris outpaint help now explicitly includes priority repeats and lower-resolution warmup. Static review covers common data controls, bucketing-gated crop, submission/edit paths and cancellation/error ownership. TS/TSX syntax passes; owner build/type-check is pending. |

Evidence extends backend/tests/iris_3b_priority_crop_test.py and
iris_3b_priority_curriculum_test.py with Standard/LLLite factories, real condition
and weight checks, and complete-checkpoint validation. Tiny native RGB models,
synthetic frozen text encoders, isolated images and in-process CPU trainers are
used. This receipt does not establish real worker/TCP/WebSocket crop/curriculum,
reference-prefix/decoder/Vision training compositions, ReLoRA, hybrid U-net,
packed/offload/compiler or official-weight GPU acceptance.

Verification history: the first8 fixture cases used the API-facing
controlnet_init_from_unet constructor keyword instead of init_from_unet and
failed before training. After correcting it, all8 failed at continuation in
17.51s, revealing the missing constructor request forwarding. A separately
running pre-fix curriculum handle finished with16 continuation failures in
148.13s; it was polled to terminal before a new run. The production fix passed
all8 crop/bucket cases in16.84s and all16 curriculum cases in131.89s. Related
filtered regression passed40 tests (39 deselected) in41.52s; the filter excluded
standard/lllite labels to avoid duplicating the new matrix. Therefore the
reference Control and public decoder suites were separately run in full: all23
tests passed in79.29s. These regression counts overlap and are not a unique
aggregate. Every process asserted CUDA remained uninitialized.

Changed backend modules and tests pass py_compile and real API-first imports
with CUDA triggers stubbed. Frontend syntax is separate from owner build and
type-check. No new API field/default or endpoint is added, and no server is
started, stopped or restarted. The existing constructor/explicit runner contracts
are now consistent. Future worker and official-weight acceptance remains separate.

Final gates: the 387-row generated option census passes --check; OpenAPI YAML
parses and git diff --check passes. Main remains at 7d24f293 with only its
preexisting untracked cache directory.

Worker follow-up: [IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_WORKER_CPU_AUDIT_2026_10.md](IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_WORKER_CPU_AUDIT_2026_10.md) closes the separate native
Standard/LLLite crop/curriculum public-worker lifecycle subset. Reference/decoder,
live WebSocket, numerical worker equivalence and GPU gates remain.
