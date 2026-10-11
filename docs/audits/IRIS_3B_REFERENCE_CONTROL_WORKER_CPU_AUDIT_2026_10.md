# Iris reference Control real-worker CPU audit

2026-10-11. Public ASGI routes with the real TrainingProcessManager, real
train_runner subprocesses and isolated SQLite databases. This extends the
[shared reference Control audit](IRIS_3B_PUBLIC_REFERENCE_CONTROL_CPU_AUDIT_2026_10.md).

## Real runner defect and fix

The Control YAML generator preserved use_reference_images, but the Control
branch of train_runner.main did not pass it into trainer.train. BaseTrainer
therefore replaced the active reference flag with its false default. Ordered
reference samples still rendered, masking disabled dataset conditioning; saved
Control headers lacked their reference declaration and state lacked the semantic
receipt. A latest restart then refused the incomplete reference checkpoint set.

The runner now forwards use_reference_images and all four Vision options from
train_config using central defaults, as the Full/LoRA/ReLoRA branches do. Iris
continues to refuse unsupported dense Vision selection outside Full and external
Vision/routing before load. Native Control defaults retain their former behavior.

## Implementation / verification table

| Surface | Actual verification | Boundary |
|---|---|---|
| Public lifecycle | Create, start, duplicate-start refusal, edit, latest start, public stop, restart to completion | Standard/LLLite × decoder off/on × native/reference |
| Worker | Real subprocess, real runner main and trainer, actual optimizer/MNT2/GAS2 | Reference cases use actual local Qwen; CPU device and isolated environment adapted |
| Reference training | Real dataset DB reference rows reach Iris training prompt encoding; both source image names consumed | Independent of preview Vision calls |
| Ownership | Transformer unchanged and frozen; reference Vision unchanged and frozen across each worker | Tiny local actual Qwen/Iris |
| Stop/restart | Worker pause fixture synchronizes public stop; process returns2, run stopped at4; latest completion at6 | Real manager monitoring and coordinator cleanup |
| Reference export | Complete v4 receipt, matching optional decoder/EMA selection, Vision recipe header and Control semantic state | Both decoder ownership modes |
| Public results | Continuous step1..6 DB metrics, resumable checkpoint, ordered reference PNG fetched through samples API | ASGI; no live TCP server |

The first run found the runner defect: native cases passed, all four reference
cases failed latest resume (4 passed / 4 failed, 260.59s). The corrected run passed all 8 cases in 315.76s (24 actual worker launches).
Changed Python files passed py_compile; API-first imports and actual child
bootstrap imports completed with CUDA uninitialized. Census JSON still has
386 rows with unchanged status counts; overview links and git diff --check pass. No owner server is started/stopped.
Each worker runs with CUDA trigger stubs and checks CUDA remains uninitialized.
Native frozen-decoder cases retain the earlier synthetic text-Encoder fixture;
reference cases and native decoder-training cases use actual local Qwen modules.
Frontend sources were not changed here; owner build/browser acceptance remains
separate from these public API/process receipts.

## Remaining gates

Reference Full/LoRA/ReLoRA real-worker lifecycles, live TCP/WebSocket transport,
official-weight reference GPU and owner frontend build/type-check/browser remain
pending. This receipt does not prove loss/RNG equivalence to uninterrupted
training; that separate shared-trainer evidence remains in the Control audit.

A source comparison additionally found Control runner omits param_tracking,
param_tracking_interval and priority_training when calling trainer.train, although
Iris Control YAML can retain them. Their direct shared-trainer or request receipts
do not prove real worker execution. This remains explicit integration work.

Later integration: the Control tracking/priority forwarding gap above is superseded by [the priority/tracking audit](IRIS_3B_CONTROL_PRIORITY_TRACKING_CPU_AUDIT_2026_10.md). Its broader GPU/UI/epoch/crop boundaries remain explicit.
