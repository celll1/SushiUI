# Iris reference routing: all public trainer worker CPU acceptance

Date: 2026-10-12. This extends the Control worker receipt to Full, LoRA and ReLoRA. Production admission and routing are exercised without bypasses. CPU device selection and observation hooks are the subprocess fixture substitutions; the real train_runner, shared loops, process manager, public ASGI endpoints and isolated SQL databases execute.

## Matrix and invariants

Five routing cases cover Full/LoRA/ReLoRA and Standard/LLLite Control, each with three real workers. Frozen Vision, dense Full/Control decoder or LoRA/ReLoRA decoder adapters, trainable RGB/Control, MNT2/GAS2, EMA, ordered reference previews and parameter tracking are enabled. Reference-priority batches occupy steps1..4; normal batches5..6 have no references. Each worker snapshots decoder state after construction: priority workers must leave it exactly unchanged, while the final normal-data worker must change it. RGB/Control updates remain positive. Persisted TE update metrics are0 at2/4 and positive at6.

The public sequence completes2, edits duration to6/latest, publicly stops4 and resumes6. Assertions check duplicate-start refusal, process/coordinator cleanup, SQL loss1..6, status and resume metadata, samples readable via the API with ordered PNG reference metadata, final checkpoint and v2 routing policy. ReLoRA merges once at6 and emits its complete base companion. This exercises the transition from frozen referenced decoder updates to ordinary decoder updates across restart and a subsequent merge.

## Receipts

The combined matrix passes4 and fails1 in176.32s: Full/LoRA and both Control cases pass; ReLoRA exposes a production runner UnboundLocalError before its first training call. The branch passed priority_training and concept_batch_order without initializing them. Both now come from YAML/central defaults, with legacy priority paths wrapped consistently with Full/LoRA. This fixes shared ReLoRA worker entry, not just Iris routing.

The first post-fix ReLoRA worker completes all three lifecycles but its final merge_count assertion fails (1 failed in41.59s): MNT2/GAS2 update boundaries reach2/4/6 and skip the fixture's merge_every5. The corrected fixture merges at6. Corrected ReLoRA passes1 in41.46s, three actual workers, including merge_count1 and the base companion. Five unique routing cases are thus accepted across runs; only ReLoRA needed the production fix. Full/LoRA/Control were not rerun after this branch-local fix.

Routing-disabled Control reference/decoder regressions pass2 in83.87s (six workers). Reference ReLoRA, priority epoch accounting and runner save-cadence regression pass21 in52.00s. These are separate runs, not an all-green combined matrix.

The first extension run passes Full/LoRA and refuses ReLoRA at public create: 2 passed, 1 failed in80.53s. The fixture explicitly sent train_adapter=false, which the existing ReLoRA API contract does not accept. The corrected request omits that field, matching frontend submission. No production admission was weakened.

## Boundaries

Tiny actual Qwen/Iris models establish CPU execution, persisted metrics and artifacts. This is not official-weight GPU memory/quality or owner UI acceptance. ASGI transport does not verify live TCP/WebSocket delivery. Duration extension changes the LR schedule; no continuous-versus-resumed final-weight equality is inferred. Routing with crop/curriculum, arbitrary MNT/GAS, adapter families, dense Vision worker updates, swap/offload and U-Net compositions remains separately scoped. Prior numerical shared-loop continuation audits retain their own bounds.

Frontend static review covers reference/routing controls, submission gating, central defaults, ReLoRA omission of unsupported train_adapter/adapter_lr, and numeric zero TE metric retention. No frontend source change is needed for this receipt; owner build/type-check and browser operation remain pending. No server was started, stopped or restarted. Tests use the repo virtualenv and CUDA initialization guards.

Evidence: backend/tests/iris_3b_control_training_api_lifecycle_test.py and backend/tests/iris_3b_control_worker_bootstrap.py.

Final source gates: all three changed Python files compile and actual API-first runner/test imports complete with CUDA uninitialized. git diff --check passes. Main remains7d24f293 with its preexisting untracked cache; no main file was changed.
