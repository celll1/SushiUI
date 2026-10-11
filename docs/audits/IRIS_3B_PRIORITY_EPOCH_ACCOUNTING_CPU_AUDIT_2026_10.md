# Iris priority epoch accounting — bounded CPU receipt (2026-10-11)

The shared no-bucketing image path previously estimated epoch length from
physical items. Priority repetitions therefore disappeared from the initial
scheduler/DB target and saved batches_per_epoch. The first-epoch correction
also reused physical item counts, ending an epoch-based run early.

Setup now classifies the preloaded captions and counts the priority batches
with the same batching helper used by execution, including multiplier and the
separate normal tail. MNT scales this physical batch count; GAS does not.
First-epoch correction reads the actual priority plan before resume slicing.
Temporal/audio setup retains its separate batching policy. Bucket/crop setup
accounting remains pending and is not covered by this change.

| Surface | Implementation / observed acceptance |
| --- | --- |
| No-bucket epoch target | Two image items, matched target repeated twice, normal tail once; MNT2/GAS2, two epochs yield 12 forward/backward passes. Initial total callback is 12. |
| RGB execution order | Actual tiny native Full ops consume pixel100 four times then pixel60 twice per epoch. No forward/backward bypass. |
| Saved count | Complete checkpoint state declares 3 batches per epoch instead of 2. |
| Explicit step target | Initial callback remains 4; four target passes are saved at step4. |
| Continuation | Fresh trainer loads model/optimizer/state and reaches step6 with only the two normal-tail passes, without a false structure-change restart. |
| Legacy missing config | Normal training still proceeds; preview failure does not reference a not-yet-initialized ledger flag. |
| UI/API | Existing epochs/total_steps/priority controls and defaults retain their contracts; no frontend or schema parameter change. Owner build/type-check is not claimed. |

Evidence: backend/tests/iris_3b_priority_epoch_accounting_test.py uses the real
FullParameterTrainer, RGB encoding, Iris forward/backward, saver and restoration.
It runs on CPU with a tiny synthetic text encoder and isolated images. It does
not establish official-weight GPU acceptance, Control/LoRA/ReLoRA epoch parity,
bucket/crop composition, randomized-caption plan stability, curriculum changes,
or changed dataset/multiplier resume policies.

The first test fixture incorrectly accessed trainer.ops and failed before
training; corrected observation wraps iris_3b_ops.train_step. The corrected
pre-fix baseline failed both assertions: incomplete two-epoch input order and
saved count2. After the production fix, 61 tests plus 6 subtests passed in
6.20s across Full trainer, batch alignment, resume ledger, default roundtrip
and no-bucket epoch-shuffle suites. The final callback assertion and missing-legacy-config fallback were rechecked
with all3 focused tests passing in2.59s. Census --write/--check and
git diff --check also passed; the387 status counts remain unchanged. Backend py_compile and real API-first
imports used CUDA-trigger stubs; CUDA stayed uninitialized. No server operation
or owner frontend build/type-check was performed.
