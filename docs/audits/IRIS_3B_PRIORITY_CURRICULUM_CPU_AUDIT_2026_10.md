# Iris priority resolution curriculum — bounded CPU receipt (2026-10-11)

Iris priority was previously excluded from the initial two-phase preview. The
warmup switch used a physical-item estimate, and the later correction counted
ordinary batches in the other resolution phase, omitting priority repetitions.
A normal-phase checkpoint could also be compared with the warmup batch count
and falsely treated as a dataset structure change.

The initial preview now counts the same priority partition at both resolution
grids, including each bucket's partial batch and multiplier. Warmup steps round
up against the repeated warmup plan including MNT. Epoch-based targets sum each
phase's counts; explicit total_steps stays exact. Resume selects the count for
the saved epoch. Both phase assignment and preview use the same path-seeded
bucket selector, including random multi-resolution mode, without consuming the
shuffle RNG. First-epoch phase corrections also include priority repetitions.

| Surface | Implementation / observed evidence |
| --- | --- |
| Initial target and scheduler plan | Four images, batch2, target repeat2, MNT2/GAS2. Max mode has3 warmup batches and6 normal batches. Warmup request5 rounds to6 passes, switch epoch1; three epochs total30 passes. Initial callback30. |
| Phase RGB data | Real native Iris forward/backward sees6 warmup passes with batch2 at128, then24 normal passes with batch1 at128/256. RGB tensors match independent PIL resize oracles. |
| Full / LoRA, epoch / explicit-step | Both methods and bounds reach the expected total; random-resolution grids64/128 then128/256 also count and execute their selected partitions. |
| Warmup / boundary / normal continuation | Max mode resumes from steps4,6,10. Random mode resumes from step10. Fresh trainers reproduce the input and phase suffix, save the final checkpoint and avoid false structure-change restarts. |
| Numerical continuation | Full final transformer state matches uninterrupted training at atol3e-8, rtol0. LoRA input/phase suffix and saving are checked; numerical adapter parity is not established by this receipt. |
| Empty warmup plan | Setup raises a descriptive error if known unfittable canvases leave no trainable warmup batches. This guard is source-reviewed, not a measured hardware-OOM receipt. |
| Frontend / API docs | Warmup help and OpenAPI describe priority-repeat/MNT rounding. Existing defaults, fields and submission/edit paths retain their contracts. TS/TSX syntax passes; owner build/type-check remains pending. |

Evidence: backend/tests/iris_3b_priority_curriculum_test.py executes real
FullParameterTrainer/LoRATrainer with native RGB, a tiny model and a synthetic
frozen text encoder. The max-mode matrix (two methods × two bounds × three
checkpoint positions) passed12 tests in85.03s. After extending the fixture to
calculate random-mode partitions, all4 random-mode cases passed in29.15s.
Backend behavior was unchanged between these split runs. The related existing
curriculum, priority crop, no-bucket priority, resume ledger, batch alignment
and no-bucket shuffle regression passed76 tests in48.23s. Every parent remained
CUDA-uninitialized. Changed backend files use py_compile and real API-first
imports with CUDA-trigger stubs.

Static frontend review covers central-default loading, serialized warmup fields,
priority entry/multiplier restoration and crop precedence. Syntax parsing is
separate from type-check/build; no owner acceptance is claimed. The OpenAPI
addition is explanatory; no endpoint, request field or default changes. OpenAPI YAML/API/default equality, 387-row census --write/--check and
git diff --check passed. Status totals remain partial acceptance, not
all-composition acceptance.

Remaining: Control/ReLoRA curriculum workers, reference/Vision and hybrid U-net
compositions, changed dataset/multiplier/MNT/curriculum resume policies, online
augmentation, new OOM exclusions, packed/offload/compiler/GPU combinations and
owner frontend acceptance. Crop augmentation still takes precedence over the
curriculum. This supersedes the fixed-dataset native Full/LoRA priority curriculum
accounting gap in the earlier priority bucket/crop receipt; it does not close
these broader gates. No server is started, stopped or restarted.

Native in-process Standard/LLLite priority transform acceptance is now recorded
in [the Control transform receipt](IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_CPU_AUDIT_2026_10.md).
Worker and broader composition gates above remain.
