# Iris Control priority transforms — real worker CPU receipt (2026-10-11)

| Surface | Observed acceptance |
| --- | --- |
| Public lifecycle | Four cases: Standard/LLLite × crop/curriculum. Real manager and runner subprocess, isolated SQL databases, API create/start/duplicate refusal/update/stop/latest restart. Each case launches three workers. |
| Priority continuation | DB captions select red fox, repeat2, then blue dog. MNT2/GAS2 and fixed total12. Initial automatic stop2, public stop4, then completion12. Final worker sees exactly normal2 → priority4 → normal2 passes. |
| Crop | Live encode windows agree with PIL/LANCZOS; all final-worker windows exist and at least one is smaller than128px source. Crops are planned per epoch. |
| Curriculum | Final worker finishes two warmup passes at64px, then six normal passes at128px. Warmup5 rounds to one priority-weighted epoch. |
| Condition and ownership | Every transformed worker forward checks four-channel outpaint condition against actual target RGB and mask. Frozen transformer state stays exact; tracked Control update/drift values are positive and reach metrics_db. |
| Persistence | DB statuses stopped2/stopped4/completed12; exact metrics steps1..12 and tracking steps2,4,...12. Final checkpoint, resume metadata and preview endpoints survive the lifecycle. |

Evidence: backend/tests/iris_3b_control_training_api_lifecycle_test.py and
iris_3b_control_worker_bootstrap.py. Four transformed cases passed in151.78s
(8 existing cases deselected). Tiny native patch16 transformer,128px constant
images, synthetic frozen text encoder and real local subprocesses were used.
CUDA remains uninitialized. Public routes run through ASGITransport; training
uses the real manager/monitor/SQL path. This does not establish a live HTTP
server, WebSocket message delivery, GPU memory or official-weight performance.

Initial32px fixtures failed four cases in152.46s: warmup clamps to64px, and
extending total2→12 changes crop fingerprint and intentionally restarts the
current epoch. The fixtures now use128px sources and fixed total12. A subsequent
fixture mistakenly paused the initial worker while awaiting completion; its
known faulty test process tree was explicitly terminated. The corrected initial
worker writes the stop flag at step2; the second worker waits for public stop4.
The rebuilt patch16 model has a nonzero output projection so positive Control
updates are measurable. No production trainer behavior was changed here.

Existing direct-trainer numerical-equivalence receipts remain separate; this
worker receipt checks ordered RGB/condition/phase/DB continuation, not final
continuous-versus-resumed weight equality. Reference/decoder/Vision combinations,
epoch bounds, changed dataset/priority/crop policy, hybrid/packed/offload/compiler,
real WebSocket and official-weight GPU acceptance remain pending. Crop and
curriculum are tested separately because crop augmentation disables curriculum.
Frontend crop submission remains bucketing-gated and Iris-enabled; warmup help
states this precedence. Static review is separate from owner build/type-check.
Changed tests pass py_compile; parent API-first and child runner imports execute
without CUDA. No backend/frontend server was started, stopped or restarted.

Baseline regression: the two original Standard/LLLite cases without transforms,
reference or decoder training pass in75.03s (10 deselected), using six worker
launches. Broader existing reference/decoder cases were not rerun this turn.
The generated 387-row option census passes --write/--check and git diff --check
passes. Main remains at7d24f293 with its preexisting untracked cache directory.
