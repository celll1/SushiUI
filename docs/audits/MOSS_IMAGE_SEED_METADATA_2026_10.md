# MOSS stochastic PNG seed compatibility

MOSS DPM++ SDE and DDPM used independent resolved ancestral generators, but the
shared PNG writer's legacy flat `ancestral_seed` whitelist contained only Euler
ancestral and DPM2 ancestral. The full `sushi_parameters` JSON and DB row already
kept the value; the flat compatibility chunk silently omitted it. Existing files
are unchanged. Newly saved MOSS PNGs now use the canonical MOSS stochastic
sampler set for that chunk, identified by installed model type or the actual
MOSS receipt. Other architecture behavior and deterministic chunk omission are
preserved. No request field, API default or sampler equation changes.

The gallery detail condition also treated zero as false. It now shows the
stored nonnegative seed, including zero, while keeping missing/legacy null and
-1 hidden. Source review checked the existing request controls, seed reuse,
resolved result/DB values, JSON persistence and this display condition. No
browser acceptance is claimed.

## CPU evidence

The new seed suite has 24 cases. Before the fix, eight fail specifically for the
missing SDE/DDPM flat chunk; after the fix all pass. Four stochastic samplers,
one/two-image batches, zero and incremented seeds are compared across flat PNG
chunks, JSON, DB rows and saved image bytes. Flat-seed and JSON-seed single-image
replays match each other; a single-image original also replays byte-exactly.
The batch test proves per-image seed assignment and the saved PNG bytes; it does
not assert universal bit equality between batched and isolated model execution.
Global torch RNG remains unchanged. Scope controls retain legacy behavior for
other model types and deterministic samplers.

The broader generation/backend/result/native-flow/VP sampler command reports
**554 passed / 36 skipped**, exit 0. Those 24 new cases are included in 554.
Changed Python compiles and real API/trainer imports execute with CUDA triggers
stubbed; CUDA initialization stays false. Skipped physical CUDA cases do not
establish quantized official-weight GPU quality or trajectory acceptance.

Shared path-redaction/cost tests initially report 31 passes and three setup
errors: the optional worktree gallery.db exists without `generated_images`.
It is not modified. The test can now read an explicit `SUSHIUI_TEST_GALLERY_DB`
using its existing read-only SQLite URI. A dedicated fixture contains 27 saved test
PNG metadata rows from this CPU run plus one synthetic path/prompt/warning row,
so each real-value replay category is nonempty. The unchanged assertions then
report **34 passed**, with no skips. This verifies the supplied test records,
not all contents of the owner's production gallery. Default gallery selection
and assertion behavior remain unchanged when the environment override is absent.

Frontend contracts report **15 passed**. The isolated frontend no-emit check and
production build both exit 0 using installed dependencies. The serving .next,
servers and GPU are untouched; no packages or model originals are downloaded.
The training-default census is unchanged. Results, source hashes, initial
failures, fixture provenance and isolated build report are recorded in the
receipt（非公開証跡）.
After all CPU processes ended, three existing fixture/data roots were inventoried as literal workspace tmp children, checked for reparse points and removed (about 2.0 GB); two other named pytest roots were absent. Logs/XML, fixture provenance, isolated frontend reports and the receipt remain. No deployed model, original gallery DB or user data was removed.
