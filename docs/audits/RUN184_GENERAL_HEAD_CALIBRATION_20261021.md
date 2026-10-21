# Run184 General-only multi-image head calibration

Status: private GPU comparison running; no quality conclusion yet. Production
is stopped153785 and must remain stopped. No source weight or run setting is
changed. This study follows the one-image result but uses the actual historical
run18480ch/velocity+bridge/R checkpoint, not the fresh64ch/R-free clean initializer.
See `docs/decisions/RUN184_GENERAL_HEAD_CALIBRATION_PROTOCOL.md` for acceptance.

## Data and conditioning boundary

The run's configured dataset IDs are19/38/39/42. Read-only SQL found21931/34/2810/4
General-tag candidates with source width/height at least768. Deterministic sampling
selected64 calibration,12 validation and16 test images, with source-file hashes
deduplicated and source folders disjoint across splits. The selected images come
from datasets19/39:55/9 calibration,11/1 validation,15/1 test. This reflects the
available General pool and is not equal coverage of all four datasets.

All92 have an exact General tag in the database and current source caption file,
with no conflicting rating token. No adjacent source JSON rating was available;
the evidence is the rating tags, not a new classifier or independent human
certification of each image. Original files and private provenance stay outside
Git. The test images may have been seen by run184 during training; they are held
out from this calibration and model selection, not from production training.

Conditioning uses each dataset's configured caption type. Dataset19 uses tags
with the production category ordering/normalization; dataset39 uses its configured
natural-language caption. Stochastic dropout/shuffle is disabled for this paired
control. This avoids replacing natural captions with rating-selection tags or
putting long Character tags behind General tags. Pixel preprocessing is one
Lanczos thumbnail downscale into a centered white1024-square canvas, no upsample.
Fit-row sampling and latent metrics exclude letterbox padding; decoded pixel
comparisons use the actual image content box.

## Implementation and preflight

The protected source SHA256 is
`75643faec110c07028749e3f4852ba7d2510644e321e85ce3c5c8ede60e57455`.
The existing head is320x2048, output bridge64x80x3x3. Body, input/output bridge,
estimated-state noise residual, TE/LLM adapter and VAE remain frozen. Two controls
fit the whole80-channel head or only its target64 rows (old16 rows unchanged).
The bridge's regularized right inverse gives offline internal residual targets;
phase-specific ridge fits update only the existing final weight. A private
normal-format candidate replaces that one tensor and retains source metadata.

A real3-image path preflight completed exit0: cached-head replay matches actual
model forwards with MSE0, spatial right-inverse checks pass, frozen modules and
source hash remain unchanged. This is a computational contract, not a quality
pass. The92-image main comparison now runs under one supervisor. Its linear phase
is followed by native serialization/reload,16-image held-out evaluation, four
one-step matrices and fixed-seed General portrait/full-body generation comparisons.
No teacher/reference is supplied at generation time. Existing bridge/R remains
part of the source model and is not removed or reclassified as a new leak.

Syntax and real-import checks passed for private drivers, along with a CPU
rectangular spatial-bridge right-inverse check. The shared backend and frontend
were not edited; no API/schema/default changes are introduced. All probe code,
data, feature caches, generated images, matrices, weights and inventory remain
in registered ignored storage. Results and causal limits will be appended after
actual image review; linear denoising improvement alone is not visual acceptance.

## Preliminary held-out linear results

The92-image linear child completed exit0. Both scopes select ridge0.1 on validation;
weaker ridge strengths worsen validation adjacent-latent-difference error further.
Percentages below mean error reduction, so negative values are deterioration.

| Existing head scope | Validation velocity / clean / HF | Test velocity / clean / HF |
|---|---|---|
|All80|5.430% /21.885% /-4.284%|6.401% /25.075% /-5.336%|
|Target64 only|5.534% /21.921% /-4.526%|6.541% /25.147% /-5.675%|

HF is mean squared first spatial difference of the clean-latent error inside
the content region. It is not a standalone pixel-artifact or generation-quality
score. These conditional denoising results do not establish reduced blur. The
validation-selected native saved candidate reload matches two actual held-out
forwards with MSE0. Its generation comparison is still running and has not yet
received visual acceptance. No production source/configuration has changed.

The validation HF deterioration triggers the already-authorized small nonlinear
readout control on the same cached features/splits. Its private implementation
is prepared, with CPU phase-unpacking parity, zero-initial-output and old16-mask
checks passed plus syntax/real import. It must wait until all current supervisor
GPU children exit. The protocol records its additional capacity/training and
selection rules; there is no nonlinear quality result yet.
