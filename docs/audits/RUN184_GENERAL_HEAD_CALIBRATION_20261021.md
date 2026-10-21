# Run184 General-only multi-image head calibration

2026-10-21 scope correction: this tested the historical80ch run184 architecture.
The owner has identified its restoration as contrary to the earlier64ch
requirement; see [the regression audit](RUN184_NATIVE_CHANNEL_ROLLBACK_AUDIT_20261021.md).
These results must not be attributed to the intended native64/R-free head.

Status: linear and conditional nonlinear comparisons completed exit0; all
generation and held-out matrices were visually reviewed. Neither control fixes
the fine-detail problem. Production is stopped153785 and must remain stopped.
No source weight or run setting is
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
pass. The92-image linear supervisor and both children completed exit0. Its linear
phase was followed by native serialization/reload,16-image held-out evaluation, four
one-step matrices and fixed-seed General portrait/full-body generation comparisons.
No teacher/reference is supplied at generation time. Existing bridge/R remains
part of the source model and is not removed or reclassified as a new leak.

Syntax and real-import checks passed for private drivers, along with a CPU
rectangular spatial-bridge right-inverse check. The shared backend and frontend
were not edited; no API/schema/default changes are introduced. All probe code,
data, feature caches, generated images, matrices, weights and inventory remain
in registered ignored storage. Linear denoising improvement alone is not visual
acceptance.

## Held-out linear results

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
forwards with MSE0. Main cached-head replay is also MSE0; maximum regularized
spatial inverse relative residual is1.069e-5 for all80 and1.001e-5 for target64.
No production source/configuration has changed.

The validation HF deterioration triggers the already-authorized small nonlinear
readout control on the same cached features/splits. CPU phase-unpacking parity,
zero-initial-output and old16-mask checks passed plus syntax/real import. It ran
only after both linear supervisor children had exited.

The apparent overall gain comes mainly from the noisy side. For target64 the
test velocity-error reductions at sigma0.0625/0.25/0.5/0.875 are respectively
-0.905%/-2.380%/+6.906%/+31.690%. The first two cleaner strata deteriorate.
Because clean error equals sigma-squared times velocity error in this comparison,
an across-sigma clean MSE gain can coexist with worse clean-side detail. No
claim of perceptual improvement follows from the25% pooled clean MSE reduction.
All16 test images have worse pooled HF error for both linear scopes. The paired
bootstrap95% CI of the target64 HF-MSE increase is[0.0036585,0.0044531]; images,
not individual pixels or repeated noises, are the bootstrap units.

## Nonlinear head control

The validation-selected target64 linear head receives four phase-specific
2048->128->64 SiLU residual MLPs,1,082,112 extra parameters. The fixed input
normalization uses calibration data only. The output starts at zero, retaining
the selected linear function. Only these MLPs receive1000 FP32 AdamW updates
at peakLR1e-3, warmup20/cosinefloor0.1, weightdecay0.01 and clip1, using cached
actual BF16 features and the same calibration-only spatial-preimage targets.
The body/input/bridge/R/TE/LLM adapter/VAE remain frozen. No noisy-state bypass
or teacher/reference input is added at inference.

Trained250/500/1000 states have validation velocity MSE
0.561475/0.578609/0.591231; the selected linear head alone is0.547501.
Validation therefore selects trained250. Raw1000 remains saved and is not
replaced with the initializer or the selected state. Training loss decreases,
but validation worsens with further updates. This bounded control does not
show a generalization benefit from added nonlinear capacity.

The actual normal-loaded source model with the selected linear weight and
private MLP hook reproduces the cached-feature prediction with clean MSE0.
The trained MLP state is serialized and reloaded before this check. This is a
private prototype, not a nonlinear module folded into the existing linear
matrix or a shipped native production configuration.

| Test control | Velocity MSE | Clean MSE | HF MSE | Error reduction velocity / clean / HF |
|---|---|---|---|---|
|Baseline|0.533955|0.110362|0.071311|reference|
|All80 linear|0.499775|0.082689|0.075116|6.401% /25.075% /-5.336%|
|Target64 linear|0.499030|0.082609|0.075359|6.541% /25.147% /-5.675%|
|Target64 linear+MLP128, trained250|0.512746|0.084541|0.081212|3.972% /23.397% /-13.884%|

The MLP does worse than the selected linear head on all three pooled test
measures. This does not prove that every nonlinear readout would fail: one width,
objective and1000-update schedule on64 calibration images are a bounded test.
Spatial-inverse residual targets and bridge conditioning also remain confounds.

## Decoded and pure-generation review

All12 linear matrices and all8 nonlinear generation matrices were actually viewed,
including matched full-body crops. The4 combined held-out pages were also viewed.
At sigma0.25, each row starts from the SAME noisy teacher latent and takes ONE
prediction, x_clean=x_t-0.25*v_pred. It is not generation from sigma1. The VAE
reconstruction, rather than the original pixel image, is the decoded-error
reference, isolating readout/prediction effects from the VAE's own reconstruction.

| One-step sigma0.25 decoded test score, content only | Baseline | All80 linear | Target64 linear | Linear+MLP128 |
|---|---|---|---|---|
|Mean per-image PSNR dB|24.199|24.023|24.034|23.918|
|Mean per-image SSIM|0.84029|0.83441|0.83441|0.82995|
|Pooled pixel-MSE change versus baseline|reference|+3.841%|+3.743%|+6.442%|

All16 held-out images have worse decoded pixel MSE under all three calibrated
controls at this sigma. Some outlines look stronger, but fine hair/text/clothing
is not consistently recovered. Denoising a teacher state already preserves much
of its composition; this must not be presented as memorized pure T2I reproduction.

Pure T2I uses the three previously reviewed characters, each upper-body/full-body,
Euler40, fixed shift3,1024square, nativeSDPA, FP32 model/state/VAE with BF16 compute.
Linear comparisons include CFG3.5 at seeds611809507/918273645 and supplementary
CFG1 at611809507. The MLP comparisons use that first seed at both CFGs. Prompts
explicitly request simple backgrounds and clean lineart; many results are mostly
monochrome. This is a limited style/prompt sample, not a general benchmark.

At CFG3.5 calibration often darkens lines and changes geometry, but small faces
and clothing retain jagged/doubled lines and patchy detail. The MLP does not
consistently improve those artifacts. CFG1 is visibly less coherent in all
controls and is not rescued by either head. It has no guidance amplification,
so a CFG3.5-only artifact explanation is insufficient for these prompts.

Private evidence under outputs/audits/run184_general_head_20261021:
`review_report.json`, `linear_sigma_analysis.json`, `nonlinear/report.json`,
`comparison_final.json`, `matrix_heldout_all_heads_1..4.png`, linear
`matrix_t2i_{portrait,fullbody}[_detail]_cfg{1,3.5}.png`, and nonlinear
`matrix_{portrait,fullbody}[_detail]_cfg{1,3.5}.png`. Images, reproductions,
matrices, source captions, weights and feature caches are deliberately untracked.

## Interpretation and production boundary

The earlier one-image readout fit does not establish that a multi-image fit will
repair run184. The present linear fit transfers some coarse denoising gain to
calibration-held-out images, while fine and decoded errors deteriorate. A small
nonlinear readout on the same features does not repair that failure. There is
therefore no accepted head-only remedy or candidate promotion from this test.

Neither failure proves irrecoverable information loss in the head or a strict
capacity limit. The fixed historical bridge/R, sigma-dependent feature/readout
mismatch, inverse-target objective and body features have not been separated
by this frozen-body experiment. A fresh64ch/R-free clean model is a DIFFERENT
condition and is not covered by these conclusions. The one-image and multi-image
studies also differ in training history and objective; their contrast alone
does not identify a unique cause.

Both GPU phases exited0. The normal-format linear candidate differs only in the
final head tensor; source hash, frozen modules, run params and sample configuration
remain unchanged. No source optimizer was loaded or edited. Production remains
stopped153785 and no server was restarted. Private-driver syntax/import and CPU
postprocessing checks pass; no frontend/backend runtime source was edited.
The follow-up is stopped after recording the completed review. Keep evidence
until owner review; propose any expendable files with fresh measured capacity,
without deletion.

Final read-only API/source check confirms stopped153785, training inactive,
exact params/sample equality and the original source SHA above. The ignored
study root measures14.509749GiB physically. Its normal-format candidate copy
accounts for9.070091GiB of that total and is marked cleanup_proposed: native
reload acceptance is complete and the preserved original source plus compact
selected head can reconstruct it. This is an overlapping child, not additional
storage. No deletion occurred. Other evidence remains retained for owner review.
Scoped documentation whitespace checks pass; a whole-worktree check still
reports pre-existing trailing whitespace in frontend/.package_hash, left untouched.

Owner subsequently authorized the proposed duplicate cleanup. The9.070091GiB
native-format copy was deleted after a fresh path/size/SHA/dependency dry run;
the protected Original checkpoint, compact head overlay and comparison evidence
remain. Inventory marks that child cleaned. See
`QWEN21_ANIMA_HEAD_COMPARISON_20261021.md` for the subsequent Git artwork audit
and the native-head comparison, including why this velocity80 linear-only test
does not isolate the earlier fresh64 clean-head one-image calibration result.
