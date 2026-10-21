# Eight-image native64 head diagnosis

Status: both4000-update arms, shared-eight head fitting, ordinary native reload
and all final matrix reviews are complete. Head fitting improves all eight
images' mean PSNR, but strict all-image acceptance remains unmet (4/8 pass).
This is an extension of
the fresh native64 one-image result, not of production run184's legacy80 weights.
See [the fixed protocol](../decisions/ANIMA_SMALLSET_HEAD_PROTOCOL.md).

## Frozen conditions

Eight distinct General training images and four additional folder-disjoint
General images were selected from the previously audited dataset manifest.
Training excludes the visually reviewed multi-panel examples. Exact source
hashes, processed captions, split membership and face/clothing/content ROIs were
frozen before encoding/training in the ignored private selection. Content/ROI
metrics supplement the whole-canvas metric to avoid padding hiding detail errors.
Neither caption augmentation nor adapter/TE/VAE learning is enabled.

Both arms start from the original Anima base SHA256
`bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e`.
Original uses native16ch/stride8 velocity; swap uses target64ch/stride16 R-free
clean IO, token-lift N4096. Both keep D2048/flat28, with no U-Net/CNN or latent
refiner. The native64 initializer is the same verified path as the previous
study, calibrated from the first training image; the later supervised head test
is a separate condition. Source input alignment and spatial output halos remain.
There is no independent80-to64 output bridge or output R.

Each arm receives4000 BS1 updates (500 exposures/image), peakLR3e-5,
warmup20/cosine floor0.1, FP32 master weights/BF16 compute, native SDPA and
AdamW8bit, per-parameter clip8/global1. TE, LLM adapter and VAE remain frozen and
excluded. The deterministic image/sigma schedule deliberately rotates bins per
image: a naive eight-image/eight-bin cycle would correlate image and noise level.

Evaluate raw2000/final with Euler40, shift3, CFG1, seeds611809507/918273645;
teachers are never generation inputs. Fixed posterior/codec references are
checked again on decode. For the final raw swap body, fit shared phase-aware
W0+sigmaWt jointly on all eight training images with independent-noise evaluation,
plus a W0-only primary-ridge ablation. Ridge.001 is fixed before results; .01 and
.0001 are diagnostic sensitivity controls. The owner clarified that the objective
is detailed reconstruction of the trained images. Four-image fitting and unseen
evaluation are therefore deferred. The eight trained images are ALL calibration
targets and acceptance images. Four already prepared unseen caches remain unused
by the new swap/calibration evaluation. The original GPU child had already loaded
the earlier supplemental evaluation before this refinement; any extra original
outputs are excluded from the main judgment.

## Verification and limitations

The frozen-data preparation completed successfully through both real VAE paths,
including fresh target64/R-free calibration and12 encodes per codec. Two initial
preparation attempts failed before training: CPU-only fingerprinting was called
on a GPU module, then the private trainer fixture lacked architecture flags.
The fixture now hashes at CPU residency boundaries and declares the same flags
as the previously accepted probe. These attempts did not update a model or run.

CPU checks:18 passed across the new smallset and prior fresh-swap suites. Syntax
and real imports pass for all three new example modules. The CPU process stubs
CUDA imports and asserts no CUDA initialization; GPU children use a separate,
non-stub process. An initial regression invocation failed because backend was not
on PYTHONPATH; another encountered sandbox temp-file write denial. The final
exit0 run used explicit backend/root paths and the registered private temp root.
No frontend/API contract changes were made, so no frontend build is required.

Real separate-process GPU preflights completed three updates in both arms, with
100% gradient coverage, frozen conditioner SHA unchanged and ordinary native
reload MSE/max_abs0. Original head RMSdelta2.67029e-6; native64 head
RMSdelta2.74260e-6 and time-head RMSdelta2.76289e-6. Both head paths receive
gradients and updates; warmup's first zero-LR update is not counted as learning.
These are execution checks, not successful memorization.

Full GPU training and calibrated output review are recorded below.
A successful process exit or falling loss is not a fine
detail pass. Preserve raw final weights and distinguish ordinary SGD, supervised
head fitting and any future continuation. Original velocity versus swap clean is
an objective difference; this study cannot identify that confound by itself.

Production run184 remains stopped at153785. The sole private supervisor owns GPU
children sequentially and has no production start/stop/resume/promotion calls.
Settings and sample invariants are recorded for final comparison. Private model,
optimizer, image/crop/matrix, latent, caption manifest and inventory files remain
ignored. This audit and the protocol contain no teacher artwork or reproductions.

## Original-Anima raw4000 control

Completed exit0 at2026-10-21T14:42:05UTC, with4000 updates/500 exposures per image.
Conditioner SHA is exactly unchanged; optimizer excludes the adapter. Ordinary
native reload prediction MSE/max_abs is0. Codec identity and decoded training
references remain exact. Training-stage time6214.688s includes the raw2000
evaluation and final snapshot; peak allocated19.4842GiB. The raw final snapshot
SHA256 is `fe1230c4cba642acf32fbe071e530358a24a1fbcbd5a457da0dc41b1ee7fd1b8`.

All12 matrices were actually viewed: both seeds, first/last four trained images,
full/face/clothing. At2000, geometry and local patterns are substantially wrong;
at4000, all eight recover recognizable original composition and much finer
hair/eyes/fabric/ornament details. Line hatching, fine hair strands, eye highlights,
braids and clothing folds are reproduced without the previously discussed coarse
swap-like block artifacts. Some small shifts and residual differences remain.

Numbers below average eight TRAINED images times two seeds, referenced to the
frozen original VAE reconstruction, without registration or image selection.

| ROI | Raw2000 mean PSNR/SSIM | Raw4000 mean PSNR/SSIM | Raw4000 passing cases |
|---|---:|---:|---:|
| Full |11.0053/.56699|31.4551/.97576|10/16|
| Content |10.2679/.43732|30.1901/.96987|9/16|
| Face |10.5133/.31011|30.5904/.96493|11/16|
| Clothing |9.9328/.31409|32.2384/.96229|13/16|

The strict ALL-ROIs/BOTH-seeds28dB/.90 gate passes3/8 images (sample02/04/05),
so the entire eight-image control is NOT a full numeric memorization pass.
Worst face PSNR16.4625/SSIM.75580 show why aggregate means cannot establish
universal success. The visual reproduction is much stronger than at2000, but
500 exposures/image have not yet established the same complete memorization
as the earlier1000-update one-image test. Treat remaining optimization/exposure
budget and pixel alignment as open issues, not evidence of an original-Anima
capacity limit. Continue the authorized matched swap/raw versus shared-head
comparison; do not attribute all remaining error uniquely to VAE swap based on
this incomplete native control. No criteria have been relaxed after observing it.

run184 was read-only checked stopped153785 with no active training at14:59UTC.
The private swap arm continues under the existing supervisor; no new GPU process
was started by the review. Original matrices and per-image metrics remain ignored.

## Fresh native64 raw4000 and calibration recovery

The swap arm completed exit0 at2026-10-21T16:31:08UTC. It has the verified
target64/R-free clean head, flat28/token-lift N4096/D2048, not the old80ch
production topology. All4000 image/sigma/LR entries match the original arm.
Conditioner SHA is exactly unchanged; normal native reload MSE/max_abs0 and VAE
reference/hash checks pass. Final weight SHA256 is
`99b99e6359370a575eb943bcd85497d863c011869d10df68ab929b0683c72936`.
Head W0/Wt RMS changes are.00156038/.00176550; gradients at update4000 are
.0178202/.00828327. Gradient coverage is100%; missing optimizer coverage does
not explain the remaining readout error. Training-stage6240.843s includes the
raw2000 evaluation/final save; peak allocated19.6967GiB.

All12 new original-versus-swap matrices were actually viewed, with both seeds
and full/face/clothing crops. Raw2000 has severe blur, blocks, and incomplete
structure; raw4000 reproduces the image identity/composition and substantial
fine hair, eyes, ornament, text and fabric. Remaining differences include
double/rough line edges and small local shape/texture errors. For example,
sample05's mouth and outlines differ visibly from its frozen target-VAE reference.
Do not relabel the earlier raw1000/2000 failures as successful convergence.

| ROI | Swap4000 mean PSNR/SSIM | Passing cases (two seeds) |
|---|---:|---:|
| Full |30.1607/.94587|12/16|
| Content |28.6165/.92681|10/16|
| Face |27.5627/.91568|6/16|
| Clothing |28.2871/.92029|10/16|

Strict all-ROI/both-seed acceptance passes3/8 (sample01/04/06), so this is NOT
complete eight-image numeric memorization. Different images pass than original;
compare each model to its own frozen codec reconstruction. A direct causal
original-versus-swap comparison still has the velocity/clean objective confound.
The native64 architecture can already express substantial fine patterns at this
budget; the shared-head intervention below measures a readout contribution
without establishing a universal head-capacity failure.

The first calibration child exited1 before fitting any head, because frozen
state hashing reinterpreted a0-D floating buffer as bytes without flattening.
The raw training/optimizer/generation artifacts were untouched. The repair
flattens before byte reinterpretation and includes tensor name/shape/dtype in the
digest. A new regression checks scalar float/bool buffers, empty tensors and
excluding only the selected fitted parameter;13 smallset tests pass, with syntax
and real imports passing. The empty failed calibration directory was preserved
under a separate name after verifying its path and contents; nothing was deleted.

After the old supervisor and all children exited, a single continuation owner
revalidated both raw checkpoint hashes and resumed ONLY calibration at17:01UTC.
It preserves the failed supervisor report, uses the same raw native64 snapshot,
and checked fixed non-head hashes, native candidate generation reload parity,
codec identity and production settings before rendering final matrices. No
production run/model/head was changed.

## Shared-eight readout result

Recovery completed exit0 at2026-10-21T17:14:03UTC. Its successful recovery report
supersedes the preserved failed supervisor report for calibration completion;
neither raw arm was retrained. Fit ONE phase-aware head jointly on all eight
trained images, with16 noisy states/image (eight sigmas times two noises),
131072 regression rows/phase. No image-specific head or unseen-image gate was
used. W0-only keeps the raw time-head weights; W0+sigmaWt fits both existing
matrices. Body, input, norm, AdaLN, bias and spatial halos remain fixed. No SGD
updates follow calibration in this study.

The non-head content fingerprint is exactly unchanged:
`8f6b8e1d403783b3314d6ddd506167bfcd83a409ca769b02162a40e092c698f9`.
The materialized native64 candidate normally reloads and reproduces the saved
sample00/seed611809507 generation latent with MSE0. Its output and time-head
weights are256x2048, with no independent output bridge or output R. The frozen
target codec hash remains
`b8480e5acc899ef449c9bf47808451831345c126089ffd6cc472fa4728d4c13b`;
all eight reconstruction references remain pixel-exact. These checks do not
substitute for image-quality acceptance.

All24 final matrices were actually viewed: primary comparison and time-head
ablation, both seeds, first/last four images, full/face/clothing. Calibration
reduces rough/doubled edges and improves eyes, hair strands and fabric contours.
Fine linework remains identifiable across multiple distinct images, so the
earlier one-image improvement was not exclusively a single-image head effect.
It does not perfectly reproduce every pattern: sample05's mouth/contours and
sample00's second-seed geometry remain visibly different, and sample02 clothing
and sample03 second-seed details do not meet the fixed numeric criterion.

The following means include all eight trained images and both seeds, compared
to the SAME frozen target-VAE references, without registration or selection.

| Condition | Full PSNR/SSIM | Content PSNR/SSIM | Face PSNR/SSIM | Clothing PSNR/SSIM | All-ROI/both-seed images |
|---|---:|---:|---:|---:|---:|
| Raw4000 |30.1607/.94587|28.6165/.92681|27.5627/.91568|28.2871/.92029|3/8|
| Shared W0 only |31.7194/.95590|30.1750/.93997|28.8127/.93263|29.5213/.93519|3/8|
| Shared W0+sigmaWt |32.6584/.96178|31.1163/.94786|29.7050/.94236|30.4366/.94476|4/8|

W0+sigmaWt passes15/16 full,13/16 content,12/16 face and11/16 clothing cases.
The overall all-eight pass is FALSE. Worst fitted face remains21.7329dB and
worst fitted clothing18.0519dB. Do not infer complete success from aggregate
means or15/16 whole-canvas passes.

| Image | Raw face PSNR | Fitted face PSNR | Raw clothing PSNR | Fitted clothing PSNR | Fitted all-ROI/both-seed pass |
|---|---:|---:|---:|---:|---|
| sample00 |22.3612|24.0986|21.6968|23.1216|No|
| sample01 |28.9912|31.1700|28.9878|31.7918|Yes|
| sample02 |26.8293|29.0817|24.2861|26.3698|No|
| sample03 |30.1442|32.2558|30.1754|32.0687|No|
| sample04 |30.3782|33.1858|33.5192|36.7136|Yes|
| sample05 |25.7245|27.8015|28.2848|30.0590|No|
| sample06 |29.2314|31.3206|29.9457|32.1880|Yes|
| sample07 |26.8418|28.7263|29.4013|31.1801|Yes|

PSNR entries in this per-image table are two-seed means; the pass column instead
requires EACH seed and EACH ROI. This explains sample03's failed overall gate
despite apparently high mean face/clothing PSNR. No threshold was relaxed.

## Time dependence, residual errors and head rank

Time-head fitting adds about.94dB full/.89dB face/.92dB clothing over W0-only.
The body and inference path are identical, so these differences directly show
that both ordinary and time-dependent readout optimization contribute to the
remaining error. They do not prove that more head parameters are necessary.

Independent evaluation noises are911001/911002, distinct from fitting noises
737801/737802. These are noisy TEACHER-state denoising diagnostics, not pure
T2I generation. Clean MSE averages all eight images/two noises:

| Sigma | Raw4000 | W0-only | W0+sigmaWt | Fitted high-frequency MSE |
|---|---:|---:|---:|---:|
|0|.0082370|.0072008|.0065596|.0054331|
|.0625|.0035818|.0027694|.0022210|.0043776|
|.125|.0031230|.0025056|.0020805|.0041317|
|.25|.0027218|.0023482|.0020583|.0040104|
|.5|.0027864|.0026261|.0024334|.0043992|
|.75|.0035169|.0033432|.0032138|.0053870|
|.95|.0068213|.0060764|.0055695|.0084541|

At sigma.25, fitting reduces clean MSE24.4% and high-frequency MSE20.7%;
at sigma.0625 the reductions are38.0%/31.8%. Remaining clean-side error is
substantial. The original velocity model's clean error at sigma0 is trivially0
from x_clean=x_t-sigma*v; it is NOT a learned-reconstruction advantage at that
endpoint. Native clean output is evaluated directly, with no division by zero.
Lowering ridge from.001 to.0001 changes mean sigma.25 MSE only.0020583 to
.0020131 and sigma.95 slightly worsens. Stronger ridge.01 is worse; simply
relaxing this regularizer does not remove the residual. Sensitivity conditions
have denoising metrics only; no generated-image quality is claimed for them.

Saved PURE-T2I final latents also improve, without any teacher-state input:
mean native64 MSE.0080977 raw ->.0066739 W0 ->.0061088 W0+sigmaWt;
spatial first-difference error MSE.0087056 ->.0072817 ->.0063776. The latter is
an error-gradient diagnostic, not a perceptual block-noise score. The joint fit
reduces these pure-generation errors24.6%/26.7% respectively.

A separate CPU-only check measured the effective readout W0+sigmaWt for each
of four phases at sigma0/.0625/.25/.5/.95. Every64x2048 matrix has row rank64,
before AND after fitting (FP32 relative numerical tolerance). Across these
measurements raw singular gains span.1674–3.1070, condition numbers12.93–15.14;
fitted gains.3094–2.7143, conditions6.18–7.12. Calibration improves conditioning,
without restoring a missing algebraic output rank. This is the hidden-to-native
readout, not the deprecated legacy16-to64 bridge's spectrum. Norm/AdaLN,
empirical hidden covariance and fixed spatial halos are outside this matrix
measurement. Full row rank does NOT prove that actual hidden features contain
all needed detail, nor that a single shared linear mapping can decode it.

Conclusion: head optimization is a measured contributor, and its improvement
extends to eight jointly fitted images. Head-only calibration is insufficient
for complete memorization at this budget. This does not establish a universal
head-capacity bottleneck or permanent information loss: the original native
control also fails full eight-image acceptance at500 exposures/image, and the
two arms use different objectives. Residual feature learning, shared linear
readout restrictions and optimization/exposure budget remain unresolved.
Matched longer raw-versus-calibrated continuation or a frozen-body nonlinear
readout control would distinguish them; neither was executed or substituted for
the raw/fitted outcomes above. No generalization claim is made.

## Final production and artifact boundary

A final read-only API check after calibration completion confirmed run184
stopped153785, no active training, and exact original params/sample equality.
No production restart, resume, configuration change or candidate promotion
occurred. The post-fit rank/latent diagnostics ran entirely on CPU and asserted
no CUDA initialization. All GPU children exited before the final review.

Raw final weights/optimizer/RNG, the fresh initializer, fitted native candidate,
compact head overlays and private image evidence are retained for owner review
and any explicitly selected continuation. Superseded three-update preflight
snapshot directories are cleanup proposals only; their reports/logs stay useful.
Measurements, retention reasons and non-overlapping cleanup estimates live in
the ignored probe ledger. No artwork, reconstruction, generated matrix, latent,
weight, optimizer or inventory is added to Git. The unrelated frontend hash is
left untouched. The scheduled follow-up is paused after completing this study;
the all-eight quality criterion remains unmet, not silently declared successful.
