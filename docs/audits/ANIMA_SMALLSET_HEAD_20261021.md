# Eight-image native64 head diagnosis

Status: original4000 and swap4000 completed and were visually reviewed.
Shared-head calibration was restarted after a scalar-hash fixture repair;
its quality results remain pending. This is an extension of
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

Full GPU training, calibrated output quality and matrices are pending acceptance.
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
budget; neither universal head-capacity failure nor a successful head remedy has
been established before completing the shared-head intervention.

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
and will check fixed non-head hashes, native candidate generation reload parity,
codec identity and production settings before rendering final matrices. No
production run/model/head was changed. Calibrated quality is still pending.
