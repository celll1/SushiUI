# Eight-image native64 head diagnosis

Status: real3-update preflights passed; original4000-update arm started. Final
memorization results are pending. This is an extension of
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
