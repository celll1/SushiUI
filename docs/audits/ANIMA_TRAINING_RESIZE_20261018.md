# Run184 training resize audit (2026-10-18)

## Findings

The active image path does not resize down and back up, or repeatedly resize a
previously resized image. It opens the original file, composites alpha over white,
performs one direct Lanczos resize to its bucket, and supplies those pixels to the
target VAE. There is no interpolated latent-grid conversion in this run's
`target_native` path. This excludes an extra preprocessing resize in the inspected
path; it does not exclude quality loss from the configured resize itself.

Two quality concerns remain: small sources are enlarged to the minimum configured
bucket, and `resize` stretches the image to the bucket's aspect ratio. Both occur
before the VAE and therefore affect the teacher pixels. They are independent of
whether the swap preserves the original token grid.

## Active configuration and image census

The API parameters and startup log agree: base resolutions `[1024, 1280, 1536]`,
bucket alignment 32 pixels, `resize`, multi-resolution `max`, `swap_onthefly` latent
encoding, crop augmentation off, resolution curriculum off, REPA off. The target
codec is Qwen-Image 2.1, 64 channels, 16x spatial compression; Anima uses flat ssDiT,
patch 2, D=2048. No parent-grid transport, U-Net, or local latent refiner is active.

The four saved dataset caches contain 154,304 items. Bucket selection on every
saved width/height exactly reproduces the running process's logged bucket counts.
This avoids rebuilding captions, concept batches, or a training run.

| Saved source geometry versus assigned bucket | Items | Share |
|---|---:|---:|
| At least one axis enlarged | 54,027 | 35.013% |
| Larger-axis scale >1.25 | 26,141 | 16.941% |
| Larger-axis scale >2 | 1,723 | 1.117% |
| Aspect stretch >5% | 6,766 | 4.385% |
| Aspect stretch >10% | 87 | 0.056% |

Counts use saved source metadata, not a full scan of current file headers. They
count dataset items, not concept-multiplied training occurrences. Aspect stretch
is `max((target_w/source_w)/(target_h/source_h), reciprocal)-1`; it is distinct
from the resize scale. Rare extreme panoramas have much larger distortion.

| Dataset | Items | Enlarged on either axis | >2x enlargement |
|---|---:|---:|---:|
| artist (19) | 116,606 | 41,887 | 1,257 |
| pixiv_archive (42) | 4,195 | 987 | 82 |
| dataset-C (38) | 404 | 192 | 17 |
| image-tag-caption-dataset (39) | 33,099 | 10,961 | 367 |

`BucketManager.select_bucket` first chooses the best aspect candidate at each base
resolution, then selects the largest candidate requiring no upscale. If all three
candidates upscale, it chooses the least-upscaling candidate; it does not create a
smaller native-size bucket. Thus `max` does not mean upscaling is forbidden.

It also does not search *every* bucket for a no-upscale alternative. For 385 items
some other available bucket fits without enlargement; for 304 of them such a
bucket has aspect stretch <=5%. This is a possible policy improvement, with a
tradeoff in aspect or resolution, not evidence of another interpolation pass.

Header-only checks confirm examples of substantial enlargement:

- An actual 200x200 source becomes 1024x1024 (5.12x both axes).
- An actual 236x161 source becomes 1216x832 (about 5.17x).
- An actual 1000x99 banner becomes 2048x512 (2.05x versus 5.17x axes).
- An actual 200x50 source becomes 2048x512 (10.24x both axes).

Enlargement cannot recover missing lines; it can enlarge existing JPEG/WebP
artifacts and interpolation halos. Direct aspect stretching also changes shapes.
These are plausible contributions to teacher quality, not proof that they cause
the current generated-detail artifacts.

## Exact pixel-boundary checks

The probe calls the real `BaseTrainer.encode_image`, Anima `vae_encode`, and
`NormalizedImageVAE` wrapper, replacing only the expensive codec CNN with a
CPU capture module. It records PIL resize calls and the tensor entering the raw
codec. It does not initialize a trainer or execute a VAE CNN/DiT.

| Previously inspected teacher | Actual file W x H | Training bucket W x H | Stored latent BCHW |
|---|---|---|---|
| teacher-A | 2480x2564 | 1440x1536 | 1x64x96x90 |
| teacher-B | 2480x2734 | 1440x1632 | 1x64x102x90 |
| teacher-C | 3774x3777 | 1536x1536 | 1x64x96x96 |

All three have exactly one PIL Lanczos resize and one raw-codec call. Their raw
codec RGB pixels match a direct original-to-bucket Lanczos reference with maximum
absolute error **0**. The fourth channel is opaque, also with error 0. Native latent
geometry is exactly H/16 x W/16. No source image is first reduced to 1024 and then
enlarged to its training bucket. Buffer refills reopen the original, so resizes do
not accumulate across epochs/windows.

The earlier artifact-attribution teachers used a documented 1024-square letterbox
for controlled comparisons. They are not reproductions of these training bucket
pixels. Their one-step denoising and VAE comparisons remain internally matched,
but must not be described as exact run184 batch replays.

## Metadata and configuration caveats

We checked 64 randomly selected headers per dataset plus the three known teachers:
259 readable images, 5 saved-dimension mismatches, 0 resulting bucket changes, and
0 nontrivial EXIF orientations. This is a bounded sample, not a full metadata
consistency certificate. The active setting is `rescan_before_training=off`.
For example, the teacher-C source is now 3774x3777 but the saved size is 1993x1995;
both select 1536x1536. Actual pixels come from the current original file, not a
cached image thumbnail. Twelve additional targeted extreme-header checks confirm
the enlargement examples above; one has changed source dimensions.

There are no conflicting per-path bucket assignments across the four cached
datasets. The path-only latent buffer therefore has no conflicting bucket sizes
in this census.

A separate existing configuration defect is visible in `train_runner.py`: its
four `trainer.train` calls hardcode `bucket_strategy="resize"` and
`multi_resolution_mode="max"`. A future UI/API switch to `crop` or `random` would
need that forwarding fixed and verified. It does not change this audit's run184
result because its configured values already are `resize` and `max`. This audit
changes no production preprocessing or training settings.

The target VAE's convolutional downsampling and bounded tile encode are codec
operations, not extra image resizing. The native compression checks in
`NormalizedFrameVAE` / `_FramePosterior` reject inconsistent geometry rather than
silently interpolating it. Calibration-only `calibration_grid` resampling is not
the runtime teacher-latent path.

## Verification and reproduction

`examples/anima_training_resize_audit.py` is CPU-only and uses an unpickler that
refuses every global class/function and persistent object. Primitive cache
roundtrip and refusal checks, syntax compilation and a real script import passed.
The real trainer/codec wrappers imported with CUDA initialization stubbed; the
probe verified `torch.cuda.is_initialized() == False`.

```powershell
venv/Scripts/python.exe -X utf8 examples/anima_training_resize_audit.py --run-dir <RUN184_DIR> --output <OUTPUT_WITH_PARAMS_JSON> --selection <ATTRIBUTION_SELECTION_JSON> --checkpoint <PINNED_CHECKPOINT> --log <ACTIVE_STARTUP_LOG>
```

Results are in `outputs/audits/anima_training_resize_20261018/`: `resize_audit.json`,
three lossless `*_training_pixels.png`, API parameter/status snapshots and
`extreme_header_checks.json`. Run184 continued updating throughout the CPU audit;
no one-image overfit run was started. For that later test, use a sufficiently
large source and pin the exact original-to-bucket pixels to remove enlargement
and geometry changes as confounders.
