# MOSS public generation result acceptance — 2026-10-17

The production MOSS backend returns a list of decoded PIL images. Generic image
routes previously treated that list as a latent tensor (txt2img/img2img) or passed
it to a single-image saver (inpaint/outpaint). All four routes now finish MOSS
outputs before those paths. Native solvers and model execution are unchanged.

| Surface | Result |
| --- | --- |
| txt2img REST | Existing batch_size produces every image in batch order; first image remains the legacy primary result |
| img2img / inpaint / outpaint REST | Existing single-image APIs save their MOSS list correctly; this change does not introduce batch request fields for editing |
| Metadata | Each image has its actual initial/ancestral seed, dimensions, batch index and requested batch size; replay uses batch_size=1; full sampling receipt retained |
| Gallery | All rows saved in one transaction; source/mask and VAE metadata retained; thumbnails created |
| skip_gallery | All files saved, no gallery rows/thumbnails; legacy first filename/image_path plus ordered filenames/image_paths arrays |
| Failure/cancel | Rollback removes this request's files, thumbnails and uncommitted rows, including save-after-write failures |
| UI static review | Shared getImageResultFiles retains every gallery/skip-gallery image for queue and Studio; primary selection unchanged; failure responses still follow existing catch paths |
| Seed boundary | Batch seed increments exceeding signed 63-bit replay range rejected before staging weights |

Tests use actual tiny MOSS production generation, HTTP ASGI requests with the real
four route functions, a real isolated SQLite gallery and real PNG/thumbnail saves.
The coordinator slot is stubbed for CPU verification. This is branch-local REST
acceptance, not acceptance of the owner's currently running server or UI build.
No server was started or restarted. Frontend semantic typecheck/build remains
owner-run; Node helper tests and syntax transpiles are separate evidence.

The [sampling audit](MOSS_IMAGE_SAMPLING_2026_10.md) records official-weight GPU
acceptance. The [implementation table](../guides/MOSS_IMAGE_DESIGN.md) retains the
remaining model and training boundaries. main is still at 2b8ed01d; its committed
shared U-Net changes are already merged into this branch.

## Verification evidence

- Latest focused CPU/ASGI suite: **18 passed** in 8.46 seconds, including real compilation/imports and an uninitialized-CUDA assertion.
- Frontend result-helper Node tests: **4 passed**; ten TS/TSX syntax transpiles passed. These do not replace owner semantic typecheck/build.
- Machine-readable receipt（非公開証跡）.

- MOSS/shared U-Net/legacy Ming regression: **952 passed, 45 skipped, 6 subtests passed**, 213.56 seconds. CUDA-dependent cases are skipped in this CPU harness; the separate sampling GPU audit records 204 actual CUDA cases.
