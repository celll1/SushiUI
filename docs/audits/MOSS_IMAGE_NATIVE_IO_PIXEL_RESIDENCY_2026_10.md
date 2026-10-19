# MOSS native IO CPU pixel residency

Date: 2026-10-19. Baseline: `fe946e99`. The offline plain-IO conversion
manifest path is shared by the CLI and public CPU worker.

## Change

Manifest preflight still validates all image declarations, split membership and
post-fit pixel overlap before either encoder runs. It now records paths and
hashes instead of retaining every expanded RGB tensor. Encoding rereads one
image, verifies both source bytes and fitted pixels against preflight, then
releases that tensor before sigma cases are generated. Changed bytes fail even
when decoded pixels are unchanged. Image IO and fitting run twice; this trades
additional CPU/IO work for bounded expanded-pixel residency.

Cancellation is checked before every sigma allocation. Seed domains, normalized
pixel fitting, posterior mode, case ordering, metadata receipts, defaults and
public request contracts are unchanged. Prepared latent states, model weights,
teacher outputs and regression matrices still consume memory independently;
this change does not make the entire conversion constant-memory.

## CPU evidence

- 49 tests: pixel lifetime, exact independent noise-domain reconstruction, global
  RNG preservation, mutation before/during encoding, between-sigma cancellation,
  manifest preflight, real codec migration, generation, export and training.
- 59 integration tests: public CPU worker/API, target-channel checkpoint
  restoration and Parent-grid conversion.
- 2 independent readout tests: for a 3-to-7 channel expansion, project the full
  native output head into the four-dimensional complement of the source center
  map. It starts at zero, receives finite nonzero gradients in every complementary
  direction, and acquires nonzero weights after an explicit update. Both ordinary
  and Gaussian boundaries are exercised.
- Changed Python files compile; real API/trainer/calibration imports and all
  three test processes complete without CUDA initialization.

All 110 cases pass without failures or skips. The only pytest warning is an
already-imported `anyio` assert-rewrite warning.

A separate fresh-process probe uses 32 distinct 1024x1024 solid-color PNGs, two
sigmas, and tiny deterministic encoder stubs to isolate pixel preparation:

| Measurement | Before | After |
| --- | ---: | ---: |
| Process peak working set | 1,126,473,728 bytes | 736,227,328 bytes |
| Peak growth from pre-fixture baseline | 427,675,648 bytes | 39,944,192 bytes |
| Prepared cases | 64 | 64 |
| Case SHA-256 | `a64218f3959c41691dfe53e2d0e4fd7f5b860385dc23556d9357cdb790b4c41b` | same |

This measures pixel-stage memory, not the official model's total memory or
throughput. The lifetime test separately proves that no prior pixel tensor is
retained when the next is read. Machine-readable measurements and scope are in
data/moss_native_io_pixel_residency_cpu_2026-10.json（非公開証跡）.

## Main channel-basis review

Main `3aea3aff79bb792f2b950b20ee2a25888b9f9ae0` generalizes native-width codec
boundaries and clean-readout calibration across other ports. MOSS already uses
`target_channels_v1`: spatial maps fold into full target-width trainable patch
projections/halos, with no permanent separately parameterized narrow output
branch. Its fresh calibration synchronizes native IO and global-summary EMA and
refuses a started EMA. The new complement oracle above verifies that expanded
readout directions can learn; copying main's alternate layout is unnecessary
for that requirement and would change saved MOSS contracts. Main's separately
calibrated clean-head layout remains a distinct possible follow-up, with no
claim that MOSS currently implements it.

No frontend source or REST/default/spec changes are required. Browser acceptance
and a new frontend build are not claimed for this backend-only change. Official
GPU quality/performance, total CPU model/latent memory, learned vision/reference
training and unexhausted option combinations remain pending. The training table
retains 408 top-level defaults and 448 rows.
