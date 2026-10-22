# MOSS detailed guidance acceptance — 2026-10-17

The NAG boundary recorded here is superseded by the [NAG audit](MOSS_IMAGE_NAG_2026_10.md).

Generation and scheduled/on-demand training previews now consume the seven
existing CFG controls. The public default values remain in `param_defaults.py`.
No endpoint or parameter was added. The capability payload enables generation
`cfg_schedule`/`advanced_cfg` and the seven preview controls; training UI now
offers MOSS `snr_based` and labels the threshold floor as a velocity magnitude.
NAG remains refused.

## Numerical contract

- Constant retains the native CFG scale. Linear, powered, cosine and exponential
  curves use the shared calculator with progress=1-sigma, sigma_max=1. Partial
  image edits start at their actual native sigma; Heun correctors use their own
  next sigma. End=null uses the base CFG. Start/end may be below one or descending.
- `snr_based` with positive alpha measures ||conditional-null||²/||null||² for
  each image, using FP64 reductions. The shared overshoot limiter applies
  base/(1+alpha*sqrt(ratio)), bounded by the configured endpoints. Null norms
  <=1e-8 use the start value. Alpha=0 retains the base scale. It does not rescale
  other curves. Images do not share SNR reductions.
- Negative text is encoded whenever the curve can require it, including base
  CFG1 with nonunity endpoints. All-unity curves can omit the negative branch.
  Unity rows retain the conditional prediction exactly, including mixed batches;
  nonfinite predictions are rejected before clipping can hide them.
  Native negative-block skip windows and positive SLG semantics are preserved.
- Positive threshold percentiles clamp the final FP32 velocity after CFG and
  SLG, including CFG1. The shared per-image absolute quantile and minimum
  magnitude define the clamp. There is no division, pixel clamp or x0 clamp.
  Percentile=0 bypasses it. This is the existing repository threshold convention.
- Normalized options and actual stage/sigma/per-image scale/SNR are saved in
  `moss_image_actual.sampling` and preview `moss_image_sampling_actual`.
  Untaken/no-op generation records an empty trace and zero evaluations.
- Shared exponential curves use an algebraically equivalent negative-exponent
  expression above power50 to prevent exp overflow. The default-power path is
  unchanged. Tests cover powers through 1e308 and exact curve endpoints.

## Verification

The final focused CPU stage/runtime/solver matrix passed 304 tests (24 CUDA skips),
including six exact upstream default-output comparisons, signed analytical
post-CFG/SLG clamp integration, Heun/partial-stage oracles, SNR batch isolation,
eight real ASGI route/gallery PNG metadata cases, four public training
create/edit/YAML/sample-config extraction cases and native/packed/parent-hybrid
resident versus streamed operation comparisons with LoRA, Control and SLG.
Two final zero/near-zero-null edge tests also passed, including strict JSON
serialization without nonfinite receipt values.

The wider CPU regression passed 1,485 tests, 69 skips and six subtests in 334.31
seconds. It predates the final unity-row/nonfinite guards and extra public-training
cases; the final 304-test matrix covers those additions. Backend compilation and
real API/trainer imports succeeded with CUDA initialization stubbed and asserted
absent. Main's shared U-Net ref remains `2b8ed01d`, already merged previously.
CPU/frontend receipt（非公開証跡）.

Actual CUDA passed 64 stage/production cases and six mutable Full preview/save/
resume cases on native and parent-hybrid bases. Saved WebP receipts contain the
normalized guidance and traces; two-step continuation matches uninterrupted
training. The first CUDA stage/production and preview probes verified owner idle before/after.
The final stage/production probe repeated 64 cases after the unity-row/nonfinite
guard repair and verified idle before/after. The final six preview cases also
passed (16.36 seconds), but their post-run ownership guard found the owner busy
and interrupted receipt construction; further GPU tests were stopped. That
log-only result is retained separately. No server was mutated.

Frontend static review covered existing form transports in all four operation
paths, training capability gates, saved-value restoration, queue and Studio result
handling and error/cancellation paths. Eighteen Node helper/contract tests and
eleven source syntax transpiles passed. Owner semantic typecheck/build and live
UI acceptance remain pending.

The official packed SFT/Qwen production path completed 512px/20-step Heun/Karras
with Flash attention and 32 swapped blocks: 124.000 seconds, peak allocated
9,922,090,496 bytes, 78 model calls and 39 guidance stages. The recorded CFG
moves from 0.5 at sigma1 to 2.94 at sigma0.024 (the final evaluated native sigma).
The output was visually inspected: a fox in snow is present, but the aggressive
99th-percentile/minimum1 velocity clamp produced coarse tonal/pattern artifacts.
This proves execution and receipt wiring, not a recommended preset or image
quality acceptance. The default threshold remains disabled.

Evidence: CUDA stage/production（非公開証跡）,
preview/resume（非公開証跡）,
final preview ownership interruption（非公開証跡）,
official generation（非公開証跡）.

## Remaining boundaries

NAG requires attention-level implementation and remains unavailable. Reference
conditioning, other solver coordinate ports and broader official-weight image
quality/training convergence are separate pending acceptance surfaces. The option
census distinguishes seven connected guidance controls from six pending preview
NAG controls. Shared mechanisms classified as unexhausted are not claimed tested.
