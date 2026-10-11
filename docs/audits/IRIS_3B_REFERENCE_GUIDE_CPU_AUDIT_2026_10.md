# Iris public RGB Reference Guide CPU audit (2026-10-11)

Scope: `codex/iris-3b` in the dedicated worktree. Main remained read-only at
`7d24f293`. Owner active-training API reported run 176 running. All backend
verification processes installed CUDA trigger stubs before API imports; the
final regression process printed `CUDA initialized: False`. No server start or
restart, GPU allocation, frontend build/type-check or browser acceptance was
performed. This is bounded CPU evidence, not full-task acceptance.

## Implementation

Native reference trajectories use resized RGB pixels and deterministic private
CPU noise. The ordered blend applies after Euler/Heun/DPM++ solver advancement
at the next sigma, with signed strength [-2,2] and integer 0–1000 windows on
effective-step progress. The clean preview blends references at sigma zero.
Known source pixels are restored after blending. Negative strength extrapolates
away from the reference; alpha is discarded for Guide and has no gating role.
DPM++ solver history remains ordinary; Guide is an external post-step projection.
Zero strength allocates no reference tensors and preserves baseline execution.
Guide adds no transformer passes. Nonzero configured Guide disables Spectrum
and FBCache with warnings even when a window never activates.

API extraction keeps guides in decoded condition order, removes style entries
from actual-control routing, and loads no ControlNet artifact for Guide-only
requests. Base64 and direct condition uploads work on all four image routes.
Uploads retain the existing one-image-per-config rule and reject simultaneous
Base64, input reuse or Style Transfer upload entries. Prepared-image reuse works
on image operations; Txt2Img reuse and missing Guide images return HTTP422
`iris_reference_invalid`. Raw option failures use `iris_control_invalid`;
malformed image bytes and upload conflicts retain shared decoding error codes.
Module flags, weights, prompts, preprocessors and style options are refused.
Shared metadata hashing preserves null reused-image placeholders, fixing the
observed image-save/gallery failure for source reuse. No image tensor enters
saved metadata; raw Base64 sanitation remains the shared existing path.

The frontend common selector restores Reference Guide creation, uses served
Guide defaults and signed strength bounds, and exposes input reuse/source
preview for image operations. Upload/editor inputs are hidden during Iris input
reuse. All four operation API transports skip loading stored reference bytes
for `use_input_image`; other references continue their existing temporary Base64
transport. Static review covered types/defaults, source-change invalidation,
queue/image transport, operation dispatch and existing progress/cancellation/
error paths. Owner build/type-check and browser behavior remain unverified.

## Verification

The final CUDA-stubbed venv regression ran these eleven suites:
`iris_3b_reference_guide_test`, `iris_3b_control_inputs_test`,
`iris_3b_quantized_gemm_test`, `iris_3b_control_job_api_test`,
`iris_3b_style_generation_test`, `iris_3b_style_attention_test`,
`iris_3b_generation_test`, `iris_3b_control_generation_test`,
`iris_3b_fbcache_test`, `iris_3b_spectrum_test`, `iris_3b_nag_test`.
Result: **429 passed**, one pre-existing pytest plugin-rewrite warning,
62.36 seconds. The quantized-GEMM wrapper runs actual Node contracts:
**10 passed, zero skipped**. Changed backend sources/tests passed py_compile and
real API/pipeline imports. OpenAPI parsed and route upload signatures matched
central empty defaults and all four documented binary-array transports.

Guide evidence includes independent blend arithmetic at sigma 0/.3/1 and signed
strengths, ordered-window/resize/RNG behavior, invalid/nonfinite values, actual
Euler/Heun/DPM++ with CFG 1/3, terminal-reference output and preview, exact zero
no-op/no extra model calls, hard-mask restoration, prepared-input reuse,
mid-blend cancellation cleanup and subsequent baseline parity. Actual ASGI
requests publish PNG/gallery rows across all four operations using Base64,
direct upload and valid input reuse. Txt2Img reuse and missing image publish no
row. New direct-upload paths also run actual RGB/RGBA Standard/LLLite controls.
Mixed style/guide/control requests verify decoded order and module ownership.
Native/residual/hybrid × floating/INT8/ConvRot/E4M3/E5M2 preserve model storage and
repeat output. Style/NAG forecasting guards and the actual frozen conductor CPU
transport seam are covered. This seam does not prove physical CUDA transfers.

## Remaining gates

Official-weight GPU quality/memory/performance, physical CUDA Guide/swap and
scheduled text-adapter/Control-decoder combinations, plus owner frontend
build/type-check/browser acceptance remain open. Training reference/vision
flags remain refused and are not implied by this generation feature. The latest
implementation table and full-task outstanding work remain in
`docs/guides/IRIS_3B_DESIGN.md` and `IRIS_3B_IMPLEMENTATION_PLAN.md`.
