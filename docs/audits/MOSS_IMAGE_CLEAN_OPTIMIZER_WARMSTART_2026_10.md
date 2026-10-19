# MOSS clean-head selective optimizer warmstart

2026-10-20, `codex/moss-image`, after `774a81fb7`. CPU-only; no deployed model
write, GPU use or server lifecycle operation.

## Delivered contract

The existing `output_prediction=sample` conversion now accepts
`optimizer_state=shared` through REST, CLI and the monitor form. A manifest and
explicit ridge remain required. The served optimizer default stays `fresh`;
no request field or default was added. Shared emits `moss_optimizer_seed.pt`
next to the converted clean model and exposes its path through the existing
job status. A new resident MOSS Full run explicitly selects it using
`moss_optimizer_warmstart_path`, with ordinary AdamW or Transformers Adafactor.

The seed retains moments and per-parameter ages for matching floating DiT/Qwen
owners. The existing conservative reset set is unchanged: video embedding,
final readout, all bridge/time-head leaves, global-summary K/V/Q projections
and Parent fine-input/phase owners start fresh, even where their shapes happen
to match. Missing owners and unrelated components start fresh as before.
Velocity-refiner transfer remains refused by clean conversion. A different
codec or topology cannot be selected while applying this seed. A first fresh
refiner attach is now supported by the [ownership follow-up](MOSS_IMAGE_WARMSTART_REFINER_2026_10.md); inherited refiner changes remain refused.

Clean seeds bind their clean alignment declaration, including prediction and
codec identity, alongside topology/refiner state. Per-owner initial weight
hashes cover FP32/FP16/BF16 construction. The clean migration receipt binds
the complete seed SHA and validates its format, canonical filename, algorithm,
counts and digest before exposing it as provenance. Plain seeds retain their
existing v1 contract unchanged. Algorithm/options, malformed states, altered
weights/codec or altered seed bytes refuse before any live optimizer is loaded.

New-run RNG, data position, scheduler, EMA, accumulation and pending gradients
start normally. Source pending gradients are counted and discarded. Existing
learning rates and weight decay are those of the new run. Applying a seed does
not change weights, RNG or the scheduler. Subsequent ordinary resume restores
its own checkpoint, including pending gradients and EMA; it does not reapply or
require the original seed file. These are optimizer initial conditions for a
new objective, not exact velocity-training continuation or a quality benefit.

## Verification

`moss_image_clean_optimizer_warmstart_test.py` uses actual native, legacy spatial,
target-channel and plain velocity Full checkpoints, with named AdamW/Adafactor
states. It converts through the production calibrator and reuses independent
warmstart assertions for exact moments/ages/options, IO reset, unchanged weights,
RNG and scheduler. FP32 AdamW's next update is compared with a separately
constructed Torch optimizer. FP16/BF16 cases verify initialization only.

Real new-run FP32 training combines live Qwen, EMA, partitioning, MNT2/GAS3 and
pending-gradient resume after removing a copied seed. Other cases verify SHA
and codec/weight/algorithm refusal without partial state application, malformed
seed descriptions, source/optimizer hashes across cancellation before capture
and during ZIP writes, and actual ASGI-to-CPU-worker clean/shared conversion.
Public Full create/edit/YAML retains the returned seed path. Existing plain
warmstart and clean-checkpoint tests provide compatibility coverage.

Frontend source review covers served defaults, manual fresh/shared selection,
calibration coupling, disabled central-only mode for clean prediction, transport,
status/error/cancel paths and the existing displayed seed path. The component
hook harness submits sample/shared together with calibration. Existing monitor,
rebind and training-edit contracts run alongside it. Type-check and production
build use installed dependencies and isolated outputs, preserving the serving
UI. Live browser interaction remains unverified.

Final CPU regression: **151 passed**, including **106 new cases** and 45
compatibility cases, exit 0 and no skips (`tmp/moss_clean_optimizer_seed_regression.xml`).
Changed Python files compile and real API/trainer imports pass with CUDA
uninitialized. The new OpenAPI sample/shared example validates through the
actual request model. Existing anyio rewrite, scheduler optimizer-step and
Pydantic dict warnings remain unsuppressed.

Frontend contracts: **117 passed**, exit 0 (`tmp/moss_clean_optimizer_ui.log`).
Type-check and isolated production build both exit 0:
`outputs/frontend-verification/moss-clean-optimizer-seed/check-rG0sg6/report.json`
on the owner's verification volume. The option census remains 408 top-level
entries / 448 rows, with no new defaults. Machine-readable evidence（非公開証跡）
records exact scopes and remaining acceptance.

## Remaining acceptance

Source velocity-refiner transfer, Schedule-Free/fused optimizer state migration,
other algorithms, Block Swap warmstart, codec/topology or inherited-refiner changes during
application and complete cross-products remain unsupported. Plain/clean moment
seeds carry statistics from the previous objective; convergence and image quality
require their own evaluation. Low-precision training, official-weight/GPU behavior
and interactive browser acceptance remain pending. Default fresh initialization
and ordinary checkpoint continuation retain their prior behavior.
