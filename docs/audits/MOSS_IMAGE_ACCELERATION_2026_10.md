# MOSS generation acceleration acceptance

Updated 2026-10-17 on `codex/moss-image`. Generation-only wiring of existing
Spectrum and FBCache options; no API parameters or default values were added.
The training census remains 404 top-level defaults / 444 nested rows.

## Implementation table

All four image operations expose these controls through their existing Form API
and the MOSS acceleration panel. Defaults below come from
`backend/api/param_defaults.py`; frontend controls consume the served schema.

| Existing option | Default | MOSS behavior |
|---|---|---|
| `spectrum_enable` | `false` | Enable Spectrum; takes precedence over FBCache, including short-run disable. |
| `spectrum_w` | `0.5` | Mix spectral prediction and linear extrapolation; finite, intentionally unclamped. |
| `spectrum_w_decay` | `0.0` | Nonnegative step-index decay of spectral mix. |
| `spectrum_delta_cap` | `0.0` | Nonnegative physical-time trajectory delta cap; zero disables. |
| `spectrum_m` | `4` | Positive Chebyshev basis count. |
| `spectrum_lam` | `0.1` | Nonnegative ridge strength. |
| `spectrum_warmup_steps` | `3` | Nonnegative minimum initial real steps; run needs warmup+3 actual steps. |
| `spectrum_window_size` | `4` | Positive initial anchor interval. |
| `spectrum_flex_window` | `0.75` | Anchor schedule damping fraction in [0,1]. |
| `spectrum_tail` | `0.12` | Real-pass tail fraction in [0,1]; shared minimum tail still applies. |
| `spectrum_feature_mode` | `"output"` | output: raw branch velocity; block: joint-prefix layer outputs. |
| `spectrum_cache_branch` | `1` | Block mode inclusive last joint-prefix index, zero-based, below model depth. |
| `spectrum_max_cache` | `0` | Positive retained anchor count; zero auto-selects 5 output / 6 block. |
| `fbcache_enable` | `false` | Enable native joint-residual FBCache when Spectrum is not requested. |
| `fbcache_threshold` | `0.12` | Nonnegative relative-L1 threshold; zero disables. |
| `fbcache_warmup_steps` | `1` | Nonnegative initial full-pass count. |
| `fbcache_cache_branch` | `1` | Zero-based indicator joint block, below model depth; zero remains valid. |

## Numerical and lifecycle contract

- Spectrum fits use `1-native_flow_sigma`, including snapped nonuniform grids
  and actual Heun corrector coordinates. Anchor selection and mix decay retain
  step-index semantics. The shared forecaster's optional coordinate preserves
  existing callers bitwise when omitted or explicitly equal to the step index.
- Output mode forecasts raw pre-CFG positive/null/SLG velocities. Predictor and
  corrector banks, skip sets and NAG pairing are separate; current CFG curves,
  per-image SNR adaptation and final velocity clipping still execute.
- Block mode forecasts each selected joint layer's output. Per-image, shape and
  invocation-ordinal banks separate native/coarse/preservation replay. Text
  refinement, the unselected tail, heads and U-Net correction runtime execute.
- FBCache compares image-only residuals in FP32, guarding both NAG rows, at the
  first indicator invocation. Hits use current initial joint inputs plus the
  last complete joint residual; heads remain current. If SLG skips the indicator,
  execution stays real. The configured indicator prefix still executes on a hit.
- Actual adapter/Control active-window signatures invalidate every bank at a
  transition. Static nonzero Control and adapters remain supported. Immutable
  block streaming is supported, including cache-hit early exits.
- Banks belong to one trajectory, clear on exit, and never enter model weights
  or checkpoints. Temporary overrides use the existing serialized model-generation owner.
  Methods/hooks/context restore on success, cancellation
  and joint exceptions. Nonfinite forecasts fall back to real execution; OOM
  errors propagate. Effective caches require eval mode. Disabled paths preserve
  native upstream outputs exactly.
- PNG metadata stores requested options, effective mode/reason, forecast/hit
  counts, invalidations and fallbacks under `moss_image_actual.sampling.acceleration`.
  `model_evaluations` counts actual root forwards; block/FB hits still enter the
  root and have separate counters.

## Verification and limits

CPU coverage includes six solvers, three schedules, CFG/SLG/NAG, variable text
lengths, preserved mask pixels, all four real ASGI image routes and saved PNG
receipts; native/packed/gated/parent/hybrid profiles; immutable streaming with
LoRA+Control; zero/short/force-real parity; independent physical-time and complete
joint-residual math; failure/cancellation cleanup and dynamic window boundaries.
API/default/OpenAPI parity checks all 17 controls across four routes. Compilation
and real API/trainer imports assert CUDA remains uninitialized in CPU checks.

Tiny CUDA coverage comprises six FP16/BF16 CFG/SLG/NAG Heun cases and 18
native/packed/gated/parent/hybrid streaming-versus-resident LoRA+Control cases.
These verify execution, finite tensors, restoration and streaming equality;
forced-large FB thresholds in the tiny matrix are not quality recipes.

Frontend helper tests exercise real rendered control callbacks, API defaults,
zero-valued branches, loaded-depth bounds and exclusive enable transitions.
Static review covers types, edit/preset transport, all four Form send paths,
loading, cancellation and backend error propagation. TSX syntax transpilation
passes. Owner build/type-check and interactive branch UI acceptance remain open.

Official-weight measurements and final regression totals are recorded below.
Single-prompt approximate-cache images cannot establish general quality, and
short total wall times include text encoding/codec/offload work. Both caches
remain disabled by default.

Main `2f81ff18` adds Anima codec-flow experiments; its preceding `4a5dfd4b`
change is Anima-specific direct/refiner pooling. Both were inspected; no shared
MOSS U-Net runtime change needs porting from these commits.
REPA, reference conditioning, latent refiner and wider quality acceptance remain
open; this acceleration increment does not complete the full integration goal.

## Official SFT observation

Pinned SFT `fc5de0d56fc910cbca6f6625a70f5f582b26deb1`, INT8 ConvRot
DiT/shared Qwen, native VAE, BF16 DiT, normal attention, 512px, Euler/uniform,
20 steps, CFG3, seed14, 32 swapped blocks/ring2. Prompt is a sleeping red fox
in snow at golden hour. Cache parameters are the shared defaults with only the
selected method enabled; block mode additionally selects prefix endpoint20.
A fifth run additionally lowers the FB threshold to0.02.
Each method runs in a fresh standalone process. Full provenance, image hashes,
actual options and pixel differences are in the
official receipt（非公開証跡）.

| Mode | Actual root forwards | Cache work | Total generation seconds | Pixel MAE vs off (0–255) |
|---|---:|---|---:|---:|
| off | 40 | none | 113.34 | 0.00 |
| output | 22 | 18 output forecasts | 104.45 | 36.18 |
| block | 40 | 378 layer forecasts | 106.50 | 11.30 |
| fbcache (threshold0.12) | 40 | 21 joint hits | 101.45 | 21.90 |
| fbcache (threshold0.02) | 40 | 0 joint hits | 178.64 | 0.00 |

All five outputs were visually inspected. The additional threshold0.02 control
made zero FB hits and matches the off PNG hash exactly. This confirms the
non-hit path on official weights; it gives no acceleration in this example.
The first four conditions use the recipes described above. The baseline renders a detailed fox
in snow; output forecasting changes silhouette/ears and background substantially.
Prefix forecasting retains a plausible detailed fox but changes its head pose.
FBCache at the common threshold 0.12 produces visible blur and grain in this
example. Pixel errors measure difference, not perceptual quality. These
single-run end-to-end timings include text/codec/offload and concurrent CPU
regression; they do not establish a repeatable throughput gain. No method's
quality is accepted generally. FBCache is experimental for MOSS, and both
accelerators remain opt-in/default off.

The final tiny-CUDA FP16/BF16 math receipt（非公開証跡）
and immutable streaming receipt（非公開証跡）
record 6 + 18 passes after FP32-before-subtraction indicator refinement. Owner
backend generation/training remained idle before and after every GPU process;
no server lifecycle action was taken.

Reproduce tiny CUDA execution with the repository venv and a fresh output path:

```text
<REPO_VENV_PYTHON> tools/probe_moss_image_cache_gpu.py --output <OUTPUT_ROOT>/math
<REPO_VENV_PYTHON> tools/probe_moss_image_cache_gpu.py --output <OUTPUT_ROOT>/streaming --streaming
```

Official runs use `tools/probe_moss_image_gpu.py`, selecting the local SFT
checkpoint, the above recipe and `--spectrum-enable`, or additionally
`--spectrum-feature-mode block --spectrum-cache-branch 20`, or
`--fbcache-enable` with optional `--fbcache-threshold 0.02`. Receipt options
supply the complete effective recipe. Probes require an already running idle
owner backend for status checks; they never start it.

## Final regression result

Final CPU receipt（非公開証跡）: **2,072 passed,
148 skipped, 6 subtests passed**, 464.04 seconds. The skipped cases retain their
CUDA/optional acceptance gates. This includes real native forward/backward,
LoRA/Full/ReLoRA/Control, parent/hybrid U-Net, resume/export, codec/crop loss,
diagnostics, shared adapters and the cache/default/API tests. All changed Python
files compile; real API/trainer imports pass with CUDA initialization stubbed and
asserted absent. Four acceleration UI helper tests and eleven training UI helper
regressions pass. Owner frontend build/type-check remains pending.
