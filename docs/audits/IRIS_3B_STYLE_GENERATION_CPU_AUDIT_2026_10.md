# Iris public RGB reference style CPU audit (2026-10-11)

Scope: dedicated Iris worktree/branch. This connects the previously accepted
attention foundation to actual generation, API and frontend contracts. Main is
read-only. Owner active training reports run 176 running. Regression processes
used CUDA initialization stubs and remained uninitialized. A documentation helper
import incident is recorded below; no server launch/restart, frontend build or
type-check was performed.

## Implementation and numerical scope

Style references are resized RGB pixels with independent deterministic CPU
noise. Every actual model evaluation captures main-stream Q/K/V at its own
sigma using current positive conditioning/adapters; Heun correctors capture
again. Target-only Control/NAG is separate from reference capture. Injection
selects the positive CFG slice, honors effective-step 0–1000 windows and fades
strengths after late_release. Multiple references retain order and use shared
stack/common_concept and Q/K/Value conditioning. Stores clear per evaluation;
scopes and request ownership restore on errors/cancellation.

Native API intake accepts style entries without loading a ControlNet artifact,
splits them from real controls and checks raw settings, decoded images and loaded
main-block bounds before generation. Errors use HTTP422; loaded geometry/image
errors carry iris_style_invalid. Loaded model info adds generation_style_block_max
(23 for official main stream). OpenAPI lists the existing advanced style fields
and their Iris limits. Frontend ControlNet types now match integer RoPE offsets.
The common selector shows Iris block bounds and extra reference-pass cost,
disables independent style guidance, provides explicit clear actions for saved
unsupported guidance/offsets, and omits unavailable Reference Guide creation.
All four image operations retain temporary-image transport, progress/cancel/error
and gallery contracts. These are static/Node observations, not browser acceptance.

Independent guidance, nonzero offsets and reserved frame RoPE are refused. The
style/character label is metadata; explicit knobs determine the recipe. Active
style requests warn and disable Spectrum/FBCache rather than forecast reference
capture. Zero-strength styles preserve the baseline without capture/noise work.

## Evidence

`iris_3b_style_generation_test.py` runs actual Iris native models and sampler
with Euler/Heun/DPM++, CFG 1/3 and both combine modes; it checks generated effects,
repeat outputs/raw bytes, exact zero/window no-op, private RNG, independent fade
strengths and each actual predictor/corrector sigma/conditional slice.

Composition cases cover floating/INT8/ConvRot/E4M3/E5M2 × native/residual/hybrid,
actual target NAG, real frozen conductor with CPU transport boundary, a trained/
saved/reloaded LoRA, and real Standard/LLLite RGB/RGBA public combined controls.
Capture cancellation after a main block has run clears partial stores and allows
an identical subsequent request. These are bounded combinations, not acceptance
of every adapter family, text-adapter schedule or Control decoder artifact.

Actual FastAPI ASGI multipart routes run txt2img/img2img/inpaint/outpaint, native
PipelineManager dispatch, PNG/thumbnail/gallery publication and style-image hash
metadata. Hard-mask inpaint keeps its known half; style-only loads no control.
Loaded range violations and invalid images/knobs return 422 before the model and
publish no gallery rows. There is no real TCP listener or production GPU slot in
these tests: the existing isolated client fixture replaces coordination only.

Final regression: **311 passed**, 45.53 seconds, one existing pytest anyio import
rewriting warning. Suites: style generation/attention, control inputs/public job,
quantized GEMM, NAG, FBCache, Spectrum and image generation. Embedded actual Node
contract: **9 passed**, including served style capability, selector TSX parsing,
loaded bounds/clear actions and all four API temporary-image paths.
All changed backend files compiled and imported through real routes/pipeline
modules under CUDA initialization stubs; CUDA remained uninitialized. OpenAPI
parsed. The unchanged 385-option training census passes --check.

Initial public run reached Outpaint but the new fixture used unrelated expand
fields; the API correctly used its large default canvas. py-spy confirmed this
turn's own PID 53256 computing CPU Outpaint. That process alone was stopped and
the fixture corrected to actual canvas/place fields at 64px. Next run: 178 passed
and one hard-mask fixture failure because it left the default blur active. Setting
mask_blur=0 for a hard-mask assertion yielded 301 passes after composition cases.
Loaded bound/mid-capture/LoRA additions yielded 304, then Standard/RGBA and actual
HTTP422 additions yielded the final 311. No production behavior was relaxed.

## Open acceptance

Official-weight CUDA style quality, VRAM/RAM, speed, actual H2D/pinned slots,
scheduled text-adapter and Control decoder composition, live TCP coordination,
owner frontend build/type-check/browser acceptance remain open. Older GPU
receipts for ordinary Iris generation do not accept this new style path.
This completes the public style wiring slice, not the entire Iris integration goal.

## Documentation helper correction

After the regression, a short example-generation helper imported api.param_defaults
without CUDA stubs, unintentionally importing api.routes through api/__init__.py.
CUDA-context absence was not verified for that helper; it is not included in the
regression's GPU-untouched claim. The helper has terminated and the owner API
still reports run 176 running. Subsequent example correction uses file/YAML data
only and imports no backend package. No model/generation GPU job was requested.

The same helper matched the suffix of /models/current/components instead of the
root components section. Its verification failed and exposed the placement bug.
The example was moved using an anchored root section. Verification compares all
path names to the previous OpenAPI and the full current-components GET operation
is unchanged; every path starts with '/'. The actual components/examples entry
and style payload now parse and validate. This correction is included in the
final committed specification.
