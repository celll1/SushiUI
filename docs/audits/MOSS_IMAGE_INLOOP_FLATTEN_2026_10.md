# MOSS in-loop background flatten

The existing `flatten_in_loop`, `flatten_in_loop_last_steps` and
`flatten_in_loop_min_region` options now work in MOSS generation. They use the
same shared low-gradient border-region detection, median-color replacement,
erosion and feathering as SD1.5/SDXL. This is a late clean-prediction pixel
round-trip, distinct from the final Color Flatten filter. Defaults stay in
`param_defaults.py`; disabled requests retain the old trajectory.

## Coordinates, order and histories

The final N actual outer denoising steps are selected, bounded by the actual
edit interval. Each selected step runs exact predictions, bypassing output
Spectrum, block Spectrum and First Block Cache. Stage/CFG/SLG calls use the
same rule. Even when no region qualifies, these forced exact predictions can
change an accelerated request relative to its approximate cached trajectory.
Without acceleration, no-region requests preserve seeded pixels and previews.

Each selected step decodes one batch image at a time through the active codec,
clamps RGB into [0,1], applies the existing detector/feather recipe, and encodes
only images with a detected region using posterior mode. Original clean/source
tensors are immutable. Normalized packed coordinates, swapped-codec scale and
dtype, and the request's VAE tiling state are retained. The MOSS image boundary
is RGB, including its normalized wrappers over RGBA codecs.

For native flow state at the next sigma, the clean coefficient is
`1 - next_sigma`. The state receives
`(1 - next_sigma) * (encoded_corrected_x0 - predicted_x0)`; the preview clean
prediction receives the corrected x0. This preserves the running state's noise
contribution instead of copying the SD Euler coefficient blindly. Multistep
history is reconstructed at the next native index after an applied nonterminal
correction. A trajectory revision invalidates old cache banks before the next
step. Stateless solvers need no history reset.

Order is solver update, Reference Guide blending, Flatten correction, then
original-source pinning and progress. Known pixels and final compositing/paste
retain their protection. Final Color Flatten and measured VAE DC correction
keep their existing decode order; DC measurement still uses original source
latents. Native/Parent-hybrid U-Net, LoRA, Control, generation compilation and
CPU transfer simulation compose in selected tests.

The VAE returns to CPU after each selected step, including codec failure or
cancellation. Device staging and per-image decode/detect/encode failures warn
with `moss_flatten_step_skipped` and inject no partial correction for that image.
Other images can still complete. Cancellation is checked outside those failure
handlers and takes priority; cleanup failures propagate. No GPU memory/speed
claim is made for this additional round-trip while the denoiser is resident.

## Public contract and metadata

MOSS requires a boolean flag, an integer tail count in [1,16], and a finite area
fraction in [0.005,0.5], matching OpenAPI. Invalid options refuse before codec
work. Disabled and passthrough requests add no Flatten codec calls. No-confidence
images skip encoding and inject no correction. The existing capability schema
now exposes MOSS support; other DiT support boundaries remain unchanged.

`moss_image_actual.postprocessing.flatten_in_loop` records requested settings,
applied status, completed decode/encode totals, history resets, ordering and
per-step/per-image receipts. Selected steps include native sigma, actual FP32
clean coefficient, forced exact status and cache revision; items include decoded,
encoded, applied, reason and bounded failure information. Live batch status means
any image applied. PNG/DB copies bind `applied` to their own `image_index`, retain
`batch_applied` and preserve the complete batch evidence/counters. Source request
receipts are not mutated by saving. Explicitly unapplied files omit the legacy
flat compatibility chunks while JSON retains the requested flag and receipt.

All four frontend transports preserve explicit values and omit unspecified
settings. Controls use existing default overlays and describe MOSS support.
The gallery accepts legacy string flags and structured request booleans, shows
image-specific `(not applied)` status, and leaves missing/malformed historical
receipts unknown. Types, defaults, queue/loop reuse, cancellation, error paths
and result operations were reviewed. No browser interaction was performed.

## CPU evidence and remaining gates

Two capability/execution checks fail on the parent and pass after wiring. The
first expanded run exposed a local-import shadow in PNG saving and an overly
strict FP64-versus-FP32 metadata comparison. Saving now initializes its local
SSOT import before reading the defaults; metadata comparisons allow one FP32
epsilon without changing latent/pixel oracle tolerances. The corrected focused
suite has 155 passing cases, including all twelve solvers and three native grids,
intermediate coefficient and final-delta oracles, soft/hard pins, selected exact
cache calls, multistep resets, real shared pixel math, no-confidence no-ops,
per-image batch saves, bad inputs, failure/cancellation recovery, normalized
FP32/BF16 swaps and actual CPU AOT graphs. Broader CPU regression reports
**977 passed / 25 skipped** (physical GPU cases and opt-in CPU Inductor are not
run here). A final shared-PNG compatibility review retained the legacy omitted,
None and zero tail fallback using the SSOT; those three new checks plus all
in-loop and result-save cases pass in a **176-test** supplemental run. Final
capability-warning wording, OpenAPI and real imports pass **3** further checks.
The final new suite contains **158** cases. Backend source compilation and actual
API/trainer imports complete with CUDA guarded and uninitialized. The broader
run precedes the isolated legacy metadata fallback and warning-text cleanup;
the supplemental runs cover those final affected surfaces. Whole-repo acceptance
is not claimed.

The deployed official 32-channel VAE independently decodes a smooth RGB source,
applies the real shared detector/feather recipe and re-encodes it in posterior
mode. The executor returns exactly the manually assembled packed latents
(shape `[1,128,4,4]`, max absolute error **0**). The source tensor, global RNG and
before/after model-file hashes are unchanged; CUDA remains uninitialized. This
is VAE-only CPU evidence, distinct from official full-model generation/quality.

Frontend contracts report **30 passed**; isolated type-check and production build
both exit **0**. The later frontend edit adds contract tests only; production TSX/TS
sources remain the ones verified by that build. The training census remains
byte-identical at **410** top-level keys / **450** entries. The receipt retains
source hashes, XML/log evidence, the frontend report and official-VAE hashes.

GPU execution, official full-model quality/speed/VRAM, browser acceptance and
unverified feature cross-products remain pending. CPU transfer simulation and
VAE-only checks do not prove those gates. See
hashed evidence（非公開証跡）.
