# MOSS masked content initialization

MOSS inpaint and outpaint now consume the existing `inpaint_fill_mode`,
`inpaint_fill_strength` and `inpaint_blur_strength` options. No API fields or
SSOT defaults were added. `original` preserves the existing starting state;
`blur`, `noise` and `erase` replace its repaint-region clean contribution.

## State and numeric contract

Original active-codec source latents remain immutable and drive every known-region
pin, midpoint/progress reinjection and final protected compositing. A separate
starting tensor uses `source * (1 - mask * strength) + fill * mask * strength`
in FP32 normalized packed coordinates. Initial diffusion state is
`(1 - sigma) * initial + sigma * diffusion_noise`. Hard keep pixels retain the
original source; soft masks are blended once for the initial clean contribution.
Subsequent pinning retains its existing solver behavior.

Blur works on prepared target RGB using an FP32 separable Gaussian before one
additional single-source posterior-mode encode through the active codec. Its
width-based kernel and up to five passes match the shared SD recipe in the UI
range. Support saturates to available image context for extreme API strengths;
zero-padding taps outside the canvas are trimmed without renormalization. Kernel,
sigma, pass count and cap status are recorded. Zero blur is an exact no-op.

Noise uses isolated per-image CPU generators with a SHA256 domain-separated seed
(`moss-inpaint-fill-v1`). It does not consume diffusion, ancestral or global RNG.
Erase uses normalized latent zeros. Neither needs an extra encode. Fill strength
must be finite in [0,1]; blur strength must be finite and nonnegative. Invalid
options fail before codec work. Zero fill, empty masks and passthrough edits do
no fill work. At sigma=1 the clean source has zero contribution: fill is explicitly
not applied, with reason `pure_noise_start`, avoiding redundant encoding or noise.

VAE drift measurement still decodes the original prepared source before fill.
Cancellation, blur failure, cleanup and the next request are verified. The receipt
at `moss_image_actual.inpaint_fill` includes requested settings, actual application,
reason, extra encodes, noise seeds/domain and blur recipe. PNG JSON and gallery
retain it. The viewer labels explicitly unapplied non-original choices. Old or
malformed receipts remain unknown.

## API and frontend

OpenAPI documents both edit requests, accepted modes, numeric bounds, normalized
coordinates, actual receipts and the sigma=1 boundary. Touched inpaint Form defaults
now use `INPAINT_DEFAULTS`; outpaint already did. Frontend transport preserves zero
and omits unspecified options so the server supplies defaults. The strength slider
now preserves zero instead of rendering it as one. Types, default overlays,
request/state/queue reuse, cancellation, errors and result operation paths were
reviewed; browser interaction remains pending.

Capability discovery advertises masked initialization for MOSS, SD1.5 and SDXL;
other architectures warn only for active unsupported choices. Full-resolution
masked cropping (`inpaint_full_res` and its padding) is globally an unimplemented
compatibility path, as confirmed by source inspection. Its existing warnings remain;
OpenAPI now describes this boundary accurately. This change does not implement it.

## CPU acceptance

Four initial checks failed on the parent: blur/noise/erase pixels and capability
exposure. Final verification is **426 passed**, including **117 new fill cases**.
Changed Python compiles and actual API/trainer imports pass with CUDA guarded and
uninitialized. Independent NumPy Gaussian/mixture and SHA256 seed oracles cover
soft masks, exact hard keep values, immutable inputs, ordinary and extreme blur,
all twelve solvers across three grids, inactive paths and bad requests. Selected
scale-2/8/16 FP32/BF16 swapped-codec paths, HTTP inpaint/outpaint PNG receipts,
noise batch-prefix/ancestral independence, drift-reference ordering, cleanup and
recovery pass. Parent-hybrid U-Net, LoRA and Control compose in CPU resident versus
transfer simulation; this does not establish physical GPU acceptance.

The deployed official VAE also passes three starting-transform checks on CPU with
32 raw channels and packed source shape `[1,128,3,4]`. Mixtures meet an independent
FP64 oracle with an explicit FP32 rounding bound, protected columns are exact,
global RNG is unchanged and before/after model-file hashes match. This uses the
VAE alone; full official-weight generation and perceptual quality remain pending.

Frontend contracts: **25 passed**. Isolated type-check and production build both
exit **0**. The training-option census remains byte-identical at **410** top-level
keys / **450** entries. Broader repository acceptance is not claimed. Hashed source,
logs, test XML summaries, frontend report and official-VAE results are recorded in
data receipt（非公開証跡）. GPU, live browser and
full-resolution crop implementation remain outstanding.
