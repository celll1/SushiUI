# Anima initial state and preview selection

The Preview Predicted x0 checkbox was ignored when off for Anima and eleven
other flow architectures. `preview_arch_kwargs` combined the requested boolean
with an architecture allow-list using `or`, forcing predicted-clean previews.
The frontend sent `false` correctly. The shared factory now preserves the
requested value: off decodes the current latent; on decodes the sampler's clean
estimate, falling back to current state when none is supplied. Existing native
decoder selection, preview intervals, cancellation and disabled demand remain.
Defaults stay false and API/helper defaults reference `GENERATION_DEFAULTS`.

Anima txt2img starts with full-canvas FP32 Gaussian noise. Its first transmitted
preview is after the first Euler step, not an initial-noise frame. With x0
selected, that frame is `x_t - sigma * velocity`, projected by the lightweight
16-channel matrix decoder. It can already look white when the clean estimate
is large; it does not show the initialization. Preview clipping and RGB pixels
are display-only and are never fed back to the sampler. Final image decoding
separately denormalizes the final latent and invokes the actual VAE.

The CPU probe executes the production sampler, scheduler, callback factory and
matrix decoder with synthetic data. At seed731 the initial state's mean is
-0.000082 and standard deviation0.9955; edge and center deviations are0.9983
and0.9874. It exactly equals the expected seeded Gaussian, with a zero padding
mask throughout. A synthetic denoiser that predicts a white surround produces
a mostly white first x0 preview despite that unchanged Gaussian start.
Current-latent/x0/disabled/absent previews yield identical final latents; matrix
decoding changes neither its input tensor nor RNG. Img2img strength1 starts
from the same Gaussian, while0.75 correctly mixes source and noise at sigma0.9.
The final decode boundary also preserves full-canvas dimensions and applies
latent denormalization once.

These are numerical plumbing checks, not a real-weight quality acceptance or
an attribution of the owner's final white borders. No source dataset images,
training updates, model changes or server lifecycle operations are required.
Historical component-loading problems and the remaining prompt-dependent
centered composition are recorded separately in
[the earlier component audit](ANIMA_GENERATION_COMPONENT_PARITY_2026_10_28.md).

## Verification

Focused preview/callback/Anima/Iris/Ming/Qwen preview tests pass60 cases; separate
Anima precision, partition and U-Net geometry checks pass35 cases. Six changed
Python files compile, the two changed API modules import with CUDA uninitialized,
and JSON/Form/OpenAPI defaults agree. Frontend contracts pass137 cases, type-check
has zero diagnostics, and the isolated production build exits0. Frontend source
review confirms checkbox state, loop inheritance and all four multipart
transports preserve false; no browser or live-backend acceptance is claimed.

The expanded CPU run reports175 passes and one unrelated Qwen model-directory
fixture failure: its settings stub lacks `training_dir`. The same test fails
with the unchanged HEAD API modules. The preview change does not edit that
scanner or fixture, and the expanded suite is not reported as fully passing.
