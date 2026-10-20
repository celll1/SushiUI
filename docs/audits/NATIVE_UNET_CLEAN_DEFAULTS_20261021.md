# Native U-Net and fresh clean swap defaults

## Changes

The owner requested removal of fresh old-plus-new-channel construction and
R-bearing Anima initialization, together with original-codec U-Net preservation.
`vae_swap_channel_policy` now defaults to `target`. Legacy paired channel creation
and fresh Anima zero initialization refuse before rebuilding the model. Readers
continue to restore saved80ch/velocity/R and64ch clean artifacts exactly as
declared; a default change does not migrate production weights.

Fresh paired Anima swaps allocate only the target latent-channel coordinates and
preallocate a clean/time readout. After paired codec calibration, offline source
predictions at five sigma values fit `[h,sigma*h]`. A temporary source noise
coefficient is calibration-only; no output R survives the fit or normal save.
The source function is approximate after this R removal, so initialization
quality is not inferred from parameter or save parity. Other codec ports retain
their native prediction/noise contracts; R-free clean prediction on every port
is not claimed.

Native independent-token presets now install zero-gated output preservation,
including nested regions and custom block layouts. Optional SDXL-like zero
branches retain that contract. Parent-lifted swap presets retain their existing
initialization. The generic calibration transaction captures original predictions
before changing shared weights, fits coarse-only, and retires replay only after
held-out prediction and mandatory full-generation acceptance. Rejected or
cancelled fitting restores source weights and the protected path. Initially
retained replay costs more compute; it is not a fast compression success.

The UI removes new legacy layout selection, explains clean calibration and
exposes the native preservation switch and compute warning. Defaults, schema,
TypeScript and frontend parameter round trips are reviewed. Saved configuration
inheritance remains explicit. The shared Python calibration primitive is not
presented as a new unattended retirement endpoint.

The Anima tile-origin check now requires integer operator coordinates only when
a spatial block replacement is installed. Ordinary attention uses the separately
calculated rotary positions and supports odd parent origins. This repairs the
real parent-tile regression without weakening packing/CNN phase alignment.

## Verification status

The final combined191-case CPU run passed, including clean-head fitting with Gaussian
alignment on/off, lifted/native states, finite sigma0 clean gradients, parameter
identity, EMA refresh, strict saved-boundary restoration and native transaction
rollback. Earlier runs exposed metadata-only fixture stubs and a native
tile-origin refusal; these are repaired without suppressing checks. Syntax and real trainer/API
imports pass with CUDA uninitialized. OpenAPI parses.

Final isolated TypeScript and production build both passed with exit0, including
the preservation switch and schema addition. All12 frontend contract cases pass.
Six additional fresh-swap cases confirm use of actual `raw_caption` values, EMA
refresh and optimizer ownership. Browser operation is not tested.
No serving `.next` directory or
preexisting `frontend/.package_hash` is changed by this work.

One GPU pause is authorized. The private supervisor will protect current
production model/optimizer/state, run four fresh clean CUDA contracts and compare
original Anima with protected one-/two-level U-Nets. Each independent candidate
gets100 offline updates on portrait trajectory inputs; landscape inputs and
generations are held out. Both accepted and rejected students are retained as
private matrices, with explicit acceptance/fallback labels. Production must
resume the pristine source once, with unchanged params/sample and named optimizer
restoration. A start receipt alone is not accepted recovery.

Private evidence is under `outputs/audits/native_unet_clean_defaults_20261021`.
The probe root was registered before artifact creation. No image, reconstruction,
matrix, decodable latent, model/optimizer tensor or ledger belongs in Git.

## First CUDA pass and retry

Production153785 was normally stopped and its model/optimizer/state hash-checked.
The first two fresh-clean CUDA cases passed. Gaussian folding then exposed a
default-device bug: `torch.eye` inherited CUDA while composed coefficients were
explicitly CPU. The identity now uses the residual coefficient's actual device.
The first supervisor requested pristine153785 resume at23:25:11UTC; only normal
caption initialization occurred, with no new update at the retry decision.
The owned retry under `attempt2/` repeats the CUDA stage before native U-Net
generation. Identical protected snapshots share only private hardlinks. GPU
quality and final training recovery acceptance remain pending.
