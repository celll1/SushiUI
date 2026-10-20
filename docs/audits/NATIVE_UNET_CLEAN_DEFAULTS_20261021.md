# Native U-Net and fresh clean swap defaults

Owner update2026-10-21: keep run184 stopped for upcoming validation. This
supersedes the recovery instructions below; no candidate is promoted.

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

The owner's clarified criterion is coarse structure and pretrained knowledge,
allowing subsequent fine tuning. Native presets therefore execute only the
coarse path by default, including nested regions and custom layouts. Optional
zero-output SDXL-like branches and saved parent-lifted initialization remain.
The generic transaction captures original predictions before weight changes,
fits only the coarse model, and requires separate generation acceptance. A full
prediction RMS bound is optional and the offline loss may emphasize low-frequency
features. Rejection restores selected weights, not the original topology of a
plain candidate; publication must be rejected explicitly. Exact zero-gated replay
remains opt-in, adds computation and is never reported as a speedup.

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

GPU pauses are authorized. The private supervisor protects current
production model/optimizer/state, runs four fresh clean CUDA contracts and compares
original Anima with fast one-/two-level U-Nets. Each independent candidate
gets100 offline updates on portrait trajectory inputs; landscape inputs and
generations are held out. Both initial and fitted students are retained as
private matrices. Provisional numerical outline criteria are 64x64 low-pass RGB
RMSE<=0.15 and SSIM>=0.50; actual visual review is required separately, and these
heuristics do not establish generalization. Production must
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
The `attempt2/` stop request exceeded its60s client timeout during initialization;
the server continues waiting for the cooperative stop flag. It ran no GPU child
and did not issue a second start. `attempt3/` adopts that same pending stop,
without another stop POST, then repeats the CUDA stage and fast U-Net comparison.
Identical protected snapshots share only private hardlinks. GPU quality and final
training recovery acceptance remain pending.

After the clarified criterion,84 targeted CPU cases pass, including plain/coarse
calibration without replay and optional exact-mode rollback. Changed Python files
pass syntax and real trainer/API imports with CUDA uninitialized. OpenAPI parses;
the final fast-defaults isolated TypeScript/build both exit0. These replace the
earlier exact-default frontend evidence. No browser acceptance is claimed.

The third attempt completed the already-owned cooperative stop, protected153785
and passed the two non-Gaussian cases. Gaussian noise-prior calibration then
exposed a separate CPU-index/CUDA-accumulator mismatch under a CUDA default
device. Its offline statistics now explicitly aggregate on CPU regardless of
buffer/input residency; runtime filtering is unchanged.30 fresh-clean/noise-leak
CPU regressions, syntax and real import pass. Attempt3 requested pristine resume
at23:36:34UTC; no native generation comparison ran. Recovery remains unconfirmed.
The native probe also enables checkpoint execution on individual Anima block
flags during fitting while keeping child dropout and source evaluation in eval.

## Fair inference measurement

Attempt4 passed all four fresh-clean CUDA cases. Its native fit was cooperatively
cancelled before updates to improve measurement isolation. The shared fitter now
clears final calibration gradients before evaluation/generation callbacks, and
the probe releases unused allocator cache before measuring each generation.
Original timing is measured in a separate pass without CPU capture hooks; its
repeat latent MSE is reported. Both allocated and reserved CUDA peaks are saved.
Seven transaction tests, changed-file syntax and real import pass. Attempt5 owns
the final comparison only, with no production start/stop/resume operations.
