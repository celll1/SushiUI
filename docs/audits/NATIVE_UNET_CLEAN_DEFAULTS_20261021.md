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

## Completed native comparison

Attempt5 completed both100-update candidates, generation and source/config guards
with exit0 at2026-10-21 08:57JST. No candidate was promoted. Source is original
Anima base with its native16ch/stride8 VAE, velocity,1024px square, native diffusion
state `[1,16,1,128,128]`, D2048, Euler40/CFG3.5/shift3/native SDPA/BS1. No swap, R,
runtime teacher replay or additional SDXL-like modules. Every block executes once.
One-level uses6F16C6F; nested uses6F6C4CC6C6F at N4096/1024/256.

Both candidates independently start from the same source. Calibration is100
AdamW8bit updates at1e-5 on8 conditional portrait trajectory states (sigma~0.30–1),
with landscape prompt/states excluded. Seeds611809507/918273645 and initial noises
are identical across configurations. No unconditional/near-clean calibration is
claimed. TE/VAE remain frozen; LLM adapter is optimizer-excluded with exact hash
before/after. These two prompts are insufficient to establish generalization.

### Actual precision

The executed cohort used BF16 weights and BF16 compute with FP32 diffusion state.
The requested loader float32 argument does not cast assigned checkpoint tensors:
`load_state_dict(assign=True)` preserves their BF16 dtype. Post-run normal CPU
loader census confirms all2,091,068,928 parameters BF16, matching the recorded
memory footprint. This is **not** an FP32-master calibration result. No separate
stochastic-rounding wrapper was enabled in this private fit. The probe now calls
`model.float()` explicitly and records actual weight/compute/state dtypes for
future runs; that corrected FP32 cohort has not been GPU-tested here. The loader
and production configuration are unchanged by this probe-only correction.

### Measured generation cost

Seconds are the mean of portrait and landscape, one40-step generation each;
peaks are the maximum of those two. TE/VAE decode, fitting and source-capture
hooks are excluded. Allocated/reserved are PyTorch GiB, not total WDDM usage.
Unused allocator cache and final fit gradients are cleared before measurement.
Coarse cases include resident calibration inputs; this is a process-local peak,
not isolated architecture activation bytes. No training-peak or production-Flash
speed claim follows from this native-SDPA BS1 comparison.

| Configuration | Seconds | Speedup | Peak allocated / reserved GiB |
|---|---:|---:|---:|
| Original28F |19.836|1.000x|4.136 /4.248|
|1-level before|10.896|1.821x|4.222 /4.318|
|1-level after100|10.881|1.823x|4.231 /4.398|
|2-level before|10.464|1.896x|4.235 /4.396|
|2-level after100|10.898|1.820x|4.236 /4.398|

Token traces verify28 fine blocks originally;12 fine+16 coarse in one level;
12 fine+12 coarse+4 deep in two levels. Linear/quadratic token budgets relative
to28F are57.14%/46.43% and54.46%/45.59%, respectively. These are token budgets,
not measured FLOPs. Nested pooling only removes another4.7% of the one-level
linear budget, so a large further speedup is not implied. High-N edge blocks,
unchanged parameters and live skip buffers explain why inference peak VRAM does
not decrease. Calibration does not change structure or block token counts.

### Output review

All full matrices and the four fitted1024px images were actually viewed. Both
uncalibrated topologies collapse to colored texture, failing even coarse output
preservation. After100 updates, both recover a recognizably related portrait:
face layout, blue eyes, brown hair, blue jacket and blossom background survive,
while hair/eye details change. The held-out landscape is weaker. One level recovers
mountains, village, river and bridge but moves the bridge forward and changes
composition. Two levels retain a mountainous green landscape but replace much
of the river/bridge/village with an open valley/path. The latter is not adequate
preservation of the original held-out scene.

| Configuration | Low-pass RMSE portrait / landscape | Low-pass SSIM portrait / landscape |
|---|---:|---:|
|1-level before|0.366 /0.422|0.189 /0.128|
|1-level after100|0.131 /0.165|0.816 /0.649|
|2-level before|0.389 /0.452|0.184 /0.153|
|2-level after100|0.121 /0.206|0.807 /0.544|

These metrics compare64x64 box-filtered RGB. Both candidates fail the declared
provisional RMSE<=0.15 on the held-out landscape; both generation receipts reject
publication and restore selected source weights. Matrices show the raw100-update
student outputs captured before rollback, not a substituted best/initial state.
Offline held-out prediction relative RMS improves (one-level max0.288→0.128,
two-level0.377→0.190), but that alone does not ensure full-trajectory preservation.
The result supports retained pretrained knowledge after short calibration, most
strongly for the fitted portrait; generic held-out composition preservation is
still unproven. The failure is not evidence of an irrecoverable capacity limit.

After reviewing the result, the owner indicated that this quality was acceptable
for the intended coarse-knowledge initialization and later fine tuning. Treat
that as qualitative acceptance for continued work, distinct from the unchanged
provisional metric receipts and from production promotion. Do not impose exact
composition matching as the owner's criterion or reinterpret this acceptance as
permission to restart run184.

Private reports, CSV and explicitly labelled matrix are under
`outputs/audits/native_unet_clean_defaults_20261021/attempt5/`. No pixels, latent,
model, optimizer or inventory files are committed.

## Owner-directed production boundary

Run184 remains normally stopped at153785; no restart/resume was issued by attempt5.
API active=false and process_status=null confirm no training process. Original
model/optimizer/state and protected copies match saved SHA256, and params/sample
match exactly. Historical80ch velocity/bridge/R, N-preserved6F16C6F+SDXL-like+
adaptive_parent_v1, latent refiner off remain selected. The private original-Anima
comparison does not change that saved production model. Backend was not refreshed
after the owner-directed resume cancellation; source default changes are committed,
but this comparison does not claim their live-server activation. Keep run stopped
for the owner's next tasks, and stop this completed comparison follow-up.
