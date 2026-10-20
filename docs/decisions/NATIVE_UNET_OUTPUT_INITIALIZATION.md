# Independent-token U-Net initialization

For compute-reducing transformations, output preservation means retaining coarse
structure and pretrained knowledge, with subsequent fine tuning allowed. Pixel
identity, latent equality and fine-pattern equality are stronger optional goals.
New native U-Net presets execute only the coarse path from the first forward.
This applies to nested regions, unchanged latent channels, VAE swaps and optional
zero-output SDXL-like modules. Saved
topologies retain their saved operators and weights; resuming a run does not
install this policy. Parent-lifted swaps retain their separate repeated-token
initialization contract.

The optional `preserve_output: gated_teacher_v1` port preserves context, positions, prefixes and
auxiliary state when replaying a region. The shared runtime already has ports
for13 transformer architectures. Each zero region gate selects the original
full-grid result; both the pooled and original paths execute. This preserves
output but adds initial computation. It is not a demonstrated speedup or an
analytic solution to compressing independent features without loss.

## Offline approximate initialization

`core.rewiring.native_initialization.calibrate_native_unet` accepts plain fast
native topologies and explicit exact-replay topologies. It captures original
model predictions before changing
any shared weight, fits only caller-selected image parameters, and evaluates
separate held-out native inputs. Its prediction callback isolates native model
signatures from the transaction. The same callbacks support one or more nested
regions, without architecture-specific feature dimensions in the fitter.

The student explicitly runs coarse-only during fitting. Otherwise zero gates
would return the teacher, produce zero fitting loss and falsely suggest successful
compression. The existing hybrid fitter uses the same student context. Text
encoders, language adapters and VAEs are excluded by the caller's image-parameter
selection. A fresh optimizer must own exactly that selection. Calibration updates
are not ordinary production updates; touched optimizer moments require a separate
continuation policy if a candidate is promoted.

Acceptance requires a caller-supplied generation check against cached originals,
including prompts excluded from fitting. Full prediction relative RMS remains
reported; its bound can be omitted for coarse-output acceptance. An optional
prediction transform can emphasize low-frequency structure in the offline loss.
Rejection or cancellation restores selected weights, gradient flags, modes and
RNG. A plain topology remains plain after rejection: restored weights do not
imply original output, and callers must reject publication or restore the source
topology explicitly. With exact replay, rejection retains the protected path and
acceptance retires it. No runtime teacher image, reference latent or captured
prediction is installed. Failed outline preservation is not a successful
conversion merely because further training might recover it.

This API is a shared Python conversion primitive. The existing frontend preset
and topology inspection expose fast initialization and optional costly exact replay;
an unattended retirement service is not claimed. Offline callers remain
responsible for prompt/data splits, source hashes, output publication, disk
inventory and full trajectory acceptance.

## Distinction from parent duplication

For duplicated parents, `P E=I` and matching repeated positions can make
`h + E(F(P h)-P h)` equivalent to the original low-N swap function. It does not
prove equivalence to the original unswapped model. A second pooling level below
that parent grid combines independent features. The previous real-weight audit
`../audits/VAE_SWAP_LIFT_UNET_20261017.md` rejected that uncalibrated two-level
case. Preserved coarse image outlines are weaker than fine-detail or prediction
equality.

Original Anima starts with independent fine positions. Its earlier one-image
overfit controls established memorization capacity after1000 updates, while
update0 U-Net conversion materially changed the model's function. This policy
repairs the initialization contract without treating later recovery as initial
preservation.

## Fresh Anima codec defaults

New paired Anima swaps allocate only `C_after` latent input/output coordinates
and a clean prediction head. After codec alignment, a bounded offline fit uses
`[h,sigma*h]` and source targets `x_t-sigma*v_source(x_t,t,text)` at five noise
levels. The source boundary and its estimated residual exist only during the
offline fit. The exported model contains no output R or separate old-channel
readout. The input spatial/noise alignment is retained.

The fit runs on the native target patch grid before activating lifted token
phases or pooled regions, fills preallocated parameters in place, and updates
fresh EMA only after completing both calibrations. Incomplete calibration blocks
normal inference and checkpoint publication. Frozen conditioner modes, native
codec geometry and private noise RNG are retained. Initialization is approximate
and can soften generation; this is not an original-VAE equivalence claim.

`vae_swap_channel_policy=target` is the server default. `auto` is an alias for
the target layout; `legacy` is restore-only for new paired swaps. Historical
80ch, R-bearing velocity and clean-head artifacts still load with their saved
contracts. They are not silently migrated, especially after the documented
production rollback. Other architecture ports keep their native prediction
conventions; this change does not claim general R-free clean sampling on them.

Estimated R derives from the current noisy state. It is not by itself proof of
teacher-clean leakage. Removing it changes the predictor unless initialization
is refitted; schema/save parity alone is not generation-quality acceptance.
