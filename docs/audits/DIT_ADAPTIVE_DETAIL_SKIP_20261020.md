# Adaptive boundary detail gate — 2026-10-20

The owner requested a shared learned control of the fixed full-width U-Net skip,
with output-preserving initialization and a normal stop/introduction/resume of
run184. The implementation is described in the
[contract](../guides/DIT_ADAPTIVE_DETAIL_SKIP.md).

The selected gate changes only the within-parent detail component; its correction
has zero parent mean. All four coefficients start at zero, so the effective
detail gain starts at one. Existing source weights, velocity head, bridge/R,
Qwen2.1 latent geometry, sample settings and learning rates are retained.

## Verification

CPU verification initially passed 217 cases with one explicitly CUDA-only RNG
test deselected. That CUDA test subsequently passed in a separate process without
stubs after the production run stopped. The suite includes thirteen real native
port forwards, nested boundaries, reference prefixes, grouped frames/layers,
aligned tile/full-canvas comparison, FP32/BF16 gate arithmetic, named optimizer
continuation, flattening, strict structural weights and initialized exports.
CPU tests/imports stub only CUDA initialization and assert it remains uninitialized.
Six additional cases cover adaptive Ming sharded exports and explicit NaN/Inf
state loading, giving 223 distinct passing CPU cases across the recorded runs.

New gate introduction matches the existing function exactly in CPU port tests.
Tests also check nonzero coefficient gradients, conditional behavior after
changing coefficients and attenuation to the parent mean. These are functional
checks; they do not measure semantic detail quality.

Frontend types and production build passed in the isolated verification runner,
without touching the serving `.next`. Source review covers inherited versus
configured topology, asynchronous preview invalidation, hybrid editing, explicit
resume conversion, module counts and the full-parameter-only constraint. Browser
operation has not been tested.

## Production acceptance

Run184 stopped normally at step137853. An immutable copy of the model, optimizer
and state was hash-verified before GPU acceptance. The accepted source is Anima
28 blocks/D2048, internal80ch, native Qwen2.1 C64/16x diffusion, N-preserving
6F16C6F+SDXL-like, velocity prediction and unchanged bridge/estimated-noise R,
without the latent refiner. No clean-head or native64 migration is included.

At source step137853, Euler40/constant CFG3.5 and the fixed seeds611809507 and
918273645, all five full-body/portrait/landscape prompts have latent MSE0 and
maximum absolute error0 after conversion and after normal candidate reload.
Decoded 1024-square PNGs also have RGB MSE0 and maximum absolute error0. Conditions
use FP32 weights, diffusion state, CFG, Euler and VAE, with BF16 model autocast
and native SDPA. No calibration data or teacher output is used in this conversion.

All 756 existing named AdamW8bit state entries reload bit-identically. One new
parameter tensor contains four scalar coefficients; only this tensor begins with
fresh moments. Two synthetic full-model GPU updates, with checkpointing/CPU
activation offload, produce finite losses5.4682713 and5.3990726. All four coefficient
gradients are finite/nonzero in both updates (magnitudes0.000526–0.003861).
The resulting coefficients are approximately `[1.474e-6,-9.006e-7,1.477e-6,-9.276e-7]`.
Peak allocated GPU memory is21.114GiB for this bounded fixture; it is not a
full-resolution production memory benchmark. Canary input is random latent
state, not a new overfitting or image-quality trial.

The pristine candidate was saved before these updates; its SHA256 is
`719c9fc1e518f603c891eb195f478f6c81691a499d6e433631ff39bd247d085b`.
The original tensor payload is retained and only zero gate tensors/topology
metadata are appended. No canary update is introduced to production. Production
resumes from the unchanged source family using the same verified explicit
structure transition. Backend code is refreshed through the designated restart
API while training is stopped; server processes are never launched manually.

The comparison grids are `matrix_full.png` and `matrix_detail.png` in the ignored
audit directory. Their legends identify architecture, VAE, native latent format,
N/D, precision, solver, prompts and seeds. The canary candidate and source are
separate; experimental updates remain excluded from production.
Results, images, latents, optimizer files and source/candidate weights stay ignored
under `outputs/audits/run184_detail_gate_20261020/` and in the local probe ledger.
No teacher images or reconstructions are committed.

The restart request was accepted from137853. A later snapshot shows a live
process in `initializing`, captions116606/116606; the new log is
`training_20261020_061405.log`. This is startup progress, not yet a new update.
Only `dit_rewiring_spec` and `resume_from_checkpoint` changed in the parameter
comparison. The sample config is unchanged. Completion requires a new finite-loss
training update above137853, matching target structure and named-state restoration.
This final check is handed to a bounded scheduled follow-up rather than repeated
short polling during dataset planning.

## Production continuation accepted

The second scheduled check at2026-10-19T21:36Z confirms active training at
step137938,85 updates beyond the source, with finite loss0.3993325233 and
LR7.5e-7. The complete API parameter map equals the verified target map, including
`detail_skip: adaptive_parent_v1`, hybrid `[6,22)` middle region, preserve-N token
policy, legacy internal80 channel policy and latent refiner off. Source headers
confirm28 blocks/D2048/internal80 and native Qwen2.1 C64/16x; head/loss/bridge/R
remain those of the previously accepted velocity source.

The production log confirms resume state epoch0/batch49962/step137853 and
`756 tensor(s) restored, 1 start fresh`. Its configured200-step fresh-group
warmup is re-armed for the new gate tensor; the underlying scheduler retains its
position. The temporary planning total changes from3886887 through3796647 to
3886886, with the logged continuous schedule remap at137853. Training is advancing
with activation offload, without a new traceback in the inspected log tail.

At the checkpoint inventory snapshot, only the137853 source family existed;
there was no new gated production checkpoint whose four coefficients could be
inspected. This check establishes successful production updates and optimizer
ownership, while direct coefficient-growth evidence remains the earlier GPU
canary. No additional save or run interruption was requested. Image-quality
improvement is still unmeasured. The completion receipt and log/API snapshots
are retained privately, and the bounded startup follow-up is stopped after
recording acceptance.

## Learned gate measurements at step140000

The live run remains uninterrupted. The saved140000 checkpoint is2147 updates
after introduction. All four gate coefficients changed from zero; the gate's
AdamW8bit state has step2147, LR7.5e-7, and nonzero finite first/second moments
for all four coefficients. Approximate coefficients, ordered as bias/encoder
mean/detail energy/decoder features, are
`[1.239536e-3,-1.607940e-4,1.089844e-3,-1.101813e-4]`.

The learned action currently slightly amplifies most detail, rather than broadly
attenuating the shortcut. Two general-rated saved training inputs were measured
at sigma0.03/0.25/0.8, with a fixed saved general full-body text context. Native
latent sizes72x52 and80x48 correspond to1152x832 and1280x768 pixels; hidden fine
N is3744/3840, coarse N936/960, D2048, in the same6F16C6F+SDXL-like graph.
Weights are FP32. The six primary runs use actual CPU BF16 autocast/native SDPA;
one additional FP32 run checks direction. Clean latent and saved noise velocity
construct x_t only. This is a forward to the first decoder fine-block boundary,
not full denoising or a new image-quality comparison.

The table averages the two inputs in each BF16 condition.100% detail RMS means
the gate retains the original detail amplitude; a larger number amplifies it.
Attenuated fraction counts parent spatial cells times hidden channels, not image
area. The RMS multiplier weights each component by its actual detail energy.

| Sigma | Mean gain | Detail RMS retained | Fraction with gain below1 |
| --- | --- | --- | --- |
|0.03|1.001526|100.6940%|0.04849%|
|0.25|1.001518|100.6849%|0.04389%|
|0.80|1.001509|100.6925%|0.10520%|

Across the six conditions, observed gain extrema range from0.991534 to1.023852.
Thus rare components attenuate by up to0.8466%, while some amplify by up to2.3852%.
Approximately99.9% of parent/channel components lie on the amplification side.
The FP32 control at sigma0.25 similarly retains100.6895% detail RMS, so the
amplification direction is not specific to the mixed-BF16 trace.

Independently of these sampled inputs, RMS normalization bounds each normalized
component by sqrt(2048). With the current positive detail-energy coefficient,
the conservative all-feature bound is gain0.988977..1.062741. These coefficients
therefore cannot strongly suppress a detail skip even under different features;
the worst-case attenuation bound is about1.10%. This is a mathematical bound
for the current gate, not an empirical distribution or an image-quality bound.

To isolate the gate, the diagnostic captures the actual learned upsample update
inside the same private CPU forward. It reconstructs the gated merge exactly
and compares it with that same merge with the gate correction omitted, holding
encoder/coarse/SDXL-like features fixed. All seven primary/control observations
match the runtime boundary tensor bit-for-bit. Replaying a convolution separately
is deliberately avoided because CPU BF16 replay can add rounding differences.

The correction changes full boundary hidden RMS by only about0.00108–0.00133%
in the six mixed-BF16 cases. A dedicated dtype check at sigma0.25 finds saved
encoder features, decoder features, correction and merged hidden all FP32 despite
BF16 autocast.94.8235% of boundary hidden elements differ from the no-gate merge
there; the small correction survives this boundary, rather than disappearing
through a BF16 merge cast. This does not establish CUDA/Flash bitwise parity,
effects through the remaining fine blocks, or final image improvement.

The gate is learning, but its current learned use does not broadly thin the
shortcut. The training objective does not require attenuation: increasing detail
gain can also reduce the loss. A learnable gate supplies a choice, not a guarantee
that optimization will suppress the bypass. No gate formula, LR, loss, run or
server configuration was changed in this audit.

Reproducible measurement code is `examples/anima_detail_gate_growth.py`, with
four passing known-gain/runtime-formula tests. The CPU trace uses two low-priority
threads, streams block weights, aborts if host-memory headroom falls below3GiB,
and asserts CUDA remains uninitialized. The seven-case run finishes in147.765s;
end-of-process RSS/private memory are2.654/4.451GiB, not measured peaks. Numeric
reports and input references remain ignored under
`outputs/audits/run184_detail_gate_growth_20261020/`; no source image, VAE
reconstruction, decoded sample, decodable latent or model-weight copy is exported
or committed.
