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
