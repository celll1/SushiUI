# Fresh C_after swap capacity gate

The owner requests matched one-image memorization at N4096 and N1024 before
testing U-Net/CNN compression. Production run184 stays stopped; no probe weights
or configuration are promoted, and no server or training restart is authorized
by this protocol. Do not reuse deprecated80ch/R-bearing architecture as a fresh
capacity control.

Start both arms from the same original Anima pretrained DiT and frozen original
text conditioner. Initialize the current production C_after64, R-free clean head
using the configured Qwen2.1 codec and one audited calibration image. Source input
alignment remains, but no separate16ch output or output R survives calibration.
The target codec always owns the external64ch/stride16 state `[1,64,1,64,64]` at
1024square. Both arms keep all28 blocks at D2048; only hidden token policy differs:
`preserve_nd` N4096 versus `target_native` N1024. No U-Net/CNN/refiner initially.

Reuse the original-Anima capacity control's audited teacher, caption, single
Lanczos downscale, VAE posterior seed, noise and sigma streams, seeds611809507/
918273645, Euler40/shift3 and CFG1(primary)/3.5(supplementary). The two swap arms
must have bit-identical pixels, target latents, conditioner inputs and evaluation
noises. Target-VAE reconstruction is their pixel reference; show teacher pixels
and the frozen reconstruction separately. Neither is an inference input.

Freeze TE, LLM adapter and VAE, exclude them from optimizer, require absent
conditioner gradients and identical exact before/after hashes. Use actual FP32
master parameters, BF16 compute, FP32 state/VAE, TF32 off, native SDPA. Fresh
AdamW8bit, LR3e-5 for image body/IO, warmup20 then cosine floor0.1, per-parameter
clip8/warmup20 then global1. No LoRA or auxiliary reconstruction loss. Record
actual dtypes. BF16 master arms, if later added, require stochastic rounding.

Use the current clean-head native x_clean MSE. Original-Anima's velocity MSE is
a different objective, so compare memorization rather than raw training-loss
values. Rename fresh training records to `prediction_clean_mse`; diagnostic
velocity MSE comes from explicit conversion at positive held-out sigma. Evaluate
sigma.0625/.125/.25/.5/.75/.95 with4 independent noises; do not invert sigma0.

Each primary arm trains1000 raw updates, with pure-T2I evaluations at0/300/600/
1000 and fixed face/clothing crops. Both CFG1 seeds should pass full/face/clothing
PSNR28dB and SSIM0.90 versus target-VAE reconstruction AND actual visual
fine-pattern reproduction. Loss decrease or one-step denoising alone is not a
pass. Preserve raw finals; never substitute initialization or a selected best.
Save optimizer/RNG snapshots at500/1000 and hardlink final native weights to the
final snapshot. Verify normal native reload prediction parity and unchanged VAE.

N4096 is the mandatory gate. If it fails, do not advance to compression or
declare a capacity limit from that result alone: inspect IO rank/gradients,
codec scale/normalization, clean/velocity conversion, input paths and optimizer
coverage; use matched objective/precision controls if needed. N1024 remains a
useful diagnostic comparison. After reviewing N4096's raw matrices and metrics,
continue the already-authorized compact U-Net and low-N DiT+high-N CNN controls.
Their exact initializations, retained native weights and calibration/training
update counts must be stated separately. The first compressed controls are
6F16C6F and its central16-block high-N CNN256 counterpart, prepared from the same
fresh full-N swap initialization as the primary arm, with the same raw1000-update
stream. Report any later conversion from an already-memorized full-N checkpoint
as a different continuation experiment. New fine CNN weights use3x body LR.
Do not start these controls automatically merely because a GPU child exited0:
the full-N visual and numeric review is mandatory.

The raw1000 controls failed the gate. A separate frozen-body, teacher-supervised
readout regression on16 noisy states produces a CFG1 pass without adding an
inference teacher or outputR. Record this as an additional calibration condition,
not a relabeling of the raw SGD result. A300-update peakLR3e-6 continuation with
a fresh optimizer tests whether the calibrated details survive training and
ordinary native reload. Review its final raw state before moving to compression;
do not select its initial calibrated state if subsequent training degrades it.
The same per-condition calibration recipe can then be reported separately beside
raw compressed controls. One-image supervised readout fitting establishes neither
multi-image training quality nor a production change. The final additional300-update
N4096 state passed both primary seeds on every ROI and ordinary native reload;
see the audit for numbers. This permits the compressed capacity controls while
retaining the failed raw1000 results and explicitly counting the readout bootstrap.

Only one GPU supervisor owns these arms. It never starts/stops production. Use
cooperative pause requests saving optimizer/RNG at update boundaries; no forced
termination or callback injection. Long waits use quiet scheduled follow-up.
All teacher/reconstruction/generation/crop/matrix/latent/weight/optimizer data
remain in registered ignored storage and never enter Git. Keep the ledger
current and preserve the previous production recovery source.
