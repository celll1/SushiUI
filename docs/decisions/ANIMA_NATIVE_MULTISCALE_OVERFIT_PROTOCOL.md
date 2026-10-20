# Original Anima multiscale one-image capacity control

Owner authorized six architecture controls and one normal run184 interruption.
This protocol starts from the original pretrained image DiT and original
16-channel/stride8 VAE, without VAE swap. It does not continue run184 weights.
The earlier original-Anima trial produced only300-update images; it did not
establish fine-detail memorization. See `ANIMA_ORIGINAL_FP32_OVERFIT_20261018.md`.

## Architectures

All28 native image blocks and their D2048 weights are inherited. F denotes
N4096, C denotes N1024 at1024square, patch2. U-Net boundaries use the common
residual-delta avgpool/nearest path and adaptive parent detail skip. There are
no additional lightweight SDXL-like boundary/refiner/skip modules in this
control; the learned fine branch is the shared dense ResNet implementation.

| Profile | Native DiT grid | Fine CNN blocks,0-based |
|---|---|---|
|28f|28F|None|
|6f16c6f|6F16C6F|None|
|2f24c2f|2F24C2F|None|
|28f_cnn8|10F8C10F|10-17|
|6f16c6f_cnn16|6F16C6F|6-21|
|2f24c2f_cnn24|2F24C2F|2-25|

CNN width256, N4096. Native low-N DiT processing and evolving high-N narrow
state run together. The28F CNN control coarsens8 native blocks; the two other
CNN controls augment already-coarse intervals. Their CNN depths differ, so
the six-cell comparison is a capacity control, not a fixed-cost single-factor
causal estimate. Record parameter counts, real block grids and costs per cell.
Fine conv2 and feedback start zero; encoder/decoder and internal paths are
nonzero. Native block weights are preserved at conversion. Pooling new source
intervals is approximate; no runtime teacher replay is introduced.

## Frozen and trained weights

**Text encoder, Anima LLM adapter and VAE are frozen.** No LoRA is installed.
Only native image DiT and added image CNN/U-Net weights enter the optimizer.
Check optimizer exclusion and absent conditioner gradients, and compare exact
LLM-adapter state hashes before/after. The reusable one-image probe now freezes
the LLM adapter by default. Historical reproduction of older adapter-trained
experiments requires its explicit `--train-llm-adapter` flag.

## Training and evaluation

Use the same previously audited general one-image teacher, fixed caption,
one1024square Lanczos downscale and original-codec posterior sample. Verify
pre-VAE pixels and bit-identical teacher latents/text/noise across cells. No
augmentation, caption CFG dropout or dataset/epoch planning. Native velocity
MSE from `anima_ops.train_step`; teacher clean appears only as the supervised
target and source of the normal noisy training state.

Each primary arm uses1000 updates, BS1, fresh AdamW8bit, FP32 master weights,
BF16 compute, TF32 off. Image-DiT LR peaks at3e-5 and fine CNN at9e-5;20-update
warmup followed by cosine decay to0.1peak. Per-parameter clipping factor8 with
20-update warmup, then global norm1. VAE/state/Euler areFP32. NativeSDPA avoids
comparing attention backend changes. Recompute28 native blocks on their actual
grids; narrow fine work has its own nonreentrant checkpoint.

Evaluate0/300/600/1000 updates with pure noise-to-image Euler40, fixedshift3,
CFG1 at seeds611809507/918273645 and supplementaryCFG3.5 at the first seed.
Separately measure single-forward denoising with four independent held-out
noises across sigma.0625/.125/.25/.5/.75/.95. Sigma0 is not evaluated as a
velocity inverse. Native state is `[1,16,1,128,128]`; VAE reconstructions before
and after must be identical. Fixed face/clothing crops are shown alongside
whole images; their PSNR/SSIM include alignment differences.

Record gradients by fine-path role, parameter deltas and four-child variation
of actual conv/decoder updates at sigma.25. Nonzero gradients alone do not
establish useful learned detail. Save **raw** final weights and matrices; never
replace them with initialization or a selected best state. Verify normal
native checkpoint reload. Cooperative stopping saves weights/optimizer/RNG
before evaluation; no external callback injection or forced process exit.

## Baseline-first decision

Complete28F before the remaining five arms. Its original reconstruction and
initial/300/600/1000 pure-T2I matrices must be inspected. As provisional numeric
indicators, both CFG1 seeds should reach full/face/clothing PSNR28dB and SSIM.90
against the frozen original VAE reconstruction; visual reproduction of fine
patterns is also required. These are memorization diagnostics, not a general
image-quality score. If the baseline remains insufficient, investigate or
extend the baseline protocol before treating architecture differences as a
capacity limit. Do not call loss reduction alone successful overfitting.

The supervisor waits at an explicit baseline-review gate after raw28F results
and matrices are saved. The agent may authorize the remaining already-requested
arms after reviewing that evidence, without asking the owner again. Save the
decision and limitations. Present each completed arm's raw matrix as available.

## Production and artifact boundaries

Normally stop and hash-protect the latest run184 checkpoint/optimizer/state
once. No probe updates are copied into production. Restore exact original
params/sample and resume original/latest once after GPU children finish,
including on failure. A start receipt is insufficient: confirm a new finite
step and full named optimizer restoration. Owner stop/config changes override
the supervisor. No direct server lifecycle commands are permitted.

All teacher images, reconstructions, generated copies, crops/matrices, latent
and model/optimizer artifacts stay under registered ignored probe storage and
never enter Git. Save resumable snapshots at500/1000; the final native weight
name hardlinks the final snapshot to avoid a second weight-file allocation.
Account for intermediate weights and optimizer state; do not delete them
without owner approval and a fresh dry run. Protect the production source
until recovery and review are complete. Use a quiet bounded scheduled follow-up
for long waits and the baseline-review gate; do not repeatedly short-poll.
