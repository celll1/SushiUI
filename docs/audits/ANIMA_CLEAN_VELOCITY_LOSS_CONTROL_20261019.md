# Paired native-clean versus velocity-equivalent continuation

The resumed clean production state in this experiment is historical. The owner
subsequently chose [velocity133852 with parent-hybrid execution](ANIMA_VELOCITY_PARENT_ROLLBACK_20261020.md).
Both arms below kept a clean head; neither was a direct-velocity-head conversion.

2026-10-19. Run184 was paused cooperatively at145631 for an explicitly requested
loss-only comparison. Neither experimental arm is a production promotion.

## Fixed conditions

Both arms start from the same native64 clean-head checkpoint, SHA256
`239157029dd5d3a46d0aac5c5f675bbb3465cc19dd8dca339fe898677ddef1e8`,
and optimizer SHA256
`d43bcd97205a3196f1d208e34ae689a68682210ce19957fa7139f9a4c58b0bf0`.
The source checkpoint, optimizer, data cursor and production configuration are
preserved separately. Experimental updates never advance that cursor.

Architecture: Anima flat ssDiT28, D2048, patch2, N1024 at1024-square. The codec
is Qwen2.1 VAE64ch with W/H compression16; the normalized diffusion state is
`[B,64,1,64,64]`. The clean head, input spatial/Gaussian alignment and output
spatial heads remain. There is no output R, separate old16 output branch,
U-Net, SDXL-like module, refiner or token lift.

Each arm performs1000 optimizer updates, batch4, on the same eight previously
audited general images, using the same cached native-codec latents and frozen
Qwen3 embeddings. Two disjoint images are validation-only. The dataset is
deliberately bounded to avoid rebuilding the production batch plan. This is
a short continuation control, not a representative full-dataset quality trial.

Image order, noise seeds, actual BF16 timesteps,10% null-conditioning decisions
and model RNG seeds follow one deterministic plan. Each arm reloads the same
named optimizer moments. FP32 weights, BF16 compute, AdamW8bit, body7.5e-7,
native IO7.5e-6 and LLM adapter2e-7 remain fixed. There is no second LR warmup.
Per-parameter clip8 with a fresh200-update scale warmup and global clip1 apply
to both arms. Clipping frequency and gradient norms are recorded because the
changed loss can change clipping and inherited-moment adaptation.
The restore verifies691 saved parameter states bit-identically. The eight
state-free tensors belong to the partition global adapter, which is inactive
for these whole-canvas calls; they are not lost active-head/body moments.

## Objective and zero-sigma boundary

For `x_sigma=(1-sigma)z+sigma*epsilon`, the model predicts clean latent `q`.
For positive sigma and exact flow arithmetic,

`MSE((x_sigma-q)/sigma, epsilon-z) = MSE(q,z)/sigma^2`.

The clean arm minimizes the ordinary per-sample `MSE(q,z)`. The other arm uses
`mean_i MSE(q_i,z_i)/max(sigma_i,1/64)^2`. The weighting is not normalized.
Above and at1/64 this is velocity-MSE-equivalent; below1/64 it is explicitly
capped at4096. At exactly zero it is finite clean regression, not a claim that
zero-sigma velocity exists. Both arms retain identical uniform/stratified sigma
draws, including the near-zero region; no samples are dropped. Evaluation also
includes0,1e-5,1/128 and1/64. The implementation uses actual BF16 timesteps for
the FP32 loss weights. BF16 noisy-state arithmetic is shared between arms;
the algebraic equivalence does not remove its rounding error.

The production train-step source is unchanged. The opt-in experiment replaces
only its module-local, unreduced prediction MSE during that call; scalar
reconstruction diagnostics remain unchanged. Four CPU tests check positive-
sigma loss and gradient equivalence, finite capped zero-sigma gradients,
unchanged clean/diagnostic losses and identical data/noise/timestep plans.

## Evaluation and custody

Baseline,250-update and1000-update samples use the same four full-body prompts,
including the earlier character-B, character-C and character-D garden prompts
and a character-C simple-background control. All use seed611809507,1024-square,
Euler40, CFG3.5 with constant schedule, the same negative prompt and lossless
PNG. The ordinary dynamic shift is used, about3.15819 at this native geometry.
Model inference is BF16; initial noise, state/CFG/Euler arithmetic and VAE
decoding are FP32. No forecast/cache or divided generation is enabled.
Both arms use native PyTorch SDPA for training and inference; this is a fixed
probe condition rather than the production run's configured Flash backend.

Validation reports clean-space and velocity-equivalent errors separately by
sigma; different training-objective values are not treated as comparable
quality scores. Full images and fixed-region crops are qualitative evidence;
they are not pixel-aligned ground truth or an automatic block-noise metric.

Private files are under the ignored `outputs/audits/run184_loss_control_20261019/`
and the registered temporary artifact root. Teacher pixels/reconstructions,
generated reproductions, matrices, decodable latents and weights never enter
Git. The shared probe inventory owns their retention and measured capacity.

## Results

Both arms complete1000 updates and exit0. Their checkpoint/optimizer hashes,
deterministic plan, boundary noise hashes and actual BF16 sigma values match.
All four initial pure-generation latents are bit-identical, MSE0. The common
plan SHA256 is
`20936ee3b3436e3ab86777ff0e41a8a13b150b5f0310218bb0e6e59f5cbe8a49`.

The following is mean clean-latent MSE over two held-out images and two fixed
noise seeds per sigma. It is a teacher-image noisy-state diagnostic, not a
no-reference score of block noise in the generated full-body samples.

| Actual sigma | Initial | Clean+1000 | Velocity-equivalent+1000 | Velocity versus clean |
|---|---:|---:|---:|---:|
|0|.02169484|.02344068|.02223543|-5.14%|
|.015625|.02133620|.02302396|.02188844|-4.93%|
|.0625|.02137856|.02304168|.02213120|-3.95%|
|.125|.02286880|.02496327|.02461812|-1.38%|
|.25|.02970708|.03293460|.03367608|+2.25%|
|.5|.05139283|.05870798|.06018590|+2.52%|
|.94921875|.30009024|.37578580|.37640605|+0.17%|

Negative percentages mean lower error. Velocity-equivalent weighting has a
small low-sigma advantage over clean training, but both arms are worse than
the initial checkpoint on these held-out measurements. Near-zero samples
(1e-5 and1/128) show the same direction; neither arm produces nonfinite values.

| Training measurement | Clean | Velocity-equivalent |
|---|---:|---:|
|Global-clipped updates /1000|492|1000|
|Per-parameter-clipped updates /1000|151|162|
|Median norm after per-parameter / before global clip|.88756|15.03021|
|Maximum norm at the same boundary|18.37979|2436.36304|
|Mean clean training MSE, last200 updates|.06763504|.06750293|
|Elapsed seconds, including intermediate/final generation and snapshot|1421.563|1409.625|
|Peak allocated GiB|25.11569|25.11569|

The larger raw gradient scale and100% global clipping are material limits on
interpreting this as a comparison of unclipped objectives. Optimizer moments
were inherited from clean training. No loss normalization or optimizer-state
rescaling was introduced to compensate for the changed units.

Visual inspection of the complete matrix and native-resolution character-B/character-C
outputs finds smoother contours in some velocity-equivalent outputs, but no
consistent removal of gridlike face/hair/flower artifacts across the prompts.
Both arms change the background, pose, outfit and sometimes hair color
substantially; the shared eight-image continuation also changes their style.
Reduced background clutter or smoothing cannot be counted as recovered fine
detail. The simple-background baseline renders a portrait despite its full-body
prompt, so it is not a matched small-face resolution control.

This bounded test does not establish that loss weighting is irrelevant, that
N/D is insufficient, or that a loss-only production switch fixes the artifact.
It provides no convincing basis for promoting this velocity-equivalent arm.
The corpus is small, only one generation seed is used, and the cap/clipping/
inherited-moment conditions have not been independently ablated.

After both GPU jobs exited, `control.py resume --execute` verified the original
three production file hashes and unchanged run/sample parameters, then requested
run184 continuation from the original145631 via the supported API. No probe
weights or objective were installed. The scheduled loss-control completion
follow-up was paused to avoid duplicate work during this user-requested report.

The four focused CPU tests, changed-file syntax compilation and real imports
without CUDA pass. There is no backend runtime/API/default/frontend change;
frontend checks are outside this experiment's scope. Generated pixels, matrices,
latents and snapshots remain private and ignored, with inventory retention
pending the owner's comparison/production decision.
