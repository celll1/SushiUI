# Anima partition training and residual U-Net

## Current partition contract and resource boundary

The intended design processes smaller spatial inputs and uses learned global
summaries for distant information. The previous cumulative CNN halo could
expand every input to the full canvas. Commit `9ee145c53` removes that forced
expansion; native run185 now executes distinct cropped inputs. Logical core
counts alone still do not establish speed, peak VRAM or quality improvement.
See the [current specification audit](../audits/ANIMA_PARTITION_SPEC_AUDIT_20261104.md)
for source/CPU/live-history evidence and the [halo audit](../audits/ANIMA_PARTITION_HALO_FAILURE_2026_11_04.md)
for the historical failure and correction criteria. Training's token threshold
selects 1/2/4 cores; it is not a maximum token count for every expanded input.
Controlled full-input versus two-input GPU comparisons now include the same
global adapter, fusion, checkpoint count, optimizer and MLP projection: zero-pair
updates are about 10% faster, one-pair updates differ by less than 1%, and peak
allocated memory moves in either direction. See the specification audit for
the two measured canvases and the limits of this comparison.

Subsequent owner-output inspection found a composition failure with global
summaries enabled: one split result draws separate subject compositions in its
upper and lower regions. The saved adapter restores correctly, but its presence
and the resource measurements do not establish global composition quality.
The specification audit records this failure, a bounded CPU high-noise signal
diagnostic, and the matched generation comparison still needed to isolate causes.

## Generation auto mode and preview boundaries

### Optional direct absolute-coordinate conditioning

`anima_partition_position_enabled` defaults to false in the training defaults.
Enable it for Anima Full fine-tuning with region training, global summaries and
DiT training to add a direct coordinate branch to the existing summary module.
Legacy checkpoints remain unchanged unless this option is enabled. Once the
branch is saved, loading restores it automatically; clearing the training option
does not remove learned checkpoint architecture. Other architectures and LoRA
cannot request this addition.

For every local patch, the branch constructs full-canvas normalized `(y,x)` in
FP32 and appends sine/cosine features at frequencies `pi * [1,2,4,8]` for both
axes. Its 18 features pass through a bias-free `18 -> D` projection and are
added alongside the global-summary residual before the first DiT block. Position
features bypass summary attention and contain no noisy latent values. They are
computed only for the halo-expanded input box and once per shared batch geometry;
overlapping boxes receive identical features at the same full-canvas patch.
There is no tile-local coordinate reset, region-number embedding or per-tile
bounding-box conditioning. Coarse U-Net blocks inherit the corrected fine stream.

The projection starts at zero without consuming initialization RNG. Attaching it
preserves all existing parameter objects/names, including the original five
global-summary tensors. Zero-start forwards match the legacy path; only the new
`anima_partition_global_adapter.position.weight` tensor needs fresh optimizer
state. Named restoration retains the old moments. With D2048 this adds 36,864
parameters (144 KiB at FP32), for 181,632 total summary/position parameters.
Runtime adds local Fourier features, one shared coordinate projection and a
broadcast addition; physical CUDA timing and peak memory have not been measured.

The global-adapter declaration uses schema version 3 with
`position_encoding: absolute_fourier_v1`. Schemas 1 and 2 remain loadable and
retain their original tensor vocabulary. A declared position branch with a
missing/nonfinite weight is rejected rather than silently initialized. Full-frame
forwards still bypass the partition-only module. Both native-IO conversion and
target-channel folding retain learned position weights.

This supplies a learnable position signal independently of summary diversity.
It does not create a text-conditioned global layout planner or force a single
subject across tiles. Zero initialization intentionally requires subsequent
learning before the new branch can affect predictions. CPU compatibility and
gradient evidence are recorded in the
[direct-position audit](../audits/ANIMA_PARTITION_POSITION_20261106.md); production
adoption, CUDA performance and visual quality remain separate acceptance gates.

`anima_partition.mode=auto` is inherited by loop generation and resolved from
each step's actual latent canvas. At or below `max_target_tokens` the native
full-canvas forward is used; above it, halo-expanded, topology-aligned inputs
must fit the ceiling. Token lifts and parent grids adjust that accounting.
This is a token limit, not an automatic free-VRAM budget. An impossible halo
or a plan requiring more than 64 regions fails explicitly.

`GET /models/current` serves `anima_partition_geometry`: source pixel/token
stride, cumulative grid alignment, minimum codec halo, fine-token
multiplier and global-adapter presence. The editor uses these same constraints
and reports the effective halo without rewriting the configured value. The
backend checks the snapped canvas before text encoding or model staging and
returns HTTP 400 with an Anima-specific explanation for impossible ceilings.

Under the previous policy, a 6F/16C/6F, CNN256 graph with seven local refiners
had a convolution radius of 79 source patch tokens, rounded to halo 80. On a synthetic
832x1472px native canvas (52x92 tokens), the minimum possible largest input
is the entire 4784-token canvas. Auto with a 4096 ceiling cannot execute;
raising it to 4784 chooses the unsplit forward and leaves partition-only
summaries unused. A manual split executes saved global summaries but its
expanded inputs still cover the full canvas, so it offers no input-memory
reduction. No setting is automatically relaxed to hide this constraint.
This is a historical halo-80 example, not current native-codec admission:
convolution radius is now diagnostic, while configured/codec halo determines inputs.

Image requests select scoped fields using the loaded model's served
`image_parameter_architectures` policy, including queued and loop requests.
After existing API validation and ignored-feature warnings, the backend
removes foreign fields before logging, prediction and metadata persistence;
Form defaults no longer contaminate an Anima record with Qwen/MOSS/Ming or
SenseNova-only options. Shared controls remain intact. CPU regression evidence
includes native hybrid/global summaries in FP32 and BF16; this establishes
execution and admission, not production-weight quality or GPU memory savings.

Installed LoRA branches remain on the same native model during every region
forward. Reference Guide updates the assembled canvas; Style Transfer shares
a bounded whole-reference bank. Learned ControlNet, NAG/negative-token
wrappers and prediction caches are refused with partition mode enabled,
including auto mode below its threshold.

Image previews and the full-size viewer offer a shared **Partition lines**
toggle. Lines describe actual core boundaries, not the halo or the
settings editor's estimated plan. Live Anima callbacks send the executed
`anima_partition_actual` geometry independently of preview/CFG-metric cadence;
null clears full-canvas fallback, and queue ownership prevents reuse across
loop items. Completed results and gallery images use stored image parameters.
Malformed or missing execution metadata produces no lines. The overlay follows
the contained image through resizing/letterboxing and is never baked into saved
images or downloads. The preference is local to the browser.

Verification uses synthetic CPU Anima/LoRA forwards, callback transport,
frontend geometry/state tests and an isolated frontend build. A temporary
synthetic browser fixture exercised the actual preview/viewer components,
letterboxing, shared toggling and full-canvas clearing; it is not shipped.
These checks do not establish real-weight generation quality or peak VRAM.

2026-11-01 acceptance: 23 focused CPU tests, 140 frontend contract tests,
9 Python files compiled and 7 modules imported with CUDA uninitialized.
Frontend type-check (zero diagnostics) and isolated production build passed;
normal Next image/hook lint warnings remain visible.

## Scope

Implement complete-coverage image partition training, a trainable full-canvas
global adapter, and composition with residual U-Net and target-native VAE swap.
After verification, create run #174 from the current #173 settings, replacing
the base with `<PRIVATE_PATH>` and the topology with
Anima's inspected 28-block preset. Do not start the new run automatically.

The requested global adapter settings match runs #167 and #173: rank 64,
16 summary tokens, and partition activation above 4096 image patch tokens.
Dataset, optimizer, sample, exposure and dropout settings inherit #173 at creation.

## Initial state and constraints (historical)

- The native model patchifies BCHW latents through a singleton frame axis.
  Image patch size is 2; the standard codec is 16 channels at spatial scale 8.
- Image self-attention uses 3D RoPE. Text conditioning enters separate
  cross-attention through the LLM adapter. Tiles retain complete text context.
- `AnimaArchHandler` does not yet declare partition support. Runner preflight
  rejects partition settings; rewiring validation also rejects their composition.
- U-Net execution and paired-spatial VAE swap already exist. With Qwen 2.1's
  scale 16 and two nested 2x regions, full canvases require 128px alignment.
- Run #173 is active. CPU/synthetic verification must not disturb its GPU work.

## Execution contract

1. Sample timestep, conditioning-dropout decision and full-canvas noise once per
   logical exposure. Partitioning never resamples any of these per tile.
2. Generate 2/4-region plans using the shared partition subsystem. Supervised
   cores cover the full patch grid exactly once. Halo inputs may overlap.
3. Expand halo inputs to cumulative per-axis U-Net alignment. Keep cores unchanged;
   reject a full canvas that violates the topology instead of dropping pixels.
4. Keep each tile's full-canvas RoPE coordinates. At a nested downsample use coarse
   integer coordinates, with the tile origin divided by the cumulative factor.
   The native position buffer is a cache, not a learned-table canvas limit.
   Larger canvases use the same analytic RoPE at extended integer coordinates,
   without resizing saved buffers. Full-canvas bounds remain enforced by the
   partition adapter; an extended tile must still equal its full-canvas slice.
5. Compute the global summary from the same full noisy canvas. Map through the
   VAE bridge with the noise estimate from that current canvas before native-channel
   processing; the revised output residual also uses current-state estimation
   ([noise contract](../decisions/VAE_SWAP_NOISE_LEAK.md)).
   A zero-initialized output projection adds a patch-embedding residual without
   altering the initial native prediction. Apply it only on the partition path
   (`partition_box` present); full-frame training and generation bypass it.
6. Recompute the small global-adapter graph per tile. Backpropagate sequentially,
   weighting each core loss by its area / full canvas area. Preserve batch means,
   gradient accumulation, GradScaler and the shared conditioning graph lifetime.
7. Stitch detached core predictions only when debug output requires a full canvas.
   Normal training must not retain full tile activation graphs or predictions.

Global-summary attention uses the shared
`core.models.components.global_summary_attention` implementation with autocast
disabled for QK, softmax, PV and the intermediate summaries. Linear projections
retain their configured dtype; the local context returns to that dtype before
the output projection. Anima, Qwen 2.1 and Ming use this same precision policy.
It preserves adapter weights, metadata, optimizer parameter identities and
zero-start behavior, so existing checkpoints resume without conversion.
See [the attention precision audit](../audits/ANIMA_OWNER176_ATTENTION_PRECISION_2026-10.md)
for the BF16 cancellation measurements that motivated the change.

Saved Anima artifacts declare `sushi.anima.partition_global_application=partition_only`.
Earlier artifacts without this marker remain loadable and use the same new
partition-only execution policy. This intentionally changes their full-frame
predictions: an already-trained always-on adapter is now bypassed. Its weights
and optimizer moments remain available for partitioned batches. Non-partitioned
backward leaves adapter gradients unset, preventing momentum/weight-decay updates
when no accumulated partition gradient exists. Switching an existing run requires
owner authorization to accept adaptation; #176 was explicitly authorized.

The 2026-10-12 change passed 63 CPU regressions, including unchanged full-frame
outputs with a nonzero installed adapter in train/eval, no adapter invocation or
momentum/weight-decay update without a partition gradient, legacy artifact load,
partitioned U-Net/swapped-codec backward and checkpoint optimizer restoration.
New artifacts carry the application marker; old adapter tensor names are retained.
Frontend helper text now states that summaries apply only when a batch is split;
types/defaults/config restoration are unchanged. Owner frontend build/type-check
was not run.

#176 was saved/stopped at step 129414 and resumed through a backend API restart.
Only `timestep_sampling.distribution` changed, from `logit_normal` to `uniform`;
the existing interval is [0,1], morph is disabled and adaptive mode is off. A
regression verifies that resume keeps the newly configured uniform law rather
than the checkpoint's old law when morph is disabled. Model/optimizer state,
dataset, seed/order, LR, exposure/dropout, partition threshold and crop settings
were preserved. No quality acceptance is inferred from this policy change.
The live timestep-distribution endpoint reports effective `uniform`, bounds
[0,1], optimizer update 129414 and no active morph after the restart.
Deployment record（非公開証跡）.

Reconstruction metrics always report latent-space predicted-x0 MSE, including
when `reconstruction_loss_weight=0`; only a positive weight adds its gradient
to the objective. Full-frame metrics average the batch; partition metrics also
weight supervised cores by area. Debug `recon_loss` describes the first image,
while `recon_loss_batch_mean` matches the training metric. This is independent
of VAE preview decoding. Historical zero metrics are not backfilled.

### Swapped-codec fine-detail diagnostic (2026-10-12)

Run #176 was cooperatively saved/stopped at step 122404. This is **native Anima,
not residual/hybrid U-Net**, with Qwen 2.1 64-channel/16x VAE, paired-spatial
bridges and global summaries. Current DiT LR was `5e-6`. Diagnostics did not
change training settings or weights. Numeric evidence is in
`<PRIVATE_EVIDENCE>/anima_owner176_detail_2026-10.json`; images remain private in
`local/verification/owner176_detail_diagnostic/`.

- `components.wiring.ANIMA_LATENT_IO` preserves the channel-major input order and
  position-major output order used by native patchify/unpatchify. A token
  spans 2x2 external latents (32x32 pixels), but independently predicts
  4x64 values. The saved output head is 256x2048, numerical rank 256 at
  relative tolerance 1e-5; added-channel rows have nonzero norm 1.101.
  Learned input/output bridge matrices have rank 64 at DC and checkerboard
  spatial frequencies. These probes exclude a forced channel/phase collapse;
  they do not prove uniform conditioning or easy optimization at every frequency.
- The actual decoder contains spatial upsampling/residual convolutions and a
  final 3x3 convolution; it does not assign a constant RGB block per latent.
  Synthetic 1/2/4/8px lines and one revalidated rating:general illustration
  reconstruct sharply through the checkpoint-declared Qwen codec. Posterior
  sampling adds normalized-latent RMS 3.29e-5 on that illustration; it does not
  produce the reported jaggies in the training targets.
- Fixed-seed 1472x896 Euler samples retain jaggies at CFG 1/3/7, 40/80 steps,
  and CFG 3 with 160 steps and an FP32 integration state. The latter preserves
  the original BF16 initial noise, BF16 DiT inputs and timestep precision.
  BF16 full/tiled decode of the **same** latent retains the same defects
  (pixel MSE 11.24 on 0..255 RGB); FP32 tiled decode also retains them.
  These are bounded comparisons, not an exhaustive sampler/attention audit.
- Known-target denoising through the same trained DiT/bridges preserves fine
  lines at sigma .02. At sigma .1/.5/.9, latent x0 MSE is
  .00904/.08260/.27908, with progressively poorer detail. This supports an
  upstream denoiser/latent-distribution problem during noise-to-image generation,
  rather than inability of the codec/head to express sub-16px detail.
  At sigma .02 the input still contains 98% of the clean latent; this test
  demonstrates compatibility, not learning to invent or repair fine lines.

The configured logit-normal mean 1/std 1.5 devotes only 1.65% probability to
sigma < .1, and 5.58% to sigma < .2. Stratification preserves this distribution;
it does not give low-noise intervals equal exposure. Increasing low-noise
coverage and assessing decoder-sensitive detail loss are candidates for a
controlled continuation, not verified fixes. Do not infer a single root cause
from one target/prompt or simply increase reconstruction-loss mixing: for this
flow, x0 MSE = sigma squared times velocity MSE, so that mix further discounts
low-noise velocity errors. Direct composition of learned input/output bridges
also need not be identity; its poor synthetic roundtrip is not evidence of an
unavoidable bottleneck because the trained backbone sits between them.

### Known-target denoising loops (2026-10-12 follow-up)

The step-122519 checkpoint was tested using **production `sample_img2img`**,
not a single-step reconstruction. One revalidated general target (512x768),
its tag conditioning and the same seed-73 BF16 noise were held fixed. Exact
start sigmas .02/.05/.1/.2/.35/.5/.7/.9/1 were prepended to suffixes of one
resolution-shifted 200-step Euler grid. The low-noise grid was also refined
to maximum spacing .0025 at sigma <= .2; every arm ended at exactly zero.
CFG 1 and 7 were tested. Noise correction and codec normalization use the
same production paths as training samples. UI denoising strength selects an
index in a shifted schedule and is not numerically identical to start sigma.

The visual onset is gradual: .02 stays close to the codec reference, .05-.1
starts disturbing fine lines, .2 has clear angular/polygonal contours, and
.35-.5 and above lose considerably more detail. CFG 1 already exhibits this;
CFG 7 can amplify it. Changes in pose or reference pixel MSE at high noise
are not by themselves failures: the contour artifacts were inspected separately.

Fine integration with BF16 state adds numerical drift. A control retaining
the identical BF16 initial state/noise and BF16 model boundary but integrating
in FP32 reduced final latent MSE at start .1/.2/.5/.9 from
.01858/.04747/.13724/.42210 to .01443/.03395/.12091/.39863. It does **not**
remove the visible artifacts. In the FP32 start-.5 trajectory, predicted x0
MSE rises from .08482 initially to .11160 near sigma .1 and .12091 at clean.
Distortion is already present at intermediate noise and is not repaired by
the tail; this is not evidence that only the extreme low-noise band is deficient.
Increasing low-noise coverage remains an untested remedy, not a diagnosed
single cause. All settings/weights were preserved and the owner run resumed.

Numeric checkpoints and precision controls:
`<PRIVATE_EVIDENCE>/anima_owner176_loop_2026-10.json`.
Private full traces, final/snapshot images and plots:
`local/verification/owner176_loop_{diagnostic,refined,fp32}/`.

## Wiring and persistence

Anima crop decode auxiliary loss now supports partition training. One region
is sampled in proportion to its supervised core area and evaluated last.
Its auxiliary loss is added once, without a second area factor; ordinary
velocity/reconstruction terms still sum with their existing core weights.
The output crop is sampled inside that core, while predicted/target decode
uses the region's real halo. The halo expands to cover the configured decoder
margin in external VAE latent cells and retains topology alignment. These
geometric contracts also apply to target-native VAE swaps and hybrid U-Net.

Region backward restores the VAE's original device/dtype after consuming its
decode graph, including on errors. Weight zero skips the new region RNG and
halo expansion. SNR-ineligible batches skip loss-bank initialization and VAE
placement. Torch RNG checkpoint restoration reproduces region/crop selection;
there is no new persistent state. The existing UI fields, `/params` restoration
and request pass-through cover all six crop options; OpenAPI now documents them.
Ming's current native region path does not consume this shared crop-decode loss;
this change does not advertise Ming support or enable the loss on owner runs.

Verification includes real small-model U-Net/global/VAE-swap backward and a
GPU step using owner #176's step-123218 Anima/Qwen21 artifact, frozen VAE and
synthetic [1,64,32,32] latents, four regions, 28 checkpointed blocks, 8-cell
output crop and 4-cell margin. At sigma .2, MSE auxiliary raw loss was .03554;
weight .1 added .00355 to total loss and changed the output-head gradient by
L2 .40083. Peak allocated VRAM was 7.73 GiB without auxiliary / 11.22 GiB with
auxiliary, **without optimizer state**. The VAE returned to CPU. These are
function/gradient checks, not evidence that contour quality improves in training.

- Install the adapter before optimizer construction; include its parameters in
  Full FT and preserve the existing trainable-component learning-rate ownership.
- Export versioned adapter dimensions and weights with native model config,
  U-Net topology, VAE declaration and bridge weights. Restore before optimizer
  state loading and refuse incompatible dimensions or missing declared tensors.
- Both full-frame and partitioned generation consume a checkpoint-declared global
  adapter. Sample generation uses the active VAE/U-Net canvas alignment.
- Declare handler depth and partition support only after runtime integration.
  Update API/OpenAPI capability documentation and frontend static capability
  review together; do not broadly remove unrelated feature refusal gates.

## Verification and milestones

1. Global-coordinate RoPE foundation: compare tile embeddings with a slice of the
   full grid, including nonzero origins and nested downsample factors.
2. Native small-model forward/backward: core coverage, full-frame fallback,
   deterministic plans, halo, fixed/tokens-threshold modes, gradient accumulation,
   per-item conditioning dropout and independent sample exposures.
3. Combined small-model tests: global adapter + U-Net + Qwen-shaped target-native
   VAE bridge, finite nonzero backbone/adapter gradients and stitched debug output.
4. Artifact integration: save/load prediction equality, named optimizer restoration,
   resumed batch-plan continuation, full-frame and partitioned sampling.
5. Real-model smoke when GPU is available: general-rated images only for agent
   image verification; no hidden dataset mutation or competing GPU process.
6. Create #174 through the public API and compare persisted settings with #173;
   list only intended architecture-specific changes. Owner runs frontend builds.

After backend fixes, restart through `/api/v1/system/restart-backend` and verify
recovery before handing control back. Check the active process first; preserve
the owner's running training process and never start servers directly.

## Implementation status

Native global-coordinate RoPE, nested U-Net coordinates and portable global
adapter weights are implemented. The partition planner preserves exact core
coverage while expanding inputs to cumulative U-Net alignment. Sequential
velocity/reconstruction backward is implemented as an internal primitive; CPU
tests compare its losses and gradients with a full-canvas pointwise reference,
including a shared conditioning graph and accumulation scaling. Checkpoint
prefix scopes preserve activation-offload modes and restore them on exceptions.

Trainer dispatch now performs one logical noise draw and sequential region
backward with gradient accumulation scaling and shared deferred-metric flushing.
Debug output stitches detached supervised cores; convergence diagnostics receive
the recovered full first sample. Synthetic real-Anima tests include its LLM
adapter, nested U-Net, global adapter and 64-channel/16x target-native VAE bridge.

Partition execution currently refuses REPA, TREAD, BlockSkip, stochastic block
dropout and crop-decode auxiliary loss rather than silently dropping them. Run
#173 has these options disabled. The handler, config converter, runner preflight,
rewiring gate, frontend controls and OpenAPI now expose the implementation.
Combined full-parameter artifacts preserve every model tensor exactly. Restored
full-frame and region predictions agree within FP32 rounding tolerance (1e-6),
and named optimizer moments restore even with reversed parameter traversal.
Trainable Anima global summaries currently require Full FT; LoRA cannot declare
new summary weights because its artifact writer does not yet export them.
CPU tests do not establish real-model convergence or performance.

Run #174 was created through the public API as
`Anima_Full_UNet_2stage_deep4_Qwen21VAE_Global`, pending and not started. A fresh
#173 settings read supplied 20 epochs and dataset #38. Saved-parameter comparison
found only base model, native U-Net spec, run identity/name, cleared resume path
and disabled Ming quantized-base dequantization changed. The Qwen 2.1 codec,
global rank 64 / 16 tokens and checkpointed prefix counts of 24 were preserved.
The actual generated YAML passes native Anima checkpoint/partition preflight
without CUDA initialization. Real-weight synthetic GPU checks are recorded below;
dataset calibration and generation-quality acceptance remain separate. The owner
subsequently stopped #173 at step 19854 after backend
restart lost its child-process tracking. The restart endpoint now refuses live
and starting registered training children with HTTP 409, preventing that loss
through the API. Run #173 must not be resumed implicitly.

## DRAM investigation

A read-only snapshot on 2026-10-08 measured 57.31 GiB working set in the active
#173 training process, versus 4.50 GiB in the backend process. This is process
resident memory, not a tensor ownership census or proof of a leak. The current
run uses asynchronous activation offload with a 2048 MiB pinned arena budget.
That arena alone does not explain the training process's footprint.

Prioritize an ownership census at encoding, backward, optimizer-step and save
boundaries: CPU weights and mirrors, optimizer state, activation arena, text and
latent swap buffers, and checkpoint staging. Account unique storage rather than
tensor references. Inspect high-water buffers and in-flight transfers before
reducing prefetch depth; a smaller buffer may increase encoder swap frequency.
Successful shared VAE calibration deletes its retained source-VAE owner; the
failure path retains it for retry, so it must be distinguished from a leak.
Anima's frozen FP8 option copies its base during quantization, but full DiT FT
does not take that path. Avoid adding a second inference model or full-canvas
prediction graph while the owner's run is active.

## Real-weight GPU checks and topology performance

On 2026-10-08, the official Anima BF16 weights passed synthetic Full FT GPU
forward/backward and AdamW8bit steps with nested U-Net, a 64-channel/16x bridge
and global summaries. Two-region and four-region sequential backward produced
finite gradients. The initially zero output projection received gradients on
the first update; all global-summary parameters received nonzero gradients on
the next update. No dataset images were read and #174 remains pending.

The separate ablation below isolates full-frame DiT execution on RTX 6000 Ada:
batch 1, BF16, AdamW8bit, checkpoint prefix 24, identical global-summary settings,
one warmup and three measured iterations per resolution/condition. Times are
medians. Forward includes the FP32 MSE loss; backward includes checkpoint
recomputation. Iteration includes optimizer and synchronization. VRAM is peak
PyTorch allocated memory after optimizer-state warmup, not Task Manager usage.

| Square input | Topology | Image tokens | Forward ms | Backward ms | Iteration ms | Peak VRAM GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | Native | 1024 | 87.0 | 191.8 | 349.1 | 11.881 |
| 512 | U-Net | 1024 | 93.8 | 181.8 | 350.3 | 11.885 |
| 512 | Qwen 2.1 VAE grid | 256 | 88.4 | 174.6 | 338.0 | 11.901 |
| 512 | Both | 256 | 93.1 | 180.0 | 344.0 | 11.889 |
| 1024 | Native | 4096 | 249.9 | 949.9 | 1279.5 | 12.243 |
| 1024 | U-Net | 4096 | 120.3 | 357.1 | 557.1 | 12.293 |
| 1024 | Qwen 2.1 VAE grid | 1024 | 90.5 | 179.1 | 342.6 | 11.901 |
| 1024 | Both | 1024 | 93.0 | 174.8 | 345.4 | 11.896 |

At 1024, iteration speedups are 2.30x for U-Net, 3.73x for the swapped grid,
and 3.70x for both. U-Net uses the two-stage, deepest-four-block default.
Its region-weighted image-token count is 43.75% of native (8 full-resolution,
16 half-resolution and 4 quarter-resolution blocks); attention's quadratic
term is 32.2%, before text, shared projections and other operations. The swapped
grid has one quarter as many image tokens: 16ch/8x becomes 64ch/16x, retaining
the same latent element count per pixel. Both give 10.94% of native region-weighted
image tokens and 2.01% of its image-only quadratic term. These are operation
proxies, not whole-model FLOP counts or measured throughput predictions.

U-Net retains all weights and adds skip/down/up work, so parameter count is
unchanged and VRAM reduction is not guaranteed. These tests measured almost
constant VRAM because weights, gradients and optimizer dominate with
checkpointing enabled. At small grids, fixed overhead and approximately 70–75 ms
optimizer steps dominate; combining U-Net with swap did not improve iteration
time over swap alone at either tested size. Larger grids require separate
measurement; do not extrapolate the quadratic proxy to wall-clock speed.

Native plus global summaries has 2,091,213,696 parameters. The synthetic swapped
configuration has 2,092,110,848 (+897,152, about 0.043%), including its changed
input/output projections, spatial bridge and global-summary input dimensions.
Process RSS was approximately 2.4–2.6 GiB in these isolated probes; it does not
represent the full dataset worker/swap-buffer footprint observed in #173.

The probes use synthetic latent/text inputs (five source and three target text
tokens), center-identity spatial coefficients, and no real VAE calibration.
They exclude VAE encode/decode, caption encoding, disk I/O, spatial partitioning
in the ablation and the calibrated Gaussian noise complement. Therefore these
are DiT grid/bridge measurements, not complete #174 training throughput or a
generation-quality test. Full-run captions and calibrated bridge/noise handling
can change the timings. The partition functional probe's cold first optimizer
step must not be used to compare two versus four regions.

Reproducible tools: `backend/tools/verify_anima_partition_gpu.py` and
`backend/tools/benchmark_anima_topology_gpu.py`; both require explicit model,
saved-parameter JSON and output paths. Raw local measurements are retained in
`local/verification/anima174_gpu_partition_smoke.json` and
`local/verification/anima174_topology_benchmark.json`. The processes exited and
GPU memory returned to approximately 1.8 GiB baseline; no training was started.

### Batch-size ablation

The same four conditions were measured at 1024x1024 with actual batches 1, 2
and 4 on 2026-10-08. Batch 1 was remeasured in the same session. All earlier
exclusions apply; checkpoint prefix remains 24, CPU/async activation offload is
disabled, and each condition has one warmup plus three measured samples.
Rows show medians; per-image time is iteration divided by actual batch size.

| Topology | Batch | Forward ms | Backward ms | Iteration ms | ms/image | Peak VRAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 1 | 247.4 | 945.4 | 1267.9 | 1267.9 | 12.231 |
| Native | 2 | 533.6 | 1996.3 | 2607.0 | 1303.5 | 14.502 |
| Native | 4 | 1206.6 | 4355.2 | 5637.5 | 1409.4 | 20.968 |
| U-Net | 1 | 109.0 | 365.9 | 553.3 | 553.3 | 12.275 |
| U-Net | 2 | 218.4 | 761.5 | 1057.8 | 528.9 | 14.055 |
| U-Net | 4 | 486.7 | 1654.3 | 2220.5 | 555.1 | 20.068 |
| Swap | 1 | 82.0 | 172.6 | 334.6 | 334.6 | 11.889 |
| Swap | 2 | 102.6 | 360.4 | 541.1 | 270.6 | 11.868 |
| Swap | 4 | 232.5 | 800.7 | 1114.2 | 278.6 | 12.261 |
| Both | 1 | 83.3 | 158.8 | 310.8 | 310.8 | 11.895 |
| Both | 2 | 87.3 | 173.3 | 338.7 | 169.3 | 11.907 |
| Both | 4 | 97.1 | 311.4 | 491.5 | 122.9 | 12.306 |

Combined versus swap alone is 1.08x at batch 1, 1.60x at batch 2 and 2.27x at
batch 4. The small batch-1 difference varies across sessions; earlier results
showed no combined advantage there. At batch 4, combining is 2.53x faster per
image than its own batch-1 baseline, with approximately 0.41 GiB extra allocated
memory. Native and U-Net alone do not show comparable batching gains.

This supports the hypothesis that small low-resolution block operations gain
utilization from batching while optimizer costs are amortized. It does not
identify individual kernel bottlenecks without a profiler. Non-monotonic small
VRAM differences can reflect allocator lifetimes and kernel workspace choices;
they are not evidence that doubling the batch reduces tensor storage. No OOM
or nonfinite loss occurred. Throughput is not a convergence-equivalence claim:
larger batches change gradient averaging and optimizer update frequency.

Raw results: `local/verification/anima174_batch_benchmark.json`. Reproduce using
the benchmark tool with `--samples 3 --batches 1 2 4 --resolutions 1024` plus the
explicit model, params and output arguments. The tool now requires batch sizes
and resolutions explicitly. #174 stays pending; GPU memory returned to 1.8 GiB.

### Frozen encoder reuse (2026-10-08)

Concept sample multipliers expose an item repeatedly inside nearby batch
windows. Previously the shared swap producer encoded every occurrence and
discarded its result at the next refill. The latent consumer remains keyed by
image path, so 603 encoding calls could leave only 187 entries. Ming's native
producer similarly discarded results after consuming each batch position.

The implementation plan and completed sequence are:

1. Introduce one trainer-owned CPU LRU with a tensor-payload budget and entry
   limit, without adding a disk cache or changing REST/config parameters.
2. Reuse frozen, eval-mode VAE posterior parameters for identical processed
   pixels; keep the native sampling and normalization operations outside the
   cache. VAE swaps wrap the raw codec inside the normalized facade.
3. Reuse frozen TE outputs by resolved caption, lyrics, null-condition flag,
   producer identity, precision and run configuration. Preserve occurrence
   caption processing; shuffled/dropped captions are different keys.
4. Deduplicate Anima's true CPU-prefetch TE batch misses, and wire Ming's
   native swap and CPU-prefetch conditioning producers by actual processed
   token/vision inputs and dimensions. Single/batched TE payload formats use
   separate namespaces.
5. Check RNG, invalidation, cancellation, ownership, capacity and existing
   concept-plan/resume paths with synthetic inputs. Restore original module
   modes after Anima, SD/SDXL and Lens sample generation, including mixed
   trainable/frozen children.

`backend/core/training/encoder_reuse.py` owns the policy. Internal defaults live
in `backend/api/param_defaults.py`: at most 512 MiB of stored tensor payload and
4096 entries per trainer. Metadata, transient copies and existing swap/prefetch
buffers are additional memory. Oversized entries are not retained; eviction
only affects performance. Logs expose cumulative hits, misses, evictions and
retained tensor bytes at swap refills.

VAE reuse currently recognizes the standard diffusers diagonal Gaussian
posterior only; other return types bypass it. Exact pixels include the actual
crop, flip and channel preprocessing. A batch-shaped VAE result is cached as a
whole, so different regroupings of its images miss. TE reuse in the common path
is enabled for the reviewed Anima, SD1.5, SDXL, Qwen-Image 2.1, Z-Image, FLUX.2,
Lens and Krea2 producers; other architectures bypass pending contract review.
Trainable encoders, training-mode encoders, reference-conditioned common TE
calls and producer changes bypass or invalidate reuse. Ming separately keys
its actual prepared multimodal inputs. Normal parameter updates/replacements,
configuration and small normalization buffers participate in identity;
large buffer moves conservatively cause a miss.

Caches are process-local and absent from checkpoints. Restart/resume rebuilds
them without modifying the saved occurrence plan or adding RNG draws. Each
posterior sample still executes at the original call site; the existing
per-image-path latent-buffer consumer semantics are unchanged. Caption/null
draws and training timesteps remain occurrence-specific. Anima true-batch TE
deduplication can change padding/batch dimensions and floating-point rounding;
it does not promise bitwise equality across different producer batch shapes.

The synthetic 603-exposure/187-input regression executes 187 VAE forwards with
416 hits. Posterior samples and generator state match uncached calls exactly
for both raw and normalized toy codecs. This is an operation-count check,
not a measured #174 wall-time speedup. Input loading, preprocessing, input
hashing and component residency transfers still execute; all-hit windows do
not yet skip GPU residency transitions. No owner images or sidecars are read
for these tests, and no training run is started by the verification.

### Decoded training debug previews

Anima now consumes the existing `qwen_debug_latent_view` setting in both native
and partitioned training. `pixel` queues target/noisy/predicted-x0 tensors on
CPU and decodes them after backward through the installed native or swapped
VAE. The shared exclusive debug-decode residency guard evicts training
components and optimizer state during decode, then restores them. The monitor
already prefers the matching `decode_t*_*.webp` sidecars; no REST payload change
is needed. TrainingConfig exposes the comparison setting for Anima too.

Previously Anima saved only `.pt` latents regardless of this setting. Those
historical steps retain their latent-channel previews; this fix applies to new
debug dumps. CPU synthetic tests cover deferred decode, three sidecar names,
latent-only mode and both ordinary and partitioned dump construction.

### Swap-refill batch identity repair

The shared caption and latent refill collectors previously rebound the outer
training loop's `batch` to the last batch in the refill window. At #174's first
256-batch boundary this selected the wrong samples and disagreed with the
previously captured concept-exposure items. Different batch sizes triggered
`Exposure timesteps must match the completed sample batch`; equal sizes could
silently associate the wrong samples with the current batch cursor.

All four shared prefill/refill collectors now use a separate `buffer_batch`
local. Synthetic regressions execute the production collectors with unequal
and equal batch sizes and verify active item identity, buffer coverage, exposure
counts and restoration. The strict exposure validation remains unchanged.

The #174 emergency checkpoint at step 256 held the prior 256 optimizer updates,
but its saved cursor skipped to batch 257 and included unapplied gradients from
the erroneous refill-selected batch. A verified copy of the original state is
retained as `*_step_000256_state_before_refill_batch_fix.json`; the active state
now resumes at batch 256 and ignores those pending gradients. Model, optimizer
and gradient files are retained unchanged. The failed attempt consumed RNG;
this repair re-exposes the correct batch without claiming a bitwise replay of
an uninterrupted run. It does not start training automatically.

### Bounded Qwen 2.1 VAE work and debug failure recovery

The step-300 debug dump held one 2304×1664 image (64×104×144 latent).
Exclusive residency reported only 1.30 GiB allocated before decode, but the
untiled FP32 decoder reached 43.09 GiB allocated and failed in normalization.
Unwound decoder frames and feature caches then retained tensors during model
restoration. A single image can therefore exhaust VRAM without another model
remaining resident.

Shared image encoding now scopes Qwen 2.1 tiling to 512-pixel tiles with
384-pixel strides in patched encoder coordinates (roughly 1024 source pixels).
Shared debug residency scopes its decoder to 256-pixel tiles with 192-pixel
strides. Both restore the prior codec policy and clear feature caches; encoder
reuse keys include all four tile dimensions. This does not enable tiling for
other codecs or the separate native Ming encoder path. Tiling can change latent
values and edge behavior; numerical or visual equivalence is not promised.

Debug residency clears unwound traceback locals and codec caches before
restoring training components. Anima publishes its three decoded sidecars only
after every decode and residency restoration succeeds. Decode failure removes
partial sidecars, logs the failure and leaves the `.pt` dump available for the
monitor's latent preview fallback. A genuine residency restoration failure
still stops training rather than continuing with incomplete model state.

Synthetic GPU probes used official Qwen 2.1 VAE weights in FP32, without owner
images. At 2304×1664, tiled decode peaked at 2.16 GiB allocated; at 1024×4096,
2.18 GiB. Tiled encode peaked at 2.38 GiB for both 1664×2304 and 1024×4096.
These are VAE-only memory measurements, not end-to-end training speed or
quality acceptance. Reports live in ignored `local/verification/` files.
The combined CPU regression suite passed 29 tests, including decode-OOM
fallback, partial-file cleanup, traceback tensor release, policy restoration,
encoder reuse and swap-refill batch identity. Changed modules also passed
compilation and CUDA-stubbed real imports.
