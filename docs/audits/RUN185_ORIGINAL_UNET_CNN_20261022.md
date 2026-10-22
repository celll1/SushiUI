# Original-codec Anima run185

## Initialization retry status

The first complete160-update fit at1e-5 failed its generation screen. Held-out
portrait/coast low-pass RMSE was.42069/.35963, SSIM.26624/.35537. Images were
actually viewed: subjects/scenes were recognizable, but colors were washed out
and the full-body figure lost its head outside the canvas. This condition is
rejected; no initializer was published and no production run was created.
The rejection report and generated outputs are preserved separately.

The next private attempt uses320 updates at3e-6, shuffled36 fitting states and
12 reserved states from the SAME fitting prompts. Selection every40 updates
uses those reserved native-velocity errors, never the two public holdout prompts.
The selected trained weights are restored before final prediction/generation
evaluation. No update0 state is selected. Save selected weights before the
generation screen so rejection cannot erase useful diagnostic evidence.
The generation threshold and visual criterion remain unchanged.

A separate short discarded BS4/1536 Flash/token-grid24 smoke is also required
before starting production. It records finite gradients, unique adapter ownership
at2e-7 and peak memory, and inspects partition geometry. The compact/hybrid
preview reports a79-token convolution halo, which may make high-resolution
partition inputs overlap the full canvas. The copied4096 threshold is retained;
no performance improvement is claimed before actual measurement. This resident
smoke does not install production activation offload, so its failures need that
limitation considered. The older160-update plan below describes the first
attempt; the320-update procedure above supersedes its budget and selection.

Owner instruction2026-10-22: abandon VAE swap, copy run184's settings into185,
and start fresh from Original Anima with the new U-Net/compact-CNN conversion.
Adapter learning is explicitly enabled. Run184 itself remains stopped153785.
Initialization, native reload and both discarded GPU canaries are accepted.
Run185 was created and its single start request accepted at08:51JST. It is
confirmed training at512 new updates as of09:41JST; startup acceptance is complete.

The first private initialization stopped BEFORE calibration because its assertion
assumed the current default preset still meant6F16C6F. The retry builds that
interval explicitly, preserves/reuses the hash-matched original generations and
offline inputs, and writes a separate log. No model calibration, production
mutation or run creation occurred in the failed attempt. The retry is the sole
GPU owner; it must exit before publishing or starting the new run.

## Intended configuration

Original Anima base SHA256
`bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e`,
native16ch/stride8 VAE, flow velocity head, D2048 and28 inherited DiT blocks.
At1024px, native diffusion state is `[B,16,1,128,128]`. Patch2 gives4096 fine
tokens. Blocks6–21 (zero-based) run at1024 tokens, alongside an independently
evolving4096-token CNN state of width256. The first/last six DiT blocks retain
4096 tokens. SDXL-like boundary/local modules, compatible compressed skips and
adaptive detail skips use the existing shared implementation. No token lift,
VAE swap bridge/R, latent refiner, teacher replay or runtime reference input.

The run copies all four dataset selections,20 epochs,BS4,LR7.5e-7,clip factor8,
200-step warmup,FP32 weights/BF16 compute/FP32 VAE,Flash attention,token-grid24
checkpoint placement,partition threshold4096,activation dispatch and async2GiB
offload settings. Dataset rescan remains off. Samples retain the source run's
prompts,seed,dimensions,40 steps,CFG3.5 and WebP format. No run184 weight,
optimizer,training progress or batch-plan state is inherited.

Both `train_adapter=true` and `train_llm_adapter=true` are retained, with
`adapter_lr=2e-7`. These control the SAME Anima LLM adapter: an explicit common
`train_adapter` value takes precedence, otherwise the architecture-specific
flag supplies the policy. They do not create duplicate optimizer ownership.
The Qwen3 text encoder and VAE stay frozen in ordinary Anima full training.
Offline output calibration freezes the LLM adapter; production learning enables
it afterward, as the owner requested.

## Initialization and acceptance plan

Use the common coarse-only output calibration transaction, native velocity
coordinates and explicit FP32 casting after checkpoint loading. Three synthetic
prompt trajectories (portrait,village,full-body) supply48 conditional/unconditional
states, including late steps; two disjoint prompts supply32 held-out states.
Fit image parameters only for160 updates at1e-5. TE/LLM adapter/VAE remain frozen.
Record the before/after generations and held-out prediction error; a loose
predeclared low-pass screen (RMSE<=.25,SSIM>=.40) precedes actual visual review.
This is approximate pretrained-knowledge initialization, not pixel equality.
No failed screen or collapsed image may be silently promoted.

Require normal native reload with generation MSE0 and a two-update discarded
canary with actual adapter/CNN optimizer inclusion and finite positive gradients.
Save the step0 initializer BEFORE canary updates; no probe optimizer/state is
published. Keep Original Anima as the configured base/companion path and seed
only the new run's empty output directory with the accepted step0 checkpoint.
`resume_from_checkpoint=latest` then loads calibrated initialization without
importing old training progress, and later resumes select newer run185 saves.
Inherit the saved native topology; disable structural migration and VAE swap.

New run creation/start are owner-authorized. Before creation verify185 is free,
all source184 parameters/sample settings are unchanged and no GPU training or
generation is active. Compare the complete request echo and sample configuration
before start. Completion requires a NEW finite loss at top-level step>0 plus
the intended native codec/head/topology and adapter optimizer-group evidence.
An accepted start request or a stale initialization status is not completion.

Private scripts,source snapshots,initializer,latents and matrices live in the
registered ignored audit root. Only text enters Git; the unrelated frontend
package hash is untouched. Preserve the initializer for startup/recovery and
account for the production step0 copy separately, without deleting run184 data.

## Accepted initialization and GPU checks

The320-update3e-6 cohort selected update320 using ONLY the12 reserved states
from fitting prompts. All five original/fitted1024px images and the full matrix
were actually viewed. Portrait eyes/hair/clothes/blossoms remain coherent;
the full-body figure retains its head/boots and park; held-out library/book/
glasses and lighthouse/cliff/ocean/town remain recognizable. Pose, face, fabric
detail and the held-out coastline framing change. This passes the owner's
approximate pretrained-knowledge criterion, not fine or pixel identity.
No acceptance threshold was relaxed after observing the rejected160 cohort.

| Prompt | Role | Fitted low-pass RMSE | Fitted low-pass SSIM |
|---|---|---:|---:|
| Portrait |Fit|.08426|.87054|
| Village |Fit|.15087|.71070|
| Full body |Fit|.17594|.65540|
| Library portrait |Held-out|.17633|.55155|
| Coast |Held-out|.23546|.45381|

The accepted initializer SHA256 is
`037bbd9ca6f9f0f6d8fa24678b20643d474f3e6d0d96df4efc4a8409beb3720b`.
Ordinary native load reproduces the saved held-out portrait generation with
latent MSE0. No output R, independent VAE bridge, token lift or latent refiner
exists. Frozen LLM adapter hash remains exactly
`66e33a8aa2076fa99aa0a1482f059aefbe6ab8c6a223fd60c0a0cbba6dbf76a2`
through offline fitting. The initializer is saved before any production-style
canary; its SHA remains unchanged afterward. The raw selected candidate and
initializer names share storage and must not be counted twice.

The two-update canary includes all134,663,680 LLM adapter parameters exactly
once at2e-7. Adapter gradient norms.007078/.002861 and CNN norms.0006348/.0001493
are positive, with finite losses. All canary updates/optimizer state are discarded.
The complete native+hybrid model has2,140,579,332 parameters;49,510,404 are
added over the original, including45,117,440 in the narrow multiscale branch.
SDXL-like local modules are distinct from the disabled VAE latent refiner.

After that GPU owner exited0, a separate real CUDA process executedBS4/1536
forward+backward+optimizer at FP32 weights/BF16 compute, Flash self-attention
(masked attention falls back to native), native state `[4,16,1,192,192]`.
Token-grid24 selects0–17/22–27. Adapter/CNN gradient norms1.06687/.065997
are positive, loss2.64036 finite. Peak allocated31.5919GiB/reserved34.5605GiB;
one cold discarded update took7.7079s. No activation offload is installed in
this conservative smoke, and it is not a matched production-throughput benchmark.

The partition preview concern is confirmed: configured count2 at1536 yields
TWO identical96x96 full-canvas input grids,9216 tokens each, because halo79
clips to the full image. Thus this copied partition policy can duplicate compute
without reducing input memory. Threshold4096 is retained as instructed and
the owner is informed; the test does not silently change training semantics,
global-adapter behavior or source settings. Max-bucket smoke weights are discarded.

Only repository-venv private scripts changed; syntax and real-import checks pass
without CUDA for their import path. GPU checks are separate unstubbed processes.
No backend/API/frontend implementation changes or serving builds are involved.

## Production creation and initial startup snapshot

The copy is run185, `Anima_Original_UNet6F16C6F_CNN256`. All requested settings
and the sample configuration echo exactly. The response-only `run_id` is excluded
from the creation body and checked separately as185; an initial clone assertion
stopped before start because it compared that new ID with184. The recovery reused
the already-created185 and hash-matched step0 copy; no duplicate run or start
request occurred. Source184 params/sample remain exact and it stays stopped153785.

The accepted step0 initializer was copied into the new empty production output
directory with SHA verification and inventory registration before writing. The
base path remains Original Anima, with topology inheritance and migration off.
No old model/optimizer/step/data-plan artifact was copied. The start request was
accepted at2026-10-21T23:51:16UTC (2026-10-22 08:51JST). A read-only snapshot
confirms active185/running/initializing/step0/lossnull, captions116606/116606,
exact params/sample and stopped184. This is NOT yet a confirmed new update.
The startup follow-up is postponed near expected completion; no short polling,
duplicate lifecycle action or further GPU probe is authorized by that follow-up.
Actual production adapter optimizer-group and new finite-step evidence remain
its acceptance conditions. The process's stale step0/null fields do not prove
success. Initializer/calibration evidence is retained while startup is pending.

## Production startup acceptance

At2026-10-22T00:41:03UTC (09:41JST), one read-only status snapshot reports
run185 running at top-level step512, loss0.08441162109375 and LR7.5e-7.
This is new production progress from step0, beyond the200-update warmup.
The phase still says latent_cache40/596 and process_status still reports0/null;
those ancillary fields do not negate the new top-level training updates.
The concept-order planner recomputed3,801,426 total steps; the initial estimate
was not forced back onto the fresh plan.

The actual production log names the accepted step0 initializer, Original Anima
companions, AnimaFlowMatchScheduler with16 latent channels, FP32 weights/BF16
compute and the intended token-grid24 mask0–17/22–27. Saved topology and all
run185 params/sample match the prestart snapshot exactly:6F16C6F, SDXL-like,
adaptive_parent_v1 and independent high-N CNN256; no VAE swap/latent refiner.
The LLM adapter is explicitly trainable. The optimizer has four groups, with
group3 owning118 adapter tensors (134.66M parameters) at2e-7, exactly once;
the other three group rates are7.5e-7. Both adapter flags remain true.
This confirms production optimizer inclusion and warmup completion; the earlier
discarded canaries supply direct gradient evidence, not a claim that the current
in-memory production gradients were inspected.

The runner also emits a ddpm/epsilon mismatch diagnostic because
ModelLoader.detect_prediction_config falls through for Anima. That inference
does not describe this run's effective objective: params explicitly request
flow/velocity, the loaded scheduler is flow matching, and Anima's native train
step uses noise minus clean latents. No model/head/loss change was made during
startup confirmation. This diagnostic-inference limitation remains unfixed here.

Run184 is still stopped153785, with its params/sample unchanged. No duplicate
start, new GPU probe, server restart or configuration change occurred during
confirmation. Startup evidence is saved privately; only this text audit enters
Git. The follow-up is paused after acceptance. Private initialization evidence
and the production step0 seed remain protected for reproducibility and recovery;
the hardlinked private candidate/initializer is counted only once. No deletion
is performed.

## Read-only production speed diagnosis

The owner reported recent6.67s/iteration and average4.50s/iteration. Run185 is
still BS4 with1024/1280/1536 resolution buckets, so nominal BS4 conversion is
1.67/1.125 seconds per image; partial batches and mixed resolutions prevent a
matched comparison with the owner's Original-Anima1s/image reference. The UI's
recent number is a20-second rolling wall-clock rate, not a CUDA kernel timer.

The latest1,200 persisted rows at steps4937–6136 show593 partition updates, all
with two regions. Partition wall time averages5.5666s (median3.1686s,p90
11.6739s). Using unsmoothed cumulative epoch elapsed counters from the log,
successive-step deltas average6.7015s for partition rows and2.3245s for the607
full-frame rows. This is mixed-resolution observational evidence, not a matched
benchmark or proof of an exact2.88x partition penalty.

The full CNN/hybrid convolution radius is79 fine tokens, rounded to halo80.
Rebuilding plans on CPU from saved debug tensor shapes confirms duplicate
full-canvas inputs:1248x1728 has8,424 tokens in EACH of two regions;
2208x1056 has9,108 EACH;1536x1440 has8,640 EACH. A960x2400 example has
9,000+8,880 inputs for9,000 full tokens (1.987x). Of593 persisted partition
rows,572 report equal input-token counts for both regions; equal counts alone
are not proof of identical boxes, so full duplication is asserted only for the
reconstructed geometry examples. Plans use the saved topology/config; the exact
historical split RNG positions were not retained in this reconstruction.

The execution loop independently forwards/backwards each expanded input and
uses only its loss core. It therefore repeats nearly/full-canvas DiT/CNN work
when halo expansion defeats the split. This is a concrete avoidable execution
cost, rather than evidence that the narrow CNN inherently costs as much as the
removed high-N DiT work. Activation offload is recorded for only2/1,200 updates
and0/593 partition updates, so it does not explain this window's partition cost.
No GPU profiling process or production configuration/lifecycle change was made.

The first correction should share computation for identical expanded inputs
and combine their core-weighted losses before backward, preserving global
adapter application, positions and objective. Simply disabling partitions or
raising the threshold can remove the trained partition-only global adapter
from those forwards. A later cost-aware policy should compare actual expanded
input work and measured peak memory against full-frame execution, then validate
same-checkpoint forward/gradient parity and matched BS4 timing at all resolutions.
No speedup is claimed until that correction is implemented and measured.
