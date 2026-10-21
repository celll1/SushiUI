# Original-codec Anima run185

Owner instruction2026-10-22: abandon VAE swap, copy run184's settings into185,
and start fresh from Original Anima with the new U-Net/compact-CNN conversion.
Adapter learning is explicitly enabled. Run184 itself remains stopped153785.
Initialization and startup acceptance are pending; no start is claimed yet.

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
