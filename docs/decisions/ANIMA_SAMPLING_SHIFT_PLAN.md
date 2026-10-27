# Anima sampling shift — implementation and acceptance plan

2026-10-27. Owner-authorized scope: configurable Anima generation and training
preview shift, official default3.0, live/on-demand wiring, CPU verification,
one run185 stop/publication/resume, finite production updates and CFG5/7 images.

## Evidence and problem

The official [Diffusers scheduler](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers/raw/main/scheduler/scheduler_config.json)
uses shift3.0 with dynamic shifting disabled. [ComfyUI Anima](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/supported_models.py)
also declares3.0. [sd-scripts sampling](https://github.com/kohya-ss/sd-scripts/blob/main/library/anima_train_utils.py)
defaults its per-prompt flow_shift to3.0; training defaults are independently
sigmoid/logit-normal and discrete_flow_shift1.0. The author's published
[fine-tuning example](https://gist.github.com/tdrussell/3f79596efb8e27672da0881afd9c1d51)
does not establish the original pretraining distribution.

SushiUI currently extrapolates a FLUX-style shift from unpatched VAE cells.
1472x896/stride8 yields20,608cells and shift51.676338; at40 Euler steps its final
model evaluation is sigma.569899, then one step to0. Fixed3.0 instead evaluates
.071429 before0. This is CPU schedule evidence, not a proven image-quality cause.

## Implementation

1. Reuse generation `timestep_shift`, central default3.0. Enable Anima's
   capability and consume the value in txt2img/img2img/inpaint, including
   style/reference and queue/loop routes. Validate finite positive input.
2. Add `anima_sample_timestep_shift`, also centrally sourced. Persist it as
   `sample.anima_timestep_shift` through REST/YAML/presets/run parameter echoes,
   runner, shared SampleContext, step0/periodic/on-demand and image metadata.
   Omitted old configurations adopt the new official sampling default.
3. Extend revision-guarded live sample settings and monitor UI. Older callers
   that omit the new field preserve its current value. Only Anima advertises
   or accepts this architecture-specific control.
4. Shared components: existing generation shift transport/UI, sample RPC,
   dispatch/context and capability tables. Anima-specific: scheduler validation
   and execution, because other models have different time conventions. No
   inference-derived change to the training noise distribution or optimizer.

## Verification before stopping

CPU: official-grid oracle, nondefault values, invalid NaN/inf/zero/negative,
all three routes and reduced precision, YAML/API round trips, live revision
and omission preservation, metadata, dispatch, training config and defaults.
Compile every edited Python source and real-import with CUDA initialization
stubbed. Review frontend defaults/transports/restore/queue/error/stale state;
run contracts/type-check/isolated build using installed dependencies.

## One production window and images

After CPU gates pass, preserve fresh original configuration and exact stopped
checkpoint/942 named optimizer states. Retain full data, CNN eps1e-10,
194FP32 CNN tensors, checkpoint save5000 and existing HF retention settings.
Reconcile latest main and owner changes; publish via the dedicated backend
restart API only. Persist only the authorized sample shift3.0 delta, then send
one production start. Require real finite updates, correct source,942restored/
0fresh and first_optimizer_update before claiming recovery.

Then use running-trainer on-demand CFG5/7 with the original prompt/seed/size/
40steps, shift3.0 and lossless PNG. Restore the original other sample settings
afterwards, retaining shift3.0. Record image metadata, actual steps and any
weight differences between sequential images; historical shift51.7 outputs
are contextual references, not a matched-weight causal experiment. No real
dataset images are required. Inspect actual outputs, record limitations and
CPU/GPU/publication/resume evidence, commit final docs and safely integrate
with latest main. Never delete checkpoints or comparison evidence without
separate owner approval. Long waits use current phase/observed ETA if an
authorized scheduled follow-up is needed.

## Completion

Implemented and bounded acceptance completed; see [audit](../audits/ANIMA_SAMPLING_SHIFT_2026_10_27.md).
