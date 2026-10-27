# Anima sampling shift

Anima uses a configurable fixed shift for generation and training previews.
The central default is3.0, matching the official Diffusers scheduler,
ComfyUI's standard Anima declaration and sd-scripts' preview sampler.
Sampling shift does not modify the training timestep distribution, loss,
optimizer, CNN epsilon or checkpoint topology.
Matching the shift scalar does not imply identical images or every scheduler's
endpoints across ComfyUI, Diffusers and sd-scripts; SushiUI keeps its Euler grid.

| Surface | Field | Persistence / ownership |
|---|---|---|
| txt2img / img2img / inpaint, queue and loops | `timestep_shift` | Existing shared generation transport, defaults, controls and gallery restore; consumed by all three Anima sampling loops. |
| Training REST, presets and run parameters | `anima_sample_timestep_shift` | `TRAINING_DEFAULTS`, API schema and common sample config generator. |
| Saved YAML | `config.process[0].sample.anima_timestep_shift` | Missing legacy values resolve to the new central default. |
| Live Training monitor sample settings | `anima_timestep_shift` | Revision-guarded sample RPC, adopted at a batch boundary before scheduled/on-demand sampling. Omitted values from older clients preserve the current value. |
| Preview image metadata | `anima_timestep_shift`, `timestep_shift` | Records the effective scalar even at3.0; the generic alias supports gallery restore. |

Anima alone advertises and accepts the new training-preview field. Other
architectures retain their own sampling conventions and controls. On-demand
POST still has no per-request overrides: edit the live configuration first,
then queue a sample; a sample already executing retains its original settings.

## Shared and native components

Generation reuses the shared `timestep_shift` API/UI/queue path, because Anima
can express its fixed flow grid with that scalar. Training reuses the existing
sample context, dispatch, capability table, YAML mapper, live revision handling
and metadata publisher. No second queue or model loader is introduced.

The grid and actual application remain in the Anima scheduler/ops: SenseNova's
time direction differs, and other models must not silently inherit this grid.
The old resolution-extrapolated helper has no remaining product callers and
is removed. Neither learned U-Net/CNN modules nor their saved weights change.

For Anima sigma1 is noise and sigma0 is clean. Given a descending uniform grid
u, sigma is `s*u/(1+(s-1)*u)`. Larger shift concentrates evaluations toward the
noisy end; it is independent of CFG. Values must be finite and positive.

## Why the default changed

The previous implementation fed unpatched VAE cells into a FLUX-style
resolution extrapolation. At1472x896 with stride8,20,608cells gave
shift51.676338. With40 Euler steps the last model call was at sigma.569899,
followed by one jump to0. At fixed3.0 the last call is.071429. These CPU grid
facts motivate comparison; they alone do not prove the cause of blurred hair.
Historical previews need not contain shift metadata and cannot be treated as
fixed3.0 images or evidence of training/architecture limitations.

## Upstream evidence and training boundary

- [Official scheduler](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers/raw/main/scheduler/scheduler_config.json): shift3.0, dynamic shifting disabled.
- [ComfyUI standard Anima](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/supported_models.py): fixed shift3.0.
- [sd-scripts preview](https://github.com/kohya-ss/sd-scripts/blob/main/library/anima_train_utils.py): per-prompt `flow_shift`, default3.0, Euler.
- [sd-scripts training](https://github.com/kohya-ss/sd-scripts/blob/main/library/flux_train_utils.py): default sigmoid ignores `discrete_flow_shift`; shift/sigma/truncated-logit-normal modes use it in different ways. The parameter's default is1.0, not the preview's3.0.
- [Author's fine-tuning example](https://gist.github.com/tdrussell/3f79596efb8e27672da0881afd9c1d51): sigmoid_scale1.3, optional flux_shift commented out. It does not disclose the complete original pretraining recipe.

## Acceptance

CPU244+6subtests, frontend89/type/build0 and CUDA-free real imports pass.
Run185 resumes originalstep128082 with942named states/0fresh and actual
finite step128108, full original data/CNN eps1e-10. Two real on-demand CFG5/7
PNG images embedshift3.0. Original other sample settings are restored and applied.
See the [acceptance audit](../audits/ANIMA_SAMPLING_SHIFT_2026_10_27.md) for images'
steps, visual findings, exact bounds and publication/recovery evidence.


## VAE swap and cross-architecture follow-up

The fixed shift also covers Anima with a swapped VAE, including run176's Qwen2.1
codec. Missing legacy YAML values resolve to3.0; historical images remain unchanged.
The [cross-architecture audit](../audits/TIMESTEP_SHIFT_CROSS_ARCHITECTURE_2026_10_27.md)
records the smaller old stride16 shift3.776320, remaining independent bridge
limitations and newly identified FLUX.2/Z-Image schedule discrepancies.
Those other architectures' product paths are not changed by this Anima fix.
