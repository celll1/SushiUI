# Multiscale CNN training epsilon

`multiscale_optimizer_epsilon` is an experimental training-only override. Its
single default in `api/param_defaults.py` is null: existing optimizer groups,
epsilon, model forward and checkpoint weight names remain unchanged.

Use a numeric value only for ordinary `adamw` or `adamw8bit`, FP32 parameter
storage, Anima/MOSS full-parameter training with an installed trainable
`rewiring_multiscale` CNN, `blocks_to_swap=0`, `num_optimizer_groups=0`.
Other methods, optimizers, missing CNNs and low-precision storage are refused.
Epsilon must be finite and within normal FP32 range, avoiding CUDA argument
underflow/overflow. This option changes learning dynamics, not the learning rate.

## Ownership and persistence

Shared `core/training/multiscale_optimizer.py::split_epsilon_groups` identifies
parameters by the installed module's actual ownership, not architecture-specific
name copies. Anima and MOSS use the same multiscale module. Other architectures
have no such installed branch and cannot activate the override. This keeps the
policy separate from their forward implementations and adapter capability tables.

The split occurs after layer-LR grouping and before optimizer construction. It
retains group LR, component, decay and other properties, appending `_multiscale`
to target group names. Existing named optimizer restoration carries the moments
by model path and preserves the live epsilon; no state reset or checkpoint key
migration is needed. Per-group LR overlays must select the resulting group names
if they previously matched an exact group name. Global/component schedules retain
their existing ownership. Opaque grouped/fused rebuilds and Block Swap are refused.

When the option is active, missing/unreadable optimizer files, unnamed optimizer
state, a different/missing saved optimizer class, incomplete moment entries,
failed restoration and missing target CNN moments abort continuation.
Optimizer construction also refuses an implicit fallback. Old/default runs retain
their existing behavior. New training with no resume does not need an optimizer
checkpoint. Changing this option during continuation is an explicit user choice.

REST validates the nullable numeric field; shared YAML generation omits null.
The training form exposes a checkbox and numeric control under optimizer
hyperparameters for Anima/MOSS Full. The checkbox enables the current global
epsilon first; the user then chooses the override. Request, edit and preset
restore preserve both a number and explicit null. Invalid or incomplete numeric
drafts use the established NumberInput behavior. API/default/YAML/UI wiring is
covered separately from CUDA numeric acceptance. The branch is not deployed.

## Why this exists and its limits

The run185 step62000 audit found FP32 CNN LayerNorm scale tensors stuck at one
despite nonzero optimizer moments. Their adaptive updates were below half an
FP32 ULP. Saved input-convolution/condition second moments were also dominated
by the global epsilon. CPU experiments separate this from the small output
convolutions' attenuation of upstream gradients. Decreasing epsilon can preserve
adaptive updates; it does not restore missing raw gradients or prove quality.

Existing BF16 stochastic rounding addresses BF16 storage and is not duplicated.
A LayerNorm delta reparameterization would change checkpoint/optimizer semantics;
it is not introduced. FP32 CNN-forward/residual accumulation remains a diagnostic
alternative, not a shipped feature: CPU synthetic BF16 additions can erase small
residual elements, but that alone does not establish a useful production change.

Anima receives the bounded real-checkpoint CUDA experiment. MOSS shares the
validated grouping logic and CPU scope tests, but has no model-weight GPU or
long-run quality acceptance from this audit. Null remains the default regardless
of short smoke results. No epsilon change is applied to production run185.

See the [plan](../decisions/RUN185_CNN_TRAINING_NUMERICS_PLAN.md). Final numerical
acceptance is recorded in the dated audit after the GPU batch and actual original
production resumption; pending steps must not be reported as completed.
