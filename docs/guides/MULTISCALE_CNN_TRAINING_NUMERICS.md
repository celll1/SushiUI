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
of short smoke results. That diagnostic did not apply an epsilon change to production run185; the later matched acceptance is recorded below.

See the [plan](../decisions/RUN185_CNN_TRAINING_NUMERICS_PLAN.md). Bounded numerical acceptance and actual original production restoration are recorded in the dated audit below.


## Bounded acceptance (2026-10-25)

The [run185 audit](../audits/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.md) records
the real checkpoint63201 experiment: CNN194-only updates within the complete
Anima network, 512px generated-latent fixtures and all other parameters frozen.
After eight updates, norm1 scales changed in0/4096 elements with global1e-8,
2047 with CNN1e-10 and4041 with CNN1e-12. Input-convolution delta RMS increased
about88x/680x. All stored weights/moments remained finite; frozen parameter hashes
matched and final allocated/reserved memory were both zero. These are weight
movement results, not image-quality gains or full-parameter long-run acceptance.

CPU activation replay also found coarse projection RMS114 versus conv1.338 and
time projection.089 before norm2. Rescaling coarse inputs in a diagnostic
increased input gradients94-96x, but changes the forward function and was not
shipped by that diagnostic. The epsilon override preserves the forward contract while addressing
epsilon domination and some FP32 update rounding.

Named optimizer state and an identical-recorded-gradient replay round-trip
bitwise. Fresh GPU backward gradients did not: the observed relative L2 range
was5.38-9.30%, and the dominant kernel is unisolated. Do not claim deterministic
fresh-gradient continuation. The original production run was restored with its
own settings and942 named states/0 fresh; the audit records actual new steps.
At the time of that audit the branch was unmerged. The option remains null by default; later publication and selection follow below.

## Later matched full-model comparison

The [four-arm acceptance](../audits/CNN_SCALE_EPSILON_COMPARISON_2026_10_25.md) supersedes the earlier diagnostic's
publication status: main now includes both optional controls. It compares all942
production trainables from step63724,64general fit/16trial-holdout images and
128updates per condition, plus24 canonical generated PNGs. Run185 selects
**epsilon** and resumes original weights/moments, with real new
updates verified. See [scale/epsilon semantics](CNN_SCALE_EPSILON_OPTIONS.md).
The earlier causal and rounding limits still apply; there is no general
long-term or official MOSS quality approval.
