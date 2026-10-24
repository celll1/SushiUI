# Multiscale CNN coarse-scale and epsilon options

Status: branch implementation and CPU contracts; matched full-model GPU
quality comparison and production selection are separate acceptance gates.
See [comparison plan](../decisions/CNN_SCALE_EPSILON_COMPARISON_PLAN.md) and
[previous numerics audit](../audits/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.md).

## Architecture boundary

These options target Anima/MOSS pooled2x2 coarse DiT + retained fine CNN
(`rewiring_multiscale` / `FineResNet`). The ordinary hybrid down/up/local
`LocalCorrection` CNNs and native full-resolution transformer have no such
coarse/fine/time sum, so a coarse override is refused for those graphs.
This is a property of the installed topology, not just the architecture name
or the presence of any Conv2d. MOSS shares CPU tests; run185 GPU evidence does
not constitute official-weight MOSS quality acceptance.

| Option | Default | Effect and persistence |
|---|---|---|
| `multiscale_optimizer_epsilon` | null | Inherit global optimizer epsilon. Explicit value splits only trainable FP32 multiscale CNN ownership, preserving all other LR/decay/group settings. Saved in run configuration; changes optimizer dynamics, not inference directly. |
| `multiscale_coarse_scale` | null | Inherit checkpoint topology scale; legacy omission means1. Explicit finite value in[1e-6,1] attenuates the projected/interpolated coarse branch before its sum with fine/time and norm2. Persisted as each multiscale region's `coarse_scale`; generation/reload use that same function. Does not multiply the CNN output or fine residual. |

Explicit training overrides currently require Full, AdamW/AdamW8bit and zero
Block Swap / multi-optimizer groups. Scale inheritance remains a checkpoint
execution property when no explicit training override is requested. Null must
stay null in REST, YAML and presets; it must not silently reset a saved scale.
Clearing an override inherits the checkpoint, so reverting a trained nonunit
checkpoint to legacy behavior requires an explicit scale1 and a new evaluation.

## Shared versus architecture-specific responsibilities

| Component | Choice and rationale |
|---|---|
| Scalar validation, topology declaration, FineResNet arithmetic | Shared `core/rewiring/multiscale_spec.py` and `multiscale.py`: Anima/MOSS execute exactly the same branch sum and scalar semantics. No duplicated per-model scale implementation. |
| Epsilon ownership and optimizer admission | Shared `core/training/multiscale_optimizer.py` and trainer named-state guards: target by actual parameter identity; preserve942 moments on run185, refuse silent reset. |
| Topology inheritance and scalar-only continuation | Shared resolver applies an explicit scalar only after ordinary topology admission. Width/depth/region/IO edits remain refused; a scalar changes no parameter names or shapes. |
| Native model load/save, condition tensor and topology identity | Existing Anima/MOSS ports remain separate because native config/conditioning/checkpoint packages differ. They call the common installer; native validation is retained. |
| API/YAML/presets/edit/UI | Common optional fields, central defaults and strict schema; backend checks installed graph even when a generic UI can show a control before loading a model. |

Legacy omitted-scale behavior and scale1 use the original arithmetic, parameter
keys/counts and checkpoint layout. Nonunit scale changes the forward function
and therefore belongs in topology metadata. A learning-only hidden attribute
would produce a different model after reload and is not supported.

## Verification and selection limits

The previous CPU causal ablation multiplied coarse input before a bias-free
projection. This implementation scales its projected contribution; real mixed
precision can round differently. The matched GPU comparison must execute this
implementation, not treat that earlier CPU ablation as quality acceptance.
Epsilon can restore rounded-away optimizer updates but does not rebalance
activations or remove BF16 residual-addition rounding.

Run four arms from identical full weights/moments, general-only real images,
fixed batches/noise/uniform sigma/dropout and validation fixtures. Evaluate
heldout denoising losses plus actual fixed-prompt/seed PNGs, clipping/finite
states and parameter movement. The holdout is disjoint only within this trial;
the source model may previously have seen those images. General-only1024center
crops do not cover all production ratings, aspect buckets or1280/1536 sizes.
Do not claim aesthetic quality from a loss or parameter-delta number. A short
trial chooses a bounded conservative profile, not universal optimality.

Original source weights/moments are retained for production resumption; probe
trained weights are never adopted. Record intended-only option changes and
prove real new production updates after942 named states/0fresh restoration.
