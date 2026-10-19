# Adaptive U-Net boundary detail skips

New DiT U-Net presets use `detail_skip: adaptive_parent_v1`, controlled by
`DIT_REWIRING_REGION_DEFAULTS` in `backend/api/param_defaults.py`. The topology
editor exposes **Boundary detail skip**. `identity`, or an absent field in an
older artifact, retains the fixed skip. Loading never inserts a new declaration
or changes an old topology hash. Existing runs require an explicit full-parameter
structure transition to introduce or remove the gate.

For saved encoder features `H`, let `P` average each parent cell and `U` repeat
its value to its children. Define `d = H - U(P(H))`. The existing boundary result
receives a correction:

```
result = existing_boundary_result + U(tanh(a)) * d
a = w0 + w1 * norm(P(H)) + w2 * norm(sqrt(P(d²) + epsilon))
       + w3 * norm(decoder_parent_features)
```

Normalization is RMS over hidden channels independently at each parent position.
There are four learned scalar coefficients per region, all initially zero.
The effective detail gain is `1+tanh(a)`, from zero to two; its derivative at
initialization is nonzero. The gain can vary with position and hidden channel,
but is shared by all children of that parent/channel. Consequently the correction
has zero parent mean in exact arithmetic. The average feature still follows the
existing middle-block transport. This definition also applies to anisotropic
pooling and temporal-only `[factor,1]` regions, independently per video frame or
layer group. It does not depend on latent channel count, VAE, or hidden width.

The implementation adds an exact zero correction at initialization without
reordering the previous merge. It computes the gate in FP32 and checkpoints its
CUDA intermediates during training. Encoder mean, encoder detail energy and
decoder hidden features provide conditioning, including the time/text effects
already in those features. The gate receives no clean target, reference teacher
prediction, or sampled noise. It has no independent text encoder or sigma input.

The shared runtime/installer cover the fourteen declared native DiT execution
ports in this branch, including MOSS and the Anima, Qwen and Ming hybrid ports. Prefix tokens stay
outside the gate; grouped spatial grids and aligned tiles retain their geometry.
Compressed SDXL-like skips retain their existing learned capture/restore maps;
ordinary transformer residual connections are unchanged. This does not retrofit
the native convolutional U-Nets or enable unimplemented architecture ports.

Gate coefficients are structural weights under `rewiring_detail_gates`; they
must round-trip with the topology. Missing, unexpected or nonfinite coefficients
are rejected. Full model saves and initialized single-file/split/sharded exports
include them. Explicit transitions preserve compatible shared weights and named
optimizer moments, add fresh gate moments, and remove them when flattening.
For the other native ports, adaptive-skip training currently requires full
parameters; a LoRA may only use an already equipped base for generation. MOSS
also supports complete FP32 gate payloads with LoRA/LoHa/LoKr/floating DoRA and
FP32 ReLoRA; native Control keeps the equipped base gates fixed. Structural
MOSS adapters require strength one without step or layer modulation. Teacher-replay preservation is a
separate feature: its initial zero gate can temporarily hide gradients from the
coarse branch until that replay gate learns or is retired.

A learned selector makes attenuation possible; it does not force the network
to stop using detail, prove that detail is semantically useful, or establish that
the old skip caused image artifacts. Initial output preservation and finite
updates are acceptance checks, not evidence of improved image quality. See the
[MOSS port audit](../audits/MOSS_IMAGE_ADAPTIVE_DETAIL_2026_10.md) for measured
boundaries and production introduction.

The shared implementation originates in main commit `2b58c66a8`; the later
`6207fbc28` change records Anima run184 continuation without changing runtime
code. MOSS acceptance here is CPU/static only and does not inherit that GPU
quality or training evidence.
