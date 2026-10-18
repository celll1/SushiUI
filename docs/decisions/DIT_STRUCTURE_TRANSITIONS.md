# DiT structure transitions during full-parameter training

The transition changes hidden token density and residual/hybrid U-Net execution
at a checkpoint seam. The native DiT width D, common DiT parameters, codec,
normalization, diffusion state channels and W/H compression stay unchanged.
It is implemented in `backend/core/rewiring/transition.py`; architecture ports
continue to own their forward execution and artifact format.

## Request and operation

Stop normally and select the resulting full checkpoint and its optimizer/state
sidecars. Set `train.dit_structure_transition: true`, choose
`vae_swap_token_policy: preserve_nd` or `target_native`, and select the layout:

| Request | Result |
|---|---|
| `dit_rewiring_mode: inherit` | Keep the saved execution regions/modules, resolve the selected token policy |
| `configure` with an explicit spec | Install the requested residual or hybrid U-Net |
| `configure` with `dit_rewiring_spec: null` | Flatten; retain parent IO only for `preserve_nd` |

For example, return a swapped checkpoint to its low-N flat ssDiT execution:

```yaml
train:
  dit_structure_transition: true
  vae_swap_token_policy: target_native
  dit_rewiring_mode: configure
  dit_rewiring_spec: null
```

The same fields are in the versioned training REST request and generated YAML.
The training topology editor has an explicit conversion checkbox, a target token
grid selector and a Flatten button. The selector is available when resuming an
already-swapped checkpoint without choosing a new VAE source. The token policy,
conversion flag and explicit null flatten spec survive form submission, run edits
and preset save/load. Its model inspection uses an absolute selected resume
checkpoint when available. A topology preview describes the supplied spec; the selected token
policy is resolved against the loaded codec during conversion.

The default is false in `backend/api/param_defaults.py`. Ordinary resume keeps
its strict topology equality gate. Conversion is full-parameter only; it does
not resize D, convert adapter-only resumes, or rehabilitate legacy v3 source-grid
diffusion artifacts. Existing architecture-specific feature refusals still apply.
In particular, changing an equipped Anima refiner's grid requires explicitly
turning that branch off. A flat layout on a native codec needs no parent IO.

## Weights and state

Conversion runs after loading source weights and before constructing optimizer
groups. It asserts that every non-structural Parameter is the same object.
Only parent/lift, hybrid spatial/skip and preservation modules can be removed,
added or rebuilt. Compatible branch tensors retain their name/shape-matched
values. Source checkpoint files are never rewritten by the converter.

Native codec declarations retain `source_token_stride`, including when active
`hidden_grid` metadata is removed. This preserves nonstandard source patches
across flatten/re-lift cycles. Existing active grids supply this information;
older flat artifacts without it use the registered native source patch, or an
explicit requested parent grid. Legacy pixel MiniT2I artifacts which lost their
original patch declaration require that explicit source stride; it cannot be
recovered safely from the resized weights. SenseNova can also recover it from
its saved patch-noise source stride. Calibrated Gaussian coefficients are preserved;
their declaration identity is rebound so converted artifacts reload strictly.

Optimizer restoration requires unique saved model paths and optimizer identity.
The shared named loader retains per-parameter steps, moments and quantization
buffers across reordered or fused groups. New structural parameters alone
start without moments; removed branches lose their active records. Unexpected
missing/disappeared shared parameters, shared shape changes, algorithm changes,
or unreadable sidecars fail instead of falling back to index restoration or a
whole-optimizer reset. Unused parameters may legitimately have no moments.
Existing targeted warmup handles fresh structural tensors.

Training step, scheduler/LR timeline, RNG/dataset continuation and EMA use the
existing resume path. EMA retains shared shadows and initializes new branch
shadows from their initialized values. A changed layout requires a saved
optimizer boundary: pending exposure gradients, a partial GAS interval, live
gradients, and Ming's native pending-gradient payload are refused. The transition
receipt, parameter changes and optimizer counts are saved in training state;
ports using common provenance also include it in model metadata.

## What output preservation means

Zero-initialized parent features and SDXL-like residual modules preserve the
preceding model algebraically for supported duplicate-parent constructions.
BF16 kernels can produce small numerical differences while the enlarged grid
is active. Returning to flat without any intervening updates restores the
original computation and can be bit-exact.

After learning, child-specific features, position mixing, spatial convolutions
and skips can carry information which a flat lower-N path cannot represent.
Removing them preserves the updated common DiT weights, not their complete
function. Arbitrary compression ratios/non-duplicate grids also permit only an
approximate initial conversion. Keep the source checkpoint if exact reversal
of its whole function is needed. The converter does not silently distill or
claim that extra training will recover every removed feature.

The initial real-checkpoint matrix and short continuation results are recorded
in [the implementation audit](../audits/DIT_STRUCTURE_TRANSITION_20261018.md).

## MOSS-Image integration

MOSS accepts explicit Full transitions on native and calibrated codec checkpoints.
Its native raw VAE is 32-channel, spatial 8x; the separate 2x2 packing produces
128 model channels on a 16-pixel lattice. The converter uses that registered
packing when retaining the source token stride across flatten/re-lift. Codec
coefficients and external geometry remain unchanged.

Partition/global-summary runtime and REPA sidecar recipes are re-evaluated with
the saved source topology and alignment. Only the requested topology changes:
teacher, tap, conditioning, summary, noise and other training settings must still
match exactly. New structural moments start empty; shared named moments, EMA
cadence, Qwen ownership and projector state continue. Unknown differing optimizer
class tags are refused when algorithm identity cannot be established.

See [the MOSS CPU audit](../audits/MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md).
