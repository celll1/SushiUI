# Vendored MOSS-Image source

`pipeline_moss_image.py` originates from
OpenMOSS-Team/MOSS-Image-Base revision
`1ceede80badddd6a7812069619edaa5633587192`.
Source: https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/1ceede80badddd6a7812069619edaa5633587192/pipeline_moss_image.py

Apache-2.0. LICENSE is retained from OpenMOSS/MOSS-Image code revision
`c1355e6b1986dfe8fba3c0455783a05899212342`.
Source: https://github.com/OpenMOSS/MOSS-Image/blob/c1355e6b1986dfe8fba3c0455783a05899212342/LICENSE

Modifications: activation casts resolve the original Linear compute dtype through shared adapter wrappers, preserving floating behavior and avoiding INT8 activation casts. Optional non-reentrant joint-block gradient checkpointing is disabled for inference and by default.
The optional joint-stream U-Net branch delegates to the architecture adapter and shared residual runtime; without a topology the native block path remains unchanged. The supplied pipeline class remains a reference; SushiUI uses its dedicated backend. Explicit optional native Control arguments add image-only residuals before joint blocks; no-Control execution retains its original path.

Mutable training block swap forces non-reentrant checkpoint replay for the streamed tail, independently of a configured resident checkpoint prefix. Closed conductors do not change the prefix policy.

Dense attention now delegates to `core.attention` after the unchanged RoPE and
Q/K dtype casts. Caption-refinement and joint blocks carry per-module backend
selection; their train/eval state sets the shared backward/fallback policy.

Optional MOSS NAG pairs independently refined positive/negative text inside each
native sample. Joint image-attention outputs use the shared DiT NAG algebra;
masked padding and separate true-length rotary coordinates preserve valid text.
Parent IO captures the paired image packet and retains both head rows until
native readout; only the positive final prediction is returned. This is a local
inference/preview extension, with no new checkpoint tensors. The no-NAG path
retains native execution. See `docs/audits/MOSS_IMAGE_NAG_2026_10.md`.

The joint execution seam supports local per-trajectory Spectrum/FBCache hooks.
No-cache native operations remain unchanged; temporary overrides restore on
failure/cancellation. See `docs/audits/MOSS_IMAGE_ACCELERATION_2026_10.md`.

Training REPA captures image-first joint outputs after native checkpoint calls;
per-training-forward contexts exclude guidance null, preservation and skip replay.
Actual coarse/parent geometry and projector continuation are documented in
`docs/audits/MOSS_IMAGE_REPA_2026_10.md`.

The native joint-block seam also delegates active training-only image TREAD and
stochastic depth to `training_depth.py`; text rows retain their native coordinates,
and inference has no active context. See `docs/audits/MOSS_IMAGE_TRAINING_DEPTH_2026_10.md`.

The same training-only seam now supports folded native DiT-BlockSkip over full
image/text joint streams. Detached boundary states and gradient-middle execution
add no inference tensors; see `docs/audits/MOSS_IMAGE_BLOCKSKIP_2026_10.md`.

The native forward now has an optional common local-refiner prediction port.
It passes the current image-prefix feature on the stack and refines only the
external target-codec prediction; see `docs/audits/MOSS_IMAGE_LOCAL_REFINER_2026_10.md`.

Partition training exports restored image features through an internal forward argument, stitches their cores and applies the existing refiner once on the full target canvas. Ordinary full-frame calls retain their original prediction path. See `docs/audits/MOSS_IMAGE_PARTITION_REFINER_2026_10.md`.

U-Net folded BlockSkip uses an internal scoped base-forward entry so teacher and
surrogate calls own separate parent-IO hook state. Corrected predictions and
features precede the single refiner call. See
`docs/audits/MOSS_IMAGE_UNET_FOLDED_2026_10.md`.

Frozen training streaming adds explicit per-block checkpoint contexts. Tile replay
releases clean slots; actual block backward recomputation holds its slot until
backward completes. See `docs/audits/MOSS_IMAGE_FROZEN_SWAP_2026_10.md`.

The same block checkpoint contexts support Full CPU-gradient masters and merge-refreshed ReLoRA partitions; see `docs/audits/MOSS_IMAGE_PARTITION_STREAMING_2026_10.md`.

Model `_apply` evicts the external ConvRot prefetch cache before residency/dtype changes; the next differentiable forward rebuilds it. See `docs/audits/MOSS_IMAGE_CONVROT_TRAINING_2026_10.md`.

Native joint checkpoint calls now delegate to the MOSS checkpoint-input storage wrapper, retaining non-reentrant replay and existing conductor contexts. See `docs/audits/MOSS_IMAGE_CHECKPOINT_OFFLOAD_2026_10.md`.

Training checkpoint selection uses the shared prefix/token-grid policy and retains mandatory swapped-tail replay; see docs/guides/DIT_EXECUTION_MEMORY.md.

Inference attention accepts a routed context (`negative_attention_routing`): `_RoPE` takes a text offset, `_forward_base` packs the routed texts, and `_attention` hands the joint softmax to the context; see `docs/guides/NEGATIVE_ATTENTION_ROUTING.md`.
