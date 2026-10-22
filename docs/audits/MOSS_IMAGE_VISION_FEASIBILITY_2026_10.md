# MOSS learned vision/reference conditioning feasibility

Update 2026-10-20: [live frozen-vision reference training](MOSS_IMAGE_REFERENCE_TRAINING_2026_10.md) is now integrated. Frozen-Qwen pre-encoded reference caches are now covered by the [cache audit](MOSS_IMAGE_REFERENCE_CACHE_2026_10.md). Reference swap/prefetch is now covered by the [buffer audit](MOSS_IMAGE_REFERENCE_BUFFER_2026_10.md). Native Full visual updates are now implemented in the [Full vision audit](MOSS_IMAGE_VISION_FULL_2026_10.md). Native visual Linear adapters and Control are now implemented in the [visual adapter audit](MOSS_IMAGE_VISION_ADAPTER_2026_10.md). Native FP32 visual ReLoRA is now covered by the [ReLoRA audit](MOSS_IMAGE_VISION_RELORA_2026_10.md). Native-reference dataset selection rebase is now covered by the [rebase audit](MOSS_IMAGE_REFERENCE_REBASE_2026_10.md). Native-reference online journals are now covered by the [online audit](MOSS_IMAGE_REFERENCE_ONLINE_2026_10.md). Standalone VE public training wiring remains outstanding; primary frozen-asset retention/continuation and automatic generation are implemented in the [asset audit](MOSS_IMAGE_EXTERNAL_ASSETS_2026_10.md); explicit resident generation is now integrated in the [generation audit](MOSS_IMAGE_EXTERNAL_GENERATION_2026_10.md); portable state/processor, per-row gradient routing and internal generation timeline are now implemented in the [external SigLIP2 foundation](MOSS_IMAGE_EXTERNAL_VISION_2026_10.md). The initial feasibility findings below describe the earlier boundary.

Public training integration was outstanding at the initial audit.  Standalone [native reference generation](MOSS_IMAGE_REFERENCE_GENERATION_2026_10.md) is now wired. A first internal image-packet and
gradient path is implemented and CPU verified in the [foundation audit](MOSS_IMAGE_VISION_CONDITIONING_2026_10.md); training dataset/API/job wiring is now covered by the linked follow-up; vision update ownership remains incomplete.
It must not be confused with the existing generation-time Reference Guide or
native paired Control. The [official repository](https://github.com/OpenMOSS/MOSS-Image)
identifies Base as text-to-image. The pinned
[official pipeline](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/1ceede80badddd6a7812069619edaa5633587192/pipeline_moss_image.py)
is recorded in `backend/core/models/moss_image/vendor/SOURCE.md`.

## Initial source evidence (historical)

- `text.build_text_encoder` constructs a complete `Qwen3_5Model`, including the
  visual tower. Loading that tower does not imply it receives training input.
- Public training callers still supply text-only messages. Generation now passes positive-branch image packets with verified local processor assets; the encoder validates native patches, grids and modality types. Training ownership and dataset/job wiring remain outstanding.
- `reference_guide.py` is an ordered post-step latent blend using the active
  codec. It does not train a visual conditioner. Native Control has its own
  image-residual pathway and separate artifact/ownership contract.
- `training_options.preflight_training` refuses active image/vision/reference
  flags and external vision paths. Inactive LR options can be serialized.

## Implementation requirements

The mechanism is feasible as a new conditioning integration. Merely unfreezing
vision parameters would leave them outside the executed loss graph. Before
removing those refusals, the following must be implemented together:

1. Define reference inputs independently of target pixels and Control maps,
   including per-item source identity, crop/augmentation, optional/multiple
   references, dropout and unconditional semantics. Target images must not be
   silently substituted for missing inference-time references.
2. Add a matching inference and training encoder. Native Qwen visual features
   through its multimodal processor, or a separately trained visual-token
   projector, are candidate designs; no equivalence or quality is established.
   Text budgets, image-grid/rotary positions, masks and cached/live modes need
   an explicit contract. Changing conditioning must invalidate affected caches.
3. Declare optimizer ownership, adapter algebra, materialization and gradients
   for visual/projector targets separately from language targets. Extend exact
   checkpoint/runtime recipes and self-contained generation artifacts.
4. Wire API defaults/spec, UI controls, dataset transport, scheduled previews,
   metadata replay and cancellation, with missing-input refusal before loading.
5. Verify input gradients and optimizer updates, held-out reference swapping,
   reference/target separation, cache invalidation, exact continuation and
   generation cleanup on CPU. Official-weight GPU quality remains a separate
   acceptance gate; the text-only pretrained DiT cannot be assumed to interpret
   a new visual-token distribution successfully without adaptation.

No new conditioning format or pretrained capability is claimed by this note.
The initial seven related entries were pending. The live reference flag now has
a conditional implementation; native Full vision/image-LR entries now have a conditional implementation; four
standalone-VE path/update/LR/routing entries remain `pending_or_refused`. Native-reference online journals are covered by the follow-up above.
