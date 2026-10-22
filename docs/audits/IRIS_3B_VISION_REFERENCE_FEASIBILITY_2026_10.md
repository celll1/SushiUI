# Iris Vision/reference training feasibility (2026-10-11)

See the later [actual reference encoder foundation](IRIS_3B_REFERENCE_ENCODER_CPU_AUDIT_2026_10.md)
for processor/encoder implementation evidence. Public reference training is now shipped for Full/LoRA/ReLoRA/native Control,
and dense Vision training is Full-only. The prepared-patch prototype below
records the earlier feasibility stage, not the current admission boundary.
See [gradient routing follow-up](IRIS_3B_GRADIENT_ROUTING_FEASIBILITY_2026_10.md).

## Verdict and shipped boundary

**Viable with caveats:** retain the Qwen3-VL multimodal model, encode an image
prefix, and select caption/assistant hidden states for Iris conditioning. This is
an experimental fine-tuning extension of a text-conditioned pretrained Iris base.
The existing native RGB flow objective and Iris text tensor shape can remain.
Reference-image quality, official-weight memory cost and speed are unmeasured.
The original prototype did not establish public admission. Later reference
loading, training and worker receipts establish bounded public subsets; this
assessment alone does not establish full Iris integration acceptance.

The native text-only encoder calls `get_decoder()` and discards the containing model:
[vendored Qwen encoder](../../backend/core/models/iris_3b/vendor/text/qwen3_vl.py:91).
Its native output excludes the system prefix and contains caption/suffix states,
with selected layers and a fixed mask. Native Iris has no separate image encoder
or VAE. Its pixel input embedding is part of the denoiser, already trained with
`train_unet`; mapping `train_image_encoder` to it would change the shared flag's
meaning. LoRA and Full still describe that shared flag as future support.

Qwen's [official usage](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct#quickstart)
uses an image-aware processor and the containing multimodal model. The
[official implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)
injects visual embeddings at image placeholders, supplies three-dimensional
positions and forwards DeepStack features into language layers. Sending only
pooled vision embeddings through the current plain-text decoder would omit these
operations. The locally installed Transformers version is 5.17.0;
its actual implementation is the execution source of the CPU prototype below.
The vendored Iris source pin remains recorded in `vendor/UPSTREAM.md`.

## Executed prototype

[iris_3b_vision_feasibility_test.py](../../backend/tests/iris_3b_vision_feasibility_test.py)
constructs real tiny `Qwen3VLModel` weights, with an active DeepStack tap, eager
attention, a four-token image prefix and two language layers. It does not mock
Vision or the language decoder. Images are supplied as already-prepared patches;
no processor, tokenizer or dataset integration is claimed.

- A text-only full-model forward exactly matches its retained language decoder
  on the tested IDs, padding and hidden states. This is a bounded tensor oracle,
  not end-to-end native tokenizer equivalence.
- Changing image patches changes the valid caption hidden states.
- Caption states have Iris's expected `[1,8,2,32]` shape; the existing mask removes
  padding, and the existing native RGB flow loss consumes them without changing
  Iris's model or flow configuration.
- With the Iris denoiser frozen, real finite nonzero flow-loss gradients reach
  the language decoder and, when selected, the vision tower. A frozen vision
  tower receives no gradients. Both paths run with checkpointing off/on.
- The fixture opens the initially zero Iris modulation gates to represent a
  learned base; it is not evidence that random untrained Iris gates provide
  useful reference guidance. No training, generation quality or speed gain is
  inferred from gradient connectivity.

Final combined verification: **196 passed in 67.93 seconds**, covering all five
prototype cases, the public/raw component contracts, concept runner preflight,
and existing actual Full/LoRA decoder training/save/resume tests. Changed backend
and test files passed `py_compile` and actual API/ops/contract imports. CUDA was
not initialized. Additional ReLoRA/Control decoder and noncomponent regression: **55 passed in
52.44 seconds**, also without CUDA initialization. The combined receipts cover
251 CPU cases. The sole pytest warning was the existing anyio assertion-rewrite
warning. This proves the tested CPU subset, not public reference conditioning.

## Remaining option implementation table

| Shared option | Current behavior | Feasibility / implementation needed |
|---|---|---|
| `train_text_encoder` | Public Full, LoRA, ReLoRA and native Control decoder training | Already wired; Vision is not included in this flag. Separate lifecycle tests cover save/resume and generation restoration. |
| `use_reference_images` | Public for Full/LoRA/ReLoRA/native Control | Dedicated reference encoder, image-prefix/DeepStack, dataset and preview/generation transport are implemented; each later receipt specifies its acceptance scope. |
| `train_vision_encoder` | Public dense Vision updates for Full with references; frozen in LoRA/ReLoRA/Control | Dedicated Vision optimizer/LR, bundle, EMA and continuation have bounded CPU evidence in iris_3b_full_vision_training_test.py. Official-weight compositions remain separate. |
| `vision_encoder_path` | Nonempty values rejected | Define an explicit Qwen-compatible tower/processor contract. Existing shared loading accepts SigLIP2 only for SD1.5/SDXL; passing an Iris path into it is not sufficient. |
| `gradient_routing_ve` | Public Full/LoRA/ReLoRA/native Control with references | Batch-wide decoder freezing retains Vision/RGB/Control gradients; MNT, sigma-null, checkpointing and resume policy have CPU evidence in IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md. Worker/GPU/owner UI remain pending. |
| `vision_encoder_lr` | Preserved but dormant without a Vision component | Full owns a real independent Vision optimizer group; the central default is reused. Frozen-Vision methods have no trainable Vision group. |
| `train_image_encoder` / `image_encoder_lr` | Training flag rejected; LR dormant | No native separate component; evaluate an explicit conditioning extension rather than treating the Iris patch embedder as a new encoder. |
| VAE bundle/override/tiling/swap | Native RGB model has no codec; active requests rejected | Ordinary VAE options have no native component. Pixel-to-codec migration would change architecture/objective/artifacts and remains a separate unimplemented extension, not a proven impossibility. |

Generation Style/Guide/Control mechanisms and diagnostic sample reference paths
are independent features. None constitutes Vision/reference conditioning training.
The exhaustive central-default table remains
[IRIS_3B_TRAINING_OPTION_CENSUS.md](../guides/IRIS_3B_TRAINING_OPTION_CENSUS.md).

## Ranked implementation plan and interactions

1. **Encoder/conditioning contract:** retain the full multimodal model only for
   declared reference-capable packages; preserve the existing no-reference
   decoder path exactly. Use the native system/caption/suffix template, an
   image-prefix-aware processor, 3D positions and DeepStack. Select only the same
   caption/suffix hidden layers for Iris. Validate token/pixel budgets and image
   counts before movement. Hooks:
   [IrisTextEncoder](../../backend/core/models/iris_3b/text_encoder.py:6),
   [loader](../../backend/core/models/iris_3b/loader.py),
   [conditioning identity](../../backend/core/models/iris_3b/conditioning_contract.py:61).
2. **Batch and null semantics:** carry ordered per-item images through shared
   dataset and Iris `encode_prompts`/`train_step`, then actual preview and public
   generation. Retain native encoding for rows without references. Record the
   unconditional policy explicitly in artifacts; candidate CFG policy drops
   both caption and reference conditioning on unconditional rows. Negative
   prompts and reference-only/null cases need independent oracles before API
   exposure. Hooks:
   [encode_prompts](../../backend/core/training/ops/iris_3b_ops.py),
   [shared training loop](../../backend/core/training/base_trainer.py),
   [generation backend](../../backend/core/pipeline_backends/iris_3b.py).
3. **Artifacts before public flags:** bind tokenizer, processor resize/crop/
   normalization, tower weights/config, image order, hidden selectors and null
   policy in a versioned conditioning identity. Bundle the required Vision
   tensors with dense decoder checkpoints; define Vision adapter namespaces,
   complete receipt membership and generation restoration. Validate the entire
   bundle before any component mutates. Existing decoder-only bundles remain
   valid. Hooks:
   [text artifacts](../../backend/core/models/iris_3b/text_artifacts.py),
   [Control conditioning contract](../../backend/core/models/iris_3b/conditioning_contract.py).
4. **Trainable ownership:** Full and Control can own dense Vision, while LoRA and
   ReLoRA require explicit Vision adapter/merge support or a documented dense
   companion policy. Preserve disjoint optimizer/LR groups, pending gradients,
   EMA selection and exact RNG/optimizer continuation. Do not declare parity on
   the basis of a single backward. Existing Full/LoRA/Control/ReLoRA TE tests
   provide lifecycle fixtures to extend.
5. **Memory, API and frontend:** frozen Vision may be staged for live encoding;
   trainable Vision cannot be silently offloaded or cached as detached outputs.
   Extend conditioning cache keys with image content/processor/weights identity.
   Pair checkpoint recomputation with gradient/ownership tests; test adapter
   gradients, cancellation/cleanup, swap and compile at real method boundaries.
   The current CPU checkpointing prototype does not accept swap, compile or
   adapter compositions. Iris U-net topology lives downstream in the denoiser,
   but its actual composition still requires output/gradient/resume evidence.
   Change OpenAPI before exposing flags; use central defaults. Enable the
   capability-driven training UI only after the public runner, save/resume and
   generation paths are implemented; preserve state on model/method switches.

Attention work grows with the image-prefix token count; tokens are derived from
processed image grids and spatial merging, not Iris's patch16 grid. This route
adds a Vision tower, longer decoder sequences, trainable state and artifact disk
cost. No GPU timing, VRAM estimate or reference-quality gain is claimed without
official-weight measurement. Owner frontend build/type-check/browser acceptance
and physical CUDA verification remain separate requirements.

## Validation hardening in this slice

Raw component flags now require actual booleans, and `vision_encoder_path`
requires a string or null. Iris load hooks validate raw configuration before
combining constructor/config flags, preventing false-like malformed values from
being masked by `or`. The default and disabled flags retain native text training.
Public strict true/false refusal is exercised for Full, LoRA, ReLoRA and Control;
raw constructor loading tests cover Full/LoRA. Unsupported features remain
unimplemented rather than silently ignored. API fields/defaults are unchanged.

Frontend static review: reference-image controls are capability-gated and hidden
for Iris; unsupported state is reset. Vision path/training/routing submission is
currently SD1.5/SDXL-only. Those branches must change together with the future
Iris public contract; the CPU prototype alone does not justify enabling controls.
No frontend build/type-check was run, as required by repository instructions.

Public routing follow-up (2026-10-12): [IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md](IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md) supersedes the
previous routing-refusal boundary. Prototype evidence above remains historical;
worker/GPU and broader compositions are separate gates.
