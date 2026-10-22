# Iris reference encoder CPU foundation (2026-10-11)

Later internal bundle restoration is recorded in [the artifact audit](IRIS_3B_REFERENCE_ARTIFACT_CPU_AUDIT_2026_10.md).
The boundary below describes this earlier encoder slice; public wiring remains pending.

## Current boundary

[IrisReferenceTextEncoder](../../backend/core/models/iris_3b/reference_encoder.py)
implements actual local image preprocessing and Qwen3-VL image-prefix encoding.
This is production encoder code, exercised directly with real local processor
assets and weights. It is not yet selected by the public generation or training
loader. `use_reference_images`, `train_vision_encoder`, `vision_encoder_path` and
`gradient_routing_ve` remain refused by the public Iris training contract.
Artifact, dataset, runner, preview/generation and frontend integration remain
required; the full user objective is active.

The preceding
[feasibility assessment](IRIS_3B_VISION_REFERENCE_FEASIBILITY_2026_10.md)
established the tensor/gradient route. This slice replaces prepared-patch-only
experiments with actual saved/reloaded tokenizer, image processor and Qwen
weights. Reference-conditioned image quality and official GPU cost are unmeasured.

## Implemented encoder contract

| Surface | Implementation and evidence | Remaining boundary |
|---|---|---|
| Local loading | Existing dense Qwen header inspection; local-only AutoProcessor and Qwen loading; one model load retains the shared multimodal parent and discards the unused LM head | No public reference-package selection or bundled Vision restoration |
| No-reference calls | Delegate the original native batched `_run`; absent/empty reference rows match native encoder states and masks exactly in the fixture | Official-tokenizer/GPU numerical acceptance is separate |
| Reference rows | Ordered PIL image lists per caption; owned RGB copies; processor image placeholders and grids; 3D Qwen positions and active DeepStack through the containing model | Public upload/sidecar transport and efficient batched multimodal grouping pending |
| Iris output | Keep native caption budget/suffix, selected hidden layers, fixed `[B,L,N,D]` states and mask; last-hidden-state mode supported | New conditioning recipe not yet serialized in a complete checkpoint |
| Mixed batch | No-reference rows use the language decoder; reference rows use the multimodal parent; gradients remain connected through concatenation | Shared MNT/GAS/dropout/cache exposure ownership pending |
| Null/negative | Existing `null()` calls text-only encoding, dropping both reference and caption conditioning for empty null | Public reference/negative/CFG composition pending |
| Input budgets | Positive explicit token budget, model context-capacity bound, image count/type/size checks, supported processor grid prediction before RGB copying/preprocessing, authoritative postprocessing grid/token/context checks before any Qwen row forward | No universal preprocessor prediction guarantee; final guard is authoritative for processors without the prediction helper |
| Failure/cancellation | Preflight all rows before forward; cancellation before work and after forward; restore the previous Qwen `rope_deltas` object on completion, exception and cancellation | Public operation cancellation and transfer ownership pending |
| Semantic recipe | Versioned native-text + processor + Vision config + special IDs + ordered-prefix/null/token-budget declaration and deterministic SHA-256 | Weight identity, strict parser, bundled tensors and complete receipt membership pending |
| Training foundation | Actual Iris RGB flow loss reaches language decoder and optional dense Vision gradients; checkpointing on/off; frozen Iris and frozen Vision ownership checked | Full/LoRA/ReLoRA/Control optimizer, EMA, save/resume and adapters not wired for Vision |

Native loading still keeps only the language decoder. The vendored Qwen encoder
has one optional component-retention hook; ordinary Iris construction does not
retain Vision or change native text numerics. The new class does not load a second
4B decoder. Its `decoder` is the parent's language model and its `vision` is the
parent's visual model. The entire parent moves together when this foundation's
`to(device)` is used; separate live training staging remains to be implemented.

`max_reference_tokens` is an explicit construction argument, not a new public
API default. No central defaults, REST fields, OpenAPI schema, supported flags
or frontend controls have been added in this slice. Vision can be made trainable
explicitly by its future owner; the constructor freezes both components.

## Real CPU verification

[iris_3b_reference_encoder_test.py](../../backend/tests/iris_3b_reference_encoder_test.py)
contains **27 cases** using tiny real Qwen weights, an active DeepStack tap and
saved/reloaded actual Transformers processors/tokenizer. The independent oracle
builds placeholder IDs and caption/suffix/mask directly, runs the full Qwen model,
and slices its hidden states without invoking the new encoder's packing/selection
helpers. It confirms exact equality for the tested geometry and image order.

Evidence includes multiple RGB/RGBA references (source images unchanged), changed
reference order, native/no-reference equality, mixed rows, truncation accounting,
masked padding, last-layer mode, real RGB flow backward, checkpointing on/off,
Vision frozen/trainable, no Iris gradients, single local model load, missing
processor assets, dense/header mismatch, processor geometry/tokenizer mismatch,
late-row and context/token-budget refusal before Qwen work, preprocessor budget
refusal, cancellation after Vision and subsequent exact request output, injected
post-Vision failure, and prior rope-state restoration. The semantic recipe hash
changes with normalization and token-budget settings, while ignoring Vision
weight dtype and transient source/version fields in the semantic declaration.
Nonempty null/negative text remains exactly native in the fixture.

The first test pass had **14 successes and one fixture failure**: current
Transformers may embed processor settings in `processor_config.json`, so removing
only separate `*preprocessor*json` files did not remove the processor. The missing
asset fixture now removes both forms; valid embedded assets remain supported.
This was not a production encoder failure, and that run is not a success receipt.

Final combined receipt: **92 passed in 18.13 seconds**, comprising the 27 encoder
cases, preceding Vision feasibility tests, existing native Qwen override tests,
dense decoder artifact restoration and decoder adapter tests. Backend/test
`py_compile` and actual API/reference-encoder imports passed. CUDA was not
initialized. The sole final warning was the existing anyio pytest rewrite warning.
The installed execution source is Transformers 5.17.0 and Torch 2.10.0+cu130.
No physical CUDA, official-weight image quality, speed/VRAM, swap/compile/adapter
reference compositions or owner UI/build/type-check acceptance is claimed.

## Next integration work

1. Declare and strictly validate the reference recipe in artifacts; own Vision
   weights/processor identity, preserve dense decoder and native legacy bundles,
   and validate every component before restore. Include Vision in checkpoint
   capacity, complete receipts, EMA and pending-gradient/optimizer restoration.
2. Route ordered dataset sidecars and mixed exposures to this encoder in shared
   Iris training; preserve CFG dropout/negative policy and live trainable paths.
   Extend all four public method lifecycles and independent Vision LR/ownership.
3. Restore the same conditioned components for actual preview and generation;
   extend image transport, cache identity, adapters, cancellation, transfer,
   residual/hybrid topology and compile tests at the real request boundaries.
4. Update OpenAPI/capabilities and the frontend together after those paths are
   implemented. Current static UI review still finds Iris reference controls
   capability-gated and Vision submission restricted to SD1.5/SDXL. No new
   control should be enabled on the basis of this encoder-only receipt.

The exhaustive current option table is
[IRIS_3B_TRAINING_OPTION_CENSUS.md](../guides/IRIS_3B_TRAINING_OPTION_CENSUS.md).
It retains the public refusal status and adds this foundation evidence without
promoting the features to implemented public training.
