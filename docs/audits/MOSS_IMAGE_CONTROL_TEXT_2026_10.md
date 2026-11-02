# MOSS native Control + Qwen adapters (2026-10-18)

Native MOSS Control now accepts `train_text_encoder=true`. The Control residuals
and Qwen language Linear adapters receive separate optimizer groups and learning
rates. The DiT, VAE, Qwen base weights, vision tower, embeddings and norms remain
frozen. Existing LoRA/LoHa/LoKr/floating DoRA capability pairs are reused; Control
without TE ownership still rejects extended adapter algorithms.

| Surface | CPU acceptance | Remaining boundary |
|---|---|---|
| Qwen adapters | LoRA/LoHa/LoKr and floating DoRA, independent text_encoder_lr | Packed Qwen DoRA refused; Full/ReLoRA TE ownership pending |
| Packed/mixed precision | ConvRot Qwen additive variants, BF16/checkpointing, finite FP32 masters | Combined GPU memory/throughput unverified |
| Continuation | Both parameter sets and optimizer state, ordinary and MNT2/GAS4 partial accumulation with CFG dropout/guidance | Frozen DiT/Qwen/tokenizer, declared latent identity, scope, algorithm and precision must match |
| Equipped body | Residual/parent/hybrid frozen body, actual PNG previews; outpaint crop-mask training | Combined GPU/block-swap and quality unverified |
| Pixel REPA | Actual projector changes, sidecar and joint weight continuation with tiny frozen CPU teacher | Official teacher/weight GPU acceptance pending |
| Public API | ASGI POST/GET/PUT, YAML and preflight; emitted settings enter an actual CPU trainer via the same runner conversion | No live owner server/worker was started |
| Generation | Embedded text application, explicit override/disable/window, single application and cleanup for all four variants | Owner interactive acceptance and official-weight quality pending |

## Artifact and inference semantics

One atomically replaced native Control safetensors file contains its existing
FP32 residual tensors and the canonical Qwen adapter tensors. The optional
`moss_control_text=language-adapters-v1` marker declares those tensors; TE-only
layout/target checks, finite-value checks and ordinary Control body validation
remain strict. No companion text file, duplicated frozen model or separate
checkpoint retention rule is required. Existing Control-only files remain valid.

Generation automatically adds each selected joint artifact's Qwen branch once,
at strength1 over the whole generation. This is a global prompt conditioner:
Control's residual strength, half-open step range and MMB weights continue to
control only the residual module. A zero-strength Control adds no automatic TE.
Identical Control artifact paths do not duplicate the automatic TE branch.

An explicit entry in the existing `loras` list for that artifact overrides its
automatic text entry. Set `apply_to_unet=false` and choose `strength`,
`step_range`, QTE weights or `apply_to_text_encoder=false`. Text windows use the
existing pre-encoded state timeline and its cache invalidation. The actual
metadata records automatic text entries with `scope=global`; Control artifact
hashes retain normal provenance. No new request fields/defaults were added.

## Training and restore contract

Control's network block retains the common rank/alpha/dtype/algorithm/decomposition
and options fields. A shared mapping moves them into the actual Control trainer,
and GET/PUT preserves them. The UI offers the existing low-rank controls only
for the relevant MOSS Control/TE combination and keeps the body checkbox frozen.
Request construction preserves a restored text recipe while model discovery is
still pending. Defaults remain in `backend/api/param_defaults.py`.

Conditional Qwen features are live; MNT recomputes their graph. Guidance-null
teachers encode the current weights without gradients, temporarily use eval
mode and restore all prior modes. Neither run-start feature caching nor a
separate mutable base conditioner is substituted for the trained branches.

Exact restore validates the frozen source identity and declared base-latent
identity, component scope, adapter specification, complete tensor names, shapes,
finite values and alpha. Text changes are prepared before the live Control is
replaced; failed text restoration rolls back text tensors too. Native Control
conditioning recipes and REPA sidecars keep their existing validation.

A fresh `controlnet_pretrained_path` load may transfer a joint artifact to a
compatible frozen base without importing optimizer progress. Exact resume still
requires the original base. Joint pretrained artifacts currently require TE
ownership; inheriting their text branches frozen for Control-only updates remains
a separate pending port. Control-only pretrained files may initialize fresh TE
branches when TE ownership is enabled.

## Verification receipt

The broad CPU regression passed **246 cases**. Final joint-Control, generic
adapter-contract and Control preview staging acceptance passed **144 cases**;
these runs overlap and are not summed as distinct tests. The dedicated joint
Control suite contains **43 cases**. A final four-case API-to-CPU-trainer run
verifies the shared network mapping after its extraction.

Frontend helpers: **28 passed**, including evaluation of the actual request
expressions during delayed model discovery. TrainingConfig TSX syntax is checked;
owner build/type-check and interactive acceptance remain pending. Changed backend
Python files compile and API/trainer modules import with CUDA initialization
stubbed. Every CPU harness asserts CUDA remains uninitialized. No servers were
started or restarted.

See the structured receipt（非公開証跡）, current
[implementation table](../guides/MOSS_IMAGE_DESIGN.md) and
[option census](../reference/validation/moss_training_options_2026-10.md).


The later [frozen text acceptance](MOSS_IMAGE_CONTROL_FROZEN_TEXT_2026_10.md)
supersedes the frozen-inheritance pending boundary above. Full/ReLoRA ownership
and combined official/GPU acceptance remain pending.
