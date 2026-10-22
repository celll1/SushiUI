# MOSS Qwen language LoRA acceptance (2026-10-18)

## Delivered scope

The public LoRA method accepts `train_text_encoder=true`, independently of
`train_unet` and `train_adapter`. The single Qwen conditioner uses
`text_encoder_lr`; the shared trainer forces live prompt encoding for trainable
text features. No new API parameters or defaults were introduced. OpenAPI and
method-scoped capability discovery describe the same boundary.

| Feature | Acceptance | Boundary |
|---|---|---|
| Qwen language Linear adapters | CPU updates with actual tiny Qwen3.5 GDN/full-attention layers | Vision, embeddings and norms frozen |
| LoRA / LoHa / LoKr / DoRA | TE-only and joint DiT/caption update, save/reload | DoRA requires floating targeted components |
| Packed Qwen | Additive LoRA/LoHa/LoKr, checkpoint off/on | Quantized DoRA refused |
| BF16 mixed precision | Dense/packed additive adapters with checkpointing, finite FP32 adapter updates | CUDA and official-weight throughput/quality unverified |
| Continuation | All four variants, TE-only/joint, ordinary and MNT2/GAS4 with CFG dropout and guidance blend | Frozen base/tokenizer, ownership, topology and precision must match |
| U-Net ownership | Residual, gated, hybrid and parent-hybrid TE-only training and resume | Frozen structural payload omitted; current body preserved |
| Generation | Shared reversible adapter session before prompt encoding, component toggles, QTE block weights | TE uses full step range; dynamic TE step windows refused |
| Public API | Create/edit/get/YAML TE-only recipes for all four variants | Full/ReLoRA/Control TE ownership refused |
| Frontend | Ownership/LR preset transport, explicit request LR, TE-only QTE graph; helper tests and TSX syntax | Owner build/type-check and interactive acceptance pending |

## Persistence and numerical contract

Virtual targets are `text_encoder.language_model.layers.N.*`, stored with the
existing reversible path codec in `moss_lora_layout=paths-v2`. Existing DiT-only
artifacts remain paths-v1. QTE00, QTE01, etc. are independent from DiT MMB and
caption TREF block weights. TE-only files carry no DiT topology or hybrid payload;
mixed/forged TE-only structural files are refused. The existing shared base-latent
identity contract still applies; this change does not grant arbitrary VAE portability.

Exact continuation binds streaming SHA256 digests of the saved frozen DiT,
Qwen component and tokenizer files, plus component ownership. Runtime recipes
also bind topology and precision settings. The digest contains no absolute paths.
Incompatible state is refused rather than silently resetting optimizer ownership.

Guidance-null teachers encode the current Qwen empty prompt under no-grad/eval
and restore every module's prior mode. They never reuse a run-start embedding
while Qwen adapters are changing. Conditional features retain their gradients
through the frozen denoiser, including frozen packed Linear execution. Other
architectures retain their existing frozen-TE guidance policy.

Generation installs both components through the shared adapter session and
releases them together. A TE-only adapter preserves the already loaded DiT's
U-Net topology. TE strength is fixed during one-shot prompt encoding; non-full
step windows are explicitly refused when applying its text component.

## Verification

The focused suite `backend/tests/moss_image_text_training_test.py` contains
65 CPU cases covering actual updates, frozen weights, component ownership,
checkpointed packed gradients, BF16 master weights, public API transport,
reversible generation, strict continuation and block inspection.

Frontend helper verification: 27 passed across MOSS training and edit-preservation
suites. TrainingConfig and LoRASelector pass TypeScript transpile syntax checks;
this is not a frontend type-check or build. The broad CPU regression matrix passed 503 cases with 34 CUDA skips; two
additional TE-only/joint PNG preview cases passed separately. One existing
classification-census test was deselected after reproducing its stale registry
expectation: its builder list omits both MOSS and Ming. Its source and registry
are unchanged from the base commit; this pre-existing failure is not counted as
a pass. Backend verification includes changed-file
compilation and real API/trainer imports with CUDA initialization stubbed;
CUDA remains uninitialized. No servers were started or restarted.


Structured counts, test selection and the excluded census source identities are
in the verification receipt（非公開証跡）. No official
Qwen weights were trained in this CPU acceptance matrix. Dataset convergence,
GPU memory/speed and full-size prompt quality remain unaccepted.


The later [text-window acceptance](MOSS_IMAGE_TEXT_WINDOWS_2026_10.md) supersedes
this audit's full-step-only generation boundary. Its training-method ownership
boundaries remain unchanged.


The later [joint Control/text acceptance](MOSS_IMAGE_CONTROL_TEXT_2026_10.md)
supersedes the Control text-ownership refusal recorded here. Full/ReLoRA text
ownership remains pending.
