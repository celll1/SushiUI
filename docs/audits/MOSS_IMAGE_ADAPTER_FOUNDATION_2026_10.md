# MOSS adapter and full-checkpoint foundation, 2026-10-17

This is not shared-trainer or training API acceptance. The API still refuses
MOSS training until dataset/collation/optimizer/resume paths are connected and
exercised. The implementation reuses architecture-neutral adapters and checkpoint
writers; capabilities are split between the common generation/training tables.

| Surface | Evidence | Boundary |
|---|---|---|
| Ordinary LoRA | Native/ConvRot tiny models: actual AdamW updates, frozen base tensors unchanged, saved adapter reloaded through production AdapterSession with matching inference predictions, unload restores original output | Standalone adapter owner; public training loop still pending |
| Native refinement bridge | Separate `adapter` ownership/LR for initial text projection and two refinement blocks; `train_adapter` can select bridge-only | Qwen TE remains frozen; TE training not connected |
| Generation LoRA | Production manager strength0/0.8, step range, per-block weight0 and cancellation restoration | Ordinary LoRA only; LoHa/LoKr/DoRA remain refused by the capability tables |
| Header/UI | MOSS key classification, MMB/TREF/BASE block graph, architecture group/display label | Owner frontend build/type-check pending |
| Gradient checkpointing | Native joint blocks use non-reentrant checkpointing only while training with gradients; tiny plain/checkpoint output and parameter gradients match exactly | Text refinement blocks are not checkpointed yet |
| Full adapter | Actual tiny native/materialized ConvRot parameter update; frozen TE/VAE; explicit materialization required before full training | Materializing quantized weights changes the base function to floating matmul; no native original duplicate is retained |
| Full export | All model tensors restore byte-equal from single and forced-sharded checkpoints; component factory resolves saved local TE/VAE locators | FP32 CPU forward tolerance1e-6 for GEMM rounding; local component paths must remain available; optimizer/RNG/batch cursor not covered |

**91 Python tests pass**, including85 MOSS cases and6 common adapter layering
cases (plus6 subtests), with11 Node control/transport/static-review cases inside
the contract suite. Changed backend files compile and import; CPU harness asserts
CUDA stays uninitialized. Warnings are existing pytest/plugin and parsed-source
escape-sequence deprecations.

## Official-weight GPU adapter proof

Receipt（非公開証跡）: the actual packed Base
DiT ran two rank4 ordinary LoRA updates over all263 targets (42*6 main plus11 text
bridge/refinement targets). All526 parameter gradients are finite;263 are nonzero
on the first update and526 on the second. A streamed SHA256 of every frozen base
tensor is identical before/after. Reloading the saved adapter through the common
generation session reproduces the trained inference prediction exactly.

The probe uses five synthetic4096-wide conditioning tokens and a2x2 packed
latent grid (32px equivalent), synthetic target, joint-block checkpointing,
FP32 adapter masters and BF16 DiT activations. It takes13.672 seconds, with
5,468,046,336 allocated /5,737,807,872 reserved peak bytes on RTX6000 Ada.
These measurements do not describe dataset training quality, normal-resolution
memory use, TE training, optimizer resume or live training API/UI operation.
The owner's backend stayed idle and was not restarted or switched.

A significant numerical distinction is explicit: the ordinary differentiable
ConvRot fallback dequantizes weights, while inference quantizes activations too.
GPU LoRA enables the existing common frozen fused forward, with dequantized
straight-through `grad_input`, so it trains against the inference forward.
The helper falls back to dequantization for CPU fixtures; those fixtures prove
updates/frozen tensors and inference checkpoint round trips, not CPU fused parity.
The official GPU proof exercises the CUDA fused forward. No complete floating
original or duplicate official model was written by this probe.
