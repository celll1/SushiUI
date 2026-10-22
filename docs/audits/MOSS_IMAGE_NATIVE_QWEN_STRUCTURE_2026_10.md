# MOSS Qwen-only adapters on native U-Net structures

> The BF16 DoRA and materialized packed-seed boundaries below are superseded
> by the [packed/precision follow-up](MOSS_IMAGE_NATIVE_QWEN_PACKED_2026_10.md).

Ordinary LoRA/LoHa/LoKr and floating-base DoRA now retain a configured native
residual, gated, hybrid or gated-hybrid structure while training only Qwen
language adapters (`train_unet=false`, `train_adapter=false`). This follows
[frozen native ReLoRA](MOSS_IMAGE_NATIVE_FROZEN_STRUCTURE_2026_10.md).

## Fix

The CPU reproducer found an empty full-module payload set for a native hybrid
Qwen-only run. The graph was configured, but complete hybrid weights were not
registered for saving. Native carrier detection was restricted to ReLoRA, so
ordinary Qwen-only adapters could omit gates/hybrid weights or static topology.

Carrier detection now applies to the MOSS adapter class for both methods.
Ordinary native carriers register complete frozen gate/hybrid payloads and retain
static topology metadata even when no DiT/caption factors are present. Existing
registration freezes the payloads and excludes them from optimizer/EMA ownership.
Equipped-source detection and existing Parent/inheritance rules are unchanged.
No shared architecture policy, API field or default was changed. OpenAPI adds
`moss_native_qwen_structure_lora`; the training form explains fixed ownership
and generation requirements. Native structural adapters require U-Net application;
gate/hybrid payloads retain strength-one and no step/block window restrictions.

## CPU acceptance

- 16 FP32 cases: four structures times LoRA, LoHa, LoKr and floating DoRA.
- Eight selected packed DiT/Qwen or BF16 cases. BF16 uses FP32 factors.
- 12 floating FP32 weights-only seeds: all four structures, cumulative ReLoRA
  into fresh ordinary LoRA/ReLoRA, and ordinary LoRA into fresh ReLoRA.
- Four actual ASGI create/params/edit/YAML paths with temporary databases and
  subsequent CPU learning/generation probes; one actual 42-layer BF16 fixture
  validates the OpenAPI example and implicit gated preset.

Ordinary cases retain an entirely frozen DiT, text-only optimizer groups, and
unchanged structural tensors without optimizer state. MNT2/GAS3 continuation from
a pending step-two checkpoint reproduces transformer/Qwen weights, optimizer
moments and EMA state/cadence bit for bit. Generation reproduces the trained
prediction (bit-exact for tested BF16) and release restores original tensors,
storage pointers and output exactly. Floating cumulative seeds require no old
merged-base companion, start with fresh counters/history, copy exact payloads,
and later resume after deleting the seed. Initializer cases compare model/EMA
continuation; optimizer-moment comparison is established by ordinary cases.

Public create/edit budgets and fixed small learning probes are separate; these
are in-process ASGI handlers, not live queued server jobs. The preset test checks
its graph/scope/dtype while using small fixture ranks and learning budgets.
Backend checks include py_compile and guarded real API/trainer imports. CUDA
remains uninitialized. Source hashes, final counts, commands and frontend results
are in machine-readable evidence（非公開証跡）.

Final verification: **137 passed, 0 failed, 0 skipped**, including **41 new**
cases. Frontend contracts: **203 passed**; standalone type-check and isolated
production build both exited 0. Existing pytest rewrite, Pydantic deprecation,
Adafactor scheduler and SWIG warnings remain; tolerances and compiler gates
were not relaxed.

## Boundaries

Official-weight GPU quality, physical transfer/memory/speed and live browser
acceptance remain pending. BF16 DoRA, FP16/AMP, packed cross-method initializers,
other optimizers, partition/offload/compile/codec/global/refiner combinations are
not established here. ReLoRA keeps its FP32 ordinary-LoRA contract. No deployment
or server lifecycle action occurred. Main remains `bd1c3f094`; the latest Parent
change is an audit/proposal rather than a new production initializer to port.
