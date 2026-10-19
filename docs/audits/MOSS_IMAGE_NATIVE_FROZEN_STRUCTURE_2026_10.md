# MOSS native frozen-structure ReLoRA

This follow-up removes the new-structure DiT-ownership restriction recorded in
[MOSS native ReLoRA](MOSS_IMAGE_NATIVE_RELORA_2026_10.md). Native residual,
gated, hybrid and gated-hybrid configurations can retain a fixed DiT while
training caption adapters, Qwen language adapters, or both. ReLoRA remains
ordinary LoRA with FP32 weights/training/factors and mixed precision disabled.

## Implementation

The loader records whether the source has an equipped topology before configure
or resume installs one. Native configured runs carry their complete gate/hybrid
payloads even when `train_unet=false`. These payloads are frozen, absent from
optimizer/EMA ownership, and excluded from Linear merges and resets. Caption
and Qwen adapter ownership is unchanged. Pure residual Qwen-only runs retain
the static topology in metadata despite having no structural weight tensors.

Existing frozen-graph runtime recipes bind the original source, topology and
scope. Native resume retains the configured graph and fixed payloads. Equipped
sources retain inheritance and their earlier payload contract. No new API
fields or defaults were introduced. OpenAPI documents the behavior and includes
`moss_native_frozen_structure_relora`; the training UI explains frozen ownership.

Applying a structural adapter on a native base requires U-Net application,
including text-only factors that were trained through the declared graph.
Disabling it refuses before graph installation; the model remains usable.
Gate/hybrid payloads retain strength-one and no step/block modulation rules.
Parent configuration and equipped-source edits remain Full-training workflows.

## CPU verification scope

`moss_image_native_frozen_structure_test.py` covers all four profiles with
caption-only, Qwen-only and joint caption/Qwen roles (12 cases), six selected
INT8 ConvRot/materialized-source combinations, and two default automatic-seed
continuations. MNT2/GAS3 training crosses merges and resumes a step-four pending
checkpoint through step ten. Model and Qwen tensors, optimizer moments and EMA
state/cadence match uninterrupted execution bit for bit. Frozen DiT tensors and
payloads remain identical and outside optimizer state/groups. Saved cumulative
adapters reproduce the trained prediction on the native source; release restores
base tensors, storage pointers and output exactly.

`moss_image_native_frozen_structure_contract_test.py` covers four actual ASGI
create/params/edit/YAML paths with temporary databases, followed by six-step
CPU learning probes and generation. The API creation/edit budget is separate
from the probe budget. Four negative generation cases disable U-Net application,
verify refusal without state/pointer/output changes, then apply successfully.
These are in-process handlers; no live queued server job is claimed. A separate
42-layer fixture parses the new OpenAPI example, applies its implicit preset,
trains caption/Qwen with the DiT fixed, and generates from the saved adapter. Five
resume-refusal cases cover changed ownership, missing gates/hybrid payloads and
changed original frozen weights, including a pure residual Qwen-only graph.

Final CPU verification: **228 passed, 0 failed, 0 skipped**, including **34 new**
cases. Frontend contracts: **203 passed**; standalone type-check and isolated
production build both exited 0. Existing pytest rewrite/Pydantic deprecation and
Anima CPU-autocast warnings remain; no tolerance or compiler gates were relaxed.
Source hashes, commands and separate frontend check results are
recorded in machine-readable evidence（非公開証跡）.
Backend verification includes py_compile and guarded real API/trainer imports.
CUDA remains uninitialized. No model deployment or server lifecycle action is
part of this follow-up. Main was reviewed through `bd1c3f094`: its latest
Parent learned-path audit and diagnostic scripts propose analytical initialization,
with no new production initializer to port in that increment.

## Remaining acceptance

Official-weight GPU quality, physical transfers, memory/speed and live browser
acceptance remain pending. The tests do not establish unlisted optimizer,
FP8, global-summary, partition/depth, calibrated-codec, refiner or streaming
cross-products. BF16 ReLoRA and LoHa/LoKr/DoRA dense merges remain unsupported.
