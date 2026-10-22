# MOSS frozen FP8 complements for Full and ReLoRA

This extends `fp8_base_dtype`, whose purpose is frozen base storage. Native
update/merge targets stay floating. It does not implement an optimizer over FP8
owner weights or claim native FP8 GEMM, memory savings or quality gains on GPU.

| Surface | Implemented boundary |
|---|---|
| Ownership | Full supports a frozen caption component, a frozen DiT, BlockSkip-excluded blocks, or a TE-only run. ReLoRA keeps adapter merge targets floating, including decoded ConvRot owners; unowned input/head/time projections can remain FP8. |
| Contract | Ownership-v2 records floating native paths and each frozen source/function hash. Legacy LoRA/Control v1 hashes and layout stay unchanged. Disjoint FP8 and decoded-ConvRot execution contracts can compose. |
| Full IO | Frozen weights serialize as decoded F32 plus exact F32 row scales and biases. Load checks shape, ownership, scale set, dtype, finite values, recovered code/scale/bias hashes and exact decoded equality before replacing modules. Owned weights retain ordinary output precision. Single-file and sharded bundles are supported. |
| Fresh / resume | A fresh scope may expand frozen buffers into ordinary floating parameters; this preserves the represented function and global RNG. Exact continuation refuses changed scope or FP8/material policy. An inherited frozen Full base can retain its policy for LoRA/Control without reconversion. |
| Generation | Full loads directly with reconstructed FP8 buffers. Cumulative ReLoRA adapters replay their frozen complement and floating merges on the original native/ConvRot source; release restores source tensors. |
| INT8 export | Validate frozen FP8 payload one projection at a time, convert decoded weights, remove resume scales and active FP8 declarations, retain inert origin metadata. Preserve original training files. |
| Schedule-Free | Full training-y and evaluation-x retain the exact frozen FP8 buffers; conversion resolves the separate evaluation-x bundle. |
| API / UI | Existing nullable SSOT setting, no new defaults. Partial Full/ReLoRA selection is enabled, with the floating-owner/frozen-complement boundary explained. Create/edit/YAML transport and preset/request retention are checked. |

## Verification

**159 CPU cases and 62 Node contracts passed.** Explicit `-m py_compile` covers
9 changed Python files; 8 production modules import with CUDA uninitialized.
OpenAPI parses and all training defaults are unchanged. Frontend type-check and
isolated production build both exit 0. Accepted case IDs, source and log hashes
are recorded in `data/moss_fp8_full_cpu_2026-10.json`. CPU tests use tiny native
and packed parent-hybrid packages, live Qwen conditioning, MNT4/GAS3 continuation,
FP32/BF16/FP16 load comparisons, corrupt payload refusals, actual conversion and
generation, cumulative ReLoRA merges, and Schedule-Free evaluation output.
CUDA initialization remains stubbed and asserted false. No servers are started.

Frontend source review covers the schema-derived nullable default, existing
preset/request pass-through, explicit clearing, stale method options and server
preflight errors. Node contracts, type-check and isolated production build are
separate from browser operation, which was not performed.

Exploratory fixture failures came from ordinary low-precision weights left F32
in a direct restore fixture, duplicate ReLoRA constructor options, a LoRA-only
field asserted for Full transport, and a missing explicit packed-owner opt-in.
These were corrected to follow the production contracts; failed runs are not
included in final acceptance counts.

## Remaining work

Fully owned all-FP8 Full updates need optimizer/master-weight semantics beyond
this frozen-base option. DiT DoRA and non-auto ConvRot policies still refuse.
New mixed Full/ReLoRA FP8 streaming, inherited cross-method end-to-end matrices,
refiner-only ownership optimization, official-weight CUDA transfers,
throughput/VRAM and image-quality acceptance remain pending. Earlier LoRA/Control
FP8 slot acceptance is not evidence for these new mixed owner graphs. Other
training-option and main native-IO migration work remains in the integration
implementation table; this milestone does not close the full MOSS objective.


Subsequent conventional mixed-streaming and refiner-only/joint ownership work
has bounded CPU acceptance in [the follow-up](MOSS_IMAGE_FP8_OWNED_SWAP_2026_10.md).
Its physical CUDA and fused/grouped mixed-owner paths remain pending; the
original accepted case counts above are historical and unchanged.
