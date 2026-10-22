# MOSS inherited FP32 execution combinations

2026-10-20, `codex/moss-image`, after `04ed4ec78`.

## Accepted CPU scope

The existing inherited-materialization implementation is exercised with CPU
checkpoint-input offload, the CPU fallback of pinned checkpoint mode, frozen
H2D-only Block Swap, native/Parent partitions and actual AOT Autograd compilation.
No production path, API option or default is changed by this follow-up. The
numerical/run-state acceptance below replaces part of the previously untested
execution combinations; it does not establish hardware memory or speed benefits.

The real ordinary-LoRA runs start from cumulative materialized ConvRot ReLoRA
exports, load the same initial factors and FP32 bases, and keep DiT/caption/Qwen
ownership. For each accepted case, an eager resident reference uses the same
partition geometry and noise/data seed. Each trainer is constructed immediately
before its run so constructor seeding yields the same noise sequence.

| Scope | Execution case | Optimizer |
|---|---|---|
| dit_bridge | cpu | adamw |
| joint | pinned | adamw |
| dit_bridge | swap | adamw |
| joint | swap | adafactor |
| text | swap | adamw |
| dit_bridge | partition_swap | adafactor |
| joint | partition_swap | adamw |
| dit_bridge | aot | adamw |
| joint | partition_aot | adamw |
| joint | partition_swap_aot | adamw |
| dit_bridge | parent_swap | adamw |
| joint | parent_partition_swap | adafactor |

`swap` uses three of four physical joint blocks, one slot and the real shared
transfer engine with CPU storage/stream simulation. `partition` selects fixed
two-region execution; its reference has the same local attention geometry.
`parent` selects an equipped Parent source and 128px training geometry. `cpu`
uses real saved-tensor pack/unpack hooks; `pinned` exercises the real CPU fallback
and does not allocate pinned CUDA transfer buffers. `aot` uses PyTorch's actual
`aot_eager` backend, including backward, with compiler errors unsuppressed.

## Evidence and invariants

The test module `backend/tests/moss_image_materialized_lora_execution_test.py`
compares actual learning against the resident reference at every saved model
weight, every optimizer state tensor and EMA shadow/cadence. MNT2/GAS3 across
six inner steps produces two optimizer updates. It then removes the initializer,
resumes step2 pending state and compares the continued run to uninterrupted
execution again. The saved materialization contract must remain identical.

The frozen conductor must select physical blocks1/2/3, perform nonzero logical
H2D copying and zero D2H writeback, and keep every CPU master byte unchanged.
Trainable leaves must stay outside the transferred tensor inventory. No transfer
lease may remain active, including after explicit cleanup.

Checkpoint-input modes must execute nonempty saved-tensor unpack hooks. Compiled
cases must build real AOT graphs and execute every declared block without eager
fallback or `_orig_mod` state keys. Streamed compilation retains its v2 recipe
and explicitly disables CUDA graphs and weight freezing.

Two negative cases change checkpoint-input storage or partition execution while
resuming the initialized run. The saved runtime recipe must refuse before any
model update and leave both DiT and Qwen tensors unchanged. These refusal checks
also run with the initializer already removed.

The initial smoke attempt was deliberately interrupted after source review found
that constructing both trainers before either run would give different global
noise sequences. No numerical acceptance is claimed from that attempt. The
fixture now trains each reference before constructing the compared trainer.
The first refusal tests successfully rejected the changed recipes and preserved
weights, but their final cleanup assertion read a trainer attribute already
cleared by normal teardown. They now retain the actual conductor objects before
training and verify those same objects after rejection; no rejection or weight
invariant is removed.

Final CPU regression: **45 passed** (14 new cases, including twelve accepted
combinations and two refusals, plus31 existing inherited-materialization cases),
zero failed/skipped, exit0. Changed Python compile and guarded real imports pass;
the option census tool also compiles and imports successfully.

Final results and source references are recorded in
machine evidence（非公開証跡）. The CPU
runner compiles changed Python, imports the real route/trainer stack under the
`AGENTS.md` guards and asserts CUDA remains uninitialized. Existing Adafactor
scheduler-wrapper and pytest deprecation warnings are not suppressed.

No frontend source changed; type-check/build and live-browser checks are not
rerun for this tests/docs-only follow-up. The prior milestone's frontend
acceptance remains historical evidence, not a new result.

## Remaining acceptance

This is CPU numerical and lifecycle acceptance with transfer simulation, not
physical H2D/pinned-stream ordering, GPU memory/speed, CUDA compiler/kernel or
quality acceptance. Real Inductor, alternate dtypes, FP8 mixtures and unlisted
execution combinations remain unaccepted. Source optimizer/runtime/ReLoRA history
migration remains outside the weights-only initializer contract. The detailed
option census remains409 top-level defaults /449 rows.

Main remains `31d89e2e4`. No deployed weight or server lifecycle is changed.
