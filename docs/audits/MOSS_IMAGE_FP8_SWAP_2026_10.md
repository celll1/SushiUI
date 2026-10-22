# MOSS frozen FP8 training block swap

Updated 2026-10-19 on `codex/moss-image`.

Frozen FP8 LoRA/Control training now accepts `blocks_to_swap` with
`block_swap_h2d_only=true`. Native FP8 codes, FP32 row scales and biases, and
other frozen joint-block tensors use the existing dtype-separated transfer
layout. Trainable adapter/structural leaves stay resident. The frozen engine
performs no dirty D2H writeback. Mutable FP8 block swap is still refused before
model loading; automatic ConvRot execution remains required.

The existing runtime recipe already binds both the FP8 source/function and
frozen-swap ownership/block count. No new public parameter or default is added.
Control itself stays resident and FP32. Qwen follows its existing precision and
conditioning residency policy. ReLoRA and Full FP8 remain outside the frozen-base
contract, and DiT DoRA remains refused; floating-Qwen Control text DoRA retains
its existing support.

CPU validation uses the real conductor, dtype layouts, transfer engine, hooks,
checkpoint replay and optimizers, with device transfers/streams replaced by
host-backed operations. It establishes CPU ownership/replay behavior, not CUDA
DMA, concurrency safety, pinned-memory performance, peak VRAM or throughput.
Official-weight image quality and GPU acceptance remain pending. The original
native DiT linear functions are row-scaled FP8 decoded for arithmetic; this is
not evidence for a fused FP8 GPU kernel.

The frontend retains schema defaults, controlled selection, explicit clearing,
edit/preset/request transport and existing validation errors. The explanatory
text now directs FP8 block-swap users to H2D-only mode. Static syntax and contract
checks do not replace owner semantic typecheck/build/browser acceptance.

The full integration goal remains active; other option cross-products and the
remaining implementation boundaries retain their existing audit status.
## CPU acceptance matrix

`backend/tests/moss_image_fp8_swap_test.py` passes 77 focused cases:

- 48 resident-versus-streamed forward and every input/model-gradient comparisons:
  E4M3FN/E5M2, FP32/BF16 arithmetic, native/parent-hybrid/recomputed-hybrid,
  one/two slots, full-frame/complete-coverage partition execution.
- Eight actual LoRA/Control training continuations with both FP8 types and
  floating/decoded-ConvRot sources; recomputed hybrid and partition/global
  summaries, live Qwen, MNT2/GAS3 pending gradients and EMA.
- Four public API/create/edit/YAML/actual-worker paths for both FP8 types/methods.
- Four LoHa/LoKr native/text training continuations on packed parent grids and
  one Control floating-Qwen DoRA continuation.
- Four explicit mutable-swap pre-load refusals and four PNG-preview/changed
  frozen-ownership continuation refusals across both methods/FP8 types.
- Four actual FP8 LoRA TREAD continuations on packed parent grids, both FP8
  types and full-frame/partition execution.

Frozen CPU masters and raw FP8 code bytes remain unchanged; trainable leaves are
excluded from managed ownership, no dirty D2H bytes are recorded, and conductor
cleanup releases active slots. Existing oracle tolerances remain 4e-6 absolute /
3e-4 relative for FP32 and .005 / .04 for BF16; optimizer/model/EMA continuation
uses 1e-6. These tests do not establish whole-model FP8 or CUDA correctness.

## Corrected continuation evidence

The inherited frozen-swap integration helper copied only `run_step_000002*`,
which omitted Control's `run_lllite_step_000002.safetensors`. A Control run could
start from scratch and reproduce final weights under the fixed seed. The helper
now copies every step-2 artifact and requires Control's loaded-checkpoint path
to name that adapter. The new changed-runtime test exposed the missing resume;
all focused continuation evidence above was rerun after the fix. Existing
non-FP8 integration cases are rerun with the corrected helper as well.
Other Control suites that already copied both artifact families are unaffected.

## Frontend and static review

H2D-only now inherits `trainingDefaults.block_swap_h2d_only`; an explicit false
still overrides a served true. The new executable control-expression contract
covers both served defaults and explicit values. Frontend tests pass 79 cases;
the changed TSX source passes syntax transpilation. API defaults, optional FP8
typing, selector/clear actions, method visibility, edit/preset transport and
existing submit/cancel/error paths were reviewed. Owner semantic typecheck,
production build and browser acceptance remain pending.

Changed Python files pass explicit `py_compile`; the changed production module
imports successfully with CUDA initialization stubbed. CUDA remains uninitialized.
A stale boundary test also still expected LoRA TREAD to refuse frozen swap,
although the later depth/full-frame streaming implementation accepts it. The
boundary now accepts LoRA and keeps Control depth transforms refused. The four
new FP8 TREAD continuation cases exercise this existing capability rather than
changing its production validation rules.
Final acceptance: 77 focused cases plus 186 existing regression cases passed
(263 distinct pytest nodes), with no skips. The complete non-FP8 frozen-swap
integration matrix passed with the corrected Control checkpoint-copying helper.
Frontend contracts: 79 passed; changed TSX syntax: no diagnostics. Five changed
Python files compile, the changed production module imports, and CUDA remains
uninitialized. The 407-top-level / 447-row option census is updated without
changing its scope or hiding shared/unexhausted entries.

Machine-readable evidence（非公開証跡） records case IDs,
log hashes and source hashes. GPU execution/quality, owner frontend semantic
checks and the stated remaining implementation boundaries are not accepted by
this CPU result.
Follow-up: ordinary mutable adapter slots now also accept frozen FP8 bases with
fused/grouped optimizers; see [mutable-slot audit](MOSS_IMAGE_FP8_MUTABLE_SWAP_2026_10.md).
It also corrects Control worker constructor omissions and strengthens public
acceptance to require a live conductor. Earlier Control public/config tests
alone did not establish that the requested streaming actually ran.