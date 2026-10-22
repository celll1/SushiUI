# MOSS 2D Parent mean/detail phase acceptance

The dedicated `codex/moss-image` branch now supports independent mean/detail
phase regions inside MOSS residual and hybrid 2D Parent image lattices. This
extends the original phase port; it does not change Anima's Parent boundary.

## Execution and ownership

Parent recursion preserves `context_image_first` alongside the explicit rotary
token axis. Phase execution transports the coarse Parent RoPE to its fine image
grid before native attention, then repeats each coarse caption token four times
and aggregates the four outputs. This retains the pretrained coarse image/text
attention mass. The saved Parent caption-copy policy, including rational and
shrinking grids, remains intact at entry and exit. New phase input gains start
at zero; converted prediction preservation is numerical within the existing
FP32/BF16/FP16 phase tolerances, not a universal exact or image-quality guarantee.

The existing depth preview/conversion/fitting/publication job accepts
`phase_regions` on these sources and saves the complete topology and gates.
Full training updates gates. Equipped LoRA/ReLoRA/Control keep source gates
frozen and bind the source topology. Fresh phase adapter configuration remains
refused. Temporal Parent, other architecture Parent ports, nested phase,
teacher replay, phase/compact overlap and compressed-skip replay remain refused.

Phase native blocks, hidden states, attention and FFNs execute on the fine grid.
This has a different cost from compact fine-state ResNets. No performance or
quality benefit is established by CPU numerical acceptance. No defaults, request
fields, training ownership policy or parameter shapes change. OpenAPI and the
conversion editor describe the expanded MOSS combination.

## Verification

Final Parent phase suite: **89 passed**, exit 0. The broader shared/MOSS run
had **262 passed and 8 failed**; all failures were the 3:1 caption-count fixture
corrected and rerun in the final suite. Latest evidence by JUnit case identity
covers **291 unique passing cases**, with no unresolved failure or skip.
See the CPU receipt（非公開証跡）.

`moss_image_parent_phase_test.py` covers residual/hybrid, five Parent ratios
(1:2, 3:4, 3:2, 2:1, 3:1), FP32/BF16/FP16 and checkpointing on/off. It checks
ragged captions, source/RNG preservation, learned phase gains, strict tensor and
prediction reload, and actual native caption-token counts. An independent
RoPE oracle repeats captured coarse rows/columns and caption tokens directly;
it does not call the product transport helper.

Integration cases exercise public CPU preview/fitting/publish/reload, offline
fitting and phase-gate remapping, ConvRot FP32/BF16/FP16 reload, real Full updates and
EMA/pending continuation, frozen LoRA/ReLoRA/Control gate inheritance, and all
four methods' exact reference-image continuation with frozen/live Qwen.
Streaming generation composes LoRA, Control, NAG and masked/outpaint corrections.
Actual CPU AOT output and parameter gradients are compared with eager execution.
Partition tests compare predictions, REPA features, input/text/time gradients
and every parameter gradient with independent tile graphs, including learned
phase gates and Parent fine inputs.

The initial integration fixture reused a compact-only weight initializer and
failed before its phase partition oracle. It now initializes phase parameters.
The first Full fixture supplied an unequipped source to Parent `inherit`; the
corrected fixture saves the requested phase topology before constructing the
trainer. The remaining partition failures were a coarse-only REPA receipt
expectation after all numerical/gradient comparisons passed. The shared test
fixture now expects the fine grid inside phase regions. Failed logs remain.
The first 3:1 caption-count assertion assumed one coarse copy per token; the
existing Parent policy keeps two copies there. The corrected oracle derives
the fourfold phase caption count from the source block, while checking the
physical image grid independently. No output or gradient tolerances were
increased to pass these corrections.

Backend checks compile changed Python files and import real API/trainer modules
with CUDA initialization triggers stubbed, asserting CUDA remains uninitialized.
Frontend source review covers topology types, schema/default transport, preview,
start/use/cancel paths, stale-result guards and errors. Contract tests: 63 pass;
type-check: zero diagnostics; isolated production build: exit 0 using installed
dependencies. Browser interaction and official-weight GPU quality, memory and
speed remain pending. Servers and production model storage are untouched.

## Probe lifecycle

All synthetic/build roots belong to `codex-moss-parent-phase-20261021` and are
registered in the main checkout's ignored shared ledger before creation.
Configuration, source, tokenizer/input assets, logs and JUnit reports are retained.
Before owner-authorized synthetic tensor/build cleanup, embedded checkpoint and
optimizer metadata are copied under
`<PRIVATE_PATH>` together with source diffs.
Fresh path/link/stat/hash and live-process checks guard individual-file removal;
protected regular-file hashes must still match after deletion.

Cleanup completed: **2,507 files / 5,569,673,165 logical bytes** removed across
six registered roots. All 3,734 protected paths remain and 3,733 regular-file
hashes match. Remaining payload is 19,573,025 bytes. Safetensor metadata from
1,732 files and optimizer metadata from 627 files were read successfully before
deletion. The shared ledger is refreshed with all six roots `cleaned`.
Official model weights, production artifacts and other agents' roots were not
deletion candidates.
