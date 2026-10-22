# MOSS FP8 bases with mutable adapter slots

Updated 2026-10-19 on `codex/moss-image`.

| Surface | Implemented / CPU acceptance | Boundary |
|---|---|---|
| Normal training block swap | Frozen E4M3FN/E5M2 native DiT buffers share dtype-separated slots with mutable adapter/structural parameters | Existing fused/grouped optimizer, GAS1, no-EMA and topology constraints remain; automatic ConvRot execution required |
| Independent update oracle | Resident-versus-streamed SGD weights match for LoRA/LoHa/LoKr, FP32/BF16 source/arithmetic, native/parent/CPU-skip parent-hybrid | Quantized resident comparison, not original floating quality equivalence |
| Per-parameter fused update | Actual Adafactor LoRA/Control, floating/decoded-ConvRot sources, hybrid CPU skips, live Qwen, PNG previews and checkpoint continuation | Both FP8 kinds; additional LoHa/LoKr, floating-Qwen Control DoRA and BF16 continuation cases |
| Grouped update | Actual AdamW/Adafactor LoRA/Control on packed parent grids with MNT2 and three requested groups | Full model, Control weights and all optimizer states compared after genuine step-2 resume |
| Frozen-base ownership | Code, scale and bias buffers are unchanged after training/resume; adapters update normally | LoRA slots record dirty D2H traffic; Control's entirely frozen base blocks require none |
| Effective optimizer guard | MOSS checks the actual `setup_optimizer` argument before parameter grouping/factory creation | An incompatible override now gives an actionable error before slot exhaustion; resident, H2D-only, host-gradient and non-MOSS paths retain their contracts |
| Public worker wiring | Control receives block count, pinned selector, optimizer-group count and reconstruction loss at construction | Existing SSOT defaults; earlier saved configuration alone did not prove these reached execution |
| Worker acceptance | LoRA/Control x native/E4M3FN/E5M2 x fused/grouped/H2D-only, actual SQLite/API/YAML/worker training | One real conductor required, selected groups/fused mode and reconstruction weight .25 asserted; pinned allocation is emulated on CPU |

FP8 codes remain frozen in both transfer modes. This enables mutable *adapter*
slots, not Full or ReLoRA training of FP8 base codes. DiT DoRA and non-auto
ConvRot execution remain refused. Qwen and learned auxiliary payloads retain
established precision. Existing FP8 source/function and checkpoint recipes remain
in force; no new artifact format or public default is introduced.

## Corrected Control worker evidence

The Control branch had omitted `blocks_to_swap`, `use_pinned_memory`,
`num_optimizer_groups` and `reconstruction_loss_weight` from its constructor.
The default block count could silently leave streaming inactive; nonzero group
counts instead failed the architecture's constructor/config consistency check.
The worker now passes all four values with `TRAINING_DEFAULTS` fallbacks.

Earlier Control API tests checked configuration/dispatch and completed training,
but did not require an actual conductor. New tests capture the conductor and
require the requested count/pinned/group settings, selected optimizer mode,
reconstruction coefficient and successful cleanup. Native and both FP8 variants
are covered in all three modes. Direct trainer streaming/continuation suites
that already supplied constructor arguments remain separate valid evidence.

## Scope and verification

`backend/tests/moss_image_fp8_mutable_swap_test.py` passes 82 cases:
36 SGD resident oracles, eight fused continuations, eight grouped continuations,
18 actual API/worker cases, eight optimizer-mode/early-error/non-MOSS cases and
four additional algebra/text-DoRA/BF16 fused continuations. Raw float8 codes use
exact byte comparison. The existing SGD oracle uses 2e-6 output and 3e-6 absolute /
2e-5 relative weight tolerances; continuation models and moments use 1e-6.
Frozen buffers are compared exactly. No continuation test may silently start a
fresh run in place of its step-2 checkpoint.

The real transfer layouts, hooks, checkpoint replay, optimizers and training
loops run with host-backed transfers and streams. Pinned allocation in the
public-worker matrix is replaced by ordinary CPU allocation to test the packed
layout without touching CUDA. These tests do not establish DMA, GPU scheduling,
physical pinned behavior, VRAM, throughput or official-weight image quality.
No server lifecycle operation or GPU execution was performed.

Frontend review covers schema-owned defaults, both streaming-mode explanations,
controlled selection/clear, method visibility, edit/preset/request transport and
existing error/cancellation paths. Node contracts and syntax transpilation are
separate from owner semantic typecheck/build/browser acceptance.

Main was checked through `73eee65b`; it has no new runtime U-Net change since
the previously inspected documentation update. Existing MOSS target-channel IO
and U-Net ports remain in place. The full integration goal remains active.
A legacy ordinary-swap preflight test still treated Full GAS/EMA as refused,
although the later host-gradient mode supports them. It now checks that existing
mode while retaining the mutable LoRA/Control constraints. No production
Full/GAS/EMA policy was relaxed by this test correction.
Final acceptance: 82 focused cases and 241 regression cases passed (323 distinct
CPU pytest nodes). Ten actual-CUDA hybrid cases were skipped by their CUDA guard;
17 other CUDA cases were deselected. None ran, and they do not count as CPU
acceptance. The final runtime guard, Control constructor wiring, ordinary/frozen
streaming, grouped optimizers, source-bound FP8 artifacts and all four real-worker
branches are covered by the selected regression scope.

Frontend contracts: 79 passed; changed TSX syntax: no diagnostics. Nine changed
Python files compile and all four changed production modules import with CUDA
uninitialized. The option census remains 407 top-level defaults / 447 rows,
including 39 shared/unexhausted and seven pending/refused vision/reference rows.
Machine-readable evidence（非公開証跡） contains
case IDs, skipped GPU IDs, exclusion counts, log hashes and source hashes.
Owner frontend semantic/build/browser checks and GPU acceptance remain pending.