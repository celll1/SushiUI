# Iris hybrid packed Control swap numerical continuation (2026-10-12)

The actual public Standard/LLLite constructor path now has hybrid numeric
continuation evidence with all four packed formats. Eight CPU cases extend the
existing native/residual/native-folded continuation test; they do not replace
its gradient, optimizer or RNG assertions.

A continuous run goes to step4 and retains the complete step2 bundle. A new
public constructor in a different output directory resumes that explicit step2
checkpoint and goes to step4. The test verifies:

- Control and REPA projector tensor states, complete optimizer state and scheduler
  state match with the existing floating bound rtol0/atol3e-7. Integer tensors
  and non-tensor values match exactly.
- Python and PyTorch RNG states match exactly; optimizer restoration occurs once
  and returns true. The resumed step4 Control checkpoint is complete.
- All frozen base tensor bytes stay unchanged through continuous and resumed
  runs, including inherited hybrid spatial/skip state and packed planes.
- Configured crop and SNR/Energy regularizers actually execute with positive
  contributions. MNT2/GAS2, CPU-prefetch text and four fixed regions are active.
- Six blocks are streamed through real mutable CPU rings. Standard uses both
  base and branch conductors; LLLite uses the frozen base conductor. Transfer
  acquisition counters advance and no engine remains active after completion.

The source fixture now genuinely creates the inherited hybrid layout, rather
than passing a profile label over a residual base. This source fixture correction
was committed with the prior hybrid swap integration. Its configuration and
strict Control base/topology contract are reused here.

Verification: repository virtualenv py_compile and real production API imports
with CUDA initialization stubs; eight tests pass,24 existing profile cases are
not rerun in this targeted command. CUDA remains uninitialized. Owner run176
was active, and main stayed at7d24f293. No frontend/API/default contract changes
are introduced by this receipt.

This supersedes the earlier hybrid packed Control numeric-continuation pending
note. Physical CUDA transfers/ring reuse, official-weight quality and resource
measurements, owner build/type-check/browser and other combinations remain
pending; CPU transfer rings emulate the CUDA admission/device contract.
