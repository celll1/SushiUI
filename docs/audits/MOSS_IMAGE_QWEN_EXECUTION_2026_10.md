# MOSS packed Qwen execution boundary

Baseline `92f7395a4`, branch `codex/moss-image`. CPU only; no physical GPU use, server lifecycle changes or dependency installation.

## Finding and fix

The DiT execution validator now recognizes both decoded and optimized BF16 formats. Bundled Qwen reused that validator, but its loader always configures packed language projections for decoded-weight execution. Consequently an optimized Qwen declaration could pass inspection and silently execute another function. The Qwen reader now explicitly requires the decoded format after shared schema/target validation. This is independent of the DiT format: optimized DiT support remains available, while optimized Qwen has not been implemented or accepted.

## Coverage

New tests use actual Full vision checkpoints with frozen packed language weights: FP32/BF16 compute and single/sharded files. Valid records reload with identical stored tensors and decoded execution. Invalid optimized Qwen records refuse in header inspection while the tensor-payload reader is forbidden. Existing vision Full and packed Full-text execution suites check generation, visual gradients through frozen language projections, pending-gradient continuation, EMA, export and corruption handling. Final counts, source-import checks and retention measurements are recorded after execution.

No frontend/API/default change is needed for a loader contract correction. Browser and GPU acceptance remain pending. Explicit conversion from optimized Full sources into mutable Full/ReLoRA remains separate work; changing a declaration alone cannot establish numerical equivalence.

## Visual/refiner ownership

A real combined run exposed a second issue: the local-refiner DiT ownership recipe excluded language groups but attempted to resolve Qwen visual parameters through DiT-only names, raising `KeyError` during trainer construction. It now excludes both conditioner groups; Qwen visual ownership remains in its existing component recipe and optimizer/EMA state.

Additional acceptance covers actual visual/refiner training with a frozen packed language model, all three optimized DiT modes, single/sharded Full save/reload and reference-conditioned production generation. Separate pending-gradient/MNT2/GAS3/EMA continuation cases cover all floating-DiT refiner update modes and all optimized frozen-DiT modes. Visual parameters must actually change; recipes contain only actual DiT parameters; model/optimizer/EMA state is compared after continuation.

## Results

Receipt（非公開証跡）: final single run 97 passed (20 new, 77 existing), exit 0, two existing pytest/Pydantic warnings. All changed Python compiled and real API/trainer/model imports passed; CUDA remained uninitialized. The first combined run exposed the actual visual/refiner initialization defect, which was corrected before repeating all suites. No frontend files/defaults/API fields changed, so frontend type/build checks were not repeated; browser was not run.

## Retention

Removed 1,685 owner-authorized synthetic-weight/optimizer files (4,352,826,794 logical bytes) after fresh path/link/hash/process checks. All 3,333 configuration/source/log/input/report files retained with identical hashes; the registered root retains 7,442,289 logical bytes. Source/baseline snapshots, XML/logs, 1,295 safetensor headers and 390 optimizer non-tensor/scalar metadata records are retained in ignored main-checkout `local/moss-qwen-execution-20261021`; metadata read errors were zero. The shared ledger records this root as cleaned. No production weights, other owners' artifacts, source or logs were removed.
