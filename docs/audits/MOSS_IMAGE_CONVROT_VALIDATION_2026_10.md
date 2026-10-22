# MOSS ConvRot validation acceptance

Date: 2026-10-21. Branch: `codex/moss-image`.

## Change and numerical boundary

The native CPU shard converter now uses `quantize_verified_weight` for both
DiT and Qwen. It verifies CPU source geometry/dtype/finite values, INT8 code
shape, FP32 positive finite row scales, decoded FP32 geometry and finite values,
and a finite relative L2 reconstruction error no greater than 0.05 before
placing a layer in the candidate state. Deterministic FP32 rotation, 256-wide
groups, eligibility rules, markers and existing checkpoint execution contracts
are unchanged.

The previous FP32 reduction produced `inf/inf = NaN` for a finite random weight
scaled by 1e20; `NaN > 0.05` is false, so that audit could pass. FP64 norm
reductions now produce a finite measured error. The denominator has no epsilon
floor: a tiny nonzero source must satisfy the same relative error gate as an
ordinary source. Exactly zero source/reconstruction has zero error; nonzero
reconstruction from a zero source is rejected. Nonfinite reconstruction cannot
reach the numeric threshold check.

This is an offline-conversion correction and a reusable layer validator.
Generation-time conversion of floating DiT/Qwen is still pending. Its public
capability must remain disabled until component-wide preflight, partial-failure
and cancellation receipts, persistent one-way conversion, checkpoint-owned
layout refusal, override/residency ownership and adapter compatibility have
CPU acceptance. Shared mixed INT8/e4m3 conversion is not the native MOSS
ConvRot format. Already deployed Base/SFT weights were not rewritten.

## Verification

The focused suite covers actual FP32/FP16/BF16 codes/scales against the existing
quantizer, zero/ordinary/large inputs, an independent FP64 oracle, malformed
source/payload/reconstruction, tiny and zero-source rejection, and both actual
DiT/Qwen eligibility inventories. A bad second layer leaves neither a final
output nor a partial file; source hashes are unchanged. Successful protected
floating tensors are byte-equal, and existing destinations are not overwritten.
Existing native and real Qwen reload/gradient tests are included.

No GPU, full official-weight CPU load, server lifecycle or dependency installation
is used. The implementation does not change API parameters/defaults, frontend
or OpenAPI. Browser and official-weight GPU quality/performance remain pending.
Committed main `97108ad9e` was rechecked read-only; in-progress working-tree changes are recorded below.
## Final result and diagnostic history

The focused conversion/native/Qwen run passed 68 cases. The broader
LoRA/ReLoRA/Full/Control/offload run passed 251 of 256 cases. All five failures
also reproduced with the original HEAD converter in a separate process:
Control stubs lacked `config`; the exact-paste fixture inherited the newer
24-pixel feather default; and the ReLoRA gate still expected the now-supported
MOSS `configure` mode to fail. The fixtures now state their intended configuration
explicitly, and configure is a positive case while no-owner and foreign-architecture
refusals remain checked. These are test corrections, not new product permissions.

Final acceptance passes all 116 cases, including 40 new numeric/publication
cases. An intermediate added tiny-source assertion incorrectly expected the
real quantizer to erase tiny values; it preserves them. That assertion now
compares the actual relative error to an independent FP64 oracle. Injected
tiny-source corruption is still refused. Diagnostic failures and baseline logs
are retained; no tolerance or compiler gate was relaxed.

Changed Python files pass py_compile, actual API/trainer imports and CPU tests
with CUDA uninitialized before and after the run. Diff whitespace checks pass.
No frontend code/contracts changed; frontend type/build/browser were not rerun
for this backend conversion correction. Validation logs, XML results, before/after
converter source, SSOT defaults and fixture sources are preserved with hashes
under ignored main `local/moss-convrot-validation-20261021/`.
## Artifact cleanup and main follow-up

Fresh owner-scoped dry-run and hash/link/process checks removed 2,506 synthetic
weight/state files totaling 4,401,955,303 logical bytes. All 3,829 protected
configuration/source/input/log/report files remain and their hashes match.
Five roots retain 14,395,343 bytes. Metadata from 1,967 valid embedded headers
is preserved; three deliberately malformed fixture headers are recorded as such.
The shared ignored inventory/CSV, manifests, process snapshot and final measurements
are retained. Deployed weights, worktrees and shared dependencies were preserved.

Committed main remains `97108ad9e`. At final inspection its working tree also
contained new uncommitted Anima fresh-clean initialization changes: offline
readout calibration, sample prediction setup and fresh-swap legacy-policy
restrictions in shared channel/spatial helpers. Those in-progress edits were
read only and left untouched. Their eventual shared effect on MOSS must be
reviewed when a stable commit is available; this conversion-validation commit
does not port or claim acceptance for them.
