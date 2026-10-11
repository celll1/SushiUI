# Iris Spectrum CPU implementation audit

Date: 2026-10-11. Base `3b2d1c2f`; isolated `codex/iris-3b` worktree.
Main remains `7d24f293`. Owner training run 176 was confirmed running;
verification keeps CUDA uninitialized.

| Surface | Implementation and CPU verification target | Remaining gate |
|---|---|---|
| Public option | Served Spectrum capability, existing all-panel acceleration controls and request serialization | Live worktree API and owner browser/build |
| Numerical method | Shared Chebyshev/ridge output forecaster before Iris CFG | Official-weight quality and speed |
| Samplers | Euler, Heun and DPM++2M; separate Heun correction history | CUDA and longer trajectories |
| CFG/NAG | Separate histories for changing CFG batch layouts and NAG activation | Full combinations and official weights |
| img2img/inpaint/outpaint | Effective trajectory length, masks and exact known-pixel preservation | Owner image workflows |
| LoRA | Activation identity includes all parsed adapters; changes discard history and restart real warmup | Larger adapter stacks |
| Rewired/packed model | Actual INT8 residual and hybrid native generation retains structure | Official-weight CUDA |
| Guarded combinations | ControlNet and untracked conditioning use actual passes with warnings | Future safe acceleration with those controls |
| Mode and length | Block request resolves to output; short trajectory uses actual passes with warnings | Deep block-mode forecasting is not implemented |
| Lifecycle | Request-local histories; cancellation also checked when a forward is skipped | Owner cancellation flow |

GPU quality/speed and build/type-check are not implied by fewer tiny-model
CPU forwards. Block-mode behavior follows the shared DiT output-mode policy;
Iris U-net structures do not change that numerical boundary. FBCache remains
unsupported until it has its own native block-cache integration.

## Verification receipts

The first process accidentally received 1024px generation defaults from the
fixture's parameter merge. A read-only py-spy stack confirmed it was our CPU
test executing native attention. That process alone was stopped; the fixture
now imports only Spectrum defaults, retaining its intended tiny dimensions.

The corrected focused run reported 49 passed and four fixture failures. Two
NAG assertions expected a nonexistent batch of one: its initial no-CFG pass
contains the extra NAG row, so observed native batches are two and three.
Two cleanup assertions treated ControlNet manager records as modules; they
now read the existing `module` record field. Production behavior was unchanged
by these corrections.

Final wide acceptance: **217 passed**, 25.76 seconds, across Spectrum,
shared capability consistency, GEMM/UI contracts, generation, DiT/text runtime
quantization, ControlNet, NAG and schedule tests. The actual Node frontend
contract has seven passing cases; no frontend build/type-check was run.

Final boundary acceptance: **82 passed**, 12.19 seconds, including all 33
Spectrum cases, untracked live-conditioning guard, native solver parity,
training previews and scheduled conditioning. No case was skipped.
Changed backend files compiled and imported; OpenAPI parsed. CUDA stayed
uninitialized. The 385-option training census remains synchronized.

Frontend static review confirms all four panels derive Spectrum visibility
from the served capability, retain existing central defaults/state transfer,
and use their existing generation/cancellation/error paths. Owner browser,
build/type-check, live worktree HTTP, and official-weight GPU quality/speed
remain pending. CPU forward-count reduction is not a GPU speed measurement.
