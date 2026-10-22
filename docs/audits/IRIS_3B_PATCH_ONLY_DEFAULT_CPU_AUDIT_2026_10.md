# Iris patch-only default CPU attention audit (2026-10-12)

The prior default CPU attention hybrid Full continuation gap is now closed for
its stated fixture. After the floating CPU Linear alignment repair in cefbf417,
the original composition passes the unchanged rtol0/atol3e-7 weight bound. The
production attention default and optimizer are unchanged; this receipt does not
force Math SDPA or disable MKLDNN.

A separate default-attention test module imports only the existing cpu_threads
fixture and invokes the patch-only driver. The old module's autouse Math SDPA
fixture is not active for these tests. Fourteen FP32 CPU cases cover Full/LoRA
with native, residual, hybrid, native swap, residual swap, hybrid swap and native
folded swap. Stored pixel depth remains3 while pixel.enabled=false and physical
pixel_blocks is None, exercising the real trunk-only ownership contract.

The reused driver keeps all its checks: positive crop MSE and SNR/Energy calls,
MNT2/GAS2 save2→resume4 versus continuous4-step model state, successful optimizer
restoration, clean three-of-four trunk streaming, saved Full/LoRA generation
through Euler/Heun/DPM++2M, exact zero-strength source return, exact masked known
pixels, finite outputs, sampler cancellation and adapter rollback. Sampling checks
retain rtol1e-5/atol1e-6, while continuation retains the stricter3e-7 bound. Final
optimizer-moment equality and worker/TCP/UI acceptance are not asserted by this
driver. RNG is preserved around preview checks.

Verification:45 tests pass across this default-attention module and existing
small native inspection / rewiring regressions. Changed test files compile and
real production API/training imports complete with CUDA-init stubs; CUDA stays
uninitialized. The targeted former failure passed independently first. No new
frontend/default/API contract changes are introduced in this receipt.

The prior Math SDPA receipt remains valid bounded evidence. Its default-CPU
hybrid Full gap is superseded here, and hybrid swap is now included. Physical
CUDA/BF16, official weights, packed/Control/reference/summary/decoder/EMA
compositions and owner UI/build remain pending. Owner run176 was active and
main7d24f293 with existing cache was untouched.
