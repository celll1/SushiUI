# Iris full-frame hybrid Block Swap CPU audit (2026-10-12)

Full/LoRA and inherited Standard/LLLite hybrid Block Swap now work with region
training disabled. Full-frame execution uses the existing host-gradient
accumulation context used by region fallback, keeping streamed weights fixed
through each backward and preserving accumulated gradients for the conventional
optimizer update. Resident spatial/skip parameters retain ordinary gradients.
The full-image objective is used and no region profile is created.

The runtime dispatch resolves the loaded topology, including implicit checkpoint
inheritance. Standard Control preflight inspects only checkpoint headers when
swap is active, distinguishing inherited hybrid accumulation from native/residual
Standard's fused update requirement. The latter policy is retained. Hybrid
optimizer setup refuses nonzero groups and existing fused/GPU-only optimizer
names before parameter-group/factory setup; this is not a before-model-load
optimizer selection check. Adafactor is included in that refusal because the
shared Block Swap optimizer route installs fused hooks for it. CUDA, gradient
checkpointing, mutable H2D/D2H and a conventional CPU-capable optimizer remain
required. Encoder replay, ReLoRA swap and folded hybrid graphs remain refused.

## Evidence

The full-frame test module has28 cases:

- Full/LoRA floating MNT2/GAS2 continuous/resumed updates (two cases).
- Four packed formats × Full/LoRA (eight cases): six streamed blocks, explicit
  Full materialization or frozen LoRA bytes, crop/SNR/Energy calls, artifact
  generation/rollback and optimizer continuation.
- Four packed formats × Standard/LLLite (eight cases): public constructor,
  REPA/crop/SNR/Energy, six streamed blocks, explicit step2 cross-directory resume
  to4 versus continuous step4. Control/projector/optimizer/scheduler retain the
  existing floating bound3e-7; Python/PyTorch RNG and base bytes are exact.
- Eight optimizer refusal cases prove failure before parameter/factory setup.
- Two public Full/LoRA request→YAML→checkpoint preflight→edit cases preserve
  disabled region state, topology, memory flags and explicit AdamW selection.

A combined full-frame/region-hybrid/Control-memory/shared-rewiring run passes110
cases. The final all-format Control subset passes8 (two overlap the combined
run), covering116 unique successful cases. Changed backend files pass py_compile
and real imports with CUDA-init stubs; CUDA remains uninitialized. Mutable CPU
rings emulate CUDA admission/device placement, not physical transfers.

Frontend resolves explicit specs or matching current path/method inspection of
inherited topology. Stale, incomplete or foreign inspection does not imply
hybrid swap. Zero-group recovery and optimizer guidance now cover full-frame
hybrid as well as regions; schema/loading guards and unrelated recipe fields are
preserved. Actual helper/TSX callback checks pass18 cases, including inherited
and stale state, inactive/invalid counts and readiness. Types, defaults,
inspection cancellation/errors/retry, save validation and edit paths receive
static review. No owner-only build/type-check is run by the agent.

OpenAPI and runtime field descriptions record the new scope, including the
previously stale blocks_to_swap description. The option census remains387 fields.
Earlier standalone non-region hybrid swap refusals are superseded. Official CUDA,
memory/speed, EMA/reference combinations and owner UI/build remain pending.
Owner run176 was active; main stayed at7d24f293 with its existing cache.
