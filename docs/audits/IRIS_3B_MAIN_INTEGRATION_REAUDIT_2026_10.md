# Iris-3B main integration re-audit, 2026-10-14

Verdict: **ready for main integration within the verified CPU/API scope**.
The original Iris head was `81f24aac`; the implementation merge incorporates
main `3a790393`. The subsequent main `43533044` adds only an Anima GPU receipt
and is incorporated without changing the validated implementation.

## Repairs

- The former 64 failing tests now reach their numerical and restoration checks:
  the Full fixture owns its encoder/config and correctly freezes its decoder;
  Control has its block-swap state; the epoch harness binds the new sidecar helper.
- All seven implementation conflicts retain Iris native RGB, Control, region and
  live-decoder teachers alongside main's shared `guidance_loss_*` settings.
  Nullable `qwen_guidance_loss_*` aliases resolve through the shared defaults.
  Iris uses the shared batch draw, including an omitted mix mode and sigma-null
  selection on its actual shifted model sigma.
- The generalized objective editor preserves Iris recovery controls, while other
  architectures cannot accidentally acquire Iris/Qwen/Ming sigma-null coupling.
- Crop loss keeps both native RGB execution and Anima's supervised-core bounds.
  Duplicate crop-loss OpenAPI fields introduced by the automatic merge are removed.
- Tests follow main's BF16 rounding policy: omitted/None enables it; explicit
  False disables it. Independent carry-bit and exact restoration checks remain.
- Shared training samples now use main's WebP/XMP filename/metadata contract.
  Iris tests retain image dimensions, ordered reference hashes/paths, CFG controls
  and live REST metadata checks. Diagnostic PNGs and source-image fixtures remain PNG.
- The generated option census and its review JSON cover all 398 current defaults.

## Verification

| Group | Result / scope |
|---|---|
| Combined implementation regression | 967 passed, 2 skipped, zero failures across 34 backend modules |
| WebP, native Control/reference samples and monitor media | 364 passed; independent scheduled/on-demand coverage below |
| Shared on-demand sample contract | 55 passed, then the remaining updated checkpoint-order assertion passed separately |
| Public CPU worker lifecycle | 2 passed: Standard and LLLite with references and a trainable decoder; ASGI create/start/stop/latest resume and downloaded XMP |
| Served frontend contracts | The actual ASGI defaults/capabilities aggregate passes all Iris Node tests, including canonical objective values and non-Iris sigma-null refusal |
| Python / schema / documentation | Changed Python compiles; production route/trainer/crop/guidance imports succeed; OpenAPI has no duplicate keys; census `--check` succeeds |

The regression set covers native flow math, Full/LoRA/ReLoRA/Control restoration,
partition gradients, guided targets, MNT/GAS, Adafactor/BF16 rounding, and the
shared guidance hooks for existing architectures. The two skipped checkpoint
cases retain their platform/fixture restrictions; they are not recorded as passes.
Numerical assertions were not relaxed to make this merge pass.

Frontend types, API contracts, defaults, request gating, cancellation/recovery and
the objective rename were reviewed statically. Owner build/type-check and rendered
browser acceptance remain separate checks. Advanced physical CUDA/Inductor and
official-weight Iris compositions retain the existing acceptance boundaries.
All agent verification used the repository venv and CPU fixtures with the CUDA
import triggers stubbed; CUDA remained uninitialized. No server or owner's run was
started, stopped or restarted, and main itself was not modified.

See [completion audit](IRIS_3B_COMPLETION_AUDIT_2026_10.md),
[implementation guide](../guides/IRIS_3B_DESIGN.md), and
[option census](../guides/IRIS_3B_TRAINING_OPTION_CENSUS.md).
