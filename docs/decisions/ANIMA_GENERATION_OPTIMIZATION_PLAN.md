# Anima generation optimization plan

Implement on `codex/anima-generation-optimization`, based on the completed matched run185 profile. Production run185 stays running throughout CPU preparation.

## Scope and ownership

- CFG batch: shared tensor-only packing helper; Anima-specific admission and sampler wiring for txt2img/img2img/inpaint. Opt-in; admit only equal conditioning geometries, no branch-specific wrappers/style/cache/partition/alignment extensions. Never pad silently. Report fallback reason. One prepacked condition persists per request so fixed-KV caching remains useful.
- Pointwise fusion: shared inference-only, request-scoped dispatcher for AdaLN pointwise modulation and gated residuals; Anima block call sites own placement. Compile only these small functions with precision-cast emulation and FMA disabled, no CUDA graphs or weights captured. Compilation failure reports fallback to eager. Training and gradients always use eager. Compare actual BF16/FP32 outputs, including saved U-Net modules.
- Keep-hot allocator reuse: shared guarded cache-trim policy; Anima stage boundaries retain only allocator workspaces under valid opt-in hot residency and sufficient free headroom. No tensor cache or global allocator patch. Errors, cancellation, changed models, explicit release and training handoff keep existing full release paths.
- Three explicit API/UI options, defaults OFF until GPU evidence supports changing them. Defaults remain centralized; OpenAPI, all generation transports, queues and PNG metadata stay in sync. Other architectures retain behavior; shared helpers have no implicit activation.

## Gates

1. Commit this plan before implementation. Inventory local evidence/GPU/compiler/build roots before output creation.
2. CPU tests: B1/B2 condition packing/order/shape mismatch, all sampler modes, unsupported compositions, grad bypass, FP32/BF16/FP16 eager identity, compiler failure/finally restoration, hot trim guard/error/release, API/UI contract. Compile changed backend files and real-import with CUDA initialization stubbed. Frontend static/type/isolated build if controls change.
3. One GPU reservation after CPU readiness. Snapshot current production params, sample config, YAML, model/optimizer/state hashes. Stop normally once, confirm all production children exited; never launch a second GPU owner.
4. Group native Anima and current run185 topology at 512/1024/1536, fixed prompt/seed, FA2 BF16, 16 Euler steps, KV on: baseline, each option, combined; warmup separately, repeated alternating order; record first-call compile time, total/denoise/VAE wall time, allocated/reserved VRAM, final latent and image differences, fallbacks and lifecycle. Additional img2img/inpaint and cancel/release smoke checks bounded to existing structures. Nonzero differences are explicitly numerical changes, not exact equality. No channels-last or SDPA substitution.
5. Adopt only supported optimizations; defaults require repeatable gain, bounded memory and output evidence. Preserve all failed attempt logs. Original production settings are never replaced by probe settings.
6. Resume once from protected original state and verify >=2 actual finite-loss updates, 942 named optimizer tensors restored/0 fresh and unchanged params/sample/YAML. Prepare docs/receipts, review latest parallel main without touching owner dirty files, integrate tested commits safely and commit final evidence. No backend restart while production runs.

## Acceptance status

Plan committed before implementation (a6fe90fd5). Implementation/API/UI complete. CPU94+12subtests, frontend81 contracts/type-check/isolated build pass. Native/run18590 primary GPU rows plus img2img/inpaint/cancel/release and64 small-operation diagnostics pass. All three defaults remain OFF. The shared explicit release boundary was extended for scheduler tensors and cuBLAS workspaces after the physical probe exposed their ownership; completed timings are preserved by SHA. Main publication and original-setting production recovery are complete: step 53278 -> 53282, finite loss, 942 optimizer tensors restored / 0 fresh, unchanged params/sample/YAML. See the acceptance audit and sanitized receipt.
