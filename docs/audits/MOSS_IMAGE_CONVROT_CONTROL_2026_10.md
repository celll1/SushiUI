# MOSS Control ConvRot execution

Baseline `b4fdfbb97`, branch `codex/moss-image`. This supersedes the Control override refusal in earlier ConvRot audits. No new API field or default.

## Implementation

Native Control accepts explicit `dequant`, `transient_bf16`, `cached_bf16` and `prefetch_bf16`. Optimized modes retain the shared packed-DiT/CUDA/BF16 requirements; cached modes refuse Block Swap and transient supports conventional H2D-only streaming. Full and ReLoRA overrides remain refused. FP8 with an explicit ConvRot policy remains refused. Both bare and inherited frozen-refiner sources retain their existing ownership contracts; Control and optional Qwen adapters own updates, never the base/refiner.

Setup configures the existing frozen autograd path before loading an initialization/resume artifact. The Control owns a copied `moss_convrot_base_forward` declaration. Save, standalone reload/resave, weights-only initialization and normal resume validate it. Changed-function artifacts refuse before Control/text tensors are restored; pending optimizer/runtime recipes include the existing function declaration. Backward caches remain non-persistent. Normal exit, training failure, failed initialization and failed resume release prefetch resources.

Generation uses the shared `CompositeAdapterLayer` base executor with per-Control strength/window predicates. Outside the configured window, at zero per-entry strength or after cleanup the source function returns. Registration is required for declared Control execution; copied bindings detect post-install declaration drift before joint layers. Failed registration rolls back. Removing Control requests preserves independently owned LoRA requests. FP8 and explicit ConvRot requests refuse before Control installation. Native/declared LoRA and Control files must agree on one function at preflight; incompatible mixed functions refuse even if their windows do not overlap. Legacy no-override requests keep their previous behavior.

Control TE adapters retain their existing global automatic application. If the TE artifact has a declared ConvRot request, that request can remain active outside the spatial Control window. This is distinct from a Control-only window. The usual explicit LoRA override and text scope rules remain.

Control records and the sampling receipt report the selected base function and targets in generation metadata, including PNG metadata. The UI exposes MOSS Control mode/cache controls, preserves SSOT defaults/presets and retains stale-override reset controls for unsupported methods. Submission, cancellation and error propagation follow their existing paths.

## Verification boundary

CPU kernels and host transfers use `moss_image_convrot_cpu_backend.py`, executing the real frozen autograd nodes with a deliberate optimized-forward offset. This proves update ownership, wiring and restoration; it does not prove physical CUDA kernels, DMA/overlap, memory/speed or official-weight quality.

The new suite exercises actual Control training with live Qwen, Native/Parent-hybrid, refiner present/absent, partitions, EMA, MNT2/GAS3 pending continuation, PNG previews, trained Control reload and generation, transient H2D streaming, changed-function resume refusal, active windows/zero strength, preflight conflicts, declaration drift, failed registration, mixed LoRA cleanup, prefetch finally and malformed-save refusal. Public create/edit/YAML and frontend source contracts/type/build are separate evidence. **77 new contract cases + 3 actual API/YAML worker cases + 236 existing regression cases = 316 passing CPU cases**, zero failures/skips. Earlier successful 46/62/73-case expansion runs remain in the lineage and are not double-counted. LoRA graph oracles explicitly declare the raw Control training function; their dense references remain native. See machine-readable receipt（非公開証跡）. Frontend contracts: **309 passed**; type-check: exit 0, zero diagnostics; isolated production build: exit 0. The OpenAPI Control example also validates through the actual request class. No browser acceptance.

Remaining: official-weight physical GPU numerics/quality and DMA/VRAM/speed; browser interaction; optimized Full/ReLoRA and unlisted codec/algebra/topology/residency products. The overall integration goal remains active.

## Probe lifecycle

After all verification jobs were terminal, owner-authorized cleanup removed 6,668 synthetic/build files (6,020,994,082 bytes) from the two registered roots. All 8,795 protected paths remain; 8,794 protected files retain their exact hashes. Configuration, source, logs, build trace and input assets remain. Safetensors headers (4,113) and optimizer non-tensor/scalar metadata (2,408) were preserved with zero unreadable records. The shared local inventory was refreshed and marked cleaned; 66,341,376 logical bytes remain. Logs, source/baseline snapshots, runner and lifecycle scripts remain in the ignored main-checkout `local/moss-convrot-control-20261021/`. Official models, worktrees, shared dependencies and other sessions were excluded.
