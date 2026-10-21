# MOSS FP8 frozen-refiner adapter training

Resident MOSS adapters and native Control can inherit an equipped frozen refiner
while using the existing source-bound E4M3FN/E5M2 base function. Partial ReLoRA
keeps its established floating merge owners and freezes only their complement.
Refiner parameters remain floating and outside optimizer/EMA ownership; gradients
cross the current prediction and restored-grid feature branch.

The streaming refusal below is superseded for H2D-only LoRA/Control and
conventional ReLoRA merge-refresh by [the streamed follow-up](MOSS_IMAGE_STREAMED_FROZEN_REFINER_2026_10.md).

## Contract

The refiner retains its exact saved profile, codec/clock/tap manifest and weights.
`fp8_base_dtype` uses the existing row-scaled conversion of floating or decoded
ConvRot native targets; Qwen and structural/refiner payloads keep their existing
precision. A saved FP8 Full can also supply its already declared source.
LoRA/Control inherit it without a new conversion request. ReLoRA follows its
existing fresh-scope policy: requesting FP8 quantizes only frozen complements;
an omitted FP8 request may expand a serialized FP8 source to floating weights.
Adapter-managed continuation deterministically rebuilds its base-source policy
before validating the saved FP8 factor declaration and ReLoRA companion. Full
checkpoint continuation still rejects ownership/dtype changes; managed-adapter
negative tests reject changed checkpoint policies before loading saved factors.

Runtime validates original-slot FP8 target inventory, dtype, shape and frozen
storage across adapter wrappers. Configure/export additionally parse the complete
source/function declaration and verify exact code/scale/bias hashes. Export
rejects trainer/model declaration divergence. The existing refiner binding is
validated independently. FP8 conversion refreshes or removes an old ConvRot
execution inventory after replacing its native targets; stale original ConvRot
paths cannot survive in the converted model's runtime recipe.

Attach/update/resize/removal remain Full operations. Streaming, optimized ConvRot
kernels/backward caches, DiT weight decomposition and prediction caches retain their
separate refusal rules. No API parameters or defaults change. Existing FP8
selectors, OpenAPI, capability advisory and frozen-source help expose this scope.

## CPU verification

**140 new + 269 existing = 409 unique passing CPU cases**, with zero failures,
errors or skips in the final runs. See the CPU receipt（非公開証跡）.
Common UI contracts: **63 passed**; MOSS contracts: **81 passed**; semantic
type-check: **zero diagnostics**; isolated production build: **exit 0**.
The updated training census retains **410 top-level defaults / 450 nested rows**.

| Surface | New CPU cases | Scope |
|---|---:|---|
| Dense graph/gradients | 72 | Two FP8 formats, three compute precisions, native/Parent-hybrid, three additive algebras, Control on/off |
| Reference training/continuation | 24 | FP32 body LoRA/Control or partial caption ReLoRA, frozen/live Qwen, EMA, MNT2/GAS3 |
| ConvRot source conversion | 3 | Parent-hybrid LoRA/Control/ReLoRA, remaining execution targets and cold replay |
| Serialized Full source | 12 | Two formats, three methods, explicit/inherited requests, ordinary continuation and cold replay |
| Public API | 6 | Two formats, three methods, create/edit/YAML |
| Source windows | 4 | Two formats, native/Parent-hybrid, active/inactive/restored predictions |
| Runtime/export drift | 9 | Missing/changed target/storage/declaration and trainer/model divergence |
| Resume-policy guards | 10 | Managed/unmanaged scopes; changed saved policies refuse, Full restrictions stay strict |

These **140** cases cover distinct configuration paths. FP32 actual optimizer
acceptance and three-precision gradient acceptance remain separate; unlisted
algebra/optimizer/precision products and physical GPU quality/performance are pending.

Independent dense graphs decode the chosen FP8 weights into ordinary Linear
operations and explicitly assemble base prediction, restored features and refiner.
Both FP8 formats, FP32/BF16/FP16 compute, native/Parent-hybrid, LoRA/LoHa/LoKr
and Control on/off compare predictions, image/time/text gradients and every
owned adapter/Control gradient. The original quantization algorithm has separate
existing tests; these comparisons establish composition for its chosen function.

Actual FP32 runs use reference images, frozen/live Qwen, EMA and MNT2/GAS3
pending continuation. Native body LoRA/Control and partial caption ReLoRA preserve
FP8 storage and exact refiner weights. ConvRot-to-FP8 sources exercise execution
inventory cleanup. Body artifact cold generation loads the original source,
replays the saved FP8 function and compares trained predictions; session release
restores original slots/state. Serialized Full sources, explicit/inherited requests,
public API create/edit/YAML, source-window toggles and malformed/mutated ownership
or payload declarations are also covered.

Early fixture failures mishandled root-level native projections, omitted the
Control FP8 base declaration, recursively patched a source helper and explicitly
requested a mutable Control caption bridge. The added source-window fixture also
needed independent Parent models instead
of deepcopying context-hook closures; the gradient oracle now constructs its
dense comparison model independently for the same reason. Public Control
normalizes the base DiT flag to false. A pre-existing FP8 Control refusal fixture
also lacked the transformer required by refiner preflight; it now includes it.
These fixtures follow actual architecture contracts. Source bootstrap previously
rejected a valid ReLoRA adapter resume before reaching its saved-policy check;
the reconstructed source is now checked at the adapter boundary. Numerical
tolerances and Full resume restrictions remain unchanged. Failed
logs remain available. Syntax and real API/trainer imports are checked with CUDA
initialization stubbed and asserted inactive.

UI source review covers schema defaults/types, FP8 selection/clear, method scopes,
preset/edit transport, H2D sanitation and error/cancel paths. Browser interaction
and official-weight GPU quality/memory/speed remain pending. No server or package
was started, restarted, installed or upgraded.

## Probe lifecycle

Every synthetic/build root is registered to
`codex-moss-fp8-frozen-refiner-20261021` before creation. The main checkout's
ignored `local/moss-fp8-frozen-refiner-20261021/` holds configuration, source,
input assets, logs, JUnit and checkpoint/optimizer metadata. Only user-authorized
owned tensor/build candidates are removed after fresh path/link/stat/hash/process
checks, with retained paths and regular-file hashes verified afterward.

Cleanup completed across eight registered roots: **8,548 files / 13,619,916,452
logical bytes** removed. All 8,822 retained paths exist and 8,821 retained
regular-file SHA-256 hashes match. Registered retained payload is 58,626,136
bytes. The ignored archive preserves 5,694 safetensor headers and 2,706 optimizer
metadata records with no read errors. Official models, other sessions and
worktree source were not deletion candidates.
