# MOSS Full refiner-only ConvRot

Baseline `6c6e41169`, branch `codex/moss-image`. CPU-only verification; no server lifecycle, dependency installation or physical GPU use.

## Implementation

Full may use explicit dequant/transient/cached/prefetched ConvRot while `latent_refiner` is attach/inherit, mode is `refiner_only` and every non-refiner DiT parameter is frozen. Optional Qwen ownership remains independent. Optimized modes require packed weights, CUDA and BF16 weights/training; cached modes refuse Block Swap, while transient supports the existing frozen H2D route. FP32 refiner masters are preserved by the existing refiner `_apply` contract. Training-finally releases the shared prefetch cache.

Optimized Full files declare `convrot-bf16-kernel-v1` under `moss_dit_execution`, paired with the existing `moss_convrot_base_forward` function/target record. The loader validates schema, dtype and declaration agreement before reading tensor payloads. It restores gradient-capable frozen kernel execution. Source/default Auto resolves to the saved function for compatible Full/LoRA/Control training; it does not silently reset to decoded math. Backward caches are not serialized. Full save/resume and source formats retain strict runtime recipes, including pending gradients.

Old `convrot-decoded-weight-v1` files retain their decoded behavior and dtype contract. Explicit dequant Full can save/restart decoded execution, and floating dequant does not emit an empty packed declaration. An optimized source refuses mutable Full ownership or ReLoRA; these require separate conversion and continuation acceptance. Other codec/decoder/precision/optimizer migration products remain separate.

## Verification boundary

CPU substitutes execute the real frozen autograd nodes and host transfer protocol. Optimized forward adds a deliberate +0.03125 offset, so accidental decoded execution cannot pass the oracle. Independently constructed dense models use decoded BF16 weights plus an explicit offset and ordinary autograd to compare input/time/text and refiner gradients. The independent construction avoids copying Parent forward-context hooks.

New tests cover Native/Parent-hybrid, all optimized modes, refiner FP32 storage, live Qwen, complete/partitioned execution, EMA, MNT2/GAS3 pending Auto continuation, Full save/reload and prediction parity, transient H2D streaming, malformed header refusal before tensor IO, explicit decoded and floating sources, actual public workers, and subsequent LoRA/Control Auto inheritance. Initial failures identified an incorrect cached-mode validation branch and a copied Parent test context; both were corrected. Final results and fixture corrections are recorded in the companion receipt after verification.

Frontend review covers defaults, source/preset restoration, Full refiner-only eligibility, cache geometry and stale-override clearing. Contracts/type/build and browser results are recorded separately. No browser or physical CUDA kernel/DMA/overlap/VRAM/speed/official-quality acceptance is claimed. The broader integration goal remains active.

## Acceptance results

Machine-readable receipt（非公開証跡）: 313 distinct CPU cases passed (67 new and 246 existing); this is a reconciliation of three passing runs, not one combined run. Final 64 and lifecycle-final 34 overlap by 31 cases. Existing regression ran before the new-format-only activation guards and admission-order adjustment. All changed Python compiled and real API/trainer/model/adapter/tool imports passed with CUDA uninitialized. The new OpenAPI example parsed and validated through the actual request model.

Source activation hooks reject non-BF16 inputs before packed execution. Explicit dequant clears those hooks after admission; failed admission preserves them. Success and failure paths release prefetch state. Production-pipeline PNG metadata and cancellation restore were exercised on CPU. Two earlier ownership-refusal fixtures omitted bundled VAE configuration and were corrected to reach their intended guard.

Frontend contracts: 309 passed; type-check exit 0 with zero diagnostics; isolated production build exit 0. Source review covered defaults, API contracts, source/preset restoration, eligibility, cache geometry, stale overrides and unchanged cancellation/error handling. Browser and physical GPU acceptance remain pending.

## Retention

Synthetic weights and isolated build payloads are owner-authorized deletion candidates. Configuration, source snapshots, logs/XML, trace, safetensor headers and optimizer non-tensor/scalar metadata are retained under ignored main-checkout `local/moss-full-convrot-20261021` and the registered probe roots. The companion receipt records final measured deletion and retention counts after fresh path/link/hash/process checks. The shared probe ledger remains ignored and untracked.

Cleanup removed 6,518 owner-authorized synthetic/build files (24,879,214,622 logical bytes). All 8,991 protected paths survived; 8,990 regular-file hashes remained identical. Retained registered roots total 55,661,496 logical bytes, plus the ignored source/log/metadata archive. Header records: 3,867; optimizer metadata records: 2,504; read errors: zero. Both registered roots are marked cleaned.
