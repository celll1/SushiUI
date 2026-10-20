# MOSS external SigLIP2 conditioning foundation

Update: explicit resident external VE generation is now integrated in the [generation follow-up](MOSS_IMAGE_EXTERNAL_GENERATION_2026_10.md). Primary frozen asset retention/selection is now integrated in the [asset follow-up](MOSS_IMAGE_EXTERNAL_ASSETS_2026_10.md). The table below records the earlier internal milestone. The public MOSS training flags
`vision_encoder_path`, `train_vision_encoder`, `vision_encoder_lr` and
`gradient_routing_ve` remain refused. Native Qwen image conditioning remains
independent. The full MOSS integration goal is incomplete.

| Surface | Implemented | Remaining boundary |
|---|---|---|
| Portable processor | Canonical class/config/checksum metadata, exact restoration, model patch-size binding, explicit patch budget, duplicate-key rejection and fixed class whitelist | Legacy SD callers keep their existing processor lookup behavior. MOSS-owned loading requests local-only lookup and refuses a missing matching processor. |
| Shared VE checkpoints | Save the actual SigLIP2 image processor alongside backbone and learned header | This sidecar alone is not an exact MOSS run checkpoint. Optimizer/run ownership still needs integration. |
| MOSS conditioning | Native Qwen text followed by an external header and explicit SigLIP2 image tokens, padded to Qwen width; per-row masks, mixed paired/unpaired batches and pre-encode budget refusal | No feature truncation or implicit target-as-reference fallback. The pretrained text-only DiT has no established quality guarantee for external tokens. |
| Gradients | Actual frozen-MOSS loss reaches the requested Qwen/VE owners; routing detaches Qwen only for rows consuming references | Mutable VE requires live encoding, decoded packed execution, optimizer groups, EMA/MNT/GAS and exact continuation integration before public enablement. |
| Null/reconstruction | Dropped rows encode empty text without any VE tokens. Explicit reconstruction zeros caption features and requires an explicit image | Dataset/API reconstruction transport and preview parity remain pending. |
| Self-contained VE codec | Embedded `text_encoder.__moss_external_vision__.` tensors, native source lineage, target-width/state/processor identities; single-file and selective indexed-shard restoration | LoRA/ReLoRA/Full/Control writers and readers must all adopt this codec; no production writer emits it yet. |
| Generation timeline | Internal external-VE provider, distinct Qwen adapter-state profiles, text-only negative/NAG roles unless explicitly supplied references; CPU cleanup on success/cancel/error | The production MOSS backend does not yet select this provider. Artifact selection, metadata replay and UI remain pending. |

## Save and continuation contract to complete

The embedded namespace is retained by native MOSS component transport, avoiding
loose sidecar dependence. The native Qwen Full reader must exclude this namespace
from its language-model payload. Adapter/Control parsing must verify and remove
only the declared VE payload before parsing their own tensors. Unknown or orphan
payloads must refuse, rather than be silently ignored.

Restore the VE from the actual selected resume checkpoint before building
optimizer groups. The saved VE is authoritative; the original source identity
remains a lineage constraint, not permission to overwrite trained VE weights.
Frozen cache identities must include the effective VE weights and processor.
Active artifact selection must refuse conflicting full VE states. Adapter
strength remains a factor multiplier, not an interpolation of the full VE asset.

Native `train_image_encoder` updates the Qwen visual tower. External
`train_vision_encoder` updates SigLIP2 and its header. They must remain distinct
in configuration validation, UI scope gates, optimizer names and runtime recipes.
Language gradients are routed per item, including mixed paired/unpaired batches.
All four methods need train/save/reload/preview/resume evidence before enabling
the public options. Frozen cache/swap/prefetch and live mutable ownership require
separate coverage. Official-weight GPU quality and browser acceptance remain
outstanding; CPU gradient evidence cannot substitute for them.

## Verification

**136 CPU cases passed**, including actual Qwen LoRA/LoHa/LoKr/DoRA timeline
windows and native generation regressions. There were no failures, errors or skips
in the accepted report. Exact source/report hashes and per-module counts are
recorded in `data/moss_external_vision_cpu_2026-10.json`. Initial test-only device
type comparison failures are excluded; the corrected final suite passes.
The guarded runner compiles changed Python files, imports the real API/trainer
stack and asserts CUDA remains uninitialized. Network processor lookup is
forbidden in portable roundtrip tests. Shared legacy lookup remains separately
covered. No dependency installation, server lifecycle action or GPU query is
needed. Frontend source and public API/default/spec files are unchanged in this
milestone; no new frontend build or browser acceptance is claimed.
