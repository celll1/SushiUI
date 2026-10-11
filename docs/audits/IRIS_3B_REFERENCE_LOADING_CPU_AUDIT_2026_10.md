# Iris reference source loading and token budgets (2026-10-11)

> Current public Full reference/Vision admission supersedes historical refusal notes below; see [the public Full audit](IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md). Other-method, generation and GPU gates remain open.

## Current boundary

The production training selector now constructs the actual local Qwen reference
encoder from native Iris packages, learned-decoder bundles and strict Vision
bundles. The Full Vision fixture substitutes only public flag admission; its
loader substitution has been removed. Public reference/Vision flags remain
refused pending complete continuation receipts, reference-conditioned preview
and generation wiring. This is bounded CPU evidence, not public feature acceptance.

## Implementation table

| Surface | Implemented behavior | Evidence / remaining gate |
|---|---|---|
| Native/local source | Local processor/config preflight before RGB/Qwen weights; actual retained Qwen parent owns decoder and Vision | Real feature/gradient comparison; compatible local Qwen assets required |
| Learned decoder source | Restore saved dense decoder while retaining native Vision; single/sharded packages | Exact tensors and conditioning, real Vision-only RGB flow gradient |
| Vision bundle | Restore both learned components and immutable recipe | Auto inherits budget; mismatched explicit budget refused before component tensor reads |
| Token budget | Positive integer or null; Auto uses central native limit within actual local Qwen context, or inherits bundle | No arbitrary API cap; inherited 100000-token budget tested within fixture context |
| Training selection | Actual ops select reference factory and record resolved budget in trainer config | Full Vision lifecycle uses actual factory; public admission still refused |
| API/YAML | Defaults SSOT, OpenAPI nullable positive schema, strict Pydantic field; Full/LoRA/ReLoRA/Control YAML and edit restoration | Inactive-flag serialization only; does not enable reference training |
| Frontend | Optional nullable type and Auto/positive input under existing capability gate | Static review only; Iris gate remains closed; owner build/browser pending |

The native operating limit lives in
[api defaults](../../backend/api/param_defaults.py); no numeric UI default is
introduced. Caption/suffix length remains unchanged. The source implementation is
[reference_loading.py](../../backend/core/models/iris_3b/reference_loading.py),
[loader.py](../../backend/core/models/iris_3b/loader.py) and
[training ops](../../backend/core/training/ops/iris_3b_ops.py).
Tests are [reference loading](../../backend/tests/iris_3b_reference_loading_test.py)
and [Full Vision](../../backend/tests/iris_3b_full_vision_training_test.py).

## Verification

The first combined run exposed fixture errors: YAML revalidation omitted the
required training_method supplied by its normal caller, and the over-context test
assumed a 65536-token bound below the actual fixture context. Both were corrected;
the next run passed 96 cases in63.57 seconds with CUDA uninitialized. The invalid
API budget fixture was subsequently corrected to supply training_method too,
so rejection cannot pass solely because a required field is absent.

Final verification passed **319 cases in117.09 seconds**, covering source loading,
Full Vision, strict reference bundles, shared training references, native Full
text training and component boundaries. All changed backend/test files compiled;
real API/model/training imports completed with CUDA uninitialized. The only
warning was the existing anyio assertion-rewrite warning. The386-option census
was regenerated and its --check passed.

## Static review and remaining work

Frontend types preserve null; schema supplies Auto; existing request/YAML edit
paths preserve the field. Loading/missing-schema disable the control. Reference
controls remain capability-gated, and existing Vision submission/routing still
requires Iris-specific public wiring. No frontend build/type-check was run.

External vision_encoder_path selection, gradient_routing_ve, complete semantic
continuation receipts, public reference/Vision admission, image-conditioned
preview/generation and LoRA/ReLoRA/Control Vision ownership remain required.
Official <PRIVATE_PATH> GPU memory/quality/performance and owner UI acceptance
remain open. The main checkout was read-only and retained HEAD7d24f293 with its
preexisting untracked cache/. The complete integration remains active.
