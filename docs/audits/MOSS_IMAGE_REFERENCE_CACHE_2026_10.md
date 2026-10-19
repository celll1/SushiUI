# MOSS native reference disk caches

Follow-up: [reference swap and CPU prefetch](MOSS_IMAGE_REFERENCE_BUFFER_2026_10.md) are now connected. Swap/prefetch refusals below record this cache change's original boundary.

2026-10-20, `codex/moss-image`, base `a19162b9c`. Main is read-only.
No GPU query/context, server lifecycle action or dependency installation was used.

## Implementation table

| Surface | Implementation | Boundary |
|---|---|---|
| Encoding mode | Existing `pre_encoded_cache` calls native multimodal Qwen with frozen weights. Live `onthefly_gpu` retains optional language training. | Trainable Qwen plus reference caches refuses before loading; swap/prefetch and online/rebased reference datasets remain refused. |
| Identity | SHA256 key binds architecture namespace, frozen conditioner signature, processor/effective identities, dataset/target path, ordered reference paths and decoded RGB hashes, caption and CFG-null label. | Frozen weights use the existing frozen-conditioner recipe; untracked mutation of frozen model parameters is outside the training contract. |
| Storage | One safetensors entry holds embeddings, boolean mask, canonical recipe and a digest over tensor names/dtypes/shapes/bytes. CPU validation checks hidden width, token budget, finite values and masks. | Cache hits still decode/check source RGB and processor assets; this saves Qwen computation, not source image IO. |
| Publication | Unique sibling temporary file, stop check, atomic replace and unconditional temporary cleanup. Truncated, mismatched or damaged cache entries regenerate. | Caches are disposable; valid completed entries survive cancellation. No external cache migration. |
| Epoch/loss | Per-epoch preparation builds native and caption+image-null rows; label/caption cache misses stage TE with main weights/optimizer state parked through the existing residency context. Cache hits avoid TE forward. | No CPU prefetch worker is introduced. Physical CUDA residency acceptance remains pending. |
| Continuation | Existing immutable source manifest and processor contracts remain; runtime recipe records the cache format. Full/LoRA/FP32 ReLoRA/Control retain optimizer, pending accumulation and EMA semantics. | Existing method/dtype/materialization constraints apply. |
| API/UI | Existing API field and defaults; OpenAPI/capability descriptions expose frozen-Qwen caching. Reference activation preserves compatible cache selection. Encoding options permit live/cache and disable unsupported reference modes. | Language updates require live encoding. Browser interaction is not claimed. |

Caption-empty reference rows are distinct from CFG-null rows. A null label drops
both caption and images. Mixed unpaired items remain native text-only rows; target
pixels are not substituted for references. Reference pairing/content is checked
before cache lookup, including null hits, and rechecked after encoding before
publication. Input changes during a run fail instead of silently rebinding.

## Verification

CPU: **158 passed**, including **29 new cache cases**, with one existing
LTX file-symlink test skipped because this host cannot create file symlinks.
There are no accepted failures. Accepted commands, cases, source hashes and the isolated frontend report are
recorded in `data/moss_reference_cache_cpu_2026-10.json`. Tests cover exact native
row comparisons, ordered multiple/unpaired references, caption/null/conditioner
key separation, source mutation, truncated/finite/nonfinite/mask/recipe damage,
publication cancellation, live-versus-cached training and forbidden Qwen forwards
during cached losses, all-method pending continuation/EMA, packed-Qwen and native
U-Net execution, public POST/PUT/YAML, and shared caption-cache/CFG regressions.
BF16 ReLoRA is an expected refusal, not accepted BF16 ReLoRA computation.

Source review includes submit/restore, mode selection and disabled states,
conditional TE ownership, existing error/cancellation paths, defaults and API
contracts. Frozen reference activation retains cache mode; enabling Qwen updates
atomically selects live mode. Frontend contracts: **224 passed**; isolated
type-check: **0 diagnostics**; production build: **exit 0**. Browser operation
was not run. Full commands and scope are separate in the receipt.

## Remaining work

Visual parameter ownership/updates, reference swap/prefetch modes, online/rebased
reference datasets, MOSS native Hybrid teacher initialization, more feature
cross-products, browser interaction and official-weight GPU quality/performance
remain open. This cache change does not establish useful reference semantics or
complete the broader integration goal.
