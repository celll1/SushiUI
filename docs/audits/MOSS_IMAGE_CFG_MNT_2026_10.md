# MOSS per-MNT CFG-null conditioning (2026-10-18)

MOSS now supports the existing `cfg_uncond_drop_per_mnt` option with nonzero CFG-null dropout and multiple noise transforms. This uses the inference-aligned empty Qwen caption rather than zeroing positive features. All verification in this change uses CPU; GPU was neither polled nor used.

| Surface | Implementation and evidence | Boundary |
|---|---|---|
| Frozen Qwen | Retain the original positive feature bank, independently draw each transform's batch labels, then select actual empty-caption features and boolean masks | Supports swap_onthefly, cpu_prefetch, pre_encoded_cache and onthefly_gpu; device names do not imply CUDA in these CPU fixtures |
| Trainable Qwen | Existing live per-transform encoding receives the selected positive/empty captions with a fresh computation graph | Live Qwen retains its onthefly encoding and ownership rules |
| Padding / gradients | Variable positive and empty lengths are padded to the selected bank width; true masks remain intact; detached empty bank cannot receive gradients | Independent row, dtype and gradient oracles cover all four two-row selection masks |
| Training methods | LoRA, Full, FP32 ReLoRA and native Control consume the selected tensors in actual training steps | ReLoRA's existing materialization/precision/optimizer boundaries remain enforced |
| Continuation | Copy completed step artifacts and required companions into a fresh directory; compare labels, clean latent inputs, time, actual features/masks and final weights with uninterrupted training | Runtime recipe records empty-caption strategy/rate and frozen conditioner identity; changing the active recipe refuses continuation |
| Combinations | BF16, packed DiT/Qwen, gated/hybrid/parent U-Net, paired/outpaint Control and concept exposures exercised | Finite tiny-model cross-products; official-weight GPU/quality/throughput remain pending |
| External frozen text cache | Bind actual state, config, tokenizer, sequence length and execution precision before cache lookups | Previously bare caption keys could reuse another Qwen source's features; old unsigned external caches are intentionally rebuilt |
| Embedded frozen Full text | Preserve existing payload/tokenizer recipe and cache prefix | Existing embedded record hashes remain byte-compatible |
| Hash memory | Stream the contiguous tensor buffer into SHA256 through a memoryview | Avoids a second embedding-sized Python bytes object; FP32/BF16/int8/int64/bool and noncontiguous legacy-byte oracles pass |
| REST / YAML / frontend | Four methods exercise real isolated ASGI create/read/edit and YAML; existing flag survives presets and served-default fallback | No new default or API field; owner build/type-check and live UI acceptance pending |

The architecture hook is opt-in. Other caption-stage architectures retain their existing capability and refusal paths. MNT=1, zero dropout and the batch-shared setting retain their current behavior. Native Control conditioning is retained when the text branch is null.

The independent actual-loss-input oracle calls the native Qwen encoder directly for each selected caption, rather than constructing expectations through the new row selector. It also checks padding and true attention masks. Source identity testing mutates actual encoder weights, semantic config and tokenizer content separately and verifies different cache signatures/keys. This caught a real pre-encoded positive-feature collision that was invisible when only continuation weights were compared. The repaired external signature is separate from the legacy embedded-Full runtime recipe.

Two shared caption-stage fixtures needed their existing Qwen stub updated for the current transformer-components and encode-prompt keyword contracts. No production Qwen behavior was changed by those fixture repairs.

The OpenAPI MOSS concept example now enables per-transform CFG dropout. It passes request validation and direct preflight against official packed SFT headers, without loading official tensors or starting training. The option census remains 405 top-level defaults / 445 rows; two CFG rows now carry explicit conditional evidence. Remaining 42 pending/refused and 89 shared-but-unexhausted rows are retained as such.

Verification counts and commands are recorded in the CPU receipt（非公開証跡）. Frontend static review covers served defaults, the architecture-specific explanation, preset/edit/request transport, and unchanged start/cancel/error routes. The 31 Node helper cases and 12 syntax transpiles are separate from owner-run semantic type-check/build. No server was started or restarted; main remains untouched.

Final regression: **262 CPU cases passed** (including **56 dedicated CFG/MNT cases**), zero failures/skips, in **246.99 seconds**. Eighteen warnings are existing Pydantic/pytest deprecations; all changed Python compiles and real imports pass with CUDA uninitialized. Frontend helpers pass **31 cases** and **12 TS/TSX syntax transpiles**. `git diff --check` and official packed-SFT header-only example preflight pass.
