# MOSS full-KV query chunks (2026-10-18)

The existing `qwen_full_kv_query_chunk_tokens` training option now reaches MOSS attention. Previously MOSS could retain the value in run configuration without an attention consumer. Positive counts split query rows in the caption bridge and every native joint block; zero retains the original dense dispatch. Qwen language-encoder attention is not changed by this DiT option.

| Surface | Implementation | Acceptance boundary |
|---|---|---|
| Attention math | Normalize Q/K and apply full-position RoPE once, then dispatch query slices against the same complete K/V and concatenate output rows | Same noncausal, zero-attention-dropout objective; optimized-kernel rounding can differ |
| Masks / NAG | Keep 2-D key-padding masks and singleton query masks intact; slice query-dependent masks; apply NAG guidance once after stitching | Invalid query-axis length, causal chunking and attention dropout are refused by the split helper |
| Native / equipped models | Attention installation reaches caption/joint blocks under native, residual/gated U-Net, hybrid and parent-hybrid layouts | Existing topology/codec/partition contracts remain in force; no new trainable tensors |
| Partition training | Every tile retains all its own image/caption K/V while query rows are chunked | Does not reintroduce attention between disjoint tiles |
| Training lifecycle | LoRA, Full, ReLoRA, live Qwen, paired Control, REPA, codec/refiner and preview use the installed setting | Runtime and ReLoRA companion recipes bind positive counts; old zero-count recipes stay unchanged |
| Public controls | Existing defaults, typed field, preset restoration, create/read/edit/YAML transport and the training UI control | New fields/defaults are unnecessary; owner build/type-check and live UI acceptance remain pending |

A fresh generation load does not obtain query-chunk attributes from weights. Training previews reuse the installed attention setting and restore their existing RNG/mode/device state through completion and cancellation. Explicit attention installation without a count resets the setting to the SSOT default. The inference artifact's tensor/config schema remains unchanged.

Query slicing may reduce an individual kernel's workspace but introduces repeated dispatch and retains the ordinary autograd graph. GPU peak memory/speed is unmeasured; FlashAttention may already tile internally. No GPU memory or quality benefit is asserted. CPU forward/gradient comparisons and continuation are evidence for this execution path, not official-weight GPU/kernel acceptance.

CPU validation passed 536 distinct backend cases: 101 dedicated checks and 435 existing regressions. The regression run deliberately excluded 2 CUDA-named cases and reported 0 skips; excluded/skipped cases are not successes. Node tests passed 35 cases and thirteen TS/TSX syntax checks passed. Changed Python sources compiled and six changed production modules imported with CUDA uninitialized. Twenty-six SSOT/API/OpenAPI defaults agree; the official packed-SFT example with partitions and positive query chunks passes header preflight without official tensor loading.

Detailed results and exclusions are recorded in the CPU receipt（非公開証跡）. Frontend static review covers the existing API type and default, edit/preset/request retention, zero handling, displayed model scope and unchanged operation/cancellation/error paths. Node checks and TS/TSX syntax transpilation are separate from owner semantic build/type-check and live UI verification.
