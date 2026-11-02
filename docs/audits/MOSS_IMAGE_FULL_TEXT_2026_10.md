# MOSS Full Qwen acceptance (2026-10-18)

This extends `33b87934` with native full-parameter Qwen language ownership. Earlier text-LoRA/ReLoRA receipts remain historical; this audit supersedes their Full-TE refusal. GPU was unavailable and was neither polled nor used.

| Surface | Implemented / exercised | Boundary |
|---|---|---|
| Full ownership | Complete Qwen language model, including embeddings/norms; TE-only or joint DiT/caption; independent text LR; FP32/BF16 updates | Vision tower frozen; this is native parameter training rather than an adapter family |
| Precision | FP32 checkpoint off/on; explicit materialization for owned ConvRot Qwen targets | Official-weight memory and GPU behavior pending; BF16 acceptance recorded in receipt |
| Body inheritance | Frozen residual/gated/parent/hybrid/parent-hybrid bodies, with continuation; unowned packed DiT retained and reloaded unchanged | Body topology construction/training follows existing Full contracts |
| Artifact | Qwen config, source lineage, scope and tokenizer fingerprint; complete Qwen weights bundled with DiT, existing optional VAE; streaming shared shard writer | Tokenizer remains an explicit external locator; original Qwen weights/directory unnecessary |
| Reader | Header/index selection excludes TE tensors from DiT payload reads; embedded Qwen has strict native state loading | Invalid declarations, absent config/tensors and TE override rejected |
| Public API | Real ASGI create/get/edit, YAML preflight, then actual CPU Full update | Owner live REST/UI acceptance pending |
| Continuation | Ordinary and MNT2/GAS4 with lossless FP32 save precision, weights and optimizer comparisons; strict saved ownership and tokenizer identity | Cross-optimizer/augmentation changes and untested precision combinations retain existing limits |
| Frozen warmstart | Saved Full Qwen can remain frozen for DiT updates, all four text modes, conditioner-bound cache keys, re-export and resume after removal of original Qwen and initializer artifact | Fresh warmstart permits ownership change; exact resume requires saved ownership |
| Generation | Actual txt2img/img2img/inpaint/outpaint with embedded trained Qwen and feature oracle | Tiny components; official-weight GPU and visual quality pending |

The text-owned runtime marker is `language-full-v1`. Pure LoRA/ReLoRA keep their language-Linear contract. Full saves use `moss-components-v2` locators for an explicit tokenizer; older `moss-components-v1` remains accepted. Native Qwen weights are stored once in the Full artifact, including the frozen vision tower, and read separately from the DiT through the existing marker-validated weight reader.

A numerical investigation found identical FP32 Qwen weights/config/buffers could give approximately `1e-6` different CPU features solely from safetensors storage alignment. In five initializations, reload weights were bit-identical; source noise/time inputs matched, while initial conditioner features differed around `7.75e-7..9.54e-7`. Copying only storage into canonical allocations made the isolated encoder features identical (`9.5367431640625e-7 -> 0`). One uncorrected hybrid continuation exceeded the existing `1e-6` bound by reaching `1.5366822481155396e-6`. This path now aligns only noncontiguous/misaligned CPU parameters before owned training or embedded reload, preserving values and existing tolerances. It does not change CUDA kernels or global model loading.

Frozen body/vision and exported/reloaded TE tensors are compared bitwise. Feature and ordinary continuation assertions retain `atol=rtol=1e-6`; no tolerance was widened to accept the observed failure. LoRA/ReLoRA/Control can also use the saved Full Qwen either through trainable adapters or frozen disk-cached conditioning after the original Qwen directory is removed. The common frozen namespace binds payload, tokenizer, token budget and precision settings.

A storage guard verifies that loading a sharded DiT does not fetch embedded TE tensors.

Verification accepts **42 dedicated CPU cases** (36.21 seconds) plus **213 legacy regression cases**, 255 distinct cases in total. Frontend helpers pass 28 cases and 11 TS/TSX syntax transpiles. The intermediate combined run had one new test-constructor failure, repaired through the existing Control config contract and covered by the final 42-case run; all legacy cases passed. Changed Python compiles and 11 production modules import with CUDA untouched; OpenAPI/default checks pass.

See the verification receipt（非公開証跡） and the regenerated [405-default / 445-row census](../reference/validation/moss_training_options_2026-10.md). Frontend review covers capability-driven Full TE availability, independent LR and flags, API types, edit restoration and existing cancellation/error paths. Helper tests and syntax transpiles are separate from owner build/type-check.

Official full-size GPU training, memory/throughput, optimizer/EMA/block-swap/REPA cross-products, convergence/quality and owner UI acceptance remain pending. This audit does not claim the overall MOSS integration is complete.
