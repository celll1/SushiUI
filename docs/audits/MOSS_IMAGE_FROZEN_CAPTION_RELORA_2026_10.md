# MOSS frozen U-Net caption ReLoRA (2026-10-18)

Caption-only and caption+Qwen ReLoRA can now inherit an equipped residual, gated, parent or hybrid U-Net while keeping its body frozen. Only the selected caption/Qwen Linear adapters participate in merge, reset and cumulative export. No new request field, default or checkpoint tensor format is introduced.

| Surface | Implementation and evidence | Boundary |
|---|---|---|
| Ownership | Structural modules and output-preservation gates remain frozen and outside optimizer/merge payloads | Ordinary LoRA retains its existing structural-payload policy; body-owned gated/hybrid ReLoRA remains refused |
| Packed sources | Owned caption/Qwen ConvRot targets use explicit FP32 materialization; unrelated frozen packed body tensors remain unchanged | Existing mixed-precision and materialization preflight still applies |
| Gradients | Eight cases compare live factored caption adapters against a separately loaded dense effective-weight model, including packed bodies and recomputed skips | Output and both factor gradients are checked; frozen body parameters receive no gradients |
| Continuation | Actual GAS1 and GAS3/MNT2 training matches uninterrupted loss/input suffixes, model weights, optimizer slots and LR after fresh-directory resume | Existing accumulation contract and merge companions remain required |
| Structural storage | Resident, CPU-saved and recomputed hybrid skip modes preserve body tensors through training and continuation | All fixtures execute on CPU; this does not establish CUDA storage or Block Swap acceptance |
| Generation | Original-base cumulative adapters support strengths 0, 1 and negative, step windows and exact unload restoration | Includes caption+Qwen, floating and packed sources, residual/gated/parent/hybrid/parent-hybrid fixtures |
| Early resume validation | Newly admitted frozen caption scopes bind original source hash, topology, ownership and frozen conditioner before the first merge | Five corruption cases reject changed body/gates/hybrid/tokenizer or missing runtime recipe before a training step |
| Compatibility | Pure parent continuation retains its existing original-base contract; native and existing TE-only recipes are unchanged | Equipped inheritance only; topology edits and foreign-architecture exceptions are not enabled |
| Public API / UI | Six real ASGI create/read/edit and YAML cases cover packed gated/hybrid/parent-hybrid sources with optional Qwen; UI explains frozen inheritance | Node helper and syntax checks are separate from owner-run build/type-check and live UI acceptance |

The packed test fixture converts native floating weights before equipping the topology. The native converter intentionally rejects structural boolean buffers; its production format was not broadened. Full structural export keeps its existing path.

Verification totals **208 distinct CPU cases**, including **83 dedicated cases**: the original six-suite regression passed 188 cases, 12 additional skip-storage cases passed separately, and eight dense-gradient oracle cases passed separately. Deselected cases in the latter runs are not counted again. Changed Python compilation and real imports, OpenAPI parsing and five ReLoRA default checks pass without initializing CUDA. Frontend verification covers 32 Node helpers and 12 TS/TSX syntax transpiles. Static review covers caption/Qwen flags, start gating, inheritance/materialization explanation, request/preset/edit preservation, and existing cancellation/error paths; those paths are unchanged.

These are tiny native CPU fixtures, not official-weight training or image-quality acceptance. GPU availability was neither queried nor used, and no server was started or restarted. Official-weight GPU memory/throughput/quality, owner UI/build/type-check and remaining option cross-products remain pending. See the CPU receipt（非公開証跡） and [implementation table](../reference/validation/moss_training_options_2026-10.md).
