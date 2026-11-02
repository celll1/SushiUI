# MOSS packed ReLoRA materialization (2026-10-18)

This extends `b2a7cae5`. Earlier ReLoRA audits retain their historical refusal; this record supersedes owned-ConvRot refusal when `full_finetune_dequantize_int8_base=true` explicitly opts into MOSS ReLoRA materialization. Floating owned targets with frozen packed downstream layers also record decoded execution automatically, without physical expansion or opt-in. No new API default is added. GPU was unavailable and was neither polled nor used.

| Surface | Implemented / exercised | Boundary |
|---|---|---|
| Public contract | Existing opt-in exposed for MOSS ReLoRA in API/YAML/edit/UI; default false | Other architectures/methods retain their previous restrictions |
| Ownership | DiT-only, caption-only, TE-only, DiT+caption and joint scopes; checkpoint off/on | Only owned ConvRot targets become FP32 resident weights; quantization error remains |
| Execution | Separate owned-target and decoded-execution inventories; source fingerprint and recipe persist | Frozen downstream layers retain packed storage but decode weights for the recorded computation |
| Precision | FP32 weight/training/factor types, mixed precision off, GAS1 | BF16/FP16 computation refused before load; nonordinary ReLoRA and hybrid/gated body ownership remain refused |
| Export | Two merges, nonunit alpha/rank, cumulative original-base dense oracle and no-grad original-packed-source reload | Cumulative rank and companion storage grow; memory/throughput remain unmeasured at official scale |
| Generation | All four production image operations; Heun/Karras text windows, zero/negative strength, inactive windows, exact source restoration | Actual decoded-execution scope appears in MOSS generation metadata |
| Continuation | Ordinary/MNT2 post-merge weights and optimizer state; exact source/tokenizer/ownership/materialization recipe | Requires original source and exact `.moss-resume` companion |
| Topology | Equipped parent source retains original packed-base identity for adapter generation | No hybrid/gated DiT ownership extension |
| Failure | Changed source, missing companion, invalid execution/export declaration, cancellation and encode failure | Cleanup must restore execution-only wrappers as well as tensor branches |

Materialization alone is insufficient for numerical parity. ConvRot's ordinary inference path quantizes activations, while decoded FP32 training uses the recovered weight in a floating matmul. Further, a frozen packed layer on a live TE/caption gradient path already takes the autograd-visible recovered-weight path. Naively applying the cumulative adapter to normal packed inference produced conditioner differences up to about `0.055` on tiny inputs. This implementation explicitly records the decoded-execution scope and uses it for training/null teachers/previews and active-adapter inference. No tolerance was widened to hide this difference.

The shared composite owns typed base-execution requests through the existing module-wrapper mechanism. A request's activity reads actual owned branches and nonzero effective strengths through `AdapterSession.file_active`. Zero-strength/inactive branches do not request decoded execution. Multiple matching requests can share the same base. Cleanup removes only the current owner's request and detaches empty execution-only composites, including exception paths. No instance `forward` replacement is used.

The default packed path remains unchanged when there is no active materialized adapter. Runtime inference cache signatures already include every adapter branch, including TE windows, so execution changes invalidate those caches. Qwen timeline profiles use the same active branch state as the base-execution request.

Resume identity includes the original packed component/tokenizer source fingerprint and the materialized FP32 base digest. The exact companion recipe also includes owned/execution target inventories. Older mixed-source checkpoints without this execution recipe are not accepted as exact continuation of the corrected computation. Parent adapter lineage retains the original packed-base digest before materialization, so the exported cumulative artifact applies to the actual starting parent source.

Verification: **286 CPU passes**, including **43 dedicated cases**, in 220.94 seconds. The strengthened parent numerical oracle also passes (overlapping case). Shared training-wrapper awareness adds 20 passes; three unrelated failures are reproduced against the unchanged HEAD composite and recorded below. Frontend helpers pass 28 tests and 11 TS/TSX syntax transpiles. Changed Python compiles and 15 production modules import with CUDA untouched; OpenAPI/default checks and the official `<PRIVATE_PATH>` header-only example preflight pass. No training was started against official weights.

Assertions retain `3e-6` dense-weight and `1e-5` encoder/DiT no-grad reload tolerances; post-merge continuation uses `1e-6`. Zero/inactive/unloaded source results and source tensor restoration are exact. See the verification receipt（非公開証跡） and regenerated [405-default / 445-row option census](../reference/validation/moss_training_options_2026-10.md).

Frontend static review covers the explicit opt-in for MOSS ReLoRA, request transport, generic required-value pinning including FP32 computation, edit restoration, cancellation/errors and unchanged restrictions for Qwen/Ming Full. Helper tests and syntax transpilation are separate from owner build/type-check.

Official-weight GPU memory, throughput, quantized-vs-decoded quality, block-swap/kernel combinations, convergence and owner UI acceptance remain pending. This audit does not establish completion of the overall MOSS integration.

Shared regression note: three existing `training_adapter_composite_awareness_test` cases fail before exercising composite forwarding (Anima trainer stub lacks `config`; two CLIP stubs lack `text_model`). A read-only isolated run loading the unchanged HEAD composite reproduces all three. They are recorded separately from MOSS acceptance; their unrelated model/runtime fixtures are not changed here. One old MOSS generation-validator test still expected Full TE to be refused after the previous Full TE commit; its expectation now reflects the shipped Full TE support and explicitly checks the new FP32 ReLoRA computation gate.
