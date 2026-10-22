# MOSS native reference training

Follow-up: frozen-Qwen `pre_encoded_cache` is now implemented in the [reference cache audit](MOSS_IMAGE_REFERENCE_CACHE_2026_10.md). The live-only/cache-refusal boundary below records the original acceptance scope.

2026-10-20, `codex/moss-image`, based on `341a5cf8b`. CPU/static only;
no server lifecycle operations or GPU queries/context were used.

## Delivered contract

| Surface | Implementation | Remaining boundary |
|---|---|---|
| Dataset/loss | `use_reference_images=true` consumes each item's ordered explicit `reference_images` through the native Qwen processor and final hidden states. Mixed items without references keep ordinary text conditioning; Control still requires a paired map or an enabled condition preprocessor. Target pixels are never a fallback. | Full reference images are processed independently of target crops. Visual updates are not enabled. |
| Methods | LoRA, Full, FP32 ReLoRA and native paired Control; frozen vision with optional existing language updates | Existing ownership/materialization/precision rules still apply. |
| CFG/MNT | Conditional references survive an empty caption; a CFG-null label drops caption and references together. Frozen and trainable language paths use their existing per-MNT semantics; guidance teachers remain text-only null. | Other null policies need a new explicit contract. |
| API/jobs | Existing REST field, create/edit/YAML and Control serialization/execution are connected; capability is experimental | Live `onthefly_gpu` text encoding and static datasets required; cache modes, online collection and dataset rebasing refuse. |
| Identity/resume | Ordered target/reference pairing, decoded RGB dimensions/content and processor/effective hashes bind runtime continuation. All four checkpoint formats carry stable reference mode/processor metadata; text-only descendants retain the inherited generation contract separately. | Copy paths consistently with the existing immutable dataset contract; no reference cache migration. |
| Generation | Full/adapter/Control metadata is parsed and native reference requests must match saved processor identities. Failed checks unwind adapter sessions. | Text-only generation remains available. Official reference quality is unaccepted. |
| Preview/UI | Native positive image tokens, text-only negative/NAG, RGB/processor receipts, cancellation and RNG/mode/device restoration; Control exposes both condition and native reference inputs | Live browser interaction and physical GPU acceptance remain pending. |

The verified config-only processor installed in the prior generation change is
reused. `reference_processor.inspect` validates it from local configs/tokenizer
before loading weights. Both deployed Base/SFT packages passed this config-only inspection with identical receipts while CUDA and weight loading were forbidden. No new defaults, model downloads or model files were
introduced by this change; `use_reference_images` now reads its existing SSOT
API default explicitly.

The initial Full+language CPU resume probe exposed a small difference from
safetensors parameter alignment in the newly executed frozen visual tower.
Reference setup now applies the existing CPU storage alignment helper to that
tower. The strict comparison passes without increasing its tolerance. ReLoRA full-reset optimizer states are correctly empty after a merge; comparisons verify that state as well as live moments at other methods, final weights and EMA shadows.

Public-path testing also found that Control YAML omitted reference settings,
the common runner refused MOSS references and Control's final train call did
not pass the flag. Those paths are connected here. BaseTrainer's direct MOSS
preview now dispatches to the architecture sample handler, as scheduled samples
already did.

## Verification

Final acceptance: **210 CPU cases** (206 related regression cases plus four
additional mixed-batch cases), **207 frontend contract cases**, type-check exit 0
and isolated production build exit 0. Commands and group counts are recorded in
`data/moss_reference_training_cpu_2026-10.json`. GPU and browser checks were not run.
The new suite exercises actual small Qwen/DiT/codec models, not only stubs:
all four methods, optional language ownership, pending MNT/GAS continuation,
public create/edit/YAML, ordered/mixed image packets and gradients, real batched reference/no-reference masks in all four methods, source
mutation refusal, preview CFG/NAG/cancel restoration and artifact generation.
It also covers scheduled reference PNG receipts and all-method text-only descendants retaining the processor contract. Existing reference generation/API, conditioning, shared trainer and Control
regressions are included in the final run.

Frontend source review covers capability visibility, request/preset/edit
pass-through, enabling live encoding in the same checkbox state update,
validation of restored incompatible modes, separate Control/reference preview
inputs and existing asynchronous upload/error paths. Type-check/build,
contract tests and browser interaction are reported separately in the receipt.

## Preserved work

Visual tower optimization and its LR/routing flags, reference-aware text caches,
online/reference journals, dataset rebasing, official-weight GPU quality and
remaining option combinations are still open. The latest main U-Net adaptive
parent-detail gates at `2b58c66a8` were inspected read-only; their explicit
native MOSS port is also retained in `MOSS_IMAGE_DESIGN.md`.

The option census contains 409 top-level defaults / 449 rows; six vision-update
related rows remain pending/refused. Exploratory failures (fixture argument and
checkpoint selection errors) are excluded from the accepted counts. Existing
Pydantic, dependency registry and image-lint warnings were not suppressed.
