# MOSS ungated residual body ReLoRA (2026-10-18)

ReLoRA can now update Linear adapters in an inherited ungated residual U-Net body. This topology adds no trainable structural modules, so the existing FP32 merge/reset and cumulative export paths apply. Caption and Qwen ownership remain independently selectable. Packed owned targets still require explicit FP32 materialization.

| Surface | Implementation and evidence | Boundary |
|---|---|---|
| Preflight | Accept an equipped residual_delta_unet without preservation gates; require inherit mode and unchanged source topology | Gated and hybrid body payloads remain refused; this is inheritance, not structural creation |
| Ownership | Body-only and body+caption+Qwen targets are ordinary Linear adapters; no gate/full-module payload enters a merge | Other base parameters remain frozen |
| Packed arithmetic | Only owned targets materialize, preserving a packed frozen caption when unowned | Dense reference models expand owned targets only; expanding the frozen caption would change its execution contract |
| Independent oracle | Separately loaded model with dense effective weights matches forward outputs and both factor gradients | Floating/packed source and checkpointing off/on; native CPU attention |
| Actual continuation | MNT1/GAS1 and MNT2/GAS3, premerge pending gradients and postmerge pending gradients, fresh-directory restores | Compare actual clean/noise/time/text/mask/loss suffixes, weights, optimizer slots, LR and effective cumulative weights |
| Source identity | New residual_body_relora runtime recipe binds original base hash, topology, ownership and frozen conditioner | Native, pure-parent and frozen-caption recipe formats retain their existing behavior |
| Corruption | Changed source body/tokenizer or missing runtime recipe must refuse before training at premerge and postmerge saves | Checkpoints and optimizer companions are explicitly retained and verified before copying |
| Generation | Cumulative adapters load onto the original floating/packed equipped source with strengths 0/1/negative and step windows | Inactive/zero/unloaded predictions and original state restore exactly; active strength 1 matches the live trainer |
| Public contract | Real ASGI create/read/edit and YAML preparation exercise body-only and optional caption+Qwen, floating/packed source | Existing request defaults, API fields and method selection are unchanged |

The tests explicitly distinguish MNT batch-boundary saves from arbitrary step numbers. The corruption fixtures retain all selected checkpoints and assert an optimizer companion exists, avoiding a false fresh-run fallback when an old save has been pruned. These are test-fixture constraints, not changes to production save retention.

Frontend static review covers the ReLoRA scope/materialization explanation, existing method/start gating, request/edit/preset preservation and unchanged cancellation/error paths. Owner semantic build/type-check and live UI acceptance remain pending. All training and generation checks use tiny native CPU fixtures; official-weight GPU memory, throughput and quality are not established. GPU was neither queried nor used, and no server was started or restarted.

Verification: **205 distinct CPU cases passed**, including **35 dedicated body cases**. The five-suite regression passed 203 cases in 324.13 seconds; the two additional null-caption cases passed separately in 5.08 seconds and were not collected in that regression. Zero failures/skips. The 32 Node helpers and 12 TS/TSX syntax transpiles pass. Changed Python compilation and real imports, OpenAPI parsing, five ReLoRA SSOT checks and diff formatting pass with CUDA uninitialized. Main remains clean at `20b3bf2c`. Final verification results are recorded in the CPU receipt（非公開証跡）. See the [implementation table](../reference/validation/moss_training_options_2026-10.md) for remaining option boundaries.
