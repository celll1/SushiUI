# MOSS native Full global summaries (2026-10-18)

This records the Full phase at `381ae0b9`. Subsequent [LoRA payload support](MOSS_IMAGE_PARTITION_GLOBAL_LORA_2026_10.md) extends that boundary; its results are recorded separately.

This phase connects the six existing canonical/legacy global-summary controls to native Full partition training. LoRA/ReLoRA/Control ownership and adapter-payload generation transactions remain required work and are still refused. The broader MOSS integration goal remains incomplete.

| Surface | Implemented / evidence | Boundary |
|---|---|---|
| Full-canvas input | Packed noisy BCHW values plus normalized full-grid Y/X coordinates; singleton axes use zero | One packed MOSS token is one spatial cell; no clean-latent or teacher-label input |
| Learned summaries | Full-canvas K/V compress into learned summary queries; each region supplies local queries; a zero-initialized projection adds the residual before joint image/caption attention | Dense attention between image tiles is not restored |
| Autograd | Ordinary whole-canvas parameter/input gradients through non-reentrant tile replay | Independent FP32 softmax/gradient oracle and whole-model ordinary stitched tile graph; no separate local loss |
| Precision / ownership | Native Full DiT optimizer owns summary parameters at its DiT LR; summary masters stay FP32 through BF16 moves and mixed precision | Requires train_unet and native partition training; other methods remain refused |
| Checkpoints | Strict declaration/geometry, finite FP32 dense summary weights and exact state tensors; single/sharded Full save/load and ConvRot inference export preserve the branch | Missing/corrupt/dtype-incompatible payloads refuse; saved dimensions cannot change or disappear during training |
| Generation | Full-frame and tiled native forwards apply the saved summary branch; previews retain existing RNG/mode/cancellation behavior | Sampling receipts declare the branch and whether a model evaluation applied it; zero-strength edits report not applied |
| Resume | Runtime recipe binds global declaration plus the existing partition recipe; pending gradients and optimizer state restore | Missing/disabled/dimension-changed summary recipes refuse before a training update |
| Public surface | Existing defaults, aliases, request/read/edit/YAML and Full UI controls | UI retains a repair action for other methods or missing partition/DiT prerequisites; owner build/type-check/live UI pending |

MOSS full-frame inference uses the learned branch too. This is an explicit architecture extension recorded as `sushi.moss.partition_global`, with `moss-packed-global-v1` geometry/application metadata; it is not silently discarded when loading a trained checkpoint. No tensor/config change occurs for models without a global adapter. Installation for checkpoint loading uses meta tensors so it does not consume training RNG. ConvRot export validates the extended model shape and leaves summary tensors FP32.

Only native topology/codec is accepted by the partition contract. U-Net/parent/hybrid, aligned codec/refiner, depth transforms and Block Swap combinations remain refused. Other optimizer/kernel/EMA/conditioning cross-products, official-weight GPU memory/speed and image-quality/convergence remain unaccepted. CPU gradient and continuation evidence does not prove these GPU properties.

The remaining LoRA/ReLoRA/Control phase must register ownership, serialize full summary payloads, bind original-source identity, restore generation contributions atomically and support rollback/unload/window semantics before those methods can be enabled. The implementation table classifies the controls as conditional Full support, not completed adapter-method parity.

CPU verification passed 456 distinct backend cases: 43 dedicated global-summary cases and 413 existing regressions. The dedicated count combines a 40-case run and five focused alias/receipt cases with two overlaps. All selected regression cases passed; no cases skipped or deselected in those CPU suites. Node checks passed 36 cases and thirteen TS/TSX syntax checks passed. Changed Python sources compiled and ten changed production modules imported with CUDA uninitialized; 32 SSOT/API/OpenAPI defaults agree. The official packed-SFT native Full/global-summary example passes request/header preflight without loading official tensors.

Detailed CPU results and exclusions are recorded in the receipt（非公開証跡）. Frontend static review covers types/defaults, Full-only visibility, presets/edit/request transport, method-switch/prerequisite repair actions and unchanged cancellation/error paths. Node/syntax checks are separate from owner semantic build/type-check and live UI acceptance.
