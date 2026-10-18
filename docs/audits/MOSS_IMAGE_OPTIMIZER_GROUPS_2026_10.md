# MOSS component-preserving optimizer groups

The existing `num_optimizer_groups` control now configures mutable Block Swap for MOSS Full, LoRA, FP32 ReLoRA and native Control. No default or API field was added. CPU transfer slots and real post-accumulate hooks verify the implemented contract; actual GPU memory, speed and quality remain pending.

| Surface | Implemented behavior | Boundary / evidence |
|---|---|---|
| Partition geometry | Joint parameters split along physical streamed-block boundaries; caption, Qwen and resident leaves form a separate outside bin | Actual group count may be below requested; count 1 intentionally combines ownership |
| Ring capacity | Before backward, reject a layout whose maximum streamed-block footprint exceeds live ring slots | More groups can reduce required slots; no automatic ring/default change |
| Component options | Preserve source group dictionaries: LR, decay, betas/epsilon and component identity | Legacy shared constructor remains flat unless `preserve_param_groups` is opted in |
| LR scheduling | Rebuild per-bin schedulers over one shared timeline; preserve component schedule selection and layer-wise decay | Full/LoRA tested; ReLoRA retains its existing merge-restart schedule convention |
| Methods / sources | Full/LoRA/ReLoRA/Control; floating and packed source; residual, parent and GPU-storage hybrid | Full/ReLoRA owned packed targets still require explicit materialization |
| Precision / optimizers | Native AdamW and Adafactor, FP32; selected BF16 Full/LoRA cases | GradScaler fused-path refusal remains; external 8-bit/paged optimizers cannot update CPU-resident swapped parameters |
| Update semantics | Every backward applies grouped updates; MNT counters reset per backward and incomplete groups flush afterward | GAS1 and no EMA; global norm clipping unavailable; this differs from one update of averaged MNT gradients |
| Save / continuation | Every optimizer and scheduler uses existing shared persistence; named bin layout and requested count enter runtime recipe | Actual loaded checkpoint is required in tests; source/model/optimizer states match after continuation |
| Empty ReLoRA reset | A dedicated marker is emitted only at a full-reset merge step with all grouped moments empty | Verify step, merge count, class and exact ordered names before empty-state restoration |
| Cleanup | Remove optimizer hooks at normal exit and in outer method finally paths | Includes recipe rejection before the main training loop; conductor lifecycle remains shared |
| API / UI | Capabilities advertise conditional support; create/edit/YAML and preset transport retained; stale group values can be cleared after swap is disabled | UI uses schema-owned group default; owner semantic build/typecheck and live interaction pending |

Frozen H2D-only swap, partition training, depth transforms and compilation remain incompatible with this grouped path. Existing topology checks still refuse output-preserving teachers and recomputed hybrid skips in mutable streaming. All stated structural acceptance uses native/residual/parent or GPU-storage hybrid fixtures, not an exhaustive topology/codec/adapter/optimizer cross-product.

Two investigation failures came from fixtures: direct constructors initially did not receive the group's explicit argument, and the Control continuation copy initially missed its differently named weight artifact. The tests now pass both API-equivalent arguments and require a loaded checkpoint path. A shared empty-moment restore gap after a grouped ReLoRA merge and an early-exception hook cleanup gap were fixed. Exploratory failures and repeated runs are excluded from final accepted counts.

## Verification

Accepted CPU suites: **57** new grouping/policy/method/API cases, **131** shared MNT/optimizer-resume and existing MOSS/ConvRot regressions, and **94** shared LR regressions: **282 passed**. Frontend Node contracts: **52 passed**, including TSX syntax transpilation. Changed Python passed `-m py_compile` and real imports. **59 defaults** agree across SSOT/API/OpenAPI; **8** official packed-SFT method/optimizer combinations pass header/schema preflight without loading weights or initializing CUDA.

The complete shared LR suite has **13 pre-existing failures**, reproduced with HEAD's capability table and byte-identical HEAD LR tests, Chimera handler, routes and config builder: one Chimera depth-capability mismatch and twelve legacy edit/YAML fixtures serializing `ConceptBatchOrderRequest` as an unsupported Python-object YAML tag. These exact 13 node IDs were deselected for the clean 94-case LR run, and remain unresolved. They are not counted as passes.

The census remains 406 top-level defaults / 446 rows. One row becomes `conditional_optimizer_groups`, reducing pending/refused from 9 to 8; shared-unexhausted stays 89. Machine-readable receipt（非公開証跡） records exact summaries, baseline failure IDs and source/log hashes. Exploratory failures and repeated runs are excluded from accepted totals. The real CPU optimizers, schedulers, checkpoints and post-accumulate hooks run with CUDA transfers/streams substituted by CPU slots. This does not verify actual asynchronous CUDA ordering, VRAM reduction, speed or dataset convergence.
