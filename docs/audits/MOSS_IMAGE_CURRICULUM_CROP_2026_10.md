# MOSS resolution curriculum with epoch crops

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `f2f1dbac`.

MOSS now composes resolution curriculum with epoch-dynamic pixel crops. The shared trainer previously disabled curriculum whenever a crop planner was present, and the MOSS preflight refused that combination. MOSS now owns a normal-grid planner and a warmup-grid planner, then changes grids at a complete epoch boundary without losing the source crop.

| Surface | Implemented behavior | Evidence / remaining gate |
|---|---|---|
| Warmup boundary | Count actual warmup batches, including priority entry/repetition boundaries, times MNT; switch after the complete epoch containing the requested warmup steps | Independent 7-step oracle: three ordinary batches × MNT2 needs two warmup epochs; one priority repeat makes four batches × MNT2 and needs one |
| Physical grids | Snap warmup resolutions to lcm(64, actual codec/U-Net pixel alignment), deduplicate them, and keep normal and warmup CropSpecs separate | Independent 16/32/64 alignment checks and actual native/packed parent-hybrid training |
| Actual target pixels | Both grids use the existing original-image crop/resize before VAE encoding | Independent PIL/VAE input oracle, observed shape change and exact replayed latent tensors |
| Methods | LoRA, Full, FP32 ReLoRA and native Control | Live Qwen, accumulation, native/packed parent-hybrid and pre/post-switch pending continuation; priority and outpaint combinations |
| Continuation | Active options, normal/warmup grids, alignment, switch policy and effective switch epoch bind the runtime recipe | Changed steps/scale/enable flag and legacy missing schedule reject before optimizer updates |
| ReLoRA reset state | Intentional empty moments bind optimizer class, named ownership, group identity, checkpoint/merge boundary and the exact empty-name set | Preserve groups/LR instead of triggering fresh-parameter rewarmup; independent exact next-update oracle, complete/partial empty CPU paths and tamper refusal; host-residency check retained |
| Disabled/no-effect | Disabled settings leave the existing crop recipe unchanged; zero warmup or unchanged grid runs at normal resolution | Explicit no-effect cases; no numeric API defaults change |
| UI / API | Three curriculum values and reset fallbacks follow schema defaults; partial preset values survive late defaults | Public create/edit/params/YAML for all four methods, Node state/contracts and TSX syntax checks; owner semantic build/browser pending |
| Planning | Exact normal/warmup batch-count passes, progress callbacks and stop checks through the shared priority counter | O(epochs × images) evaluations for each grid; count histograms and epoch totals are retained, not every future crop |

The step unit is the trainer's backward/MNT iteration, not an optimizer update: gradient accumulation does not divide the warmup request. Explicit total_steps remains the stop bound. The effective switch epoch is bound to continuation, so extending/retargeting a schedule or rebasing datasets is not accepted by this milestone; those require separate continuation work.

An exploratory post-merge ReLoRA fixture failed the existing companion recipe check because it saved GAS3 but reconstructed the trainer without that setting. The diagnostic found only the missing accumulation declaration. The fixture now supplies GAS3 before constructor-time restoration, as a real API run does. Companion identity/rank/alpha/merge-count and accumulation checks remain intact.

A second diagnostic showed identical continuation inputs, all parameters, pending gradients and retained optimizer moments, but the generic named loader classified reset LoRA moments as fresh and restarted their group LR at zero. New `moss_relora_named_reset` optimizer metadata explicitly records the intentionally empty names and preserves the matching saved group/LR layout. Fully empty payloads retain names only when the MOSS handler declares that proof present; other architectures keep their existing path. Missing/modified proof, owner/class/group changes or lost additional moments reject. Legacy merged full-reset checkpoints with empty moments require a compatible new checkpoint; complete-moment legacy states keep their existing path. Grouped-optimizer reset metadata remains separate.


Concept ordering keeps its existing curriculum refusal. Online injection, dataset rebase/schedule-extension combinations, swapped-codec/REPA/auxiliary-loss crop cross-products and official-weight GPU quality/VRAM/speed remain unaccepted. This CPU acceptance uses FP32; BF16/FP16 phase numerics and physical GPU transfer behavior are unaccepted here. Non-MOSS crop/curriculum behavior is unchanged. The full MOSS integration objective remains active.

Final accepted counts, source hashes and log hashes are recorded in the CPU receipt（非公開証跡）. Exploratory failure logs are excluded from accepted evidence.

The option census remains 406 top-level defaults / 446 rows. The three curriculum controls move to `conditional_crop_curriculum`; shared-unexhausted rows decrease from 55 to 52, with eight pending/refused rows unchanged. These counts do not imply every cross-product is accepted.

Validation: **241 CPU cases passed**, including the existing ReLoRA accumulation matrix, plus **4 grouped-optimizer regression cases**. **108 Node contracts passed**, including whole-form TSX syntax. Changed Python files passed explicit `-m py_compile` and real API/trainer/curriculum/reset imports with CUDA initialization false. API training defaults equal the previous commit and all 15 crop/curriculum OpenAPI defaults match. UI static review covered schema readiness, partial preset/edit preservation, request types, bucket/curriculum state, and existing errors/cancellation. Owner semantic build and mounted-browser checks are pending.
