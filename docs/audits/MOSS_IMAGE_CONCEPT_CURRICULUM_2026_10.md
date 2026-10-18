# MOSS concept ordering with crop resolution curriculum

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `081ff6a0`.

MOSS now combines concept batch ordering with resolution curriculum through epoch crop augmentation. The pre-load contract previously refused the combination. The planner now counts the shared concept plan on each actual warmup/normal crop grid, including partial focus batches, background, replay and fixed/uniform sample multipliers. The switch follows cumulative warmup batches times MNT at a complete epoch boundary.

| Surface | Implemented behavior | Evidence / limits |
|---|---|---|
| Exact warmup counts | Use the shared concept builder with physical crop geometry and the run's concept seed on both grids | Independent six-image oracle: three focus batches doubled plus one background batch = seven batches; MNT2 and 17 requested warmup steps require two epochs |
| Early resume seed | Read the concept seed from the actual loaded step's common training-state sidecar before planning | Drawn seed restoration, malformed/missing seed refusal and Control's distinct weight/state filename conventions |
| Runtime binding | Active curriculum recipe includes concept config hash and effective seed, alongside grids/alignment/switch | Altered concept config and legacy missing proof reject before an optimizer update |
| State accounting | Initial and per-epoch saved batch counts follow the actual concept plan; resume recomputes the selected epoch for multiplied and plain plans | Fixes strict resume incorrectly comparing ordinary image counts against concept occurrence counts |
| Actual training | Full, LoRA, FP32 ReLoRA and native Control; native and packed parent-hybrid bases, live Qwen, MNT2 and GAS3 | Fixed multiplier with checkpoint2; uniform multiplier and drawn seed with checkpoint26 after warmup; actual replay consumption is required |
| Continuation | Replayed model inputs, crop boxes/latent tensors and occurrence sequence match exactly; final model/TE/Control, optimizer groups/moments and pending gradients match within 1e-6 | Plain nonmultiplied plans across all four methods and packed parent-hybrid outpaint Control also exercised |
| Public API | Existing fields compose through create/edit/params/YAML/preflight for all four methods | OpenAPI descriptions updated; defaults unchanged |
| UI | Existing concept/curriculum fields remain schema driven; help describes concept exposures/replay and the crop requirement | Ten Node contracts, including TSX syntax; request types, state/submit/error paths reviewed statically; owner semantic build/browser pending |

The crop grids retain codec/U-Net alignment and full original-image crop geometry. No new API fields/defaults are introduced. Other architectures keep their existing concept/curriculum refusal. Priority and concept order remain mutually exclusive, and online injection, noncrop concept curriculum, dataset rebase and schedule-extension remain separate work.

An exploratory fixture omitted its tag-format declaration and therefore classified all rows as background. That evidence was discarded. The final fixtures declare tagged items and require actual replay exposures; the corrected oracle verifies partial-batch/multiplier accounting independently. Actual tagged data then exposed stale ordinary batch counts in saved state. Production accounting now stores the actual concept plan count. A separate rejection fixture was corrected to use a valid training length rather than tripping the generic no-optimizer-update guard. Exploratory/terminated logs are excluded from accepted evidence.

Final validation: **127 CPU cases passed**, including all 33 new module cases and existing concept/curriculum/codec/shared-planner regression. **10 Node contracts passed**. Changed Python files passed explicit `-m py_compile` and real API/trainer/concept/test-module imports; CUDA remained uninitialized. Training defaults equal HEAD and all 15 crop/curriculum OpenAPI defaults match.

This is tiny-model CPU numerical/lifecycle acceptance using real production training/model/optimizer and frozen packed-weight code. It does not prove official-weight quality, CUDA memory/speed/transfers or mixed-precision numerics for this combination. Calibrated-codec/REPA/auxiliary-loss combinations with concept curriculum remain unaccepted, independently of the earlier codec/objective audit. Plain-plan disk text caches and other untested cross-products retain their existing contracts without new acceptance here. Planning builds per-epoch shared concept plans on both grids; memory/time scale with expanded sample exposures, with source-loop stop checks and progress callbacks. The full MOSS objective remains active.

The option census remains 406 top-level defaults / 446 rows, with 52 shared-unexhausted and eight pending/refused rows. Updated assessments describe this bounded support. See the receipt（非公開証跡） for accepted log/source hashes. Earlier concept and curriculum audits retain their historical cutoff; this audit supersedes only their MOSS epoch-crop concept/curriculum refusal.
