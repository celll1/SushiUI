# MOSS online crop resolution curriculum

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `9f50e468`.

Online image injection now composes with epoch-crop resolution curriculum. Warmup uses the actual recorded batch schedule, including injected batches, multiplied by MNT. The grid switches at the first following complete-epoch boundary whose cumulative steps reach the requested warmup count. It never switches partway through an epoch. An empty buffer contributes no injected batches; images that arrive after epoch planning wait for a later epoch.

| Surface | Behavior | Acceptance / boundary |
|---|---|---|
| Physical grids | Existing lcm(64, codec/U-Net alignment) normal/warmup grids and deterministic crop pixels | Independently checked warmup/normal phase sequence, actual VAE pixel oracle and physical latent/condition tensors |
| Actual boundary | Recorded ordinary plus injected batches determine complete warmup epochs | Injection makes a boundary earlier than the ordinary-only forecast; zero/unreachable warmup and identical grids covered |
| Future totals | Before collection, future epochs estimate ordinary batches only; observed additions and revised phase forecasts reanchor the existing LR timeline | Epoch-based runs adjust totals; explicit step limits retain their requested bound |
| Durable state | Each immutable journal includes prior actual batches, phase and compact base-count history; matching runtime/training-state reference binds it | Recorded epochs replay without collector drains; known previous/current journal chains must agree; old journals can be pruned without losing the cumulative proof |
| Four methods | LoRA, Full, conditional FP32 ReLoRA and native Control, floating native or packed parent-hybrid sources | Live Qwen, MNT2/GAS3, warmup and normal-phase pending-gradient continuation, REPA and generated/outpaint Control |
| Generation | Curriculum affects training geometry; generation reload keeps its existing codec/architecture contract | Four trained parent-hybrid artifacts reload through production CPU generation |
| API / UI | Existing enable/steps/scale controls; defaults unchanged; contextual online help explains observed boundary and estimated future totals | Create/edit/params/YAML/preflight, Node contracts and syntax/static review; owner semantic build/type-check and mounted browser acceptance pending |

Keep `.moss-online` with training checkpoints. Recorded inputs replay exactly within the tested contract. Unrecorded future epochs collect fresh images, so future network arrivals cannot promise equivalence to an uninterrupted run. Compact cumulative state survives pruning of unreferenced past journals. Changes to active warmup options, physical grids, epoch count or MNT do not constitute exact continuation. Explicit step mode derives effective epochs from its step bound, following the shared trainer's existing precedence.

Concept ordering plus online injection remains refused. Priority/online/curriculum, calibrated-codec and arbitrary precision/optimizer combinations are not exhaustively accepted here. New integration tests use tiny real production model/codec/trainer/optimizer paths on CPU in FP32, with frozen packed sources and explicit owned-weight materialization where required. No live network, official weights, CUDA context or server is used. GPU quality, VRAM, speed and owner UI/build acceptance remain pending. The full MOSS objective remains active.

Final validation: **356 CPU cases passed with no skips** across ten test modules, including **38 online-curriculum cases** and **11 positive-axis bucket cases**. Existing online/crop/Control/curriculum, caption synchronization, no-bucket geometry/order and temporal bucket/cache golden tests are included. **10 Node contracts passed** and both composed UI components passed syntax-only transpilation. Explicit `-m py_compile`, real API/trainer/handler/new-module/test imports, all 15 crop/curriculum plus 31 online schema defaults/nullable omissions, unchanged SSOT and CUDA-uninitialized assertions passed. Owner semantic build/browser acceptance remains pending. The census stays 406 defaults / 446 rows, 49 shared-unexhausted and eight pending/refused; online and curriculum assessments now describe their bounded composition.

The earlier [online crop audit](MOSS_IMAGE_ONLINE_CROP_2026_10.md) retains its historical cutoff; this audit supersedes its online/curriculum refusal only. Accepted source/log hashes are recorded in the receipt（非公開証跡）.

The physical-grid partition oracle exposed an existing shared bucket-generator defect: alignment could floor an axis to zero, and the crop selector could choose that candidate before dividing by its height. The generator now excludes zero axes, preserving the order and values of valid candidates. Positive-axis/alignment, standard 1024px table identity and real 64/128px selection/crop tests cover this correction.

Frontend static review: the existing schema-backed crop/online state still drives the contextual text. Request types, setters, edit/default arrival, submission, cancellation and error paths are unchanged. New text explains observed warmup and estimated future totals. Backend preflight and runtime proof reject incompatible settings; existing epoch/source planning stop checks remain active. Owner semantic build/type-check and browser acceptance are separate from Node contracts and syntax checks.

Exploratory negative tests exposed fixture selection mistakes: step mode derives effective epochs, and a damaged step-2 optimizer must be explicitly selected instead of an unchanged latest checkpoint. The final tests use epoch mode for effective-epoch changes and retain/select the pending step-2 artifact for every damage case. Failed exploratory logs are excluded from accepted evidence.

Main was inspected read-only at `4ca8280e`. Since the preceding milestone, its additional commit tests Anima parent-lift learning rates; shared rewiring/training code has no added committed or uncommitted changes to port here. Dataset rebase, schedule extension and arbitrary runtime policy changes remain outside this strict continuation contract.

Broad regression also found an older nonbucket dimension fixture missing the existing static metadata helper invoked by bucket caption synchronization. It now binds the real `BaseTrainer._sensenova_bucket_metadata`, matching the existing caption-sync fixture; dimension/caption assertions are unchanged.

Live-worker stochastic acceptance is not established: `DanbooruImageCollector._pick_path` and `_pick_query` currently consume the global Python random stream. Their background timing can interfere with training RNG and base-batch replay, unlike the deterministic local collector used by these tests. Isolating those draws is a concrete remaining CPU-verifiable task; this milestone does not claim live-worker exact stochastic continuation.
