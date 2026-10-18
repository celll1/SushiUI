# MOSS ordinary-geometry online concept plans

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `3e259cd4`.

The combined online concept catalog now also supports ordinary bucket/area-fit geometry with epoch crop augmentation disabled. Compressed source images, original dimensions, selected physical dimensions, tags, resolved captions and the final shared concept/exposure schedule are recorded under `.moss-online`. The shared ordinary geometry preparation uses canonical source identities for online random bucket selection; physical paths still locate the owned images.

| Surface | Implementation | Acceptance boundary |
|---|---|---|
| max/random bucketing | Original-size, per-source/per-epoch deterministic selection through the existing concept resolution preparation | Physical targets use the existing pixel transform; no epoch crop spec is fabricated |
| No bucketing | Shared area fit and active codec/U-Net alignment | Source aspect and actual aligned dimensions govern batching |
| Observed epoch totals | Existing cumulative online timeline with ordinary-only normal/warmup forecasts | Final classification/replay/multiplier regrouping can produce signed batch deltas |
| Resolution curriculum | Phase selected from recorded prior actual batches times MNT before applying geometry | Complete-epoch boundaries; disabled curriculum retains normal geometry |
| Durable continuation | Existing optimizer/training-state/journal proofs plus an active geometry contract | Moved run folders preserve logical identities; unrecorded future arrivals remain fresh |
| Control geometry | Ordinary center-crop metadata aligns paired maps, generated CPU detector inputs and outpaint known pixels with the target | Random bucket selection is supported; Control `bucket_strategy=random_crop` remains refused pending dynamic transform capture |
| Latent windows | Logical source keys preserve owned-media references through saved CPU windows | Ordinary datasets retain their previous path keys |
| Worker dispatch | All four MOSS methods forward saved bucket strategy and resolution mode; ReLoRA priority config is initialized and MOSS Control forwards priority ordering | Public API/YAML-to-worker CPU integration; other architecture dispatch retains previous geometry defaults |
| Public options / UI | Existing settings, no new REST parameter/default; journal hint also follows MOSS concept selection | Owner semantic frontend build and mounted-browser acceptance remain pending |

Keep `.moss-online` with training checkpoints. Resize and center-crop pixel strategies have independent target/Control pixel checks. Ordinary Control random-crop pixel fitting remains an implementation follow-up, distinct from random bucket selection. Crop and ordinary geometry have different active recipes; changing geometry, concept policy or effective seed requires a fresh compatible run rather than silent replay. Ordinary nonconcept online injection retains its earlier volatile behavior. Priority plus concept ordering, dataset rebase, schedule extension, remaining cross-products and official-weight GPU quality/VRAM/speed remain separate acceptance work. The full MOSS goal remains active.

CPU acceptance and source/log hashes are recorded in the verification receipt（非公開証跡）. This audit supersedes the noncrop online-concept refusal in earlier dated audits only for the new recorded geometry contract.


## CPU acceptance scope

The new actual-trainer matrix uses FP32 tiny production components with a packed parent/hybrid DiT source, explicit floating Full/ReLoRA ownership, live Qwen, batch size one and MNT2/GAS3. Max/random/no-bucket geometry is exercised with curriculum off/on for all four training methods. Saved artifacts are loaded for generation; moved-folder continuation compares exact latents, text/masks, times and applicable Control/loss-map tensors, then model/optimizer/named pending gradients and completed exposure counts.

Sixteen latent-window cases use all four text modes across the four methods. A pending checkpoint is selected only when its serialized latent window actually owns a canonical online source key. Plain order uses frozen disk text caching; CPU-prefetch also freezes the TE, while live/window modes exercise Qwen updates. Epoch-based two-epoch totals, a second-epoch checkpoint and uniform multipliers with a drawn seed have separate four-method tests. Center-crop tests compare independent PIL target pixels and outpaint conditioning; one additional generated-Control case checks the CPU detector input against the center-cropped source. The detector is mocked; learned detector quality is unaccepted. A transport-mocked real collector thread covers the ordinary no-bucket LoRA path.

Independent contract oracles make one online image introduce a fourth eligible label: 15 ordinary items in six partial batches become 16 items in four complete batches. Both normal-only and two-warmup-epoch, max/no-bucket plans produce a -2 per-epoch effective delta and replay with -4 cumulative delta after old history is pruned and the run moves. Changed original/selected dimensions, concept proof, policy and seed refuse. A differently sized paired map uses the same source-canvas center crop. Published Control constraints preserve crop augmentation and admit center crop as a conditional choice; the backend still rejects unrecorded center-crop combinations.

Frontend static review covers request types, schema/default arrival, restored settings, required-value auto-adjustments, Control geometry warnings, submission and existing error/cancellation paths. The capability table no longer forces MOSS Control crop augmentation off. The generated table retains 406 top-level defaults / 446 rows, with four ordinary-geometry controls assessed explicitly; 49 shared rows and eight pending/refused controls remain. Owner semantic build/typecheck and browser acceptance are separate gates.

These results do not establish official-weight quality/VRAM/speed, other precision/topology/codec cross-products, or REPA with this new ordinary online path. The main checkout was inspected at `b194194b`: only precision optimizer fixture changes followed `4ca8280e`, with no new common U-Net implementation in the inspected paths.


## Worker acceptance and regression receipts

The broad numerical regression passed 391 tests across 14 modules, with zero skips. That run preceded the final worker dispatch repair. A further 16 tests passed after that repair: public API creation/editing persists real YAML, then invokes `train_runner.main()` against a temporary SQLite database. Eight MOSS cases run the actual tiny floating-source LoRA, ReLoRA, Full and Control trainers for two CPU optimizer updates, each with concept or priority ordering. The other eight cases use consumer spies to preserve historical dispatch for a non-MOSS marker; they do not establish other architectures' numerical acceptance. Core trainer devices/VAE are overridden to CPU/FP32, progress transport is mocked, and core run IDs are disabled to avoid writing metrics to the live database.

This exposed and repaired saved `crop`/`random` settings being replaced by `resize`/`max`, an uninitialized ReLoRA priority variable, and missing MOSS Control priority forwarding. The final dispatch path is covered by the 16 targeted tests rather than a second full 391-test run. Together the two scopes account for 407 passing CPU cases. Explicit compilation and real imports cover changed backend modules, including the worker, with CUDA initialization stubbed and checked false. Ten Node frontend contract tests and TSX syntax checks pass; these are separate from owner-run semantic builds/typechecks and browser acceptance.
