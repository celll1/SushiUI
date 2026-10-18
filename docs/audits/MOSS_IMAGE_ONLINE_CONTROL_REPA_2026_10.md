# MOSS online Control REPA and source lifetime

Date: 2026-10-18–2026-10-19. Branch: `codex/moss-image`. Previous milestone: `294aaf38`.

Journaled online Control REPA reads the owned compressed source images after an online latent enters a saved buffer. Actual encoder pixels and saved resized-canvas geometry determine teacher and condition inputs. The existing Control pixel transport and online journal signatures remain the continuation contract.

The real online/window test exposed a startup warning crash: a later conditional `emit_training_warning` import made the name local to `train()`, so earlier warning calls could raise `UnboundLocalError`. The existing module import now serves the whole method. Startup skip notices also distinguish persistent sources: journal-owned images reopen for REPA, whereas ephemeral swap injections whose pixels are released retain their injected-only skip policy. MOSS Outpaint keeps the bytes until conditions are built, so those retained inputs also receive REPA without the skip notice. A separate real ephemeral run exposed initial prefill trying to open `danbooru://` as a file; it now reads ready-image bytes and mirrors refill lifetime rules.

| Surface | Acceptance target | Boundary |
|---|---|---|
| Owned online pixels | Exact teacher/condition pixels on resize, center and random fitting | Compressed source objects travel with checkpoints |
| Saved online window | Resume checkpoint must actually contain canonical online latent keys and pending gradients | Future unrecorded arrivals stay fresh |
| Exposure and warmup | Combined source/replay/multiplier plan, drawn/restored seed and complete-epoch accounting | Same existing per-run journal recipes |
| Collector | Transport-mocked real worker and stop/error checks | No live service acceptance |
| Ephemeral compatibility | Real swap-prefill execution and a single truthful REPA skip warning | Nonconcept noncrop collection retains volatile scheduling |

Frozen teacher and generated detector fixtures verify pixels and continuation, not learned quality. Other codec/precision/topology/online settings, official-weight GPU quality/VRAM/speed and owner semantic frontend build/browser acceptance remain pending. The full MOSS goal remains active.


## CPU acceptance

Main suites passed 35 focused cases and 193 regression cases. A final source-lifetime adjustment was checked by 20 notice/actual-run cases, including retained Outpaint pixels. Together the scopes contain 229 distinct CPU cases (248 executions), with zero skips; the broad suites preceded that final warning-only predicate adjustment. The focused suite includes 12 owned-online Control cases crossing resize/center/random fitting, immediate/windowed latents and generated/outpaint conditions, all with tiny packed parent/hybrid production components, FP32, live Qwen and MNT2/GAS3. Random-crop cases use uniform exposure multipliers and a drawn/restored seed. Window continuation selects only pending checkpoints whose actual serialized latent buffers contain canonical online keys; teacher inputs on both baseline and replay must include owned `.moss-online` files. No ready images are drained on recorded replay.

An independent VAE pixel oracle, latent-content keyed window oracle and teacher fixed-square oracle verify exact pixels. All train forwards must carry REPA pixels and the projector must change from initialization. Moved-folder continuation compares exact clean latents, text/masks, times, conditions, applicable loss maps and teacher pixels, followed by model/optimizer/pending gradients/projector within 1e-6 and exact exposure counts. Two additional cases continue in the second epoch with no-bucket area fitting. One transport-mocked real collector-thread case covers windowed random Control REPA, verifies worker shutdown/errors, and replays recorded pools. A public API create/edit/YAML-to-real-worker case reaches two CPU optimizer updates with REPA and windowed online concepts; it uses temporary SQLite and disables core metric run IDs.

A real ephemeral LoRA run completes six optimizer updates, emits the skip warning exactly once, and applies REPA to ordinary batches while released injected batches retain the intended skip. A second six-update Control Outpaint run keeps source pixels through teacher/condition preparation, applies REPA on every forward and emits no injected skip notice. Its ReadyImage fixture uses actual bucket dimensions. Two source-lifetime notice cases and existing notice/event-channel tests pass. Regression includes all-method online concept/crop tests, offline Control REPA, shared teacher-region guards and SenseNova four-phase gradient parity; removing the conditional warning import changes Python name binding rather than those math paths. Per-module counts and source/log hashes are in the CPU receipt（非公開証跡）.

Explicit compilation of seven changed/new Python files and real imports pass with CUDA initialization stubbed and checked false; the static symbol table also proves `emit_training_warning` is global in `BaseTrainer.train`. Ten Node frontend contract tests and TSX syntax checks pass. Static UI review covers unchanged request fields/defaults, journal/ephemeral hint conditions, restored settings and existing submit/error/cancellation paths. Owner semantic build/typecheck and browser acceptance remain pending. The census remains 406 top-level defaults and 446 rows, including 49 shared rows whose complete cross-products remain unexhausted and eight pending/refused controls.

Teacher and detector fixtures are synthetic CPU models; live-service behavior, unrecorded future arrival equivalence, learned quality, other codec/precision/topology/options and official-weight GPU quality/VRAM/speed remain unaccepted. Nonconcept noncrop collection remains volatile. Main was checked at `36a4bf25`, unchanged from the previous shared U-Net inspection. The full MOSS goal remains active.
