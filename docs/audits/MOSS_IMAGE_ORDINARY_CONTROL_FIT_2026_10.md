# MOSS ordinary and priority Control pixel fitting

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `16e14579`.

MOSS native Control now accepts ordinary center and random pixel fitting without requiring online collection or concept ordering. Center geometry is derived from the source canvas before condition generation. Random geometry retains the existing encoder draws and buffered reuse; standalone MOSS runtime state owns the geometry for each saved latent window. A pixel-fitting recipe binds the strategy during continuation. Existing online-journal runtime shapes remain intact.

| Surface | Implementation | Boundary |
|---|---|---|
| Paired conditions | Same source canvas and exact target crop, including differently sized maps | Ordinary/priority paths retain references |
| Generated conditions | Center recipes are attached before pre-generation; dynamic random crops cache after encode | CPU identity detector verifies pixels; learned detector quality remains unaccepted |
| Outpaint | Known pixels, masks and loss maps follow target geometry | Native crop-mask conditioning |
| Runtime | Standalone random-crop geometry accompanies saved latent windows; existing RNG and pending gradient restoration | Incompatible/missing recipes or geometry refuse |
| Public API / UI | Existing fields/defaults; ordinary center/random choices no longer require online concepts | Epoch crops still use resize; disk latent caches remain refused |

This extends the previous online-concept-only Control crop acceptance. Other codec/precision/topology/REPA cross-products, official-weight GPU quality/VRAM/speed and owner frontend semantic build/browser acceptance remain pending. Ordinary nonconcept online collection retains its existing behavior and is outside this new offline-dataset acceptance. The full MOSS goal remains active.


## CPU acceptance

The final focused regression passed 191 tests without skips. The 24-case actual-trainer matrix crosses center/random fitting, immediate/windowed latent encoding, paired/generated/outpaint conditions and normal/priority ordering. It uses tiny production FP32 components, a packed parent/hybrid source, live Qwen, batch size one, a 64-pixel bucket grid, MNT2/GAS3 and ten training forwards. A pending checkpoint at forward two moves to a new run folder. Exact latents, conditioning tensors, text/masks, timesteps and applicable loss maps match continuation; weights, optimizer state and named pending gradients also match. Independent target/condition pixel oracles from the dynamic-crop audit remain active. Generated detectors are identity CPU stubs; learned detector quality is unaccepted.

Two public API create/edit/YAML cases invoke the real worker with ordinary priority crop settings and reach two CPU Control optimizer updates. They use temporary SQLite, CPU/FP32 overrides and disabled core metric run IDs. Five actual checkpoint cases refuse missing standalone pixel proof, missing pixel strategy recipe, invalid coordinates, mismatched buffer keys and a changed strategy before an optimizer update. Remaining tests cover existing journaled dynamic geometry, Control dataset/resume/preview, crop pixels, ordinary online plan contracts, priority crop grouping and published required-value rules. Their per-module counts are recorded in the CPU receipt（非公開証跡）.

Explicit compilation of all ten changed/new Python files and real imports pass with CUDA initialization stubbed and checked false. Ten Node frontend contract tests and TSX syntax checks pass. Static frontend review covers unchanged request fields/defaults, required-value preservation, restored settings, ordinary crop warning state and existing submission/error/cancellation paths. Owner semantic build/typecheck and mounted-browser acceptance remain pending. The implementation census remains 406 top-level defaults and 446 rows, with 49 shared rows whose cross-products are unexhausted and eight pending/refused controls.

Main was inspected at `087bfea3`: additions since `b194194b` are Anima precision verification scripts and documentation, with no added common U-Net implementation. This change does not establish other grid/precision/codec/topology/REPA combinations or official-weight GPU quality/VRAM/speed. The complete MOSS goal remains active.
