# MOSS Control REPA target pixels

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `3a0c3d5b`.

Native Control now lets REPA follow saved random-crop latent windows. Its per-source exact resized-canvas dimensions and integer crop coordinates reconstruct the VAE target pixels before the fixed-square teacher resize. Immediate encoder pixels are reused directly; buffered/disk inputs reconstruct the same target canvas, avoiding a second approximation from rounded original-pixel regions. Resize/center disk latents follow their resolved producer strategy.

| Surface | Behavior | Boundary |
|---|---|---|
| Random immediate encoding | Reuse captured VAE bucket pixels | Existing shared immediate mode |
| Random latent windows | Validate saved crop and reconstruct exact target pixels | Exception scoped to native MOSS Control |
| Offline disk latents | Rebuild target resize/center canvas before teacher squish | Existing deterministic Control disk producer |
| Paired/generated/outpaint | Teacher sees clean target pixels, independent of condition maps/masks | Detector and teacher quality remain unaccepted |
| Continuation | New `moss-control-resized-canvas-v1` transport binds optimizer/runtime | Older Control REPA transport refuses; other MOSS methods retain their previous transport |

Buffered/disk teacher inputs can re-decode their target sources. This work establishes pixel and continuation correctness rather than memory/speed gains. The shared no-metadata random-window refusal remains unchanged for other architectures. Other codec/precision/topology/online/REPA-teacher cross-products, official-weight GPU quality/VRAM/speed and owner semantic frontend build/browser acceptance remain pending. The full MOSS goal remains active.


## CPU acceptance

The final regression passed 282 CPU cases; ten existing CUDA-only REPA precision/preview/resume cases were skipped with GPU availability disabled. Twelve actual Control cases cross random immediate/windowed latents and resize/center disk latents with paired, generated and outpaint conditions. They use tiny packed parent/hybrid production components, live Qwen, FP32, priority ordering, batch size one and MNT2/GAS3. A pending checkpoint at forward two moves to another run folder; eight remaining forwards match exact clean latents, text/masks, times, conditions, loss maps and teacher pixels. Model, optimizer, named pending gradients and projector state match. The projector must actually change from initialization, and all nine teacher inputs across baseline/resume are checked against an independent pixel oracle. Teacher/detector models are frozen synthetic CPU fixtures; no learned-teacher quality is established.

An actual legacy-transport checkpoint refuses before optimizer updates. A public create/edit/YAML-to-real-worker case preserves recorded random-window mode, enables frozen-teacher REPA and reaches two CPU optimizer updates, with temporary SQLite and disabled core metric run IDs. Boundary oracles check the exception is Control-scoped, preserve exact upscaled-canvas pixels without rounding the teacher crop, retain captured pixel identity and refuse missing/wrong geometry. Existing shared REPA guards, MOSS pixel/projector/sidecar/objective tests, ordinary Control, disk-cache regeneration, dynamic geometry and required-value/worker paths also pass. Their per-module counts and source/log hashes are in the CPU receipt（非公開証跡）.

Explicit compilation of eight changed/new Python files and real imports pass with CUDA initialization stubbed and checked false. Ten Node frontend contract tests and TSX syntax checks pass. Static UI review covers unchanged request fields/defaults, restored settings, architecture guards, the new Control REPA hint and existing submit/error/cancellation paths. Owner semantic build/typecheck and browser acceptance remain pending. The census remains 406 top-level defaults and 446 rows, including 49 shared rows whose complete cross-products remain unexhausted and eight pending/refused controls.

Main was inspected at `36a4bf25`; changes since `47ce8e39` add Anima bridge-gain audit/probe scripts and controls, with no added common U-Net implementation. Other codec/precision/topology/online/teacher combinations and official-weight GPU quality/VRAM/speed remain unaccepted. The full MOSS goal remains active.
