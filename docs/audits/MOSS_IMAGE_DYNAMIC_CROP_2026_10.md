# MOSS dynamic random-crop Control

Date: 2026-10-18. Branch: `codex/moss-image`. Previous milestone: `d3c3d239`.

Ordinary online-concept Control now accepts `bucket_strategy=random_crop`. Source-size cropping retains the shared encoder's random draws and its upscale-only-when-needed behavior. Exact source dimensions, resized-canvas dimensions and integer crop coordinates are captured from the encode actually sent to the VAE. Paired maps use that canvas; generated CPU conditions and outpaint known pixels see the exact target crop.

| Surface | Behavior | Boundary |
|---|---|---|
| Immediate latents | New crop per actual encode, with existing exposure/global RNG rules | No fabricated epoch crop or change to the random draw count |
| Buffered latents | Geometry follows the source-keyed latent until refill | Cached geometry and target/source dimensions must agree |
| Continuation | MOSS architecture runtime owns a strict crop proof and one geometry entry per saved latent | Existing RNG/optimizer/pending-gradient and online source journal contracts remain required |
| Generated conditions | Full crop recipe joins the content/version/size cache key | `pre_generate` caches on demand after a dynamic crop is known; processor quality remains unaccepted |
| Public settings | Existing API fields and defaults; required-value choices expose random crop | Ordinary unjournaled Control crop configurations remain refused |

This supersedes the dynamic-random-crop refusal in the previous ordinary-geometry audit only within the recorded online-concept contract. Other precision/topology/codec/REPA cross-products, official-weight GPU quality/VRAM/speed and owner frontend semantic build/browser acceptance remain pending. The full integration goal remains active.


## CPU acceptance

The final focused regression passed 202 tests with one skip. The existing REPA historical-source mirror check skips because its pinned Git object is absent in this worktree; current-source REPA checks pass. Eight dynamic Control cases exercise packed parent/hybrid tiny production components, live Qwen, FP32, batch size one, MNT2/GAS3, resolution curriculum and both random bucket selection and disabled-bucketing area fit. Outpaint and generated conditions each cover immediate encoding and a saved latent window that actually contains owned online sources. Moved-folder resume compares exact latents, text/masks, times, conditions and loss maps, followed by weights, optimizer/named pending gradients and exposure counts. The independent oracle reconstructs encoder draws from a copied pre-encode RNG state and verifies actual VAE pixels; a latent-content lookup checks that buffered conditions match the pixels that produced the saved latent.

Twenty-three boundary cases cover differently sized paired maps on original/upscaled canvases, malformed boxes and dimensions, absent/mismatched saved geometry, owned map copies, per-crop generated-cache identity and exact encoder draw count. The generated processor is a CPU identity stub; learned detector quality is unaccepted. A public API/YAML-to-real-worker case reaches two CPU Control optimizer updates on tiny floating components, using temporary SQLite and disabled core metric run IDs. Existing all-method worker dispatch, Control crop, ordinary online geometry contracts, published constraints, common image preprocessing and REPA region/injection regressions also pass, as do actual center-crop Control/LoRA continuation checks. This establishes the listed paths rather than all MOSS codec/precision/topology combinations.

Explicit `py_compile` and real imports pass with CUDA initialization stubbed and checked false. Ten Node frontend contract tests and TSX syntax checks pass. Static frontend review covers existing request types/defaults, required-value preservation, restored settings, Control warning state and submission/error/cancellation paths; owner semantic build/typecheck and browser acceptance remain separate. Source/log hashes and per-module counts are in the CPU receipt（非公開証跡）. The implementation census remains 406 top-level defaults and 446 rows, including 49 shared rows whose full cross-products remain unexhausted and eight pending/refused controls.
