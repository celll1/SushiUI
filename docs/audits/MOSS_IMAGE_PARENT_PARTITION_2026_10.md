# MOSS parent-token partitions (2026-10-18)

Equipped spatial parent-token models support complete-coverage native-codec partition training and global summaries across Full, LoRA, FP32 ReLoRA and native Control. The native diffusion latent grid remains unchanged. Hidden parent grids can expand or contract by integral or rational ratios.

| Surface | Implementation / verification scope | Boundary |
|---|---|---|
| Geometry | Native cores align to the parent denominator and cumulative U-Net factors; threshold and input-token metrics count actual hidden parent tokens; receipts retain both native and parent canvas shapes | Requested splits must fit aligned cells |
| Positions | Root RoPE uses full native-canvas coordinates; nearest-index transport produces the exact slice of full transported fine/coarse parent context | Dense and tiled attention remain different functions |
| Parent IO | Integer expansion/reduction uses existing repeat/pool paths; rational resampling adds conservative native halo before outward alignment; odd integral expansion also covers the 2-to-odd fine-feature interpolation | Codec swaps, local refiners and depth transforms remain refused |
| Caption copies | Down/up recursion resamples fractional copy counts within each original caption token, preserving token-local means | Integral existing paths remain unchanged; generic ambiguous copy counts still refuse |
| Replay / REPA | Non-reentrant tile replay retains gradients; actual hidden-grid REPA can be larger or smaller than native input and stitches through exact rational physical coordinates | REPA cores must land on integral tap boundaries |
| Global summaries | Full noisy native-canvas K/V feed fine native image embeddings before parent IO | Summary geometry stays bound to the native codec |
| Source identity | Newly trained zero-output summaries are excluded from the equipped parent source identity; original embedded summaries and frozen parent IO remain included | Strict original-source ownership and existing structural adapter constraints still apply |
| Persistence | Parent recipe binds topology, ratio, alignment, halo and token-copy policy; all four methods retain strict model/optimizer continuation and generation restoration | ReLoRA remains FP32; official-weight convergence/GPU acceptance remains pending |
| UI/API | Existing fields/defaults remain unchanged; OpenAPI and UI explain parent-aware tokens, alignment and unavailable codec/refiner combinations | Semantic frontend build/type-check is owner-run |

The independent graph oracle compares predictions, fine/coarse REPA, latent/time/text gradients and every model/summary/parent-IO parameter gradient, including trained nonzero parent features. It rebuilds the reference model so native forward hooks own their reference modules. A separate FP64 local-feature oracle checks phase and sampling against full-canvas features away from interpolation boundaries. Fine/coarse root RoPE is compared exactly against full transported contexts for ratios 2, 3, 3/2, 1/2 and 3/4 with variable caption lengths.

Actual trainer tests exercise floating/ConvRot bases, MNT2/GAS2, all four methods, parent residual/hybrid sources, live Qwen, BF16 summary master parameters, rational physical-grid REPA and original-source generation with exact unload. Threefold parent grids exercise the previously unsupported 9-to-2 caption-copy transition.

No GPU is queried or used, no server is started/restarted, and no owner semantic frontend command is run. Main is not modified. The owner's uncommitted structural-transition work has not been merged; it remains separate integration work.

Final CPU evidence and limits are recorded in the receipt（非公開証跡）. Official GPU memory/speed, image quality, remaining training option cross-products, and owner UI acceptance remain required work.

Main integration follow-up: the observed `DIT_STRUCTURE_TRANSITIONS.md` contract converts Full checkpoints at optimizer boundaries, preserving shared Parameter identity and named optimizer slots while rebuilding structural branches. Reconcile its pure `swap_topology` resolver with this branch's `configure_swap(..., install=False)` header-only use. MOSS source token stride is 16 pixels (8-pixel VAE stride plus outer 2×2 packing); VAE stride and DiT token stride must remain distinct during flatten/re-lift. The transition must also preserve MOSS summary/source recipes and exact companion ownership. This is an inspection of uncommitted owner work, not an accepted MOSS transition implementation.

Final evidence: **674 distinct CPU cases passed** (260 parent/U-Net, 409 disjoint regressions and five additional token-metric cases; four repeated threshold cases are counted once). Node contract checks passed 45 tests; syntax transpiles passed 13 files. Changed Python passed `py_compile` and seven changed production-module imports plus the real API routes import, without CUDA initialization. All 32 checked SSOT/API/OpenAPI defaults agree; official-SFT parent Full and existing examples pass header-only preflight. Frontend semantic build/type-check and official GPU acceptance remain pending.

Follow-up: [codec-aligned partitions](MOSS_IMAGE_CODEC_PARTITION_2026_10.md) extend the parent contract to calibrated target-native codecs; codec rejection statements above describe the original parent-only scope. Main structure transitions are now committed as `d7f753be` and still require MOSS integration.
