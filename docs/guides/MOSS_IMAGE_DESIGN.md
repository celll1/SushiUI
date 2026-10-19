# MOSS-Image integration status

Updated 2026-10-19. Changes remain on dedicated branch `codex/moss-image`.
Code and Base/SFT weights were confirmed Apache-2.0; retained LICENSE files and
pinned revisions remain in the deployed `<PRIVATE_PATH>` artifacts.

| Surface | Implemented / verified | Remaining work / boundary |
|---|---|---|
| Weights | Packed Base/SFT DiT, shared packed Qwen, tokenizer and native VAE; strict readback/provenance | Broader quantization quality comparison |
| Generation | All four image operations; native Euler plus stochastic Euler, Heun, DPM++ 2M/SDE and UniPC; native/uniform, snapped Karras/exponential grids; native-sigma CFG curves, per-image SNR adaptation, final-velocity quantile clipping, joint-attention NAG and skip guidance; LoRA/LoHa/LoKr, floating-target DoRA and native multi-Control with step/MMB weights; masks, seed/batch, previews/cancel, phase offload, immutable generation block swap and VAE tiling | Remaining epsilon/VP sampler ports and reference conditioning |
| Acceleration | Spectrum raw-velocity output or joint-prefix forecast, native-time coordinates; FBCache joint residual with configurable indicator; branch/stage/NAG isolation, adapter/Control window invalidation, immutable block swap; all 17 existing controls in four image panels and API/PNG receipts | Approximate outputs; official single-prompt measurements are not general quality acceptance; both disabled by default |
| Generation API results | All four public routes verified through real ASGI handlers and isolated gallery; 18 focused tests and 952-test CPU regression; txt2img batches retain all images, per-image initial/ancestral seeds and replay metadata; atomic save/cancel cleanup; skip-gallery arrays reach queue/Studio | Editing APIs retain their existing single-image request contract; owner live REST/UI acceptance pending |
| Attention | Common dense conduit for DiT caption-refinement and joint blocks; native/Flash/TQ training, native/Flash/Sage/TQ generation; strict training kernel failures, inference fallback and observed metadata; 42 tiny FP16/BF16 CUDA cases plus official SFT 1024px/50-step Flash+32-block swap generation | Sage has no backward; SLA structural attention refused; external Qwen remains Transformers SDPA; official-weight alternative-kernel quality remains bounded |
| Training API | Public LoRA/LoHa/LoKr/Full, floating-base DoRA and native paired Control; conditional FP32 ReLoRA; POST/GET params/PUT and YAML preflight verified through ASGI with temporary real DBs; Control memory/group/reconstruction constructor wiring now requires actual worker conductor/mode proof ([audit](../audits/MOSS_IMAGE_FP8_MUTABLE_SWAP_2026_10.md)) | Owner live branch REST/UI acceptance; no server restart performed |
| Adaptive gradient controls | Named per-parameter scales/counts restore across Full/LoRA/FP32 ReLoRA/Control; native/packed parent-hybrid, Qwen, MNT/GAS and grouped CPU hooks; active-policy/ownership refusal, zero-scale and small-norm fixes, independent probe/spike logs and API/SSOT UI verified | Diagnostic windows/quotas remain session-local; active-clip topology transitions, mixed precision, GPU transfers/quality remain unaccepted. See [gradient audit](../audits/MOSS_IMAGE_GRADIENT_CLIP_2026_10.md) |
| Online collection options | Static/manual/automatic deficiency queries, weights, signed score filters, API/bandwidth/buffer controls and speed monitoring; public four-method worker consumption, startup failure propagation and bounded thread cleanup CPU verified | HTTP is mocked; live remote-service behavior and GPU/quality remain pending. See [collection audit](../audits/MOSS_IMAGE_ONLINE_COLLECTION_2026_10.md) |
| Epoch crop augmentation | Actual pixel crops, epoch re-bucketing, on-the-fly latents and strict crop/grid continuation for LoRA/Full/FP32 ReLoRA/Control; schema-backed UI/API/YAML | Native/packed parent-hybrid live-Qwen CPU replay; Control aligns paired maps, CPU detector inputs, cache keys and outpaint known pixels; priority entry order/repetition retains exact epoch crop plans; resolution curriculum uses warmup/normal crop grids; online injection now has durable epoch journals with generated/outpaint Control; online resolution curriculum uses recorded complete-epoch counts and compact cumulative proof; online/concept now builds and journals a combined source/exposure plan; GPU and other combinations pending; see [crop](../audits/MOSS_IMAGE_CROP_AUGMENTATION_2026_10.md) and [Control follow-up](../audits/MOSS_IMAGE_CONTROL_CROP_2026_10.md) |
| Priority sampling | MOSS crop priority/ordinary batches retain crop geometry and metadata; exact per-epoch counts, effective-policy continuation; Control YAML retains priority and noncrop ordinary items retain paired references | All-method native/packed parent-hybrid CPU continuation; epoch accounting and default/legacy boundaries recorded in [audit](../audits/MOSS_IMAGE_PRIORITY_CROP_2026_10.md); GPU and additional combinations pending |
| Calibrated codec + crop objectives | Inherited floating codecs compose with epoch crops, curriculum and pixel REPA across Full/LoRA/FP32 ReLoRA/Control; selected MSE auxiliary, priority and outpaint paths | CPU actual-pixel, frozen-VAE, projector/optimizer/pending-gradient continuation, artifact generation and public API acceptance; tiny FP32 fixtures, synthetic teacher; other combinations and GPU pending; see [audit](../audits/MOSS_IMAGE_CODEC_CROP_OBJECTIVES_2026_10.md) |
| Noncrop concept resolution curriculum | Max/random resize bucketing or original-area fitting without buckets; deterministic per-item/epoch geometry, actual focus/replay/multiplier counts, phase-aware disk/swap caches and bound continuation | All four methods, live Qwen, floating/packed parent-hybrid, epoch/step-based schedules and outpaint exercised on CPU; disk latents retain shared center crop; see [audit](../audits/MOSS_IMAGE_CONCEPT_RESOLUTION_2026_10.md) |
| Crop resolution curriculum | Normal/warmup crop grids, physical alignment and exact cumulative warmup epoch counts, including priority repetition or concept focus/replay/multiplied occurrences and MNT; active effective schedule binds continuation | All-method native/packed parent-hybrid, pre/post-switch pending continuation, priority/outpaint CPU acceptance; zero/no-effect and schema UI/API checked; GPU, schedule extension and other combinations pending; see [audit](../audits/MOSS_IMAGE_CURRICULUM_CROP_2026_10.md) |
| MNT sampling / strict continuation | Four noise modes, optional timestep strata and runtime binding of effective iterations/mode/active alpha/stratification; SSOT UI defaults | Native all-method and packed parent-hybrid MNT4/GAS3 pending continuation, trajectory limits, changed/missing-contract refusal and public API/YAML/real-worker policy verified on CPU; older MNT checkpoints require fresh training; GPU and additional precision/codec combinations pending; see [audit](../audits/MOSS_IMAGE_MNT_SAMPLING_2026_10.md) |
| Runtime FP8 base | Frozen native DiT E4M3FN/E5M2 from floating/decoded ConvRot, source/function-bound LoRA/LoHa/LoKr and native Control artifacts, strict continuation and reversible generation replay | Native and packed parent-hybrid MNT4/GAS3 continuation, actual saved-adapter generation, API/YAML/worker and FP8 arithmetic/input-gradient CPU oracles. Qwen/structural precision unchanged. Floating-Qwen Control text DoRA is supported; FP8 training supports H2D-only or ordinary fused/grouped mutable slots (base codes remain frozen); existing GAS1/no-EMA/topology limits apply to mutable slots. Partial Full and ReLoRA now support a frozen FP8 complement with floating update/merge owners; see the following row. Fully owned Full FP8 updates, DiT DoRA and non-auto ConvRot remain refused. Control windows, mixed base policies, PNG/cancel restoration and swapped-codec/global-summary hybrid continuation are CPU verified; generation can retain extra memory, GPU gains unaccepted; see [base audit](../audits/MOSS_IMAGE_FP8_BASE_2026_10.md) and [Control audit](../audits/MOSS_IMAGE_FP8_CONTROL_2026_10.md) and [frozen-swap audit](../audits/MOSS_IMAGE_FP8_SWAP_2026_10.md) and [mutable-slot audit](../audits/MOSS_IMAGE_FP8_MUTABLE_SWAP_2026_10.md) |
| Partial Full / ReLoRA FP8 | Ownership-v2 frozen complements; floating optimizer/merge targets; exact decoded-F32 plus row-scale Full restoration; native/packed parent-hybrid pending continuation and cumulative ReLoRA generation; separate validated INT8 output | Caption-only, DiT-only, BlockSkip middle and TE-only scopes; Schedule-Free evaluation export CPU acceptance is recorded in [audit](../audits/MOSS_IMAGE_FP8_FULL_2026_10.md). Full with every native Linear owned still cannot update FP8 weights. Conventional mixed streaming and refiner-only/joint ownership have bounded CPU acceptance in [follow-up](../audits/MOSS_IMAGE_FP8_OWNED_SWAP_2026_10.md); new fused/grouped streaming, physical GPU transfers/quality and broader combinations remain pending |
| MNT gradient cosine | Read-only incoming-gradient hooks on conventional/fused/grouped backward, pass-local scaler normalization, current sampler medians, all owned 2D leaves and deterministic independent-side projections | Batch1/MNT>1; native/packed parent-hybrid all-method pending/toggle continuation, grouped Full/Control, Control REPA, public worker and LoRA/Control CPU AOT pass. Qwen uses TE1; other leaves use UNet. Approximate 2D-only diagnostic; GPU, other combinations and quality pending; see [audit](../audits/MOSS_IMAGE_GRADIENT_COSINE_2026_10.md) |
| Parameter tracking | Optimizer-owned DiT/Qwen/Control/REPA and structural leaves, including all grouped optimizers; successful-update intervals, session baselines and bounded-block FP64 norms over FP16 CPU snapshots | All-method native/packed parent-hybrid pending continuation, tracking enabled on resume, actual Control REPA, grouped Full/Control and public API/YAML/worker verified on CPU. Qwen uses TE1; other learned leaves use UNet metrics. GPU/performance, snapshot quantization and session-bound baseline limits remain; see [audit](../audits/MOSS_IMAGE_PARAMETER_TRACKING_2026_10.md) |
| Optimizer hyperparameters / gradient clipping | Effective beta/epsilon/decay validated before component loading; API and internal fallbacks use SSOT; optimizer creation errors stop MOSS; resident global clipping retains shared behavior | All-method independent FP64 AdamW weight/moment and clip oracles, default/custom values, pending continuation and public API/YAML/worker transport verified on CPU. Lion has no epsilon; Adafactor keeps its fixed momentum/epsilon policy. GPU kernels and remaining combinations pending; see [audit](../audits/MOSS_IMAGE_OPTIMIZER_OPTIONS_2026_10.md) |
| Optimizer Groups | Mutable Block Swap, block-aligned bins, preserved component LR/options/schedules and layer decay, all-optimizer continuation including empty full-reset ReLoRA merges; CPU native/packed and structural combinations | AdamW/Adafactor, GAS1/no EMA; live ring capacity checked; frozen swap and partitions/depth refuse; block-math compile now has CPU continuation acceptance; GPU acceptance pending; see [audit](../audits/MOSS_IMAGE_OPTIMIZER_GROUPS_2026_10.md) |
| Learning rates / Control depth | Shared component/schedule/depth mechanisms; native Control blocks mapped to matching joint depths with strict active continuation | CPU independent update/rate oracles, all-method packed U-Net/Qwen and grouped Control continuation pass; GPU/quality pending; see [audit](../audits/MOSS_IMAGE_LEARNING_RATES_2026_10.md) |
| Activation dispatch | Shared packed-grid predictor, sync/async saved activations, proactive split/fixed-batch policy and CPU CUDA bypass; schema-owned UI defaults | CPU independent gradients/all-method packed U-Net/Qwen continuation/retry pass with synthetic telemetry; physical GPU calibration and throughput pending; see [audit](../audits/MOSS_IMAGE_ACTIVATION_DISPATCH_2026_10.md) |
| CPU checkpoint inputs | Sync v1 stores selected joint/tile inputs on CPU; async v2 uses bounded event-ordered D2H/H2D, one shared pinned budget and per-attempt leases before OOM retry; all four methods | CPU protocol/gradient/Qwen/U-Net/REPA/continuation/generation and compiler checks pass; actual MOSS CUDA copy/VRAM/speed and owner UI build pending; see [async checkpoint audit](../audits/MOSS_IMAGE_ASYNC_CHECKPOINT_2026_10.md) |
| torch.compile | Resident Full, LoRA/LoHa/LoKr/floating DoRA, FP32 ReLoRA and native Control compile native caption/joint blocks in place; root/Qwen/Control/Full refiner stay eager; mode/dynamic recipe binds continuation | CPU gradients, U-Net/Qwen/pending continuation, merge/reset, generation reload and physical Inductor accepted in the tested scope; Block Swap now keeps residency/host ownership eager, compiling only block math with CUDA graphs and weight freezing disabled; CPU streaming, grouped/fused hooks and refiner acceptance are in [follow-up](../audits/MOSS_IMAGE_COMPILE_SWAP_2026_10.md). CUDA performance and optimized ConvRot kernels remain unaccepted; see [adapter compile audit](../audits/MOSS_IMAGE_COMPILE_ADAPTERS_2026_10.md) |
| Frozen Control text | Fresh Control warmstarts inherit embedded Qwen adapters with train_text_encoder=false, no TE optimizer group; all four text modes, payload/config-bound disk cache, byte-identical TE export, standalone resume after source removal, PNG previews and fresh TE re-enablement verified on CPU | Exact resume retains trainable/frozen ownership and conditioner settings; combined official/GPU acceptance pending. See [frozen-text audit](../audits/MOSS_IMAGE_CONTROL_FROZEN_TEXT_2026_10.md) |
| Control + text adapters | Native paired/outpaint Control plus optional Qwen LoRA/LoHa/LoKr or floating DoRA; independent LR, live encoding, one atomic artifact, strict ordinary/MNT2/GAS4 continuation, global generation application and explicit TE overrides; packed BF16, U-Net/parent/hybrid, PNG previews and pixel REPA exercised on CPU | DiT/VAE and TE base/vision/norms/embeddings frozen. Control-only extended algorithms remain refused. Combined GPU/block-swap/quality and owner UI acceptance pending; see [joint Control audit](../audits/MOSS_IMAGE_CONTROL_TEXT_2026_10.md) |
| Text encoder LoRA | Qwen language Linear adapters; TE-only or joint DiT/caption ownership, independent LR and live encoding; LoRA/LoHa/LoKr and floating DoRA, packed additive adapters; reversible generation with QTE block weights, dynamic text-adapter step windows and exact continuation verified on CPU | Vision/embeddings/norms frozen; Ordinary floating FP32 ReLoRA now supported; Full language ownership is recorded below; GPU and owner UI acceptance pending. See [text LoRA audit](../audits/MOSS_IMAGE_TEXT_LORA_2026_10.md) and [window audit](../audits/MOSS_IMAGE_TEXT_WINDOWS_2026_10.md) |
| Full text EMA | Optimizer-owned FP32 shadows cover Qwen language weights and optional DiT/caption; independent oracle, cadence-preserving ordinary/MNT2/GAS4 resume, FP32/BF16 and sharded export/reload, live preview isolation and failed-write rollback verified on CPU; equipped residual/gated/parent/hybrid layouts checked | CPU shadow on floating and frozen packed fixtures accepted; packed Full TE/EMA records decoded-weight execution across preview/save/reload/generation, with FP32 scales preserved through dtype moves. GPU memory, official-weight quality and other-method/kernel cross-products pending. See [packed execution audit](../audits/MOSS_IMAGE_FULL_TEXT_EXECUTION_2026_10.md). See [EMA audit](../audits/MOSS_IMAGE_FULL_TEXT_EMA_2026_10.md) |
| Native partition training | Complete-coverage fixed 2/4 or token-threshold plans on active parent H×W (packed H×W without a parent), deterministic splits/halo, centered full-canvas RoPE and independent checkpoint limits; non-reentrant input replay retains native global guidance/reconstruction/regularization/crop decode/REPA/outpaint objectives and ordinary parameter hooks. Floating/packed, FP32/BF16, LoRA/Full/ReLoRA, caption/Qwen, paired/outpaint Control, exact continuation and API/YAML are CPU verified. Native flat TREAD/stochastic-depth/folded-BlockSkip now use immutable per-tile plans during replay, with live Qwen, calibrated codecs and REPA CPU acceptance | Attention is local to each tile and its caption, so dense full-frame equality is not promised. Tile replay is intrinsic; global checkpoint switch controls the per-block limit. Fixed four regions need at least 2 packed tokens on both axes; threshold respects minimum geometry. Native-grid residual/gated/hybrid U-Nets align cores/halo to cumulative downsampling, retain full fine/coarse RoPE, and stitch REPA at its physical tap scale. Equipped spatial parent grids support integer/rational ratios, transported root RoPE and actual physical REPA grids. Calibrated target-native codecs use full-canvas input/noise estimation, actual Control pixel stride and aligned summary K/V; exact codec-bound Full/LoRA/ReLoRA/Control continuation/generation are CPU verified. Full local refiners now run once after complete base/feature core assembly; all update modes, Qwen/EMA, REPA and strict continuation are CPU verified. Native flat depth transforms are covered by the [partition/depth audit](../audits/MOSS_IMAGE_PARTITION_DEPTH_2026_10.md); U-Net folded BlockSkip is supported. Full/ReLoRA partition streaming is supported with host gradients or merge-refreshed bases; LoRA/Control can select frozen H2D-only streaming. See the [codec partition audit](../audits/MOSS_IMAGE_CODEC_PARTITION_2026_10.md). Native Full, LoRA, FP32 ReLoRA and Control support global summaries. Full-frame previews stay native; GPU memory/speed/quality and owner UI/build remain pending. See [partition audit](../audits/MOSS_IMAGE_PARTITION_TRAINING_2026_10.md) |
| Global summaries | Native Full/LoRA/FP32 ReLoRA/Control own full noisy-canvas summaries with FP32 masters. Full single/sharded export, source-bound adapter/Control payloads, exact continuation, generation/debug receipts and ConvRot re-export are CPU verified | Partition training required; Full/LoRA/ReLoRA require train_unet, while Control freezes the base DiT and owns its summary in the Control optimizer. Control follows strength/window/GLOBAL/spatial gate; LoRA follows component/layer/window selection. Source geometry cannot change or be disabled. Native-grid residual/gated/hybrid and equipped spatial parent U-Net combinations are CPU verified; Calibrated target-native codecs now bind adapter/Control summaries to saved alignment tensors; Full local-refiner combinations are CPU verified; native flat depth combinations are CPU verified; U-Net folded BlockSkip and partition/Block Swap plus GPU acceptance remain pending. See the [parent partition audit](../audits/MOSS_IMAGE_PARENT_PARTITION_2026_10.md). See [Full](../audits/MOSS_IMAGE_PARTITION_GLOBAL_FULL_2026_10.md), [LoRA](../audits/MOSS_IMAGE_PARTITION_GLOBAL_LORA_2026_10.md), [ReLoRA](../audits/MOSS_IMAGE_PARTITION_GLOBAL_RELORA_2026_10.md) and [Control](../audits/MOSS_IMAGE_PARTITION_GLOBAL_CONTROL_2026_10.md) audits |
| Owned Full weights | Header-only ownership checks and native/inherited Full materialization follow DiT/caption and frozen BlockSkip spans; unowned ConvRot storage/scales remain unchanged with strict decoded execution. Caption-only, DiT-only, middle and caption+Qwen scopes, FP32/BF16 pending-gradient continuation, EMA, sharded save/reload, equipped U-Net and separate inference export verified on CPU. Public caption-only LoRA/Full/ReLoRA runner and UI scope gates agree | Owned packed targets still require opt-in. New VAE/parent/refiner bootstrap retains its existing early materialization path; official GPU/quality and remaining combinations pending. See [owned-weight audit](../audits/MOSS_IMAGE_OWNED_WEIGHTS_2026_10.md) |
| Full inference export | Existing training_export_format=int8_convrot, normal-completion hook and manual stopped/completed-run API; CPU streaming DiT/caption conversion, single/sharded artifacts, U-Net/codec/Qwen/VAE payload retention and rollback-safe replacement | Source checkpoint/optimizer retained for continuation; bundled Qwen keeps stored precision. Equipped refiners use declared decoded-weight inference. Official-size throughput/quality and owner UI acceptance pending. See [export audit](../audits/MOSS_IMAGE_TRAINING_EXPORT_2026_10.md) |
| Full text encoder | Qwen language model including embeddings/norms; TE-only or joint DiT/caption, independent LR, frozen vision; explicit ConvRot materialization, bundled/sharded Qwen export, tokenizer binding and exact ownership continuation. Frozen warmstarts retain/re-export the conditioner with isolated caches | CPU integration only; official-weight GPU, memory/speed and quality remain pending. See [Full TE audit](../audits/MOSS_IMAGE_FULL_TEXT_2026_10.md) |
| Adapters | Shared LoRA/LoHa/LoKr training and generation on floating/ConvRot bases; DoRA over floating targets with FP32 magnitude/factor persistence; DiT/caption ownership, LoKr factor/decompose_both, ordinary/MNT2/GAS4 and parent continuation; structural gates/hybrid modules and mutable transfer acceptance | Quantized-target DoRA, DoHa/DoKr, scalar training and nonordinary ReLoRA/Full/Control settings refused; official SFT synthetic LoHa/LoKr and in-memory floating DoRA updates with exact reload verified; dataset convergence/quality remain pending |
| Concept order / exposure multiplier | Shared Character/Artist focus/background/replay and fixed/uniform per-sample exposures; MOSS LoRA/Full/ReLoRA/native paired/outpaint Control, live Qwen, BF16, equipped U-Net and packed weights; actual loss-input/weight continuation, exposure counts and API create/edit/YAML verified on CPU | Multiplied captions require live/window/prefetch encoding; plain ordering permits frozen disk text caches. Priority and video/audio remain refused; online concept ordering uses a recorded combined source pool with epoch crops or ordinary max/random/no-bucket geometry. Resolution curriculum composes with epoch crops using actual concept occurrences and saved-seed planning; noncrop curriculum now has separate deterministic bucket/area-fit planning and phase cache support; see [noncrop audit](../audits/MOSS_IMAGE_CONCEPT_RESOLUTION_2026_10.md). See [curriculum/concept audit](../audits/MOSS_IMAGE_CONCEPT_CURRICULUM_2026_10.md). Outer RNG scope is saved for epoch-crossing resume. GPU/quality and remaining combinations pending. See [concept audit](../audits/MOSS_IMAGE_CONCEPT_TRAINING_2026_10.md) |
| Ownership / detailed options | DiT and caption bridge independently selected, bridge-only LoRA update verified, separate LR; token budget 1–4096; validated first-N joint-block checkpointing (global switch/auto/zero supported); shared optimizer/LR/EMA/encoding/MNT/GAS machinery retained | Full option/dtype cross-product is not accepted merely by shared wiring; swapped tails always checkpoint even when the resident prefix is zero |
| VAE swap | Public paired Full migration, calibrated flow boundaries, normalized target codec and preserve-N/D parent IO; bundled/locator export, strict reload without the old native VAE, previews/generation, ordinary/MNT2/GAS4 continuation and inherited LoRA/ReLoRA/Control verified on CPU/CUDA | Fresh swaps require an unequipped native base, Full/DiT training and paired initialization; packed bases require explicit materialization. Official-weight swap quality remains unaccepted |
| Native target-channel IO | Fresh paired Full swaps use exactly the target codec channels under Auto/Target; input/output projection folding, spatial/noise coefficients, shared parent-head transport and existing summary projection folding; IO/correction LR factors and strict optimizer continuation | CPU output/trunk-gradient oracles, channel growth/shrink/equality, parent factors2/3, preallocation identity, fresh EMA synchronization, Full optimizer/scheduler/resume, Full/LoRA/ReLoRA/Control artifact generation and PNG layout metadata exercised. Legacy layout remains selectable; older codec optimizer layouts require a fresh run. GPU/official-weight quality and remaining combinations pending; see [audit](../audits/MOSS_IMAGE_TARGET_CHANNEL_IO_2026_10.md) |
| Full/ReLoRA partition streaming | Full keeps CPU parameter/gradient masters and uses conventional AdamW/Adafactor; ReLoRA keeps factors resident and refreshes CPU merges. Existing partition + Block Swap settings select the route with H2D-only false; Qwen, GAS/MNT, Full EMA, strict continuation and generation reload have CPU acceptance | Host RAM and per-use gradient transfers increase; original trainable CPU Parameters never become slot views. Fixed slots invalidate before root calls. Real CUDA, refiner/depth combinations and other cross-products remain pending. See [CPU audit](../audits/MOSS_IMAGE_PARTITION_STREAMING_2026_10.md) |
| Frozen training block swap | Existing H2D-only selector for LoRA/Control; only immutable joint tensors enter CPU masters/slots, all trainable leaves stay resident. Conventional backward supports complete-coverage partitions, global summaries, Qwen, GAS/MNT and EMA, including gated/encoder replay | 72 FP32/BF16 numerical slot-oracle cases; actual LoRA/Control CPU integration and public request/YAML checks. Real CUDA transfer/peak/performance acceptance pending. Full/ReLoRA, refiners and training-depth combinations retain their separate refusals. See [CPU audit](../audits/MOSS_IMAGE_FROZEN_SWAP_2026_10.md) |
| Block swap | Generation: immutable joint-block streaming for all four image operations, LoRA/Control and native/gated/parent grids; pinned/ring1/2 and saved aligned codecs verified on tiny CUDA; official SFT 1024px/50 steps with 32 swapped blocks matches the resident PNG hash. Training: shared mutable joint-block engine; native/parent/plain residual and learned hybrid grids, Full/LoRA/Control and native/parent FP32 ReLoRA; packed LoRA, pinned/ring1/2, previews, strict continuation and uninterrupted-weight comparison on tiny CUDA | Generation requires CUDA and count below native depth (official maximum41); count0 is a no-op. Mutable training requires checkpointing, fused-backward optimizer and GAS1; gated teacher replay, compressed-skip replay, EMA and optimizer groups remain refused on that path; official-weight training throughput pending |
| VAE artifacts | Native and swapped Full exports honor bundle_vae; native FP32/BN payloads carry checked codec identity and restore from single/sharded files without the original VAE directory; production metadata, Full resume and inherited LoRA verified on CPU/CUDA | Full training from a native bundle requires bundle_vae=true; unbundled components retain external locators; official-weight Full artifact GPU acceptance remains pending |
| Per-MNT CFG null | Existing cfg_uncond_drop_per_mnt can redraw the inference-aligned empty-caption label on each transform; frozen Qwen uses retained positive banks and real null rows/masks in all text modes, while trainable Qwen re-encodes each transform. Native methods, BF16, packed sources and U-Net combinations verified on CPU | Runtime recipe binds the active strategy/rate; unchanged batch-shared behavior remains available. External frozen Qwen caches now bind weights/config/tokenizer/precision/length. GPU and remaining cross-products pending. See [MNT CFG audit](../audits/MOSS_IMAGE_CFG_MNT_2026_10.md) |
| Losses | FP32 native flow, reconstruction mixing, CFG-null empty caption, guidance target with canonical/legacy aliases; all six crop-decode controls with MSE/L1/LPIPS/YCbCr-DC, native/swapped codecs and LoRA/Full/ReLoRA/Control; independent loss/gradient oracles, continuation and actual CUDA verified; official packed SFT 512px two LoRA updates | Frozen FP32 decoder may remain on device; crop loss quality/convergence unaccepted; see the REPA row for its separate teacher objective |
| Full refiner + training depth | Native flat TREAD/stochastic depth/folded BlockSkip in joint/refiner_only/base_only; full-frame or complete-coverage partition execution, optional full-canvas summaries, live Qwen/EMA, calibrated target-native codecs and compatible REPA taps | Refiner-only keeps depth plans active while DiT stays frozen/evaluated. Predictions and restored features feed one full-canvas refiner call. U-Net folded BlockSkip is supported as described below; Control/Block Swap depth combinations remain refused. See [CPU audit](../audits/MOSS_IMAGE_REFINER_DEPTH_2026_10.md) |
| U-Net folded BlockSkip | Resident Full/LoRA/FP32 ReLoRA across residual/gated/parent/hybrid; dense teacher prediction plus identity joint-block surrogate gradients, dense structural autograd, optional partitions/summaries, compatible REPA and Full refiner modes | Approximate gradients; teacher and surrogate have fresh parent-IO scopes. No-grad/zero spans use one pass; refiner runs once. Equipped packed refiner exports materialize before validation with explicit Full opt-in. Control/Block Swap/TREAD/stochastic-depth combinations remain refused. See [CPU audit](../audits/MOSS_IMAGE_UNET_FOLDED_2026_10.md) |
| U-Net TREAD | Resident residual/gated/parent/hybrid Full/LoRA/FP32 ReLoRA, full-frame or partitioned; batch-shared plans for every declared physical grid, current RoPE/text-copy gathers, dense scatter after each routed joint block; all refiner modes, Qwen/EMA, paired codecs, REPA and pending continuation on CPU | Pooling, upsampling and learned structural operators keep complete grids. Native flat spans are unchanged; a 1:1 parent port matches canonical span math/RNG. Control and Block Swap remain refused. See [CPU audit](../audits/MOSS_IMAGE_UNET_ROUTING_2026_10.md) |
| U-Net stochastic depth | Resident residual/gated/parent/hybrid Full/LoRA/FP32 ReLoRA, full-frame or partitioned; one native-block mask across fine/coarse grids and teacher/encoder replay; frozen refiner modes, live Qwen/EMA, paired codecs, compatible REPA and pending continuation | Captured checkpoint policy survives frozen/evaluated refiner conditioning contexts. Control and Block Swap remain refused. GPU speed/memory/quality and owner UI acceptance pending. See [CPU audit](../audits/MOSS_IMAGE_UNET_STOCHASTIC_2026_10.md) |
| Training depth | Image-only TREAD routing with full text/RoPE retention; batch-shared low-rate stochastic depth, protected and routed spans, inverted residual scaling; native resident LoRA/Full/ReLoRA, FP32/BF16 checkpointed independent gradient oracles, packed LoRA updates, ordinary/MNT2/GAS4 and post-merge continuation, runtime recipe matching and full-network previews; seven existing controls reach API/YAML/UI | U-Net stochastic depth is supported; Control and Block Swap remain refused; DiT-BlockSkip has separate acceptance below. GPU execution and quality/speed gains unverified |
| DiT-BlockSkip | Three existing controls; native resident LoRA/Full and FP32 ReLoRA, full image/text teacher boundaries, gradient middle pass, stable identity transport, skipped LoRA targets/Full optimizer params excluded; FP32/BF16 checkpointed output/approximate-gradient oracles, packed LoRA, REPA-middle taps, full-network PNG previews and ordinary/MNT2/GAS4 continuation on CPU; runtime recipe v2 preserves inactive/v1 compatibility | Approximate skipped-span Jacobians; no GPU memory/speed or quality acceptance. ReLoRA merges/materializes only owned middle/non-block targets; floating/packed, all ownership scopes, GAS/MNT, strict continuation and original-base cumulative export are CPU verified; see [ReLoRA BlockSkip audit](../audits/MOSS_IMAGE_BLOCKSKIP_RELORA_2026_10.md). Control, Block Swap, TREAD and stochastic-depth combinations remain refused; scope changes during continuation refused |
| REPA | All 11 existing controls assessed; pixel tagger/SigLIP2 teacher, actual native/parent/coarse image tap outside checkpointing, FP32 projector; live target-pixel transport into the MOSS shared step and actual projector updates in every method; LoRA/LoHa/LoKr/DoRA/Full/ReLoRA/Control optimizer/sidecar wiring and strict continuation; replay/null isolation and checkpoint retention repaired | Existing latent stems are SDXL-bound; MOSS-specific distillation remains pending. CPU integration is verified; CUDA/official real-teacher acceptance waits for owner run184. Domain, convergence and quality remain experimental |
| Latent regularization | Eight existing controls; none/SNR/Energy/both; shared moment/norm losses on recovered x0 with outer 2x2 unpacking, native-sigma adaptation and finite zero-energy subgradient; LoRA/Full/ReLoRA/Control and inherited topology/codec paths; API/YAML and UI toggles wired | Experimental objective; no quality/convergence claim. Legacy non-MOSS method boundaries remain unchanged; see the regularization audit |
| Debug / diagnostics | Five existing controls; native packed snapshots, caption/CFG/time metadata and deferred target/noisy/x0 pixel views; paired conditional-Euler diagnostics from actual training exposure, six metrics/three images and explicit target/weight-timing receipts; LoRA/Full/ReLoRA/Control, inherited codecs and native/parent/hybrid mutable swap verified | Evaluation follows interval crossings at completed MNT batch boundaries, independently of previews; depth uses sample_steps. Full rollout uses diagnostic-time weights, single x0 uses training-time weights. This is observation, not quality/convergence acceptance |
| Samples | Shared main PNG/WebP format selection, format-aware step0/scheduled/on-demand names and live revision updates; PNG preserves decoded pixels and both formats retain replay metadata; Six flow solvers and three grids (legacy preview sgm_uniform aliases native uniform); scheduled/on-demand paired Control previews, negative prompt, native-sigma CFG/SNR/clipping and joint-attention NAG controls, seed, progress/cancel; modes, residency and RNG restored | Reference conditioning and other sampler coordinate ports remain pending/refused |
| NAG | Public generation and scheduled/on-demand previews; shared DiT attention-output algebra on positive/SLG branches, untouched CFG null; true-length caption refinement, per-branch RoPE, masked padding, native/ConvRot/parent/hybrid/Control CPU/CUDA execution, API/YAML persistence and preview restoration | Noise/signal sigma cutoff maps to native flow sigma; default3 maps to0.75. Tiny CUDA streaming and mutable Full preview/save/resume accepted; official packed SFT BF16 512px/10-step NAG generation verified; broader quality remains bounded; dense masked attention may use the shared backend fallback |
| U-Net | main's committed shared changes through `47ab26d1` merged; explicit Full structure transitions and strict source-recipe continuation integrated; joint-stream residual U-Net, default 42-block preset, output-preserving gates, LoRA gate payload, Full metadata/strict reload, editor inspection; parent-token port verified with 11 CPU /8 CUDA cases; explicit rotary token axis fixes square joint-token/head-width ambiguity | Parent-token Full supports native packed IO, image-first rotary transport, variable text prefixes, train/export/reload/resume and native previews; parent profiles support LoRA/ReLoRA/Control inheritance with frozen IO; paired VAE swap inherits the shared parent grid; learned hybrid modules now use the shared native/parent runtime; see the Hybrid row below |
| Hybrid | Topology-preserving SDXL-like down/up corrections, local convolutions, full-rank fusion and compressed skips on native or parent grids; zero additions preserve the preceding U-Net output; Full and LoRA structural payloads, equipped Control, strict reload/resume, public builder and editor inspection; GPU/CPU/recomputed skips and checkpoint off/on tested | Parent LoRA/Control inherit an equipped checkpoint without edits; structural LoRA strength must be one with no step modulation. Training block swap supports GPU/CPU saved skips with resident corrections, checkpointing, fused-backward optimizer and GAS1. Recomputed skips, gated teacher replay and hybrid-body ReLoRA remain refused; Caption/Qwen-only ReLoRA retains frozen equipped hybrid modules; corrections also stay resident during generation block swap. Native-teacher fitting and official-weight hybrid quality/performance remain unaccepted |
| ReLoRA | Native and equipped residual/gated/parent/hybrid U-Net FP32 owned weights/LoRA, floating or explicitly materialized ConvRot, mixed precision off; GAS accumulation merges only at successful optimizer boundaries, preserving pending gradients and coalescing due step intervals; merge/reinitialize/reset/restart, cumulative inference export and post-merge continuation with exact merged-base companion and matching base/recipe tested | Owned packed targets accept explicit FP32 materialization; gated/hybrid body ReLoRA keeps complete structural payloads and optimizer slots outside Linear merge/reset; strict restoration and original-source generation are CPU verified. Structural generation requires strength one and no step range; structural Block Swap remains refused. See [structural audit](../audits/MOSS_IMAGE_STRUCTURAL_RELORA_2026_10.md); ungated residual body learning and strict continuation are CPU verified, including original packed sources and dense gradient comparisons; see [residual-body audit](../audits/MOSS_IMAGE_RESIDUAL_BODY_RELORA_2026_10.md). Caption/Qwen-only ReLoRA can retain an unowned packed/equipped body without structural payload ownership; caption gradients, strict source-bound continuation and generation windows are verified on CPU. See [frozen-caption audit](../audits/MOSS_IMAGE_FROZEN_CAPTION_RELORA_2026_10.md). Qwen TE-only/joint ordinary FP32 merges, cumulative generation and post-merge continuation verified on CPU; see [text ReLoRA audit](../audits/MOSS_IMAGE_RELORA_TEXT_2026_10.md). Accumulated step/epoch cycles, post-merge pending-gradient continuation and strict boundary recipes are CPU verified; see [accumulation audit](../audits/MOSS_IMAGE_RELORA_ACCUMULATION_2026_10.md). Block swap still requires GAS1. Cumulative rank grows and exact companion storage can approach owned dense target size. Decoded-weight execution follows adapter activity on the original packed source; see [materialization audit](../audits/MOSS_IMAGE_RELORA_MATERIALIZATION_2026_10.md) Ordinary full-reset optimizer continuation now preserves intentionally empty named moments and group LR through strict reset metadata; see [curriculum/reset follow-up](../audits/MOSS_IMAGE_CURRICULUM_CROP_2026_10.md). |
| Control | Public API/YAML; paired or CPU-generated RGB and self-supervised outpaint crop-mask (4ch or explicit 3ch ablation); deterministic crop/anchor/feather, raw-codec area-weighted flow/guidance/reconstruction and seam losses; strict recipe/artifact continuation, native/residual/parent U-Net, ordinary/MNT2/GAS4, PNG/manual previews; automatic crop-mask/RGB edge-extrapolation canvas generation, condition feather, confidence/corner residual gates and actual-codec packed corner pin relaxation; multi-Control, windows/MMB weights and actual detector/hash metadata | Official-weight outpaint GPU/quality, learned-detector quality and owner UI/build acceptance remain pending. Topology edits during Control training, disk latent cache and SD artifacts remain refused; learned preprocessor weight/quality cross-products remain pending. See [training audit](../audits/MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md) and [edge/pin acceptance](../audits/MOSS_IMAGE_OUTPAINT_EDGE_PIN_2026_10.md) |
| Local latent refiner | Six existing Full controls; native or paired target-native codecs and residual/gated/parent/learned-hybrid restored grids; FP32 masters, bundled identity, all update modes including independent Full Qwen updates through a frozen checkpointed backbone, independent LR, parked optimizer/EMA, boundary width/removal, ordinary/MNT2/GAS4 continuation, PNG previews and restored-model generation verified on CPU. Complete-coverage partitions and global summaries now stitch base predictions/restored features before one full-canvas refiner call; CPU oracles, all modes, Qwen/EMA, REPA, previews and artifact reload are covered by the [partition/refiner audit](../audits/MOSS_IMAGE_PARTITION_REFINER_2026_10.md) | Codec/topology migration while equipped, other methods, grad-enabled packed execution, legacy source-grid views and reuse caches remain pending/refused. Follow-up audits record host-gradient streaming, depth transforms and resident block compilation with the eager refiner; see [compile/refiner acceptance](../audits/MOSS_IMAGE_COMPILE_REFINER_2026_10.md). Full inference export now supports packed DiT with recorded decoded-weight execution; grad-enabled packed refiner execution is refused. Pixel REPA supports joint/base_only; refiner_only REPA is refused. NAG previews/generation use the actual positive-branch restored features; see [combination audit](../audits/MOSS_IMAGE_REFINER_REPA_NAG_2026_10.md). GPU/quality and owner UI build pending. See [grid audit](../audits/MOSS_IMAGE_LOCAL_REFINER_GRID_2026_10.md) |
| Structure transitions | Explicit Full checkpoint conversion between flat/residual/gated/hybrid and parent execution; physical codec channels/compression and shared DiT Parameters remain fixed. Named optimizer moments, EMA cadence, live Qwen, REPA source recipe, generation reload and subsequent ordinary continuation verified on CPU; flatten persists provenance | Full only; missing/unverifiable optimizer state, changed nonstructural options, pending gradients and partial GAS refuse. Removed learned structures do not preserve their complete trained function. Explicit refiner removal can accompany flattening. GPU/quality, retaining a refiner through topology changes and Block Swap combinations remain pending; see [audit](../audits/MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md) |
| Resume | CPU/CUDA LoRA/Full/Control ordinary/MNT2/GAS4 and epoch-boundary continuation; post-merge ReLoRA restores exact base/live branch and optimizer/LR | Arbitrary optimizer/cache/augmentation changes and CUDA low-precision resume require separate acceptance |
| GPU | Tiny native Control (6 CUDA cases), equipped residual/parent-token U-Net Control (10 CUDA cases), parent Full (8 CUDA cases), inherited parent LoRA (5 CUDA cases) and shared continuation (17 CUDA cases); partial-checkpoint/parent ReLoRA probe (35 CUDA cases); paired Full VAE swap / adapter inheritance / continuation probe (15 CUDA cases); official native Control 512px two updates/3 previews and 1024px/50-step artifact reload; official SFT 512px two-update U-Net/guidance LoRA with 3 previews; exported adapter reloaded for 1024px/50-step generation; frozen DiT hashes unchanged | Two updates are integration proof, not convergence or training-quality acceptance; official-weight Full/ReLoRA GPU pending; parent Full CUDA proof uses tiny native components |
| Frontend | Method capability filtering, bridge selection/rate, materialization opt-in, token-budget control, edit/preset transport, native Control discovery/MMB graph, schema-owned Control defaults and stale-request protection; static error/cancel review; generation swap bounds follow loaded native depth and discard stale H2D-only state | Isolated semantic type-check and production build pass; interactive browser acceptance pending; see [caption/options audit](../audits/MOSS_IMAGE_ONLINE_CAPTION_2026_10.md) |

Main's Anima pure-native codec IO migration is now committed as `5e8a055a` and remains a separate [MOSS port candidate](../audits/MOSS_IMAGE_MAIN_NATIVE_IO_REVIEW_2026_10.md). The owner's audit reports failed pure-T2I acceptance for tested plain initializers. MOSS packing, projection paths, calibration and changed-leaf optimizer/clip/Schedule-Free history need their own port and acceptance; the migration has not been merged into MOSS.

The detailed [public-training acceptance audit](../audits/MOSS_IMAGE_PUBLIC_TRAINING_2026_10.md)
records recipes, measurements, tested boundaries and the Control feasibility decision.
The reproducible [option census](../audits/data/moss_training_options_2026-10.md)
covers **407 top-level defaults /447 rows including nested defaults**; its JSON
includes source candidate locations. Shared but unexhausted controls are marked
separately from numerical acceptance and unsupported mechanisms.

`full_finetune_dequantize_int8_base=true` is required before loading a packed
Full run. Original INT8 codes are never optimized. Full export honors output
dtype, retains rotary/preservation constants and writes the local TE/VAE component
locator sidecar. Native and paired-swap Full exports embed their codec when requested or retain a locator; swapped locators are hash-checked, and saved bridge and parent IO must restore together. The native VAE executes FP32; ordinary LoRA saves master factors.

MOSS accepts a saved structural gate payload with ordinary LoRA. It requires
strength1, U-Net application, no step/block modulation, one gate owner and matching
topology across selected adapters. Other architectures retain their existing
full-only preservation contract. Unload/error/cancel restores native structure.

The [floating-base DoRA audit](../audits/MOSS_IMAGE_DORA_2026_10.md) records magnitude persistence, transfer/resume and official-size synthetic acceptance.

The [LoHa/LoKr audit](../audits/MOSS_IMAGE_LYCORIS_2026_10.md) records adapter and transfer acceptance.

The [public generation result audit](../audits/MOSS_IMAGE_API_RESULTS_2026_10.md) records API persistence and UI result handling.

The [sampling audit](../audits/MOSS_IMAGE_SAMPLING_2026_10.md) records solver/grid semantics, scoped RNG, per-image metadata and CPU/CUDA acceptance.

The [hybrid audit](../audits/MOSS_IMAGE_HYBRID_2026_10.md) records shared-main integration, new structural ownership and CUDA acceptance.

The [attention audit](../audits/MOSS_IMAGE_ATTENTION_2026_10.md) records dense-kernel output/backward coverage and the newly inspected main U-Net changes.

The [generation audit](../audits/MOSS_IMAGE_GPU_GENERATION_2026_10.md) records official streamed/resident parity and its memory-measurement limits.

Earlier [generation](../audits/MOSS_IMAGE_GPU_GENERATION_2026_10.md),
[adapter](../audits/MOSS_IMAGE_ADAPTER_FOUNDATION_2026_10.md) and
[shared trainer](../audits/MOSS_IMAGE_TRAINING_ACCEPTANCE_2026_10.md) receipts are
historical milestones. The latter's checkpointing flag alone did not prove that
the root was in training mode; this pass fixes it and records actual calls.
The sections below retain the original foundation experiments; their pending
statements describe those earlier milestones, not the current table.

## Foundation verification

`backend/tests/moss_image_native_test.py`: **28 passed**. Python compilation and
real `core.models.moss_image.model`, `conversion` and `api.routes` imports pass;
the CPU harness asserts CUDA remains uninitialized. The loaded native state is
byte-equal; FP32 CPU forward reload and per-sample/batched comparisons use
absolute tolerance1e-6 due to CPU GEMM layout/batch rounding. Masked-token
mutations within an unchanged batch have exact output equality.

The packed tiny fixture quantizes actual native layers, verifies reconstruction
rel-L2 below0.02 and whole-model output rel-L2 below0.04, propagates nonzero finite
input gradients and retains packed codes. These bounds describe a tiny random
fixture, not official-weight image quality. Quantization rejects any eligible
layer with reconstruction rel-L2 over0.05; official acceptance remains separate.

The vendored source changes one activation cast: packed Linear compute dtype
must replace INT8 storage dtype in `_Block.forward`. Original source provenance
and the modification are recorded in `vendor/SOURCE.md`. The shared common
ConvRot implementation is reused; no alternate adapter algebra is introduced.


## Online collector RNG

MOSS collectors use a private query RNG derived from the verified run seed. Its version is bound in runtime and crop-journal proof; old online checkpoints without that contract require a fresh run for exact continuation. The production worker is CPU-tested with a mocked client/monitor through actual buffering, crop curriculum, REPA, four-method pending continuation and generation. Drawn-seed strict signatures follow the restored runtime seed. Other architecture query-RNG defaults and noncrop volatile scheduling remain unchanged. See [the RNG audit](../audits/MOSS_IMAGE_ONLINE_RNG_2026_10.md) for scope and live-service limits.

## Online caption controls

Online candidate limits now count actual returned candidates per query/cycle, including partial pages and invalid/duplicate posts; in-flight results from a reset cycle are discarded. `danbooru_aug_keep_tokens` protects the first N category-ordered tags from tag dropout, using the larger of this value and `danbooru_aug_tag_dropout_keep_first_n`. Whole-caption dropout can still empty the caption. MOSS whole-caption draws use a separate source/epoch/run RNG across crop journals, concept resolution and volatile injection. Active changed caption semantics bind runtime/journal continuation; unaffected defaults preserve the existing recipe. Recorded captions replay as saved, while future collection remains fresh. See [the caption/options audit](../audits/MOSS_IMAGE_ONLINE_CAPTION_2026_10.md) for CPU evidence and limits.

## Online collection options

Active MOSS collection settings now validate before model loading. Ordinary online injection requires on-the-fly latents; unsupported modes fail instead of silently disabling collection. Startup failures are fatal for both journaled and volatile injection, with bounded worker stop and explicit cleanup failure. Signed nonzero minimum scores now reach the query; zero preserves unfiltered scores. Disabling speed monitoring suppresses both retained cooldown gating and active-cooldown metrics, while re-enabling before expiry restores the retained deadline. Static/manual/automatic deficiency selection, all collection limits and lifecycle boundaries have bounded CPU acceptance in [the collection audit](../audits/MOSS_IMAGE_ONLINE_COLLECTION_2026_10.md).

## Online crop inputs

Online injection with epoch crops snapshots ready compressed images when each epoch plan is built, then uses deterministic physical crops and an immutable combined batch schedule. Keep the run's `.moss-online` folder with training checkpoints. Recorded epochs replay without collection; unrecorded future epochs collect new inputs. Retained checkpoint states protect referenced journals/media; unreferenced past entries are pruned. Four-method CPU continuation, REPA/Control and artifact generation are covered in [the online crop audit](../audits/MOSS_IMAGE_ONLINE_CROP_2026_10.md). Online resolution curriculum now counts recorded ordinary/injected batches at complete-epoch boundaries, with compact cumulative proof and ordinary-only future estimates; see [the online curriculum audit](../audits/MOSS_IMAGE_ONLINE_CURRICULUM_2026_10.md). Online plus concept ordering now combines ordinary and captured sources before shared classification/replay/multiplier planning. Final batch deltas can be signed because newly eligible labels can regroup ordinary partial batches. Saved canonical identities, source pools, resolved captions and exposure plans bind continuation after moving the run folder. See [the online concept audit](../audits/MOSS_IMAGE_ONLINE_CONCEPT_2026_10.md). Without epoch crops, concept ordering now uses deterministic ordinary bucketing or aligned area fitting with recorded source dimensions and selected geometry; see [the online resolution audit](../audits/MOSS_IMAGE_ONLINE_RESOLUTION_2026_10.md). Nonconcept noncrop online semantics retain their earlier volatile behavior.

## Shared conditioning boundary

`conditioning.py` reuses the common VAE normalization implementation and packs
32 raw channels into128 model channels in channel-outer 2x2 order. Decode applies
the exact inverse. FP32/BF16 tests compare packed statistics/order against the
upstream formula, including finite nonzero raw-latent gradients. `encode_prompts`
retains thinking-enabled chat formatting, sequence truncation, one unpadded
Qwen forward per prompt and the true-length mask. A reference comparison uses
the upstream pipeline method; an optional differentiable path retains embedding
gradients for future TE training rather than baking in upstream no_grad.

Foundation plus conditioning: **35 CPU tests passed**, with compilation, actual
production imports and an uninitialized CUDA assertion. This does not accept
actual Qwen weights, training ownership or a production UI path yet.
## Generation runtime foundation

`runtime.sample_latents` implements the official FP32-noise/FP32-CFG/Euler path,
negative-branch block skipping and additional positive SLG with its timestep
window. Six tiny actual-model recipes match upstream latent outputs exactly:
CFG on/off, SLG off/on, CFG1/SLG1 identity and a bounded skip window. Source
initialization uses the selected flow sigma and the original noise. Strength0
and a black mask return source exactly; per-step masked source restoration also
preserves keep-region previews. Shared cancellation unwinds before the next
prediction. Nonfinite predictions and malformed dimensions/guidance are refused.

Native/conditioning/runtime suites: **50 CPU cases pass**, with compilation,
real imports and no initialized CUDA context. This is a callable runtime
foundation; API/backend/UI registration remains pending. No official-weight
image generation or additional sampler support is inferred from these tests.


A real tiny `AutoencoderKLFlux2` (four down/up stages,8x ratio,2 raw channels)
also passes encode-mode, seeded posterior sampling, packed 8-channel geometry,
32x48 RGB decode and nonzero finite decoder-to-latent gradients. This exercises
the actual codec class, independently of the BatchNorm formula fixture, while
remaining distinct from official VAE-weight quality acceptance.
## Qwen3.5 packed conditioner

The shared TE loader constructs real Qwen3.5 empty parameters with initialized
nonpersistent CPU buffers and reuses the strict DiT shard/marker reader. Eligible
language Linears use ConvRot; embeddings, Vision, and recurrent time/gate
projections `in_proj_a/b` stay floating. The actual small two-layer Qwen fixture
contains GDN and full attention. Native state tensors restore exactly; its
FP32 CPU output comparison allows absolute3e-6 (observed maximum1.32e-6).
Packed output rel-L2 is below0.03 for this random fixture, input-embedding
gradients remain finite/nonzero, and BF16 loads retain FP32 quantization scales.
Official TE weights and prompt quality still require acceptance.

At the Qwen-converter phase: **54 CPU cases passed**, compilation/real imports included,
CUDA uninitialized. Conversion now supports `--component text_encoder` into a
shared local directory. Downloads validate Range offset/total and resume staged
bytes after a read timeout. An exclusive artifact lock refuses a second writer
and is removed on normal completion or exceptions; stale locks require diagnosis.
The original Base converter exited after a network timeout; its process handles
were confirmed absent before attempting continuation. SFT completed all three
converted shards with readback/SHA receipts and no source staging remaining.


## Local component assembly

`loader.load_components` resolves variant-local or sibling-shared TE/tokenizer/VAE
with explicit overrides and local-only loading. It validates TE/DiT hidden width
and the codec packed channel count/8x geometry. The actual small-class fixture
saves and reloads MOSS, Qwen3.5, a real tokenizer and FLUX.2 VAE, encodes positive
and negative prompts and produces finite32x48 RGB with step previews. Shared
asset acquisition tests cover both Git blob and LFS SHA verification, idempotent
reuse and corrupt-file refusal without replacing existing bytes.

The foundation acceptance covered **57 CPU tests** with compilation/real imports/CUDA-uninitialized checks.
Official Base/SFT packed artifacts also pass strict CPU load; their bounded
[deployment receipt](../audits/MOSS_IMAGE_CONVROT_DEPLOYMENT_2026_10.md) distinguishes
this from pipeline quality or GPU acceptance. Current generation/training/API/UI registration and acceptance boundaries are
listed in the implementation table above.
The [advanced guidance audit](../audits/MOSS_IMAGE_GUIDANCE_2026_10.md) records
actual predictor/corrector sigma semantics, per-image adaptation and velocity-clamp ordering.

The [NAG audit](../audits/MOSS_IMAGE_NAG_2026_10.md) records paired attention,
true-length rotary coordinates, parent IO and the explicit pending CUDA gate.

The [crop decode audit](../audits/MOSS_IMAGE_CROP_DECODE_2026_10.md) records codec-domain geometry, frozen decoder gradients, continuation and official-weight GPU limits.

The [regularization audit](../audits/MOSS_IMAGE_REGULARIZATION_2026_10.md) records the physical-grid statistics, zero-norm repair and CPU/CUDA acceptance boundaries.

The [debug and diagnostics audit](../audits/MOSS_IMAGE_DIAGNOSTICS_2026_10.md) records paired-target semantics, codec residency, failure/cancellation restoration and GPU acceptance.

The [generation acceleration audit](../audits/MOSS_IMAGE_ACCELERATION_2026_10.md) contains the 17-option implementation table, cache lifetime contract and CPU/CUDA/official-weight measurements.

The [REPA audit](../audits/MOSS_IMAGE_REPA_2026_10.md) records the 11-option table, tap/sidecar contract and CPU versus pending GPU acceptance.

The [Control preprocessing audit](../audits/MOSS_IMAGE_CONTROL_PREPROCESSING_2026_10.md) records deterministic CPU conditions, per-epoch cache, continuation and deferred acceptance.

The [training depth audit](../audits/MOSS_IMAGE_TRAINING_DEPTH_2026_10.md) records seven controls, joint-row semantics, CPU gradient/continuation evidence and unsupported combinations.

The [PNG sample-format audit](../audits/MOSS_IMAGE_SAMPLE_FORMAT_2026_10.md) records the shared main port, all four MOSS training methods, metadata/pixel/resume acceptance and UI concurrency review.

The [folded BlockSkip audit](../audits/MOSS_IMAGE_BLOCKSKIP_2026_10.md) records joint text/image transport, parameter ownership, approximate gradients and CPU versus deferred GPU acceptance.

The [outpaint Control input-port audit](../audits/MOSS_IMAGE_OUTPAINT_CONTROL_PORT_2026_10.md) records the versioned crop-mask artifact boundary. The [outpaint training audit](../audits/MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md) covers its subsequent data/loss, public options, preview and automatic-canvas implementation.


MOSS also accepts `qwen_cfg_null_sigma_schedule=true` with active stochastic guidance and positive `cfg_uncond_drop_rate=q`. The existing shared per-row draw selects guided loss with probability `p(sigma)`, ordinary native-null MSE with `(1-p)*q`, or ordinary positive MSE with `(1-p)*(1-q)`. Frozen empty-caption encodings and live Qwen re-encoding apply after the sigma draw, including MNT=1. MNT>1 requires `cfg_uncond_drop_per_mnt=true`. Runtime and ReLoRA companion recipes bind the schedule. See [sigma-null audit](../audits/MOSS_IMAGE_SIGMA_NULL_2026_10.md).


MOSS honors `qwen_full_kv_query_chunk_tokens` in caption-bridge and joint attention. It splits queries after Q/K norms and full-position RoPE while preserving every K/V row in the current stream; partition training retains the tile context. Runtime/ReLoRA companion recipes bind enabled counts, and fresh inference artifacts retain the original tensor/config schema. CPU arithmetic/continuation and deferred GPU memory/kernel acceptance are recorded in the [full-KV query audit](../audits/MOSS_IMAGE_QUERY_CHUNKS_2026_10.md).


Native Full partition training accepts `dit_partition_global_adapter_enabled` with `dit_partition_global_rank` and `dit_partition_global_tokens` (and the legacy aliases). A zero-initialized residual carries full noisy-canvas summaries into each tile; saved FP32 masters also run during full-frame generation and are declared in sampling/debug receipts. Source dimensions and runtime recipes are strict, including through sharded checkpoints and ConvRot inference export. LoRA ownership and source-bound generation transactions are now implemented separately; Control ownership/restoration is implemented separately. See the [Full global-summary audit](../audits/MOSS_IMAGE_PARTITION_GLOBAL_FULL_2026_10.md).


Native LoRA/LoHa/LoKr and floating DoRA partition training can own global summaries as complete FP32 payloads. `moss_partition_global_payload` binds the original summary identity (or `none`), while `sushi.moss.partition_global` declares dimensions/application. Generation evaluates the original summary plus `strength × (trained − original)`; multiple payloads share that original baseline, apply the file's UNet/window selection and optionally use `unet_layer_weights.moss_partition_global_adapter`. Validation precedes installation, and unload/cancel/model replacement restores only owned contributions. See the [LoRA global-summary audit](../audits/MOSS_IMAGE_PARTITION_GLOBAL_LORA_2026_10.md). Control summary ownership/restoration is implemented separately.

Native FP32 ReLoRA also owns global summaries continuously outside Linear merge/reset cycles. Cumulative artifacts include complete FP32 summary payloads; exact companions bind source/geometry while storing only merged Linear bases/live factors. Summary optimizer state survives full reset and magnitude/random pruning. See the [global-summary ReLoRA audit](../audits/MOSS_IMAGE_PARTITION_GLOBAL_RELORA_2026_10.md).

Native Control partition training owns the FP32 summary as the same module referenced by the frozen DiT execution tree, with one Control optimizer owner and one atomic native Control artifact. Generation evaluates source-bound output differences from request-owned Control modules; strength, half-open Control windows, GLOBAL layer weight and optional spatial gate apply. New summaries can warmstart ordinary Control weights, and embedded trainable/frozen Qwen branches remain self-contained on resume. See the [Control summary audit](../audits/MOSS_IMAGE_PARTITION_GLOBAL_CONTROL_2026_10.md).

Native-grid residual/gated/hybrid U-Net partition training is CPU verified across Full/LoRA/ReLoRA/Control, including global summaries. The planner aligns cores, covers the shared hybrid convolution/interpolation radius and rounds halo outward to cumulative region factors; every coarse RoPE grid uses its full-canvas origin. REPA assembles coarse/fine features on their actual physical grid rather than treating coarse tokens as fine ones. Native v1 continuation recipes stay unchanged; equipped runs bind `moss-partition-unet-v1`, topology and alignment. Equipped parent grids now use `moss-partition-parent-v1`, root-context transport, parent-aware token thresholds and physical REPA stitching. Nonintegral condition-copy ratios resample copies within each original token. Calibrated target-native codecs are covered by the [codec partition audit](../audits/MOSS_IMAGE_CODEC_PARTITION_2026_10.md); Full local-refiner combinations are covered by the [partition/refiner audit](../audits/MOSS_IMAGE_PARTITION_REFINER_2026_10.md); native flat depth combinations are covered by the [partition/depth audit](../audits/MOSS_IMAGE_PARTITION_DEPTH_2026_10.md); U-Net folded BlockSkip and partition/Block Swap remain required work. See the [parent partition audit](../audits/MOSS_IMAGE_PARENT_PARTITION_2026_10.md). See the [U-Net partition audit](../audits/MOSS_IMAGE_UNET_PARTITION_2026_10.md).

Calibrated codec partitions preserve full-canvas Wiener estimation, use aligned full-canvas summaries and bind adapter/Control payloads to original serialized alignment tensors. Full new swaps can resize an existing native summary by retaining channel prefixes and coordinate columns. See the [codec partition audit](../audits/MOSS_IMAGE_CODEC_PARTITION_2026_10.md). Main structure transitions through `d7f753be` are integrated for MOSS Full checkpoints, including native/calibrated codecs, named optimizer state, EMA, live Qwen and REPA. See the [structure-transition audit](../audits/MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md). Official-weight GPU and remaining combinations are unaccepted.


### MOSS partition depth/refiner streaming follow-up

Conventional partition streaming also supports TREAD, stochastic depth and folded BlockSkip for Full/ReLoRA and frozen H2D-only LoRA; Full host-gradient streaming supports all three local-refiner update modes after full-canvas assembly. Control depth transforms and mutable fused streaming remain refused; real CUDA acceptance is pending. See `docs/audits/MOSS_IMAGE_DEPTH_STREAMING_2026_10.md` for CPU acceptance and the implementation table.


### MOSS full-frame conventional streaming

Full/ReLoRA select conventional streaming for AdamW, accumulation, EMA, depth transforms or a local refiner, as well as partition requests. Full host-gradient masters require AdamW/Adafactor; unchanged plain fused requests retain their path. Full-frame TREAD/stochastic/folded depth, H2D-only LoRA and all Full refiner modes are supported. Optional global summaries can train on the full canvas in Full/LoRA/ReLoRA/Control with strict saved dimensions/source/codec identity. Full-frame and partition continuation have distinct recipes. CPU acceptance and limits: `docs/audits/MOSS_IMAGE_FULL_FRAME_STREAMING_2026_10.md`.


### MOSS explicit ConvRot training modes

The three existing `qwen_convrot_*` fields also configure MOSS LoRA. `auto` preserves the existing native execution; `dequant` records a decoded-base forward, while `transient_bf16`, `cached_bf16` and `prefetch_bf16` select the shared frozen ConvRot autograd paths. Optimized overrides require a packed DiT, CUDA, BF16 weights and BF16 training; cached modes refuse Block Swap. Overrides are refused for Full/ReLoRA/Control. Saved adapters bind the exact base function and packed target set for continuation and generation. Backward caches are nonpersistent, released on model moves and training exit, and prefetch rebuilds lazily. CPU acceptance uses substituted kernels; actual CUDA speed, memory and quality remain pending. See `docs/audits/MOSS_IMAGE_CONVROT_TRAINING_2026_10.md` for the implementation table and limits.


### MOSS block compilation

Existing `torch_compile`/`torch_compile_dynamic` configure resident Full, LoRA/LoHa/LoKr/floating DoRA, FP32 ReLoRA and native Control training. Native caption and joint block forwards compile in place; root U-Net/partition/REPA/checkpoint orchestration, Qwen and Control branches stay eager. ReLoRA merge/reset executes outside compiled blocks. Modes and dynamic-shape policy bind exact continuation. Setup/forward failures fall back per block while checkpoint early-stop propagates; backward errors stop training. Block Swap now has the separate eager-residency contract below. CPU numerical/lifecycle acceptance and physical Inductor evidence are distinct from pending CUDA speed/VRAM/quality and optimized-ConvRot cross-products. See `docs/audits/MOSS_IMAGE_COMPILE_ADAPTERS_2026_10.md` and the earlier Full/refiner audits.


### MOSS optimizer groups

`num_optimizer_groups` now selects component-preserving fused optimizers with mutable Block Swap. Bins follow physical joint-block boundaries, with caption/Qwen/resident parameters outside the streamed bins. The requested count is an upper bound; the live layout checks the maximum simultaneously held blocks against ring capacity. Native AdamW/Adafactor, GAS1 and no EMA are required. Every MNT backward updates weights; global-norm clipping is unavailable. Per-component rates, hyperparameters, schedules and layer decay survive splitting. All optimizer states and group layout participate in continuation; ReLoRA full-reset empty states require an explicit merge/step/class/name marker. Normal completion and early failures remove hooks. Frozen swap, partitions, depth transforms and compile remain refused. CPU transfer-stub acceptance is separate from GPU memory/speed/quality. See `docs/audits/MOSS_IMAGE_OPTIMIZER_GROUPS_2026_10.md`.


### MOSS compiled backbone with eager local refiner

Resident Full block compilation now composes with all local-refiner update modes. Caption/joint blocks compile in place; the refiner, root U-Net, full-canvas partition/feature assembly and Qwen remain eager. FP32/BF16 input/all-parameter gradients and physical CPU Inductor are verified. Joint/refiner-only/base-only training retains Qwen conditioning gradients, EMA, pending-gradient continuation, calibrated codecs, global summaries and artifact generation; joint/base-only pixel REPA remains valid. Existing Full/materialization/bundle/ownership rules apply, and compilation still refuses Block Swap. See `docs/audits/MOSS_IMAGE_COMPILE_REFINER_2026_10.md` for tested scope and remaining CUDA/quality/owner UI gates.


## MOSS checkpoint-input CPU storage

The existing CPU checkpoint controls reach selected joint-block and differentiable tile inputs for LoRA/Full/FP32 ReLoRA/native Control. Sync v1 keeps standard non-reentrant CPU storage. Async v2 stages D2H/H2D with the shared event-ordered bounded engine, sharing the existing pinned budget with async activation dispatch or owning the pool per complete forward/backward attempt. Cleanup precedes OOM retries; private checkpoint byte counters preserve dispatcher accounting, and old arena generations reject delayed backward. Active mode/budget bind exact continuation; older pinned-restore v1 states require a fresh run. CPU-only runs bypass CUDA allocation/query, and disabled defaults retain older recipes. Caption/Qwen/refiner activation policies stay unchanged. CPU protocol/gradient/training/continuation/compiler evidence and remaining real-CUDA/owner UI gates are recorded in `docs/audits/MOSS_IMAGE_ASYNC_CHECKPOINT_2026_10.md`; the original sync/pinned-restore milestone remains in `docs/audits/MOSS_IMAGE_CHECKPOINT_OFFLOAD_2026_10.md`.


### MOSS activation dispatch

Existing activation-dispatch controls now have CPU policy/integration acceptance across Full/LoRA/FP32 ReLoRA/native Control. Independent gradients, packed parent-hybrid/global-summary/live-Qwen pending continuation, fast/offload/proactive-split/fixed-batch decisions and retry-pool generations are exercised with synthetic CUDA telemetry and host-backed copies. CPU execution bypasses CUDA availability/allocator queries; UI defaults come from the schema. Physical GPU peaks, DMA, VRAM/speed/quality and remaining combinations stay pending. See `docs/audits/MOSS_IMAGE_ACTIVATION_DISPATCH_2026_10.md`.


### MOSS Control depth and learning rates

Native Control residual blocks now share the physical depth of their matching joint blocks for layer-wise LR decay; the conditioning encoder remains unscaled. Active Control depth semantics/factor bind exact continuation, with legacy unmapped states requiring a fresh run. Independent all-parameter AdamW deltas, nine actual Full/LoRA/Control schedules, ReLoRA restarts, base/zero component rates, packed U-Net/Qwen pending continuation and grouped Control are CPU verified. CUDA/quality and remaining combinations remain pending. See `docs/audits/MOSS_IMAGE_LEARNING_RATES_2026_10.md`.


### MOSS learning-rate form follow-up

The shared form now reads all LR defaults from the schema, preserves drafts/overrides, rejects incomplete base/component rates at submit/preset save, exposes MOSS caption/Control component schedules and renders labeled server-sampled component curves. Detailed controls follow component overrides, with edit-loading and stale-response guards. Node/CPU HTTP acceptance is separate from owner build/browser and GPU gates; see `docs/audits/MOSS_IMAGE_LR_UI_2026_10.md`.

### MOSS dynamic crop Control

MOSS ordinary online-concept Control also supports encode-time random pixel crops, including paired maps, generated conditions and outpaint. Exact resized-canvas geometry follows latent windows through checkpoints; dynamic condition pre-generation becomes on-demand caching. See `docs/audits/MOSS_IMAGE_DYNAMIC_CROP_2026_10.md` for CPU verification and remaining scope.

MOSS Control center/random pixel fitting also works in ordinary or priority training without online collection/concept ordering. Standalone random-crop runtime state owns saved window geometry; center geometry derives from the original source canvas. See `docs/audits/MOSS_IMAGE_ORDINARY_CONTROL_FIT_2026_10.md` for bounded CPU acceptance.

MOSS native Control supports offline disk latents for resize/center-crop fitting, including priority ordering. A versioned transform/device-specific namespace separates the new producer from legacy center-only caches. Source/transform-seeded posterior draws preserve global RNG and reproduce missing latents during setup or training. Random/epoch crops and online collection still require on-the-fly encoding. See `docs/audits/MOSS_IMAGE_CONTROL_DISK_LATENTS_2026_10.md` for CPU acceptance boundaries.

MOSS native Control REPA follows exact target bucket pixels for recorded random-crop latent windows and offline resize/center disk latents. Saved resized-canvas geometry reconstructs the teacher view, including upscaled source crops. The versioned Control transport binds continuation; older affected Control REPA optimizer/runtime states require fresh compatible training. Other architectures keep their shared refusal. See `docs/audits/MOSS_IMAGE_CONTROL_REPA_PIXELS_2026_10.md` for CPU acceptance and remaining scope.

MOSS journaled online Control REPA can reopen owned source images for immediate or windowed latents, including resize/center/random pixel fitting, combined concept exposures and resolution warmup. Its startup notice distinguishes owned journals from ephemeral injected images. Ephemeral swap prefill reads ready-image bytes; released pixels retain the injected-only REPA skip policy, while Outpaint-retained pixels remain usable by the teacher; warning emission no longer depends on a later conditional import. See `docs/audits/MOSS_IMAGE_ONLINE_CONTROL_REPA_2026_10.md` for CPU scope and remaining acceptance.


### Advanced optimizer acceptance

MOSS validates the seven advanced optimizer controls before model loading and
again against the optimizer actually selected for setup. RingBuffer-only active
flags on other optimizers fail explicitly. The UI clears unsupported modes when
switching optimizers and keeps Cautious and Schedule-Free mutually exclusive.
The shared stochastic-rounding constructor and all four worker paths inherit the
API default; null still resolves to enabled, and explicit false stays disabled.
CPU-defined Schedule-Free/RAdam and stochastic-rounding paths have conditional
acceptance. Cautious masking and pinned host-state remain `shared_unexhausted`;
CUDA acceptance and remaining dtype/residency combinations are pending. See the
[advanced optimizer audit](../audits/MOSS_IMAGE_OPTIMIZER_ADVANCED_2026_10.md).


### Schedule-Free training and previews

Schedule-Free now enters training mode before the first update. Native and
parent-hybrid Full/LoRA/Control training use the existing AdamW RingBuffer
trajectory; previews temporarily evaluate x, then restore y exactly from the
existing disk-backed parameter stash. Preview exceptions, nested calls and disk
capture failures cannot silently leave evaluation weights in the training model.
The conversion's torch RNG is isolated. MOSS owns independent averaging state
for each optimizer group; FP32/FP64 updates match independent Schedule-Free and
RAdam equations with distinct group rates and reversed group order. Saved named
owners, algorithm flags, counters and group averaging state are checked before
restoration. The versioned recipe refuses missing legacy active state or changed
settings.

Ordinary checkpoints retain training y for optimizer continuation. Separate
atomic evaluation-x artifacts are saved under `inference/<checkpoint-stem>/`,
including sharded entries and component sidecars. The checkpoint API/UI offers
training and inference downloads, and INT8 ConvRot export consumes x while
retaining y. Evaluation artifacts cannot resume training. CPU pending MNT/GAS
continuation, artifact reload and real INT8 inference are verified; CUDA 8-bit
state/transfer and native-weight quality remain pending. EMA and ReLoRA
trajectory combinations refuse explicitly. See
[Schedule-Free acceptance](../audits/MOSS_IMAGE_SCHEDULE_FREE_2026_10.md).


The [Schedule-Free export audit](../audits/MOSS_IMAGE_SCHEDULE_FREE_EXPORT_2026_10.md)
records atomic publication/retry, safe ownership-based pruning, offline HTTP
ZIP retrieval, frontend cancellation/error/retry and exact source preservation.
The ZIP includes artifact files and component locators; shared external codecs,
text encoders or tokenizers follow the same dependency contract as ordinary
MOSS artifacts.


### Compiled block math with streaming

MOSS also supports block-math compilation with frozen H2D-only, conventional
Full host-gradient / ReLoRA merge-refresh and ordinary mutable/grouped swap.
Transfer hooks and host ownership stay eager. The streamed v2 recipe resolves
requested mode options with CUDA graphs and weight freezing disabled, retaining
live reused-slot and merged weights; resident v1 recipes remain unchanged.
CPU AOT and physical CPU Inductor evidence, failure handling and remaining
GPU acceptance are recorded in [the audit](../audits/MOSS_IMAGE_COMPILE_SWAP_2026_10.md).
