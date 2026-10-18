# MOSS-Image integration status

Updated 2026-10-18. Changes remain on dedicated branch `codex/moss-image`.
Code and Base/SFT weights were confirmed Apache-2.0; retained LICENSE files and
pinned revisions remain in the deployed `<PRIVATE_PATH>` artifacts.

| Surface | Implemented / verified | Remaining work / boundary |
|---|---|---|
| Weights | Packed Base/SFT DiT, shared packed Qwen, tokenizer and native VAE; strict readback/provenance | Broader quantization quality comparison |
| Generation | All four image operations; native Euler plus stochastic Euler, Heun, DPM++ 2M/SDE and UniPC; native/uniform, snapped Karras/exponential grids; native-sigma CFG curves, per-image SNR adaptation, final-velocity quantile clipping, joint-attention NAG and skip guidance; LoRA/LoHa/LoKr, floating-target DoRA and native multi-Control with step/MMB weights; masks, seed/batch, previews/cancel, phase offload, immutable generation block swap and VAE tiling | Remaining epsilon/VP sampler ports and reference conditioning |
| Acceleration | Spectrum raw-velocity output or joint-prefix forecast, native-time coordinates; FBCache joint residual with configurable indicator; branch/stage/NAG isolation, adapter/Control window invalidation, immutable block swap; all 17 existing controls in four image panels and API/PNG receipts | Approximate outputs; official single-prompt measurements are not general quality acceptance; both disabled by default |
| Generation API results | All four public routes verified through real ASGI handlers and isolated gallery; 18 focused tests and 952-test CPU regression; txt2img batches retain all images, per-image initial/ancestral seeds and replay metadata; atomic save/cancel cleanup; skip-gallery arrays reach queue/Studio | Editing APIs retain their existing single-image request contract; owner live REST/UI acceptance pending |
| Attention | Common dense conduit for DiT caption-refinement and joint blocks; native/Flash/TQ training, native/Flash/Sage/TQ generation; strict training kernel failures, inference fallback and observed metadata; 42 tiny FP16/BF16 CUDA cases plus official SFT 1024px/50-step Flash+32-block swap generation | Sage has no backward; SLA structural attention refused; external Qwen remains Transformers SDPA; official-weight alternative-kernel quality remains bounded |
| Training API | Public LoRA/LoHa/LoKr/Full, floating-base DoRA and native paired Control; conditional FP32 ReLoRA; POST/GET params/PUT and YAML preflight verified through ASGI with temporary real DBs | Owner live branch REST/UI acceptance; no server restart performed |
| Frozen Control text | Fresh Control warmstarts inherit embedded Qwen adapters with train_text_encoder=false, no TE optimizer group; all four text modes, payload/config-bound disk cache, byte-identical TE export, standalone resume after source removal, PNG previews and fresh TE re-enablement verified on CPU | Exact resume retains trainable/frozen ownership and conditioner settings; combined official/GPU acceptance pending. See [frozen-text audit](../audits/MOSS_IMAGE_CONTROL_FROZEN_TEXT_2026_10.md) |
| Control + text adapters | Native paired/outpaint Control plus optional Qwen LoRA/LoHa/LoKr or floating DoRA; independent LR, live encoding, one atomic artifact, strict ordinary/MNT2/GAS4 continuation, global generation application and explicit TE overrides; packed BF16, U-Net/parent/hybrid, PNG previews and pixel REPA exercised on CPU | DiT/VAE and TE base/vision/norms/embeddings frozen. Control-only extended algorithms remain refused. Combined GPU/block-swap/quality and owner UI acceptance pending; see [joint Control audit](../audits/MOSS_IMAGE_CONTROL_TEXT_2026_10.md) |
| Text encoder LoRA | Qwen language Linear adapters; TE-only or joint DiT/caption ownership, independent LR and live encoding; LoRA/LoHa/LoKr and floating DoRA, packed additive adapters; reversible generation with QTE block weights, dynamic text-adapter step windows and exact continuation verified on CPU | Vision/embeddings/norms frozen; Ordinary floating FP32 ReLoRA now supported; Full language ownership is recorded below; GPU and owner UI acceptance pending. See [text LoRA audit](../audits/MOSS_IMAGE_TEXT_LORA_2026_10.md) and [window audit](../audits/MOSS_IMAGE_TEXT_WINDOWS_2026_10.md) |
| Full text EMA | Optimizer-owned FP32 shadows cover Qwen language weights and optional DiT/caption; independent oracle, cadence-preserving ordinary/MNT2/GAS4 resume, FP32/BF16 and sharded export/reload, live preview isolation and failed-write rollback verified on CPU; equipped residual/gated/parent/hybrid layouts checked | CPU shadow on floating and frozen packed fixtures accepted; packed Full TE/EMA records decoded-weight execution across preview/save/reload/generation, with FP32 scales preserved through dtype moves. GPU memory, official-weight quality and other-method/kernel cross-products pending. See [packed execution audit](../audits/MOSS_IMAGE_FULL_TEXT_EXECUTION_2026_10.md). See [EMA audit](../audits/MOSS_IMAGE_FULL_TEXT_EMA_2026_10.md) |
| Native partition training | Complete-coverage fixed 2/4 or token-threshold plans on active parent H×W (packed H×W without a parent), deterministic splits/halo, centered full-canvas RoPE and independent checkpoint limits; non-reentrant input replay retains native global guidance/reconstruction/regularization/crop decode/REPA/outpaint objectives and ordinary parameter hooks. Floating/packed, FP32/BF16, LoRA/Full/ReLoRA, caption/Qwen, paired/outpaint Control, exact continuation and API/YAML are CPU verified. Native flat TREAD/stochastic-depth/folded-BlockSkip now use immutable per-tile plans during replay, with live Qwen, calibrated codecs and REPA CPU acceptance | Attention is local to each tile and its caption, so dense full-frame equality is not promised. Tile replay is intrinsic; global checkpoint switch controls the per-block limit. Fixed four regions need at least 2 packed tokens on both axes; threshold respects minimum geometry. Native-grid residual/gated/hybrid U-Nets align cores/halo to cumulative downsampling, retain full fine/coarse RoPE, and stitch REPA at its physical tap scale. Equipped spatial parent grids support integer/rational ratios, transported root RoPE and actual physical REPA grids. Calibrated target-native codecs use full-canvas input/noise estimation, actual Control pixel stride and aligned summary K/V; exact codec-bound Full/LoRA/ReLoRA/Control continuation/generation are CPU verified. Full local refiners now run once after complete base/feature core assembly; all update modes, Qwen/EMA, REPA and strict continuation are CPU verified. Native flat depth transforms are covered by the [partition/depth audit](../audits/MOSS_IMAGE_PARTITION_DEPTH_2026_10.md); U-Net folded BlockSkip and Block Swap combinations remain refused. See the [codec partition audit](../audits/MOSS_IMAGE_CODEC_PARTITION_2026_10.md). Native Full, LoRA, FP32 ReLoRA and Control support global summaries. Full-frame previews stay native; GPU memory/speed/quality and owner UI/build remain pending. See [partition audit](../audits/MOSS_IMAGE_PARTITION_TRAINING_2026_10.md) |
| Global summaries | Native Full/LoRA/FP32 ReLoRA/Control own full noisy-canvas summaries with FP32 masters. Full single/sharded export, source-bound adapter/Control payloads, exact continuation, generation/debug receipts and ConvRot re-export are CPU verified | Partition training required; Full/LoRA/ReLoRA require train_unet, while Control freezes the base DiT and owns its summary in the Control optimizer. Control follows strength/window/GLOBAL/spatial gate; LoRA follows component/layer/window selection. Source geometry cannot change or be disabled. Native-grid residual/gated/hybrid and equipped spatial parent U-Net combinations are CPU verified; Calibrated target-native codecs now bind adapter/Control summaries to saved alignment tensors; Full local-refiner combinations are CPU verified; native flat depth combinations are CPU verified; U-Net folded BlockSkip and partition/Block Swap plus GPU acceptance remain pending. See the [parent partition audit](../audits/MOSS_IMAGE_PARENT_PARTITION_2026_10.md). See [Full](../audits/MOSS_IMAGE_PARTITION_GLOBAL_FULL_2026_10.md), [LoRA](../audits/MOSS_IMAGE_PARTITION_GLOBAL_LORA_2026_10.md), [ReLoRA](../audits/MOSS_IMAGE_PARTITION_GLOBAL_RELORA_2026_10.md) and [Control](../audits/MOSS_IMAGE_PARTITION_GLOBAL_CONTROL_2026_10.md) audits |
| Owned Full weights | Header-only ownership checks and native/inherited Full materialization follow DiT/caption and frozen BlockSkip spans; unowned ConvRot storage/scales remain unchanged with strict decoded execution. Caption-only, DiT-only, middle and caption+Qwen scopes, FP32/BF16 pending-gradient continuation, EMA, sharded save/reload, equipped U-Net and separate inference export verified on CPU. Public caption-only LoRA/Full/ReLoRA runner and UI scope gates agree | Owned packed targets still require opt-in. New VAE/parent/refiner bootstrap retains its existing early materialization path; official GPU/quality and remaining combinations pending. See [owned-weight audit](../audits/MOSS_IMAGE_OWNED_WEIGHTS_2026_10.md) |
| Full inference export | Existing training_export_format=int8_convrot, normal-completion hook and manual stopped/completed-run API; CPU streaming DiT/caption conversion, single/sharded artifacts, U-Net/codec/Qwen/VAE payload retention and rollback-safe replacement | Source checkpoint/optimizer retained for continuation; bundled Qwen keeps stored precision. Equipped refiners use declared decoded-weight inference. Official-size throughput/quality and owner UI acceptance pending. See [export audit](../audits/MOSS_IMAGE_TRAINING_EXPORT_2026_10.md) |
| Full text encoder | Qwen language model including embeddings/norms; TE-only or joint DiT/caption, independent LR, frozen vision; explicit ConvRot materialization, bundled/sharded Qwen export, tokenizer binding and exact ownership continuation. Frozen warmstarts retain/re-export the conditioner with isolated caches | CPU integration only; official-weight GPU, memory/speed and quality remain pending. See [Full TE audit](../audits/MOSS_IMAGE_FULL_TEXT_2026_10.md) |
| Adapters | Shared LoRA/LoHa/LoKr training and generation on floating/ConvRot bases; DoRA over floating targets with FP32 magnitude/factor persistence; DiT/caption ownership, LoKr factor/decompose_both, ordinary/MNT2/GAS4 and parent continuation; structural gates/hybrid modules and mutable transfer acceptance | Quantized-target DoRA, DoHa/DoKr, scalar training and nonordinary ReLoRA/Full/Control settings refused; official SFT synthetic LoHa/LoKr and in-memory floating DoRA updates with exact reload verified; dataset convergence/quality remain pending |
| Concept order / exposure multiplier | Shared Character/Artist focus/background/replay and fixed/uniform per-sample exposures; MOSS LoRA/Full/ReLoRA/native paired/outpaint Control, live Qwen, BF16, equipped U-Net and packed weights; actual loss-input/weight continuation, exposure counts and API create/edit/YAML verified on CPU | Multiplied captions require live/window/prefetch encoding; plain ordering permits frozen disk text caches. Priority/online injection/resolution curriculum and video/audio remain refused. Outer RNG scope is saved for epoch-crossing resume. GPU/quality and remaining combinations pending. See [concept audit](../audits/MOSS_IMAGE_CONCEPT_TRAINING_2026_10.md) |
| Ownership / detailed options | DiT and caption bridge independently selected, bridge-only LoRA update verified, separate LR; token budget 1–4096; validated first-N joint-block checkpointing (global switch/auto/zero supported); shared optimizer/LR/EMA/encoding/MNT/GAS machinery retained | Full option/dtype cross-product is not accepted merely by shared wiring; swapped tails always checkpoint even when the resident prefix is zero |
| VAE swap | Public paired Full migration, calibrated flow boundaries, normalized target codec and preserve-N/D parent IO; bundled/locator export, strict reload without the old native VAE, previews/generation, ordinary/MNT2/GAS4 continuation and inherited LoRA/ReLoRA/Control verified on CPU/CUDA | Fresh swaps require an unequipped native base, Full/DiT training and paired initialization; packed bases require explicit materialization. Official-weight swap quality remains unaccepted |
| Block swap | Generation: immutable joint-block streaming for all four image operations, LoRA/Control and native/gated/parent grids; pinned/ring1/2 and saved aligned codecs verified on tiny CUDA; official SFT 1024px/50 steps with 32 swapped blocks matches the resident PNG hash. Training: shared mutable joint-block engine; native/parent/plain residual and learned hybrid grids, Full/LoRA/Control and native/parent FP32 ReLoRA; packed LoRA, pinned/ring1/2, previews, strict continuation and uninterrupted-weight comparison on tiny CUDA | Generation requires CUDA and count below native depth (official maximum41); count0 is a no-op. Training requires checkpointing, fused-backward optimizer and GAS1; gated teacher replay, compressed-skip replay, EMA, H2D-only and optimizer groups refused; official-weight training throughput pending |
| VAE artifacts | Native and swapped Full exports honor bundle_vae; native FP32/BN payloads carry checked codec identity and restore from single/sharded files without the original VAE directory; production metadata, Full resume and inherited LoRA verified on CPU/CUDA | Full training from a native bundle requires bundle_vae=true; unbundled components retain external locators; official-weight Full artifact GPU acceptance remains pending |
| Per-MNT CFG null | Existing cfg_uncond_drop_per_mnt can redraw the inference-aligned empty-caption label on each transform; frozen Qwen uses retained positive banks and real null rows/masks in all text modes, while trainable Qwen re-encodes each transform. Native methods, BF16, packed sources and U-Net combinations verified on CPU | Runtime recipe binds the active strategy/rate; unchanged batch-shared behavior remains available. External frozen Qwen caches now bind weights/config/tokenizer/precision/length. GPU and remaining cross-products pending. See [MNT CFG audit](../audits/MOSS_IMAGE_CFG_MNT_2026_10.md) |
| Losses | FP32 native flow, reconstruction mixing, CFG-null empty caption, guidance target with canonical/legacy aliases; all six crop-decode controls with MSE/L1/LPIPS/YCbCr-DC, native/swapped codecs and LoRA/Full/ReLoRA/Control; independent loss/gradient oracles, continuation and actual CUDA verified; official packed SFT 512px two LoRA updates | Frozen FP32 decoder may remain on device; crop loss quality/convergence unaccepted; see the REPA row for its separate teacher objective |
| Full refiner + training depth | Native flat TREAD/stochastic depth/folded BlockSkip in joint/refiner_only/base_only; full-frame or complete-coverage partition execution, optional full-canvas summaries, live Qwen/EMA, calibrated target-native codecs and compatible REPA taps | Refiner-only keeps depth plans active while DiT stays frozen/evaluated. Predictions and restored features feed one full-canvas refiner call. U-Net folded BlockSkip and Control/Block Swap depth combinations remain pending/refused. See [CPU audit](../audits/MOSS_IMAGE_REFINER_DEPTH_2026_10.md) |
| U-Net TREAD | Resident residual/gated/parent/hybrid Full/LoRA/FP32 ReLoRA, full-frame or partitioned; batch-shared plans for every declared physical grid, current RoPE/text-copy gathers, dense scatter after each routed joint block; all refiner modes, Qwen/EMA, paired codecs, REPA and pending continuation on CPU | Pooling, upsampling and learned structural operators keep complete grids. Native flat spans are unchanged; a 1:1 parent port matches canonical span math/RNG. U-Net folded BlockSkip, Control and Block Swap remain refused. See [CPU audit](../audits/MOSS_IMAGE_UNET_ROUTING_2026_10.md) |
| U-Net stochastic depth | Resident residual/gated/parent/hybrid Full/LoRA/FP32 ReLoRA, full-frame or partitioned; one native-block mask across fine/coarse grids and teacher/encoder replay; frozen refiner modes, live Qwen/EMA, paired codecs, compatible REPA and pending continuation | Captured checkpoint policy survives frozen/evaluated refiner conditioning contexts. U-Net folded BlockSkip, Control and Block Swap remain refused. GPU speed/memory/quality and owner UI acceptance pending. See [CPU audit](../audits/MOSS_IMAGE_UNET_STOCHASTIC_2026_10.md) |
| Training depth | Image-only TREAD routing with full text/RoPE retention; batch-shared low-rate stochastic depth, protected and routed spans, inverted residual scaling; native resident LoRA/Full/ReLoRA, FP32/BF16 checkpointed independent gradient oracles, packed LoRA updates, ordinary/MNT2/GAS4 and post-merge continuation, runtime recipe matching and full-network previews; seven existing controls reach API/YAML/UI | U-Net stochastic depth is supported; U-Net folded BlockSkip, Control and Block Swap remain refused; DiT-BlockSkip has separate acceptance below. GPU execution and quality/speed gains unverified |
| DiT-BlockSkip | Three existing controls; native resident LoRA/Full and FP32 ReLoRA, full image/text teacher boundaries, gradient middle pass, stable identity transport, skipped LoRA targets/Full optimizer params excluded; FP32/BF16 checkpointed output/approximate-gradient oracles, packed LoRA, REPA-middle taps, full-network PNG previews and ordinary/MNT2/GAS4 continuation on CPU; runtime recipe v2 preserves inactive/v1 compatibility | Approximate skipped-span Jacobians; no GPU memory/speed or quality acceptance. ReLoRA merges/materializes only owned middle/non-block targets; floating/packed, all ownership scopes, GAS/MNT, strict continuation and original-base cumulative export are CPU verified; see [ReLoRA BlockSkip audit](../audits/MOSS_IMAGE_BLOCKSKIP_RELORA_2026_10.md). Control, U-Net, Block Swap, TREAD and stochastic-depth combinations remain refused; scope changes during continuation refused |
| REPA | All 11 existing controls assessed; pixel tagger/SigLIP2 teacher, actual native/parent/coarse image tap outside checkpointing, FP32 projector; live target-pixel transport into the MOSS shared step and actual projector updates in every method; LoRA/LoHa/LoKr/DoRA/Full/ReLoRA/Control optimizer/sidecar wiring and strict continuation; replay/null isolation and checkpoint retention repaired | Existing latent stems are SDXL-bound; MOSS-specific distillation remains pending. CPU integration is verified; CUDA/official real-teacher acceptance waits for owner run184. Domain, convergence and quality remain experimental |
| Latent regularization | Eight existing controls; none/SNR/Energy/both; shared moment/norm losses on recovered x0 with outer 2x2 unpacking, native-sigma adaptation and finite zero-energy subgradient; LoRA/Full/ReLoRA/Control and inherited topology/codec paths; API/YAML and UI toggles wired | Experimental objective; no quality/convergence claim. Legacy non-MOSS method boundaries remain unchanged; see the regularization audit |
| Debug / diagnostics | Five existing controls; native packed snapshots, caption/CFG/time metadata and deferred target/noisy/x0 pixel views; paired conditional-Euler diagnostics from actual training exposure, six metrics/three images and explicit target/weight-timing receipts; LoRA/Full/ReLoRA/Control, inherited codecs and native/parent/hybrid mutable swap verified | Evaluation follows interval crossings at completed MNT batch boundaries, independently of previews; depth uses sample_steps. Full rollout uses diagnostic-time weights, single x0 uses training-time weights. This is observation, not quality/convergence acceptance |
| Samples | Shared main PNG/WebP format selection, format-aware step0/scheduled/on-demand names and live revision updates; PNG preserves decoded pixels and both formats retain replay metadata; Six flow solvers and three grids (legacy preview sgm_uniform aliases native uniform); scheduled/on-demand paired Control previews, negative prompt, native-sigma CFG/SNR/clipping and joint-attention NAG controls, seed, progress/cancel; modes, residency and RNG restored | Reference conditioning and other sampler coordinate ports remain pending/refused |
| NAG | Public generation and scheduled/on-demand previews; shared DiT attention-output algebra on positive/SLG branches, untouched CFG null; true-length caption refinement, per-branch RoPE, masked padding, native/ConvRot/parent/hybrid/Control CPU/CUDA execution, API/YAML persistence and preview restoration | Noise/signal sigma cutoff maps to native flow sigma; default3 maps to0.75. Tiny CUDA streaming and mutable Full preview/save/resume accepted; official packed SFT BF16 512px/10-step NAG generation verified; broader quality remains bounded; dense masked attention may use the shared backend fallback |
| U-Net | main's committed shared changes through `d7f753be` merged; explicit Full structure transitions and strict source-recipe continuation integrated; joint-stream residual U-Net, default 42-block preset, output-preserving gates, LoRA gate payload, Full metadata/strict reload, editor inspection; parent-token port verified with 11 CPU /8 CUDA cases; explicit rotary token axis fixes square joint-token/head-width ambiguity | Parent-token Full supports native packed IO, image-first rotary transport, variable text prefixes, train/export/reload/resume and native previews; parent profiles support LoRA/ReLoRA/Control inheritance with frozen IO; paired VAE swap inherits the shared parent grid; learned hybrid modules now use the shared native/parent runtime; see the Hybrid row below |
| Hybrid | Topology-preserving SDXL-like down/up corrections, local convolutions, full-rank fusion and compressed skips on native or parent grids; zero additions preserve the preceding U-Net output; Full and LoRA structural payloads, equipped Control, strict reload/resume, public builder and editor inspection; GPU/CPU/recomputed skips and checkpoint off/on tested | Parent LoRA/Control inherit an equipped checkpoint without edits; structural LoRA strength must be one with no step modulation. Training block swap supports GPU/CPU saved skips with resident corrections, checkpointing, fused-backward optimizer and GAS1. Recomputed skips, gated teacher replay and hybrid-body ReLoRA remain refused; Caption/Qwen-only ReLoRA retains frozen equipped hybrid modules; corrections also stay resident during generation block swap. Native-teacher fitting and official-weight hybrid quality/performance remain unaccepted |
| ReLoRA | Native and equipped residual/gated/parent/hybrid U-Net FP32 owned weights/LoRA, floating or explicitly materialized ConvRot, mixed precision off; GAS accumulation merges only at successful optimizer boundaries, preserving pending gradients and coalescing due step intervals; merge/reinitialize/reset/restart, cumulative inference export and post-merge continuation with exact merged-base companion and matching base/recipe tested | Owned packed targets accept explicit FP32 materialization; gated/hybrid body ReLoRA keeps complete structural payloads and optimizer slots outside Linear merge/reset; strict restoration and original-source generation are CPU verified. Structural generation requires strength one and no step range; structural Block Swap remains refused. See [structural audit](../audits/MOSS_IMAGE_STRUCTURAL_RELORA_2026_10.md); ungated residual body learning and strict continuation are CPU verified, including original packed sources and dense gradient comparisons; see [residual-body audit](../audits/MOSS_IMAGE_RESIDUAL_BODY_RELORA_2026_10.md). Caption/Qwen-only ReLoRA can retain an unowned packed/equipped body without structural payload ownership; caption gradients, strict source-bound continuation and generation windows are verified on CPU. See [frozen-caption audit](../audits/MOSS_IMAGE_FROZEN_CAPTION_RELORA_2026_10.md). Qwen TE-only/joint ordinary FP32 merges, cumulative generation and post-merge continuation verified on CPU; see [text ReLoRA audit](../audits/MOSS_IMAGE_RELORA_TEXT_2026_10.md). Accumulated step/epoch cycles, post-merge pending-gradient continuation and strict boundary recipes are CPU verified; see [accumulation audit](../audits/MOSS_IMAGE_RELORA_ACCUMULATION_2026_10.md). Block swap still requires GAS1. Cumulative rank grows and exact companion storage can approach owned dense target size. Decoded-weight execution follows adapter activity on the original packed source; see [materialization audit](../audits/MOSS_IMAGE_RELORA_MATERIALIZATION_2026_10.md) |
| Control | Public API/YAML; paired or CPU-generated RGB and self-supervised outpaint crop-mask (4ch or explicit 3ch ablation); deterministic crop/anchor/feather, raw-codec area-weighted flow/guidance/reconstruction and seam losses; strict recipe/artifact continuation, native/residual/parent U-Net, ordinary/MNT2/GAS4, PNG/manual previews; automatic crop-mask/RGB edge-extrapolation canvas generation, condition feather, confidence/corner residual gates and actual-codec packed corner pin relaxation; multi-Control, windows/MMB weights and actual detector/hash metadata | Official-weight outpaint GPU/quality, learned-detector quality and owner UI/build acceptance remain pending. Topology edits during Control training, disk latent cache and SD artifacts remain refused; learned preprocessor weight/quality cross-products remain pending. See [training audit](../audits/MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md) and [edge/pin acceptance](../audits/MOSS_IMAGE_OUTPAINT_EDGE_PIN_2026_10.md) |
| Local latent refiner | Six existing Full controls; native or paired target-native codecs and residual/gated/parent/learned-hybrid restored grids; FP32 masters, bundled identity, all update modes including independent Full Qwen updates through a frozen checkpointed backbone, independent LR, parked optimizer/EMA, boundary width/removal, ordinary/MNT2/GAS4 continuation, PNG previews and restored-model generation verified on CPU. Complete-coverage partitions and global summaries now stitch base predictions/restored features before one full-canvas refiner call; CPU oracles, all modes, Qwen/EMA, REPA, previews and artifact reload are covered by the [partition/refiner audit](../audits/MOSS_IMAGE_PARTITION_REFINER_2026_10.md) | Codec/topology migration while equipped, other methods, quantized training, legacy source-grid views, Block Swap, routing/dropout, compile and reuse caches remain pending/refused. Full inference export now supports packed DiT with recorded decoded-weight execution; grad-enabled packed refiner execution is refused. Pixel REPA supports joint/base_only; refiner_only REPA is refused. NAG previews/generation use the actual positive-branch restored features; see [combination audit](../audits/MOSS_IMAGE_REFINER_REPA_NAG_2026_10.md). GPU/quality and owner UI build pending. See [grid audit](../audits/MOSS_IMAGE_LOCAL_REFINER_GRID_2026_10.md) |
| Structure transitions | Explicit Full checkpoint conversion between flat/residual/gated/hybrid and parent execution; physical codec channels/compression and shared DiT Parameters remain fixed. Named optimizer moments, EMA cadence, live Qwen, REPA source recipe, generation reload and subsequent ordinary continuation verified on CPU; flatten persists provenance | Full only; missing/unverifiable optimizer state, changed nonstructural options, pending gradients and partial GAS refuse. Removed learned structures do not preserve their complete trained function. Explicit refiner removal can accompany flattening. GPU/quality, retaining a refiner through topology changes and Block Swap combinations remain pending; see [audit](../audits/MOSS_IMAGE_STRUCTURE_TRANSITION_2026_10.md) |
| Resume | CPU/CUDA LoRA/Full/Control ordinary/MNT2/GAS4 and epoch-boundary continuation; post-merge ReLoRA restores exact base/live branch and optimizer/LR | Arbitrary optimizer/cache/augmentation changes and CUDA low-precision resume require separate acceptance |
| GPU | Tiny native Control (6 CUDA cases), equipped residual/parent-token U-Net Control (10 CUDA cases), parent Full (8 CUDA cases), inherited parent LoRA (5 CUDA cases) and shared continuation (17 CUDA cases); partial-checkpoint/parent ReLoRA probe (35 CUDA cases); paired Full VAE swap / adapter inheritance / continuation probe (15 CUDA cases); official native Control 512px two updates/3 previews and 1024px/50-step artifact reload; official SFT 512px two-update U-Net/guidance LoRA with 3 previews; exported adapter reloaded for 1024px/50-step generation; frozen DiT hashes unchanged | Two updates are integration proof, not convergence or training-quality acceptance; official-weight Full/ReLoRA GPU pending; parent Full CUDA proof uses tiny native components |
| Frontend | Method capability filtering, bridge selection/rate, materialization opt-in, token-budget control, edit/preset transport, native Control discovery/MMB graph, schema-owned Control defaults and stale-request protection; static error/cancel review; generation swap bounds follow loaded native depth and discard stale H2D-only state | Owner build/type-check and interactive acceptance pending |

The detailed [public-training acceptance audit](../audits/MOSS_IMAGE_PUBLIC_TRAINING_2026_10.md)
records recipes, measurements, tested boundaries and the Control feasibility decision.
The reproducible [option census](../audits/data/moss_training_options_2026-10.md)
covers **406 top-level defaults /446 rows including nested defaults**; its JSON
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
