# MODEL_FACTS

Per-architecture parameterization facts for a generic arch-maintainer agent. Every
cell is derived from code; anchors are relative repo paths. Cells marked
`(verify)` were not fully confirmed from code and must be checked before relying on
them. No subjective performance claims.

## Facts table

| arch | family | text encoder(s) | prediction / noise | latent/pixel + VAE | CFG convention | attention (infer / train) | single-file formats + completion sources | training adapter + constraints |
|------|--------|-----------------|--------------------|--------------------|----------------|----------------------------|-------------------------------------------|--------------------------------|
| iris_3b | Pixel MM-DiT, 8 dual + 16 single + 4 PiT | Frozen Qwen3-VL-4B, 12 selected hidden layers, 300 tokens, 2560-dim; native layerwise adapter trainable | velocity `noise - RGB`; discrete shifted rectified flow (shift 4), model-time sigma x 1000 | native RGB, stride 16, no VAE | standard CFG, cond-only at 1; native defaults 3 / 100 steps / DPM++ 2M; generation/training-preview uniform (legacy sgm_uniform), Karras rho7 and exponential shifted-flow grids CPU verified | instance-local conduit over trunk/text/PiT; native/flash/sage/tq inference; native/flash/tq training, mask/dtype/head guards shared; GPU external kernels pending | Native config.yaml + model.safetensors or strict Sushi single/sharded FP32/FP16/BF16/INT8/ConvRot/FP8; external local Qwen TE | `iris_3b_adapter.py`; dense LoRA/LoHa/LoKr/DoRA/DoHa/DoKr; packed additive dequant-forward contract; full packed initialization requires explicit floating materialization; CPU train/resume, EMA, residual full/LoRA, learned hybrid full, native RGB teacher fitting/rollback, public initialization job/streamed publication, initialization lineage and trunk/PiT mutable transport ownership verified; all ten shared guidance/null-sigma controls use native shifted model sigma, fresh detached text-prefix teacher and full-image RGB cap; bounded CPU Full/LoRA full/partition continuation and UI controls verified; physical CUDA swap, GPU/UI and remaining hybrid memory paths pending; see `IRIS_3B_DESIGN.md` |
| sd15 | U-Net | CLIP ViT-L/14 (`CLIPTextModel`, 77 tok, 768) | epsilon / ddpm; v-pred via modelspec/state-dict `v_pred` marker | latent, `AutoencoderKL` 4ch, sf 0.18215 | `abs(cfg-1)>1e-5` else CFG short-circuits to cond-only | conduit; native only (head_dim 40/80/160 refuse flash/sage/tq) / native | `.safetensors` single-file (embedded VAE optional), diffusers dir; size <6GB heuristic | `sd15_adapter.py`; TE trainable optional |
| sdxl | U-Net | CLIP ViT-L/14 (768) + OpenCLIP ViT-bigG (`CLIPTextModelWithProjection`, 1280, penultimate + pooled) | epsilon / ddpm; v-pred via modelspec/`v_pred` | latent, `AutoencoderKL` 4ch, sf 0.13025 | same as sd15 (`abs(cfg-1)>1e-5`); caption dropout trains the shared U-Net's text-null response while size/crop micro-conditioning remains | conduit; tq/flash/sage usable (head_dim 64) infer; tq/flash/native train (`attention_impl=conduit`) | `.safetensors` (>6GB heuristic or `XL` class), diffusers dir | `sdxl_adapter.py`; dual-TE LRs; time_ids micro-cond; see `CFG_UNCONDITIONAL_TRAINING.md` |
| zimage | DiT | Qwen3-4B (`AutoModel`, official non-distilled package: 2560 features; chat template, penultimate) | velocity / flow (`FlowMatchEulerDiscreteScheduler`) | latent, FLUX VAE 16ch (SDXL 4ch VAE if in_ch==4), sf 0.3611 | `abs(cfg-1)>1e-5 and abs(cfg)>1e-5`; cfg_truncation can drop late steps to 1.0 | conduit; tq / tq (head_dim 128, GQA) | official Diffusers package, comfy fused-qkv or sushiUI official split-qkv single-file; new package-derived full saves preserve the local component directory (including scheduler shift); legacy single-file completion uses hub `Tongyi-MAI/Z-Image-Turbo` | `zimage_adapter.py`; TE frozen; frame-dim unsqueeze |
| flux2 | MM-DiT | Qwen3 causal LM (`Qwen3ForCausalLM`, 512 tok, hidden states layers 9/18/27 concat) | velocity / flow | latent, `AutoencoderKLFlux2` (from Apache-2.0 FLUX.2-klein-4B `vae`) | `cfg>1.0 and not distilled`; distilled uses guidance vector not CFG | conduit default; tq/flash/native infer and train on non-KV attention (head_dim 128); reference-KV processors retain diffusers dispatch | transformer-only `.safetensors` + sharded index; base repo auto-detected by single-layer count (24/36/48 → klein-4B/9B/base-4B); VAE always from 4B store; embedded VAE/TE reattached if present | `flux2_adapter.py`; 8 dual + 48 single blocks; TE (Qwen3) frozen unless `train_text_encoder` |
| ideogram4 | DiT (dual transformer) | Qwen3-VL (`Qwen3VLModel`, weight-only FP8; 13-layer features → 53248-dim) | velocity / flow | latent, `AutoencoderKLFlux2` 32ch (128ch packed flat-seq) | asymmetric CFG: conditional `transformer` + separate `unconditional_transformer` (zeroed-text branch); `guidance_scale` default 7.0 | diffusers dispatch; native / native (head_dim 256; no tq entry) | diffusers-layout dir with `transformer/` + `unconditional_transformer/` + `text_encoder/` (FP8) + `vae/`; combined single-file via `unconditional_transformer.` prefix; fused-qkv → split remap | `ideogram4_adapter.py`; TE frozen; optionally trains unconditional transformer; LoRA over frozen Fp8Linear |
| lens | MM-DiT | GPT-OSS MoE (`LensGptOssEncoder`, 24-layer, multi-layer features, mxfp4) | velocity / flow | latent, `AutoencoderKLFlux2` | standard CFG blend; `guidance_scale` default 4.0 | conduit; tq / tq (head_dim 64) | diffusers dir (`LensPipeline`/`LensTransformer2DModel`); net.* full-FT single-file; own `vae/` else FLUX.2-klein-4B vae store | `lens_adapter.py`; GPT-OSS TE always frozen; VAE frozen |
| minit2i (b16/l16) | MM-DiT (MM-JiT) | FLAN-T5-Large (`T5`, frozen) | sample (x0) / flow (`MiniT2IFlowMatchScheduler`) | pixel-space (no VAE) by default; optional latent VAE variant (`is_latent` when vae_type != none) | plain CFG with `cfg_interval`; `cfg_scale` default 6.0 | conduit; b16 tq (head_dim 64) / l16 native (head_dim 52→56 padded) — same infer/train | diffusers variant dir (`transformer/` + `scheduler/`), single-file (variant auto-detected), `scratch:minit2i:` sentinel; FLAN-T5 from explicit path / sibling `flan-t5-large` dir / hub `google/flan-t5-large` | `minit2i_adapter.py`; TE frozen; pixel variant skips VAE decode |
| anima | DiT (Cosmos-Predict2 style) | Qwen3-0.6B (`Qwen3Model`) + 6-layer LLM Adapter; T5 tokenizer feeds adapter target ids | velocity / flow (rectified flow); fixed sampling shift3.0 configurable through generation and training live/on-demand previews ([contract](ANIMA_SAMPLING_SHIFT.md)) | latent, Qwen-Image VAE (`AutoencoderKLQwenImage`-style, 16ch) | (verify) standard CFG via `_anima_encode_nag_neg` | model-local conduit for infer/train, including the LLM adapter; tq reaches unmasked calls and masked calls resolve native | split-files layout (`split_files/diffusion_models` \| `text_encoders` \| `vae`) or single DiT `.safetensors`; Qwen3 uses [portable checkpoint identity](PORTABLE_TE_PROVENANCE.md) before checked legacy discovery; VAE follows its existing declaration/companion policy | `anima_adapter.py`; DiT + optional LLM-Adapter-only training; Qwen3 TE + VAE frozen |
| krea2 | MM-DiT (single-stream) | Qwen3-VL-4B-Instruct (frozen) | velocity / flow (rectified flow) | latent, `AutoencoderKLQwenImage` 16ch (latents_mean/std) | `guidance = cfg_scale - 1` (default cfg 4.5); distilled/turbo disables CFG (guidance 0) | conduit (tq usable, GQA) (verify infer/train head_dim) | diffusers dir (`Krea2Pipeline`), transformer-only dir (auto-complement), single-file (diffusers/raw/comfy/sushiUI TE+DiT combined); TE `Qwen/Qwen3-VL-4B-Instruct`, VAE `Qwen/Qwen-Image` `vae` (env `KREA2_TE_DIR`/`KREA2_VAE_DIR` overrides) | `krea2_adapter.py`; transformer only, Qwen3-VL TE ALWAYS frozen (`train_text_encoder` rejected), VAE frozen; train_runner forces bf16 |
| ming_image_01 | native DiT Design/Layer | Bailing MLLM + Qwen2 bidirectional connector; query/direct streams | native t=1-sigma, raw x0-eps, Euler scheduler uses negative raw | 16ch latents, patch2/spatial8; RGBA Qwen VAE sf8.0064 shift0; Layer F=N+1 ordered images, not video | native positive + cfg*(positive-zero) when cfg>1 | native eager conditioner; common DiT conduit with ragged KV packing, CPU output/gradient oracles; GPU kernels unverified | complete native directory/manifest; six-component sharded bundle and topology restoration CPU verified | native Design/edit/RGBA inpaint/outpaint and Layer N+1 generation CPU verified, including restored U-Net; native DiT/caption LoRA and full fine-tuning with CPU batch-boundary stochastic/MNT/accumulation resume verified; advanced parity and official-weight GPU acceptance pending; see MING_IMAGE_01_DESIGN.md |
| moss_image | native joint DiT, 42 blocks, SiTU, centered four-axis RoPE | Qwen3.5 final 4096 hidden, thinking template, unpadded per prompt | velocity / flow, t=sigma, target noise-clean | FLUX.2 VAE 32 raw channels, 8x; outer 2x2 pack to128 BCHW channels, BN normalization | exact cfg=1 conditional-only; otherwise ordinary CFG with negative block skip22; optional positive SLG | common dense conduit after native RoPE; native/Flash/TQ training, Sage inference only; Qwen TE retains Transformers SDPA | local Base/SFT package or sharded transformer index; shared Qwen/tokenizer/VAE, strict INT8 ConvRot metadata | generation txt2img/img2img/inpaint/outpaint, optional branch-isolated native-time Spectrum output/joint-prefix and joint-residual FBCache (adapter/Control windows and immutable streaming supported; approximate, default off), seeded batch, preview/cancel and metadata replay; all twelve shared sampler IDs with explicit native-flow semantics, three native-snapped grids, isolated ancestral generators and per-image solver receipts; ordered active-codec RGB Reference Guides with inclusive local windows, protected pins and history/cache invalidation (generation-time latent blending); native-attention Style Transfer uses image-only K/V, global rotate-half frequency pairing and per-grid/visit capture, positive CFG/SLG and NAG-negative isolation; active positive style calls bypass reuse caches; native Qwen image-reference tokens on the positive branch require a verified local processor and carry pixel/processor receipts (experimental, CPU wired; official training/quality acceptance pending); native-sigma CFG curves, per-image SNR adaptation and post-CFG/SLG velocity quantile clipping and joint-attention NAG for generation/previews (NAG tiny CUDA/streaming/resume verified; quality bounded); public LoRA/LoHa/LoKr/Full and floating-base DoRA (including fixed native U-Net structure during Qwen-only adapter updates), conditional FP32 ReLoRA (including native configured frozen residual/gate/hybrid structure during caption/Qwen-only updates), native samples, residual/hybrid U-Net (zero learned additions, complete LoRA structural payload) and parent-token Full and inherited frozen-IO LoRA/ReLoRA; paired Full VAE swap with calibrated boundaries, bundled/locator target codecs and strict continuation; prefix/token-grid joint-block checkpointing and execution-scoped full/partition memory calibration (CPU accepted; physical GPU pending), mutable training block swap (including hybrid GPU/CPU saved skips) and immutable generation block swap (official SFT 32-block streaming PNG parity); paired native/equipped residual and parent-token U-Net Control; frozen-FP32 crop decode auxiliary loss with six controls/four metrics, native/swapped codecs and CPU/CUDA continuation (official 512px two LoRA updates; quality unaccepted); normalized-latent SNR/Energy/both regularization with physical-grid statistics and native-sigma weighting; deferred native debug snapshots/pixel views and paired conditional-Euler convergence diagnostics (five controls, exact training target and timing receipts, six metrics, independent of previews); explicit Full flat/parent/residual/hybrid checkpoint transitions retain compatible named moments, EMA, Qwen and REPA source recipes on CPU, including calibrated codecs (official GPU acceptance pending); Full partition/global-summary training can apply the local refiner after full-canvas prediction/feature core assembly, including all update modes and Qwen/EMA/REPA CPU continuation; native flat partition/depth composition supports immutable per-tile TREAD/stochastic/folded plans, global summaries, live Qwen, calibrated codecs and CPU continuation; advanced options remain bounded; see MOSS_IMAGE_DESIGN.md; optional pixel REPA uses actual joint grids and a training-only FP32 projector with strict sidecar continuation (CPU/real-teacher CPU verified; CUDA pending); optional resident or primary-artifact SigLIP2 reference generation uses portable/local processor metadata, positive-only tokens and canonical state receipts; frozen VE assets survive four-method primary save and selected exact continuation, and inherited frozen SigLIP2 references now reach four-method losses, live/cache/swap/prefetch encoding, Qwen language updates, pending continuation and previews on CPU; external SigLIP2 full backbone/header ownership, LR, per-item language routing, named optimizer/EMA/pending continuation and public path/UI are now integrated on CPU, including selected BF16/ConvRot cases; VE-only configured gated/hybrid and equipped Parent-hybrid structural saves, pending/EMA continuation, public scope and selected four-method partition composition now have CPU acceptance (MOSS_IMAGE_EXTERNAL_STRUCTURE_2026_10.md); GPU and remaining cross-products remain pending (MOSS_IMAGE_EXTERNAL_TRAINING_2026_10.md) |
| qwen_image_21 | block-causal single-stream DiT, 32 blocks, hidden 4096 | Qwen3-VL, hidden 4096 (frozen; text plus native image context) | velocity / flow, `t0`, target `noise - x0` | RGBA latent, `AutoencoderKLQwenImage21`, 64ch, 16x, per-channel mean/std | true CFG only when scale >1 and a negative prompt exists; default cfg 1.0, 40 steps | model-owned exact segmented attention: native SDPA by default; training also accepts `flash`, which packs each sample/segment into FlashAttention varlen calls (causal text uses bottom-right alignment; image blocks are bidirectional). `tq`/`sage` are refused for training. Style Transfer remains native because it extends segment K/V | source Diffusers directory or variant manifest with separate single DiT/TE/VAE safetensors; Original and INT8 ConvRot variants; optional T2I/I2I Qwen3.5-VL 9B prompt enhancers stored separately as INT8 ConvRot single files | `qwen_image_21_adapter.py`; generation supports attention-projection LoRA strength/ranges, native reference images, latent Reference Guide, and segmented-attention Style Transfer; compatible ControlNet does not exist and is refused; training supports LoRA on Original or frozen ConvRot (128 real targets) and complete-DiT full fine-tune on Original only; TE/VAE frozen; ReLoRA/ControlNet/reference-edit training refused; prompt upsampling can use the bundled PE or a loopback LM Studio/Ollama model and never changes canvas geometry |
| ming_image_01 | native joint DiT; Design/Layer profiles, 30 main blocks in pinned packages | Bailing multimodal MoE + vision, learned query connector and dual projections; native five full-conditioner groups | clean-minus-noise velocity / flow, native time `1-sigma`, Euler receives negated velocity | native RGBA VAE, 16 latent channels, independent frames, normalization from saved VAE config | conditional only at cfg<=1; above 1 native `positive + cfg*(positive-zero)`; textual negative prompt refused | native norm/complex RoPE conduit, exact full-KV query chunks; native style requires normal attention; joint captions cannot reuse Qwen prefix KV | complete native six-component package or manifest; DiT/conditioner INT8/E4M3/ConvRot packages; no arbitrary standalone generation `.safetensors` | `ming_image_01_adapter.py` / full adapter; ordinary DiT/refiner/caption LoRA and full DiT/conditioner; Layer ordered RGBA plus auxiliary frame zero; U-Net main-only default deepest four, checkpoint/resume/graphics; official GPU quality/VRAM/throughput unmeasured; see `MING_IMAGE_01_DESIGN.md` and parity audit |
| ltx2 | joint video+audio DiT (`LTX2VideoTransformer3DModel`) | Gemma-3 text encoder (frozen) | velocity / flow (`LTX2Pipeline`/`LTX2ImageToVideoPipeline`, txt2vid + img2vid) | 5D video latent (`[T,H,W]`) via LTX video VAE (tiling enabled) + separate audio VAE/vocoder | plain CFG (`guidance_scale`); img2vid pins frame 0 via `conditioning_mask` | n/a (own pipeline backend, not conduit-routed) | not in the single-file completion matrix above (own loader) | own trainer ops (`ltx2_ops.py`); see row-level notes for AP1-3 speed/lightweight features |
| minimax_h3 | joint video+audio DiT, **single stream, no cross-attention** (vendored `MiniMaxH3Transformer3DModel`, 50 blocks, 20.1 B dense): one packed sequence of `[text \| conditioning \| audio \| video]` rows scattered by `index_copy`, split back by `index_select` | Qwen3-VL-32B (`Qwen3VLForConditionalGeneration`), truncated to **50 decoder layers**, unnormalised hidden state after layer 50, 5120-dim; frozen, never moved (layer-streamed off the mmap) | velocity / flow with the sign **opposite** to the usual convention, `x0 = x_t + σ·v` (vendored `MiniMaxH3Scheduler`); **two sigma schedules**, video shift 12.0 and audio shift 3.0, each stream stepped on its own grid once per loop iteration | 5-D 24-ch video latent, `AutoencoderKLMiniMaxH3` (16× spatial / 4× temporal, 36-layer ViT decoder, fp16, **pinned tiling policy**), pixels ImageNet-normalised RGB over `[0,1]` (not `[-1,1]`); **separate** 32-ch audio VAE (fp32, 32 kHz stereo) | **none** — no `guidance_scale`, no `negative_prompt`, no unconditional branch; guidance is distilled into the weights, one forward per step. Both keys are accepted and warned on a non-default value | conduit-routed, head_dim 128, equal q/kv heads, no mask → no capability guard fires, so native/flash/sage/tq all really run; sage refused in TRAINING mode by the shared mode guard | ComfyUI-style flat tree (`diffusion_models/` + `text_encoders/` + `vae/`) plus MiniMax's config-only `official/` for geometry, tokenizer and normalization vectors; DiT files are `*_pruned_fp8_scaled` or packed ConvRot `*_pruned_w4a8_mixed` (Comfy-Kitchen 0.2.28), each with `fl2va` and `ref2va` partitions — selecting the FILE selects the workflow | `minimax_h3_adapter.py`, LoRA plus **experimental aligned Full** on an unquantized DiT with a bundled target RGB codec; text/image encoders and codecs frozen; block swap supported; Full quality and GPU optimizer-resume acceptance pending |
| sensenova | Qwen3-8B LLM used directly as the flow-matching denoiser (MoT: every layer carries a `_mot_gen` twin of q/k/v/o_proj + norms + MLP, selected per token by a boolean mask; 42 layers, hidden 4096, GQA 32 q / 8 kv heads, head_dim 128, 3-axis RoPE) | none separate — the prompt goes through the LLM's own tokenizer + chat template, encoded by the same prefix forward pass that builds the KV cache the denoiser consumes | flow matching, `linspace(0,1)` with **t=0 noise, t=1 clean** (opposite of flux2/zimage's convention), Euler forward, `v = (x_pred - z)/(1-t).clamp_min(t_eps)` | pixel-space (no VAE); resolution free (not bucketed), only the structural /32 token grid (patch 16 x merge 2) enforced by snapping, off-range sizes warn and generate | ordinary CFG via two independent prefix KV caches (cond + empty-string uncond by default), or up to three (cond + img_cond + uncond) once `ref_images` is supplied, selected by `img_cfg_scale`; upstream's own `needs_cfg = cfg_scale > 1` collapses to single-branch at `cfg_scale <= 1`, which is how the 8-step distillation LoRA runs — no separate mode flag. **`negative_prompt` IS supported** (empirically verified A/B, not just upstream's own default): the uncond branch is built by the SAME `encode_prompt()` prefix pass as the cond branch, so a caller-supplied string substitutes cleanly for `""` and produces a real, `cfg_scale`-dose-dependent suppression effect (clean up to ~cfg_scale 6, classic CFG-too-high degradation from ~cfg_scale 8); default `cfg_scale` 4.0 is kept for both the plain and negative-prompt cases. Has no effect at `cfg_scale<=1` (warned, `sensenova_negative_prompt_no_cfg`) since no uncond branch is built there at all | conduit-routed (BSHD); sage auto-refused for GQA declaratively (`supports_gqa=False`), no per-arch registry entry / same conduit, stamped `AttentionMode.TRAINING` over all 42 layers by `training/ops/sensenova_ops.setup_attention_backend` (sage stripped to native by the shared training-mode guard). **Understanding branch (`forward_und`)**: eager by default; reaches the conduit only under `train_text_encoder=True` AND `causal_fastpath` (mask provably degenerates to plain causal — text-only prefix, no reference images; `is_plain_causal_thw_index`). Reference-conditioned prefixes always stay eager (classifier returns False), which is also the long-sequence case where the shipped default (`attention_backend="native"`) **ISOLATED ATTENTION MICRO-BENCHMARK (attention-op-only harness, not a training-step or whole-run measurement)** measured ~21% faster / ~34% less peak memory with flash at L=1600 vs L≈350-450 text-only (~4%) — so the fast path is disabled exactly where it would help most, and only reachable on the minority `train_text_encoder=True` runs. `dispatch.py`'s conduit auto-sets `enable_gqa=True` for unequal q/kv heads on the native backend, and the same isolated harness measured PyTorch SDPA's `enable_gqa=True` path ~9x slower than pre-expanding K/V at this geometry (32q/8kv, head_dim 128); `causal_fastpath` pre-expands K/V only when the resolved backend is native (flash broadcasts GQA natively, so expanding there would only cost memory). The same `enable_gqa` cost applies to any other conduit-routed architecture with unequal q/kv heads resolving to native — Krea2's image-branch attention (48 q / 12 kv heads, head_dim 64) passes `enable_gqa=self.num_heads != self.num_kv_heads` explicitly and defaults to `attention_backend="native"`, so it hits the identical slow path by default; not fixed here (out of scope). **Production-scale measurement (real int8→bf16 checkpoint, FullParameterTrainer, `train_text_encoder=True`, both eviction flags on, adafactor, dataset 37, batch_size 1, gradient_checkpointing, 256x256, 3 warmup + 10 measured steps, RTX 6000 Ada) found the whole-step effect correctness-neutral and performance-neutral: fast_native −0.65% / fast_flash +1.81% vs eager, both inside run-to-run noise (~1.1-1.2% stdev), because the und prefix is only 7.5-8.3% of step time even though it improves 6.9-7.9% in isolation — the full table, the K/V-divergence figures and the resolution-scaling argument were condensed out of SENSENOVA_TRAINING_DESIGN.md by `86291fa1` and are not tracked anywhere; the figures here are what survives (256px is the MOST favourable resolution for this change and still shows no whole-step signal)** | native BF16 shard index with sibling config/tokenizer, or sushiUI `transformer.`-prefixed shard index with embedded `sensenova_config`; native loads require complete state | `sensenova_adapter.py`, **LoRA and full fine-tune** — `relora`/`controlnet` are the refused pair (`TRAINING_UNSUPPORTED`; note ControlNet's only other guard, `controlnet_trainer.py`'s `is_zimage or is_flux2` check, runs AFTER the model loads, so `train_runner._apply_sensenova_training_contract`'s method allow-list is the free refusal). **LoRA**: the 294 generation-branch (`_mot_gen`) Linears by default, **plus 294 understanding-branch ones when `train_text_encoder` is set** (Phase U-1, `3d837202`..`327276df`; both vision towers stay frozen either way). **Full fine-tune (U-2-2, accepted 2026-08-25)**: the default generation scope is **gen-all** — 294 dequantized generation Linears, all generation-only decoder RMSNorms, and `fm_modules` (gen ViT, timestep/noise embedders and `fm_head`) in the generation optimizer component at `unet_lr`. `sensenova_train_fm_modules` defaults on and can exclude only the flow container; explicit task scopes separate `generation_decoder`, `generation_norms`, and `generation_flow`, so `generation_decoder` alone preserves the former Linear-only behavior. The understanding half remains separately selectable and has completed real measured runs. The full-FT contract is **not negotiable and is checked before the 17.6 GiB load** (`assert_full_finetune_contract` + the runner's own copy): optimizer **`adafactor`, `adamw8bit_ringbuffer` or `lion8bit_ringbuffer`**, the latter two only with `optimizer_state_host_resident` (8-bit state as pinned host memory: 30.19 / 15.09 GiB over both MoT halves, against 32.9 / 16.5 GB of GPU state without it, which does not fit) — refused before the load either way; bf16 `weight_dtype`/`training_dtype` (forced), `gradient_accumulation_steps=1` (fused backward frees each gradient as it applies it, so nothing survives to accumulate), `num_optimizer_groups=0`, no `use_ema`, no grad scaler; `optimizer_stochastic_rounding` is **forced on** for this route when unset and announced on the `training_log` channel; an explicit `False` is refused before the load instead of being silently overridden. Output format is `sensenova_full_finetune_save_format` (`mixed` default / `bf16` / `int8`) — **a new run accepts uniform supported int8 or complete native BF16**, but a run RESUMING its own checkpoint takes `mixed` (single-half) and `bf16` (both halves) losslessly through `sensenova_ops.accept_resume_shaped_base`, which decides on a class census of the constructed tree and requires the metadata to agree. A real resume has been run for `gen`/`mixed`; the `both`/`bf16` acceptance is the same write/read pair feeding the same check, which is an inference rather than a measurement. Base for either method: all 588 decoder Linears in ONE supported quantized flavour, or all native BF16 Parameters; full FT accepts complete BF16 or plain `Int8Linear`, not ConvRot. Physical `batch_size=1` **unless `enable_bucketing` is on** (a batch is one pixel tensor at one resolution and one noise scale; above 1 the prompts are packed end to end along the sequence axis rather than padded, `71672449`). Training accepts `blocks_to_swap=0..41`; non-zero uses branch-aware `(MoT half, physical layer)` transfer keys, requires gradient checkpointing and a ring of at least two slots, leaves LoRA adapters resident, and writes full-FT updates back through the common mutable engine. MoT phase/four-phase eviction can additionally cover resident layers. This composition is implemented but awaits the deferred GPU matrix. Training-time sampling and `debug_latents` both work (`dc91bef1`). **Reference-conditioned datasets work (Phase 3, `7a09af52`..`611a4a24`)** — references are understanding-tower ViT tokens spliced into the prompt prefix, NOT VAE latents like FLUX.2's, and `use_reference_images` mixes ref/non-ref items per item in one run. The base is converted UNMERGED from the 8-step distillation LoRA specifically to keep the trainable lineage canonical |
| minimax_music3 | 3-stage: 8B `Qwen3ForCausalLM` autoregressive stage + 0.6B RVQ depth decoder (semantic + 7 residual codes/frame) → condition encoder → 2.4B 1D flow-matching DiT (`MiniMaxMusic3Transformer1DModel`, 36 layers, windowed 200-frame/100-hop denoise) → vocoder decode. No separate text encoder component: `prompt`/`lyrics` are tokenized (`Qwen2Tokenizer`) and consumed directly by the AR stage's own `Qwen3ForCausalLM` | AR stage: categorical, top-k 50 sampling of semantic (vocab 16,384) + 7 residual (vocab 1,024 each) codes per 25 Hz frame, cross-entropy-trained upstream. Flow stage: velocity / flow (`FlowMatchEulerDiscreteScheduler`, `invert_sigmas: true`, `sigmas = linspace(1, 1/steps, steps)`) at 86.13 Hz | 128-ch latent = **two folded 64-ch mono streams** (`vocoder.forward` reshapes `[B,128,L]`→`[2B,64,L]`); `MiniMaxMusic3Vocoder` is **decode-only** (upsamples 512× to 44.1 kHz stereo) — the matching encoder exists in `official/dav.pth` but is not part of the released diffusers component set and is not wired | **two CFGs, no negative prompt anywhere.** AR CFG fixed at 1.5 (unconditional branch = the same prompt with interior tokens replaced by `<\|audio_cfg\|>`); flow CFG exposed as `flow_guidance_scale` (default 1.7), unconditional branch conditions on **zeros** (there is no text/audio unconditional branch to negate, structurally, not by omission) | conduit-routed (attention re-pointed at `backend/core/attention/` during vendoring, replacing upstream's `dispatch_attention_fn`); same conduit for inference and (design-only, unimplemented) training | `official/` 7-component tree (default; every config, including for a flat/GGUF DiT, is sourced from here); flat ComfyUI-repack safetensors (DiT + text encoder, key-remapped — fused QKV split, `.gamma`/`.beta` norm rename, condition encoder unfolded out of the DiT; LM+depth-decoder split apart for the text encoder); GGUF containers (same remap, native reader, no `gguf` pip dependency); Q8_0 packed text encoder (`GGUFQ8_0Linear`, dequantizes once per device move); INT8 ConvRot (`ConvRotInt8Linear`, reused unchanged from MiniMax-H3) for both the flat DiT and the pruned text encoder. `text_encoder_file` on `POST /models/load` selects which of 4 text-encoder builders (non-pruned flat, pruned flat, pruned GGUF dense, pruned GGUF Q8_0) runs, generalising MiniMax-H3's `te_override` field | **none.** Training is out of scope for the phases shipped so far; not in `ARCH_REGISTRY`. Design-forward-compatible only: flow-stage (DiT) LoRA is reachable in principle (needs a from-scratch DAV-encoder reimplementation, since the encoder half is unpublished in the diffusers component set), AR-stage (LM) training is **blocked** — the RVQ tokenizer's own encoder (turns audio into the codes the LM predicts) is not published anywhere in the release |
| yue2 | 2-stage 3B Mixture-of-Transformers: the same 28-layer, hidden-2048 decoder carries AR text/semantic and NAR acoustic halves | embedded 151,643-token ordinary-text tokenizer; the AR model consumes style, structured lyrics, and optional/generated ABC directly | AR categorical sampling produces 25 Hz semantic codec tokens; NAR uses the fixed 32-step midpoint flow-matching solve with whole-song seeded FP32 noise | 64-channel acoustic latent at 25 Hz; Oobleck VAE decodes in FP32 to 48 kHz stereo, with full or exact-boundary tiled decode | semantic CFG uses a protocol-defined negative prefix, not caller negative text; default 1.0 for `full`/`melody`, 1.01 for `off` | model-local PyTorch SDPA; no shared attention selector; native SDPA training with real per-layer gradient checkpointing | one complete Comfy-packaged `.safetensors`: embedded tokenizer + ConvRot INT8 AR/NAR + FP16 VAE. Strict header-first preflight reads markers and the tokenizer but not full model tensors; no directory, sibling completion, external tokenizer, or VAE override | `yue2_adapter.py`; Phase-A `abc_ar` ordinary LoRA over the frozen ConvRot INT8 AR half, or conditional complete dense-BF16 planner Full; LoRA has 112 attention targets plus optional 84 MLP targets; style + structured lyrics + sibling `.abc` required; Full requires checkpointing, physical batch 1, bounded optimizer and stochastic rounding; ReLoRA/ControlNet, semantic/NAR and audio-VAE training refused; adapter metadata scopes generation to the ABC stage |

MOSS also ports `adaptive_parent_v1` boundary detail gains: four FP32 structural coefficients per region, exact zero correction initially and parent-mean conservation. Full, complete native structural LoRA/FP32 ReLoRA, fixed-base Control, strict load/export and explicit state migration share the runtime. See [CPU port audit](../audits/MOSS_IMAGE_ADAPTIVE_DETAIL_2026_10.md); MOSS GPU quality/memory/speed is pending.

MOSS live native reference training accepts explicit ordered image sidecars through native Qwen vision for LoRA/Full/FP32 ReLoRA/Control. Vision is frozen unless native Full visual ownership is enabled. Optional language updates, joint caption/image CFG null, immutable RGB/processor continuation and reference previews are connected. Frozen-Qwen `pre_encoded_cache` now stores atomic native reference embeddings with input/payload integrity checks; see [cache audit](../audits/MOSS_IMAGE_REFERENCE_CACHE_2026_10.md). Frozen-Qwen reference swap and bounded CPU prefetch also support immutable source checks, native rows, serialized previews and strict worker cleanup; see [buffer audit](../audits/MOSS_IMAGE_REFERENCE_BUFFER_2026_10.md). Native Full visual updates are now implemented with `train_image_encoder`/`image_encoder_lr`, explicit live references and a complete `qwen-full-v2` artifact; see [Full vision audit](../audits/MOSS_IMAGE_VISION_FULL_2026_10.md). Online/rebased datasets and visual adapters remain refused; see [reference training audit](../audits/MOSS_IMAGE_REFERENCE_TRAINING_2026_10.md).

MOSS also supports Qwen language Linear LoRA/LoHa/LoKr and floating DoRA, TE-only or joint DiT/caption training, independent `text_encoder_lr`, live encoding, fresh guidance-null teachers and strict continuation. Vision/embeddings/norms stay frozen. Generation restores both components and exposes QTE block weights; TE step windows pre-encode distinct states before DiT residency and switch positive/negative/NAG features together, with cache invalidation. CPU verified; Native Control can also train these Qwen branches with independent LR and store both in one atomic artifact; generation applies the text branch globally unless an explicit LoRA entry overrides it. Pretrained text branches can also remain frozen for Control-only updates, retain their own disk-cache identity and export/resume without the initialization artifact. Ordinary FP32 ReLoRA also owns Qwen TE-only or joint targets with accumulated gradients and mixed precision off; owned ConvRot targets accept explicit materialization, with saved decoded-execution scope and reversible original-packed-source generation; cumulative generation and exact companion-based continuation are CPU verified. Ungated residual U-Net body ReLoRA supports unchanged equipped topology, optional caption/Qwen ownership, strict source-bound continuation and original-source generation; gated/hybrid bodies also train full structural payloads outside Linear merge/reset with preserved optimizer state. Structural generation requires strength one and no step range; caption/Qwen-only may inherit bodies frozen without that payload restriction. See [structural ReLoRA audit](../audits/MOSS_IMAGE_STRUCTURAL_RELORA_2026_10.md). See [residual body audit](../audits/MOSS_IMAGE_RESIDUAL_BODY_RELORA_2026_10.md). MOSS native Full/LoRA/FP32 ReLoRA/Control partition training can learn full noisy-canvas global summaries with FP32 masters restored in tiled and dense generation. LoRA uses source-bound full summary payloads and output differences with strength/window/multiple-owner cleanup; FP32 ReLoRA preserves summary weights/optimizer state through Linear merge/reset and exact continuation; Control also owns FP32 source-bound summaries, stored beside native Control/Qwen weights and applied with strength/window/GLOBAL/spatial gate; its base DiT stays frozen. See [Control summary audit](../audits/MOSS_IMAGE_PARTITION_GLOBAL_CONTROL_2026_10.md). See [Full global-summary audit](../audits/MOSS_IMAGE_PARTITION_GLOBAL_FULL_2026_10.md) and [ReLoRA summary audit](../audits/MOSS_IMAGE_PARTITION_GLOBAL_RELORA_2026_10.md). MOSS full-KV query chunks cover caption-bridge and joint attention while preserving complete current-stream K/V after RoPE; CPU dense-gradient/continuation checks and deferred GPU effects are recorded in the [query-chunk audit](../audits/MOSS_IMAGE_QUERY_CHUNKS_2026_10.md). MOSS sigma-dependent CFG-null uses the shared stochastic guidance draw with frozen/live Qwen labels after sigma selection, including MNT=1; runtime and ReLoRA companion recipes bind the schedule. See [sigma-null audit](../audits/MOSS_IMAGE_SIGMA_NULL_2026_10.md). Native MOSS also supports complete-coverage packed-grid partition training with centered full-canvas RoPE, ordinary autograd-compatible tile replay and globally stitched objectives. Native-grid residual/gated/hybrid U-Net partitions and global summaries are supported across all four methods with aligned fine/coarse positions and physically scaled REPA. Parent/codec/refiner/Block Swap combinations remain refused; GPU memory/speed/quality is unaccepted. See [partition audit](../audits/MOSS_IMAGE_PARTITION_TRAINING_2026_10.md) and [U-Net partition audit](../audits/MOSS_IMAGE_UNET_PARTITION_2026_10.md). Full additionally trains Qwen language weights including embeddings/norms, with frozen vision, independent LR and bundled/sharded TE export; original Qwen weights are not needed on reload. Explicit materialization is required for owned ConvRot targets. Frozen Full warmstarts preserve the saved TE and isolate caches. See [Full TE audit](../audits/MOSS_IMAGE_FULL_TEXT_2026_10.md). Full Qwen EMA includes every optimizer-owned language parameter; CPU averaging/export/continuation and equipped U-Net layouts are verified, with update cadence restored across resume. See [Full TE EMA audit](../audits/MOSS_IMAGE_FULL_TEXT_EMA_2026_10.md). Combined GPU/quality acceptance remains pending. See [text ReLoRA audit](../audits/MOSS_IMAGE_RELORA_TEXT_2026_10.md). See [text LoRA audit](../audits/MOSS_IMAGE_TEXT_LORA_2026_10.md).

> **Training-image alpha contract (2026-09-22):** Qwen-Image 2.1 alone receives
> source RGBA pixels at VAE encode: PNG/WebP/palette transparency survives crop
> and resize, while RGB sources acquire an opaque alpha channel. Its latent-cache
> VAE namespace carries `source-rgba-v1`, so earlier white-composited latents
> cannot be reused. The other image training paths retain white-composited RGB:
> SD1.5/SDXL/Chimera, Z-Image, Flux2/Ideogram4/Lens, Anima/Krea2, MiniT2I,
> and SenseNova have RGB pixel encoders or RGB pixel-space targets in their
> current model contracts; a four-channel *latent* does not imply RGBA pixels.
> Video still-image targets (LTX-2.3/MiniMax-H3) are RGB as well. REPA's
> SigLIP2 teacher remains RGB, independently of Qwen's RGBA VAE target.

> **Qwen-Image 2.1 training measurement (2026-09-21, RTX 6000 Ada):** real
> 256x256, batch-1 runs used the local artifacts and dataset 38. Rank-4 LoRA on
> the frozen INT8 ConvRot base completed losses 0.330088, 0.293226, then resumed
> from step 2 and completed step 3 at 0.316250; each adapter was 16,826,096
> bytes. Original full-DiT BF16 training used gradient checkpointing, 24/32
> swapped blocks, ring size 2, and host-resident stochastic-rounding
> `adamw8bit_ringbuffer`. Step 1 loss was 0.330214 and resumed step 2 loss was
> 0.373368. The 7,115,124,736-parameter DiT saved as four shards containing
> 14,230,249,472 tensor bytes; optimizer state was 14,453,079,941 bytes. The
> production loader reloaded the step-1 index with the frozen TE/VAE supplied by
> its terminal companion. A sampled whole-device peak was about 30.2 GiB but
> included the already loaded generation backend, so it is not a trainer-only
> VRAM figure. Keeping one complete model+optimizer bundle needs roughly 26.7
> GiB free plus filesystem headroom; the resumed run deliberately exercised the
> low-space path and exposed Windows temporary-file locking and chained-
> companion bugs, now covered by regression tests.
>
> A production-shape rank-128 LoRA follow-up used the INT8 ConvRot base,
> gradient checkpointing, batch 1 and mixed 1024/1280/1536 buckets. Direct CUDA
> events on eight native calls measured median forward+backward 10.708 s,
> backward 8.100 s (75.5%). The exact packed FlashAttention path measured
> 3.293 s and 2.273 s (69.2%) on its next eight calls. The sample-resolution
> order was not identical, so the median ratio is not a controlled speedup;
> like-sized observed calls improved about 13% at the light end and 28% at the
> heavy end. `GET /training/runs/{run_id}/step-profile` returns the per-resume
> samples and derived forward/backward medians from these direct timers.
>
> The ConvRot LoRA base now uses INT8 only for the frozen base forward. Its
> `grad_input` backward is a BF16 GEMM against a one-time 13.252 GiB
> non-persistent weight cache; LoRA and FlashAttention backward remain floating
> point. On the same GPU at 1024, rank 128, batch 1, the matched dequant run's
> 3.460 s forward+backward median became 2.367 s with all blocks checkpointed,
> or 2.087 s with the automatic 16/32 policy. At 1536 the automatic 24/32
> policy measured 5.907 s versus 7.864 s and peaked at 41.53 GiB reserved.
> A 20/32 trial reached 49.86 GiB and spilled, so it is not selected. New
> checkpoints carry a ConvRot-base-forward contract and cannot be applied to
> Original or resumed into a legacy dequant-forward run.
>
> The batch-1 packed-Flash path now passes a dense target-query suffix by view,
> avoiding its advanced-index copy, `cat`, zero-fill and scatter. At 1536,
> otherwise matching the 24/32 rank-128 run above, median forward+backward was
> 5.729 s and backward 4.300 s (3.0% and 3.3% below 5.907/4.446 s), with peak
> reserved 41.32 GiB. Qwen activation dispatch uses a measured 3.5e-3 GiB/token
> cold-start floor. A first-bucket 8,892-token offload used 26.57 GiB peak
> allocated versus about 40.6-41.7 GiB without offload, but took 8.24 s versus
> about 5.5-6.0 s because saved-tensor copies are synchronous; it is a VRAM
> fallback, not a throughput optimization.

CFG schedules on image architectures always use noisy-to-clean progress: `cfg_schedule_min`
is the noisy-start value and `cfg_schedule_max` (or the ordinary CFG scale when omitted)
is the clean-end value. This applies to SD1.5/SDXL, Z-Image, non-distilled
FLUX.2, Ideogram 4, Lens, MiniT2I, Anima, non-distilled Krea 2, SenseNova U1.5,
and SenseNova SDXL Chimera, including their training-preview samplers where available.
Distilled guidance vectors and the audio/video-specific guidance protocols are not
relabelled as classifier-free guidance schedules.

> **Attention capability correction (2026-09-12):** the SenseNova row's older
> `supports_gqa=False` statement is superseded by the installed SageAttention
> API and the conduit registry. Sage accepts its 32-query/8-KV grouping for
> inference; the training-mode guard still resolves Sage to native because the
> registered Sage path has no backward contract.

> **SenseNova latent-refiner addendum (2026-09-16):** a latent-space checkpoint
> may declare a versioned local residual refiner after `fm_head`. It consumes
> the head prediction, normalized noisy latent and timestep at the VAE latent
> grid. Full fine-tuning supports `joint`, `refiner_only` and `base_only`;
> non-full-FT methods can only inherit it frozen. The exact schema and measured
> release gates are in `SENSENOVA_LATENT_REFINER_DESIGN.md`.

> **MiniMax-H3 attention update (2026-09-12):** dense remains the exact default.
> All video endpoints expose two inference-only approximate mechanisms:
> `h3_video_window` is the FlexAttention connectivity reference, while
> `h3_sol_attn` uses the pinned official forward-only Sol-Attn package. Sol-Attn
> preserves the packed conditioning prefix as exact K/V and recomputes its query
> rows densely. Kernel and tiny real-model GPU gates pass on RTX 6000 Ada through
> the portable Triton backend; full-checkpoint visual/audio quality acceptance is
> still open, so the method remains explicitly experimental.

### CFG fine-tuning audit boundaries

- **Matched shared-model null training:** SD1.5, SDXL, Z-Image, Anima, and the
  non-distilled FLUX.2 / Krea2 routes use compatible empty-text representations
  in training and CFG inference. SDXL retains size/crop `time_ids`; reference,
  ControlNet, or frame inputs likewise remain conditions rather than being
  marginalized out.
- **Dedicated null representation:** MiniT2I's correct CFG control is
  `cfg_uncond_drop_rate` (`minit2i_label_drop_rate` is the deprecated spelling),
  which reproduces inference's zero text mask.
  `MMJiT.forward` then replaces every text row with the same learned mask token,
  so this is exact rather than approximate. Dataset-level empty-caption dropout
  is not equivalent: FLAN-T5 retains an active EOS row. The current dedicated
  label-drop default is 0.1. Lens shares the same control: an explicit
  `cfg_uncond_drop_rate` rewrites the selected rows to zero encoder features and
  an all-false encoder mask, which is what `lens_pipeline_ops.encode_prompt`
  builds when every negative is blank. Its default is 0.0, so omitting the key
  changes nothing.
- **Mismatched null representation:** SenseNova's training empty-caption prefix
  differs from its inference uncond prefix **and** the prefix-length-dependent
  image-token t indexes differ. The inference null has no system block. It does
  not support an exact implicit-classifier claim after fine-tuning, and its
  served `cfg_norm="global"` also makes the final field nonlinear. Lens's
  dataset-level caption dropout is likewise not this null: it encodes an empty
  chat-template condition, which keeps text keys in image attention.
- **Distilled / no twin CFG:** MiniMax-H3 and ACE-Step 1.5 use single-forward
  guidance-distilled inference. H3 additionally rejects empty prompts. Distilled
  FLUX.2 and Krea2 also must not be analysed as their base two-branch routes.
- **Special cases:** LTX-2.3 aligns the empty-text branch but current training
  supervises video only, not the joint audio null field. Ideogram 4 trains its
  separate unconditional transformer on every sample. MiniMax Music 3 has AR
  logit CFG and flow CFG at inference but no training entry in this repo.
- Full derivations and per-architecture implementation evidence are in
  `docs/guides/CFG_UNCONDITIONAL_TRAINING.md`.

## Adapter families per architecture (LoRA / LoHa / LoKr / DoRA)

Which `(algorithm, weight_decompose)` pairs an architecture accepts is a
per-architecture fact with **two independent axes**: *generation* (a checkpoint
of that family loads and applies) and *training* (a run may construct, save and
resume one). The tables that decide both are
`ENABLED_ADAPTER_PAIRS` and `TRAINABLE_ADAPTER_PAIRS` in
`backend/core/adapters/capability.py` — the only place a family is enabled;
`declare_adapter_capability` and `GET /schema/arch-capabilities`
(`adapter_families`) read them, so the code below is the source, not a mirror.
Reasoning, the shipped boundary and the engine's design live in
`docs/guides/LYCORIS_ADAPTER_DESIGN.md`.

| arch | generation | training | notes |
|---|---|---|---|
| sd15, sdxl | LoRA | LoRA | Outside the engine: they load through diffusers/PEFT and never reach `AdapterSession`, so the LyCORIS rows cannot be flipped from the table. DoRA is refused because `lora_state_dict` drops every `dora_scale` key (measured on diffusers 0.38.0), which would apply the file as an ordinary LoRA at the wrong numbers. |
| zimage, lens, minit2i | LoRA, LoHa, LoKr, **dense DoRA** | same | The architectures with `("lora", True)` open on both axes. DoHa/DoKr remain refused on these architectures; each decomposed pair needs its own per-architecture round trip. |
| anima, ideogram4, krea2, flux2, ltx2, acestep | LoRA, LoHa, LoKr | same | DoRA deferred on all six, because a weight-decomposed adapter needs the base weight's direction and norm and these bases may be weight-only quantized (`krea2` can load INT8/FP8; either `ideogram4` transformer can be FP8). ACE-Step carries LoHa/LoKr for its **sd-scripts codec only** — its diffusers/PEFT branch bakes `(lora_A\|lora_B)` into its key regexes, so a LyCORIS file resolves to zero targets there. |
| moss_image | LoRA, LoHa, LoKr, dense DoRA/DoHa/DoKr | same | Additive floating and ConvRot training/generation; additive FP32 LoRA/LoHa/LoKr can explicitly materialize owned ConvRot targets for fresh or inherited runs (ordinary v1, LoHa/LoKr additive v2 with zero merge history); Decomposed branches require floating targets or explicit owned FP32 v3 materialization from ConvRot (zero merge history, temporary generation directions and original-module restoration); LoRA checks selected DiT/caption targets for floating storage before load, allowing frozen ConvRot complements, packed Qwen ownership refuses at TE installation, and Control uses its floating conditioning-target gate; LoKr factor/decompose_both, shared continuation and structural payloads; immutable/mutable transfers carry bare factors. Generation preserves saved factors for extended families and declared ConvRot/FP8/visual/materialized execution paths; official packed SFT synthetic two-update LoHa/LoKr reloads reproduce predictions exactly. DoHa/DoKr independent algebra, real training/resume, BF16 structures, Control, CPU transfers, catalog and mixed stacks are recorded in [acceptance](../audits/MOSS_IMAGE_DECOMPOSED_LYCORIS_2026_10.md). This is not dataset convergence or quality acceptance. |
| minimax_h3, sensenova | LoRA, LoHa, LoKr | **LoRA only** | Both **load and generate** a LoHa/LoKr but do not train one; the training gate (H3's fused-QKV row split; SenseNova's two MoT halves and phase eviction) is separate work. Both are also the **quantized-base** case: every LoRA target is a quantized Linear (H3's DiT block stack is `Fp8Linear`, SenseNova's 294 targets per MoT half are `Int8Linear`), so enabling LoHa/LoKr here *is* enabling additive branches over a quantized base — claimed to build and forward correctly over the real quantized layer, with no quality or speed claim. It is also why DoRA is refused for them: a decomposed adapter needs the base weight's direction and norm. |

- **Block-swap interaction** is a third per-architecture fact, in
  `BLOCK_SWAP_ADAPTER_ORDER` (same file): architectures that install adapters
  *before* their offloader splits blocks (`zimage`, `flux2`, `minimax_h3`)
  carry a LyCORIS branch as a device-resident advisory
  (`lora_blockswap_not_offloaded`); those that install *after*
  (`minit2i`, `ltx2`, `anima`, `lens`, `ideogram4`) **refuse** it when block
  swap is actually live (`lora_blockswap_unsupported`), because a branch whose factors are bare
  parameters is not moved by an offloader that looks for `Linear` modules;
  `krea2`, `acestep`, `sensenova` and `moss_image` use `PACKED_WITH_BLOCK`: their common
  hook conductor is installed after adapters and recursively packs bare branch
  factors with the owning block, so the branch is offloaded too.
- **Training bare-factor transfers** use a separate verified runtime set,
  `BARE_PARAMETER_TRAINING_SWAP_ARCHS`; currently MOSS supports them with its
  mutable conductor, checkpointing, fused-backward optimizer and GAS1. Generation
  install order alone does not open this training combination.
- **Execution backend**: `backend/core/adapters/execution/` is a registry in
  the shape of `core/attention/registry.py`, but `reference` is the only
  registered backend and **nothing is auto-selected** — an unrecognised name is
  refused rather than absorbed. Selection is per-process via
  `SUSHI_ADAPTER_BACKEND`; there is deliberately no API parameter, and no
  fused backend ships.

## VRAM management: keep_models_hot (opt-in, all image archs except sensenova; ltx2 is video)

Post-load CPU offload and generation-time sequential component staging (text
encoder(s) -> GPU -> encode -> CPU, denoiser -> GPU -> denoise -> CPU, VAE ->
GPU -> decode -> CPU, one component on GPU at a time to bound peak VRAM) is
already implemented for every architecture: the SDXL reference path in
`backend/core/vram_optimization.py`, the 8 DiT archs (including sensenova) via
per-arch `_move` helpers in `pipeline_backends/*.py`, and LTX-2.3 via
diffusers accelerate's `model_cpu_offload_seq` hooks.

`keep_models_hot` (`GenerationParams`, default `false`) is an additional,
opt-in layer on top of that staging: when a queue runs consecutive
generations on the same model, it skips the ->CPU offload at the end of a
generation and the ->GPU stage at the start of the next one for components
it is safe to leave GPU-resident, cutting re-staging calls between queued
generations. Shared state/logic lives in `backend/core/keep_hot.py` and is
reused verbatim by SD1.5/SDXL (`pipeline.py`) and all 7 DiT image archs
(`pipeline_backends/{flux2,zimage,anima,lens,krea2,ideogram4,minit2i}.py`).

- **Eligibility per component**: text encoder(s) and VAE are eligible
  whenever they are not doing CPU inference; the denoiser (U-Net/transformer)
  is only eligible when there is NO LoRA applied and the arch is NOT
  block-swapped for this generation.
- **model_key** = `(checkpoint, sorted LoRA path+weight set,
  unet_quantization, text_encoder_quantization, cpu_text_encoding,
  weight_dtype)`. Any change invalidates the resident set and forces a full
  offload before staging the new request.
- **VRAM guard**: a component is kept resident only if `free_vram -
  1.5GB headroom >= component_bytes`; otherwise it falls back to a normal
  offload for that component and appends a `warnings[]` entry
  (`keep_hot_vram_guard` / `keep_hot_no_cuda`).
- **Exception path**: any exception during generation always forces a full
  offload and clears residency for every component, regardless of what was
  requested.
- **Per-arch exceptions**: `lens` never keeps its text encoder hot (it frees
  the TE to `None` every generation to reclaim ~9.7GB of untracked mxfp4
  buffers). `minit2i` gates both TE and transformer on no-LoRA (its LoRA
  wraps both) and has no VAE component (pixel-space). `ideogram4` keeps its
  conditional + unconditional transformer pair together as one residency
  unit.
- **ltx2 is excluded**: `keep_models_hot` is not plumbed to the video
  generation request path; LTX-2.3 uses diffusers accelerate's
  `enable_model_cpu_offload` hooks, and its longer denoise loop makes
  per-generation re-staging overhead comparatively small.
- **minimax_h3 and acestep are excluded too**, for the same reason plus, on
  MiniMax-H3, a structural one: its components are 21 GB (DiT) + 51.5 GB (text
  encoder) + 5.2 GB + 0.6 GB against a 48 GB card, so there is no configuration
  in which two of them are wanted resident at once. `core/keep_hot.py` is not
  imported by `pipeline_backends/{ltx2,acestep,minimax_h3}.py`.
- **sensenova is excluded too**: `core/keep_hot.py` is not imported by
  `pipeline_backends/sensenova.py`. Its transformer is the ONLY component
  (pixel-space, no VAE, no separate text encoder), so keep-hot's per-component
  residency has nothing to partition across. This is orthogonal to
  `sensenova_mot_phase_eviction` (see the sensenova row above): that feature
  moves weight HALVES within one already-resident transformer during a single
  generation, an axis keep-hot's cross-generation per-component residency
  does not have.
- **Frontend**: the generation queue (`GenerationQueueContext`) sets
  `keep_models_hot = true` on every queued item except the last one in a
  back-to-back run on txt2img/img2img/inpaint; the last item sends `false`
  so VRAM is released at queue end. The frontend does not compare models
  itself — the backend's `model_key` invalidation handles a mid-queue model
  change safely.
- **Robustness**: FLUX.2 and Z-Image's post-generation component offload
  (text_encoder/transformer/VAE -> CPU) is now wrapped in a `finally` block
  (previously happy-path only, so an exception during denoise/decode could
  strand the transformer on GPU); this brings them in line with the other
  archs, which already offloaded in a `finally`-guarded cleanup.

## VAE decoder facts per family

Properties that decide which decode-side features apply to an architecture.
Measurements, the non-locality decomposition and the two tiling options are in
`docs/guides/VAE_DECODE_BEHAVIOR.md`; only the structural facts are here.

| VAE class | Used by | latent ndim | `nn.GroupNorm` in decoder | mid-block attention | decoder-only fine-tune (`vae_decoder`) |
|---|---|---|---|---|---|
| `AutoencoderKL` (4ch) | sd15, sdxl, zimage-when-`in_ch==4` | 4-D | **30** | 1 | supported (the exercised path) |
| `AutoencoderKL` (16ch, FLUX.1) | zimage | 4-D | **30** | 1 | supported (untested) |
| `AutoencoderKLFlux2` | flux2, lens, ideogram4 (32ch) | 4-D | **30** | 1 | supported (untested); 2×2 patchify + latent BatchNorm live *outside* `decode` |
| `AutoencoderKLQwenImage` (16ch) | anima, krea2 | **5-D** `(B,C,T,H,W)` | **0** (RMSNorm over channels) | 1 | **not offered** for `vae_source: "model"` (5-D `_encode` vs a 4-D pixel batch) |
| `AutoencoderKLLTXVideo` | ltx2 | **5-D** | n/a (video VAE, not measured) | n/a | **not offered** |
| `AutoencoderKLMiniMaxH3` (24ch) | minimax_h3 (video) | **5-D** | present (`MiniMaxH3VideoGroupNorm` in the conv encoder; the decoder is a 36-layer ViT with RMSNorm) | ViT decoder is all attention | **not offered** (5-D, and its tiling policy is pinned — see the row-level notes) |
| `AutoencoderKLMiniMaxH3Audio` (32ch) | minimax_h3 (audio) | 3-D waveform latent | n/a (DAC/BigVGAN-derived 1-D stack) | n/a | **not offered** |
| none | minit2i (default variants), sensenova | pixel-space | n/a | n/a | **not offered** (no VAE) |

Consequences:

- `vae_tile_global_norm` is a **bit-exact no-op** on the Qwen-family
  autoencoder (zero GroupNorms) and is gated off there rather than costing 2×
  decode time for an identical image.
- The decoder receptive-field term is extinguished by **14–16 latent cells
  (112–128 px)** of real, discarded context (`vae_tile_mode: "context"` margin
  default 16). For FLUX.2's packed grid the equivalent is inferred, not
  measured; the module carries a runtime scale-mismatch guard.
- Wrapper objects (`SDXLVAEWrapper` / `FluxVAEWrapper` / `PidVaeWrapper`) have
  no `.decoder` of their own; both decode features install on the inner
  autoencoder. `_apply_vae_tiling` walks `vae` **and** `real_vae` for this
  reason (`backend/core/pipeline.py:1506`).

## Style transfer: training-free reference-image KV-injection (opt-in, off by default)

Reference-image style transfer (StyleAligned / Visual-Style-Prompting family):
a style reference image is VAE-encoded and forward-noised to each active
denoise step's sigma, run through the transformer once to CAPTURE the
post-norm/post-RoPE image-token Key/Value (and Query, where wired) per
attention block, then the target's forward INJECTS the
(frequency-scaled + AdaIN-aligned) reference K/V onto its own image-token K/V
before attention. No weights change, no LoRA, no training. Which CFG branches
are armed is `StyleTransferConfig.inject_all_cfg_branches`: cond only for 7 of
the 8 archs (the shift then sits inside the cond-uncond delta and is multiplied
by `cfg_scale`), every branch for SenseNova (see its row note). Default OFF (no
reference image selected) is byte-identical to a generation without style
transfer.

- **Arch-agnostic core**: `backend/core/inference/reference_style.py` —
  `StyleTransferConfig`, `inject_kv`, `cross_batch_adain_qk`, `make_ref_value`,
  `frequency_scale_vector`, `StyleContext`. Adapts the MIT-licensed community
  `ComfyUI-Krea2-StyleTransfer` reference node's math; per-arch
  wiring lives outside this module (where to hook, how to slice the
  image-token region, how to build the reference forward's position ids).
- **Krea2**: `backend/core/models/krea2/vendor/transformer.py` (attention
  hook) + `backend/core/pipeline_backends/krea2.py` (`krea2_pipeline_ops.py`
  capture/inject orchestration). RoPE present (`axes_dims_rope`), so
  `frequency_scale_vector`'s frequency-content suppression applies.
- **SD1.5 / SDXL**: `backend/core/inference/attention_processors.py`
  (`UnifiedAttnProcessor`, both backends' attention layers) +
  `backend/core/inference/custom_sampling.py` +  `backend/core/pipeline.py`.
  The U-Net has no RoPE, so the frequency-scale vector degenerates to a
  ones-vector and StyleAligned's original self-attention-layer selection is
  used instead of a RoPE axis split.
- **FLUX.2**: `backend/core/inference/style_flux2.py` +
  `backend/core/pipeline_backends/flux2.py`. Injects in both the dual-stream
  blocks (`transformer.transformer_blocks`) and the single-stream blocks
  (`transformer.single_transformer_blocks`). Style transfer is mutually
  exclusive with FLUX.2 Image-Edit `ref_images` conditioning and with
  NAG/NegPip (style wins when both are requested).
- **MOSS-Image**: `backend/core/models/moss_image/style_transfer.py` and
  `style_generation.py`; all four image operations use active-codec RGB
  references, per-image/style-domain seeds and actual native sampler-stage
  sigma. Captures image-only Q/K/V after global rotate-half RoPE, including
  fine/coarse U-Net visit identities. Positive CFG/SLG receive injection;
  NAG-negative rows mask appended columns. Target Control is omitted from
  reference capture. Active positive calls bypass inference reuse caches;
  unguided negative caches remain available and style-window changes
  invalidate banks. Ordered stack/common_concept, Reference Guides, native
  Control, U-Net and swapped codecs have CPU acceptance; official-weight
  GPU quality/VRAM remain unaccepted. Signed spatial RoPE offset, attention-mass
  late release and ordered per-reference independent guidance with unstyled
  SNR/CFG0/1/SLG have CPU acceptance; advanced fields and loop flags survive
  duplicate reference paths. See `docs/audits/MOSS_IMAGE_ADVANCED_STYLE_2026_10.md` and
  `docs/audits/MOSS_IMAGE_STYLE_TRANSFER_2026_10.md`.
- **All 3 generation modes** (txt2img/img2img/inpaint) are wired for every
  arch above.
- **Frontend**: a "+ Style Transfer" sub-mode of the shared
  `ControlNetSelector` component (`frontend/src/components/common/ControlNetSelector.tsx`),
  sibling to the existing "+ Reference Guide" sub-mode; entries carry
  `is_style_transfer: true` inside the same `controlnets[]` array (keeps the
  reference-image upload path) and expose Style Strength (`ref_k_strength`),
  AdaIN strength (`style_adain_strength`/`adain_strength`), block range, and
  a 0-1000 step range (same convention as LoRA step gating).
- **Advanced controls vary by architecture.** The shared selector exposes
  multi-reference combine mode and Style Guidance (disabled for Ming).
  MOSS also exposes signed spatial offset and late-release start. Existing
  frequency/Value recipes remain API/preset fields and survive loop editing;
  per-architecture support and measured scope are recorded above.

## Training diagnostics coverage: `debug_latents` and training-time samples

Both options are accepted by the API for every training-capable arch; on three
of them `debug_latents` still produces an empty directory and says nothing.
Paths below are relative to `backend/core/training/`.

- **`debug_latents` writes a dump on 10 of the 13 archs**: sd15/sdxl
  (`ops/sd_sdxl_ops.py:936`), zimage (`ops/zimage_ops.py:467`), flux2
  (`ops/flux2_ops.py:665`), minit2i (`ops/minit2i_ops.py:361`), sensenova
  (`ops/sensenova_ops.py:391`), anima (`ops/anima_ops.py:500`, `418525bc`),
  ltx2 (`ops/ltx2_ops.py:735`), minimax_h3 (`ops/minimax_h3_ops.py:878`),
  acestep (`ops/acestep_ops.py:637`) — the last three from `dd3e71e3`. These
  are exactly the nine `train_step` bodies containing an
  `if debug_save_path is not None:` branch.
  - **The declaring set and the writing set are now identical**, which is the
    invariant to preserve: anima/ltx2/minimax_h3/acestep previously declared
    `debug_save_path`/`debug_captions`/`debug_reference_image_paths` and read
    none of them, so the call site looked correctly wired while nothing was
    written. Adding the parameters without the body reintroduces exactly that.
- **No parameter at all**: lens (`ops/lens_ops.py:215`), ideogram4
  (`ops/ideogram4_ops.py:229`), krea2 (`ops/krea2_ops.py:201`), and the
  ControlNet path (`base_trainer.py:6005`, `train_step_controlnet`) — adding a
  dump there means changing the signature first.
- **The video archs dump the clip's LEADING window only, not sampled frames.**
  A video VAE is causal in time and compresses it 4-8x with the first latent
  frame special-cased, so **no single latent frame decodes on its own** —
  representative-frame extraction is not available and the dump has to be a
  contiguous window. The window is sized from the arch's own `TemporalSpec`
  (`leading_window_frames` in `latent_debug_dump.py` walks
  `latent_chunk_pattern` until it covers `min_decodable_frames`): **7 latent
  frames for minimax_h3** (`min_decodable_frames=22` over pattern
  `(1,4,4,4,4)`, `models/components/wiring.py:455,492`) and **1 for ltx2**
  (`min_decodable_frames=1`, no pattern declared, `wiring.py:426`). Cost is
  therefore independent of clip length. **What this gives up**: a failure that
  only appears late in the clip does not show up in the dump at all.
  - The window is tiled to `[1, C, H, n*W]` (`video_filmstrip`), the shape
    `visualize_debug_latent` already false-colours, so the endpoint needed
    only additive changes and `openapi.yaml` was untouched.
- **The x0 reconstruction sign is per-arch, and minimax_h3's is inverted.**
  ltx2, acestep and anima target `v = noise - x0`, giving `x0 = x_t - σ·v`;
  minimax_h3 targets `v = x0 - eps` (`ops/minimax_h3_ops.py:784`), giving
  **`x0 = x_t + σ·v`** — the same inverted convention its facts-table row
  already records for generation. Getting this wrong is silent: the loss still
  falls normally and only the dumped `predicted_latent` image lies. Each sign
  is pinned by a test whose stub returns the analytically exact velocity
  (`backend/tests/video_audio_debug_latents_test.py`,
  `backend/tests/anima_debug_latents_test.py`).
- **minimax_h3 writes video and audio into ONE file** rather than one per
  modality: at `u ∈ {0,1}` the video and audio shifts collapse to the same σ,
  so two σ-named files would silently overwrite each other. Audio rides under
  `audio_*` keys and is **not vocoder-decoded** — it is false-coloured as a
  latent channel-vs-time map (`audio_strip`), the same treatment acestep's
  audio-only dump gets.
- **Per-channel mean/std of every stream is saved** (`channel_stats`, surfaced
  by the endpoint): a prediction collapsing toward the channel mean is visible
  there before any image is looked at.
- **Training-time sampling is implemented for every arch except ideogram4**,
  whose `sample()` prints a warning and returns `None`
  (`arch/ideogram4.py:69`); both `base_trainer.py` sample sites skip on `None`
  (`:9113`, `:11796`). Its dual-transformer + fp8 + resolution-aware
  dual-branch conditioning is not ported to the trainer.
- **Not verified for the video/audio dumps** (`dd3e71e3` shipped with
  shape-level tests only): the false-coloured previews have never been eyeballed
  against a real clip; acestep's `dit.decoder(...)` output is assumed to match
  the `[B, T, 64]` latent layout its input is checked against
  (`ops/acestep_ops.py:521`), inferred from how the loss consumes it rather
  than confirmed on a real forward; and dump size at production geometry is
  unmeasured.

## Row-level notes

- **sd15** — Simplest U-Net path. Detection falls through to sd15 when nothing else
  matches; safetensors <6GB → sd15, >6GB → sdxl. v-prediction detected from
  ModelSpec metadata, a `v_pred` state-dict tensor, or legacy `prediction_type`.
  - **Generation LoRA (shared with sdxl; `LoRAManager.load_loras`,
    `backend/core/extensions/lora_manager.py`)**: these are the only two
    architectures whose LoRAs go through diffusers/PEFT rather than a
    component loader. Both honour `step_range` (via `is_active_at_step` and
    the step callback armed in `load_loras_for_generation`) and
    `unet_layer_weights`; both PARSE and log `apply_to_unet` /
    `apply_to_text_encoder` and never consult them. Since `2d7dc86a` a LoRA
    that cannot be applied refuses (`lora_not_found` / `lora_load_failed` /
    `lora_incompatible`) instead of returning a picture generated without it —
    diffusers' loaders return `None` and no-op silently when the checkpoint
    names no module of a component, so the applied count comes from a
    read-back of the per-adapter PEFT branch containers installed in the
    model, with `peft_config` membership as a second witness. The refusal runs
    before `set_adapters`, whose own error on an empty adapter set would mask
    it.
  - **SD1.5 and SDXL stack ADDITIVELY, by PEFT, not by
    `CompositeAdapterLayer`.** Each selected file becomes its own PEFT adapter
    (`lora_0`, `lora_1`, …) with its own `scaling`, and `peft.tuners.lora.Linear`
    adds every ACTIVE adapter's delta at forward time. These two are therefore
    deliberately NOT on the composite: putting them there would replace the
    production diffusers path with a reimplementation, which is a far larger
    risk than the defect it would remove.
  - **The defect that was there (fixed here):** `load_loras` called
    `pipeline.set_adapters(adapter_name, …)` once per file inside its loop, and
    `set_adapters` REPLACES the active set rather than adding to it. With two
    LoRAs selected, both were installed, both counted, both reported — and only
    the LAST was active. Measured on toy models through the real `load_loras`:
    the forward was `base + delta_last`, exactly. `LoRAManager.activate_adapters`
    now makes the whole accumulated set active once, after the loop.
    - Two consequences that were coupled to it: `unet_layer_weights` was folded
      into `scaling` per file at load, and the step callback's own
      `set_adapters` recomputes `scaling` from the adapter weight, so a LoRA
      carrying BOTH block weights and a `step_range` lost its block weights at
      step 0 (0.35 → 1.4 measured). Both activations now go through
      `activate_adapters`, which re-folds the block weights afterwards.
    - And the reason it was never noticed: the step callback is armed only when
      some selected LoRA has a non-default `step_range`
      (`load_loras_for_generation`), and it always set the FULL active list — so
      stacking silently worked in that one configuration and silently did not in
      the default one.
  - **Order independence here is to one fp32 ULP, not bit-exact.** PEFT
    accumulates into the base (`result = result + delta` per adapter), so
    swapping two adapters reassociates a three-operand sum;
    `CompositeAdapterLayer` sums the deltas first and adds the base once, which
    commutes exactly for two branches. Measured on the toy UNet: 0 of 40 targets
    bit-identical between the two orders, worst relative deviation 1.27e-07
    against an fp32 eps of 1.19e-07.
  - `unload_lora_weights()` removes every adapter and restores the base
    modules; verified over a two-LoRA stack on both architectures.
- **sdxl** — Dual text encoders concatenated to 2048-dim; TE2 uses penultimate
  hidden state + pooled output; `time_ids` = [orig_h, orig_w, crop_top, crop_left,
  target_h, target_w].
- **zimage** — Flow matching, velocity target, no Min-SNR weighting. Single-file
  loader normalizes both genuine Comfy (fused qkv, single-res embedders) and
  sushiUI full-FT (official split-qkv, multi-res `all_x_embedder`) layouts; in_ch
  auto-detected from `x_embedder` shape selects FLUX (16ch) vs SDXL (4ch) VAE.
  - **Weight-only INT8**: Z-Image is in `RUNTIME_INT8_ARCHS`, so
    `unet_quantization: "int8"` converts the loaded transformer in place
    (`ZImageMixin._zimage_runtime_int8`, called in all three generate paths
    before the block-swap branch / staging). It runs **after** the LoRA gate
    (`_load_lora_zimage`/`_unload_lora_zimage`) only in txt2img and img2img;
    `_generate_inpaint_zimage` has no LoRA gate at all, so a prior
    txt2img/img2img generation that loaded LoRAs can leave
    `_zimage_lora_wrapped_modules` populated for a following int8 inpaint
    request that carries no LoRAs of its own, which the hook then refuses with
    advice ("remove the LoRAs") that request cannot act on — degradation, not
    corruption, and a symptom of the larger pre-existing gap that inpaint also
    *runs* with the previous generation's LoRAs since it has no gate to unload
    them. The FP8 values are unaffected and still go through
    `move_zimage_transformer_to_gpu`, which is why zimage has **no**
    `unet_quantization` entry in `ARCH_UNSUPPORTED` (unlike
    krea2/ideogram4/ltx2/acestep, which need `ARCH_SUPPORTED_VALUES: ["int8"]`) —
    it honours both axes for every value.
  - **Generation-time LoRA key codec** (`1b0a192c`): `ZImageLoRAAdapter`
    writes FLATTENED `lora_transformer_<module_path_with_underscores>` stems,
    while the generation loader used to search only dotted
    `transformer.<module.path>` stems — so a SushiUI-trained Z-Image LoRA
    matched none of its 136 targets. `_zimage_lora_key_stems` now tries the
    flattened stem FIRST and keeps the dotted one for files already on disk.
    The flattened stem is also the trainer's in-memory layer identity and its
    resume key, which is why the repair is in the loader and not in
    `save_checkpoint`: renaming on save would strand training resume for every
    existing checkpoint.
  - **Z-Image alpha lives only in safetensors file metadata**
    (`lora_alpha` / `ss_network_alpha`), because `save_checkpoint` records
    rank/alpha there and writes no per-key `.alpha` tensor. Precedence is now
    per-key tensor, then file metadata, then rank; the previous rank fallback
    applied every `alpha != rank` LoRA at the wrong scale. A missing file,
    a load failure and zero matched targets now refuse
    (`lora_not_found` / `lora_load_failed` / `lora_incompatible`), and
    shape-mismatched targets are skipped with `lora_partial` instead of being
    assigned and failing inside the denoise loop.
  - **Z-Image is the FIRST architecture on `CompositeAdapterLayer`**; Krea 2,
    Anima, Lens, Ideogram 4, MiniT2I, ACE-Step, LTX-2.3, SenseNova, FLUX.2 and
    MiniMax-H3 have since adopted it (see their rows), so no component-based
    architecture emits `lora_stacking_unsupported` any more. SD1.5 and SDXL are
    additive by a DIFFERENT mechanism and are not on the composite: their LoRAs
    are PEFT adapters injected by diffusers, and PEFT sums every active one
    natively (see the SD1.5/SDXL note below). Each target Linear is covered
    once by a composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two Z-Image LoRAs over the same
    module now SUM instead of being refused, in either selection order, and
    each branch keeps its own strength folded into its own scale. A single
    LoRA is bit-identical to the pre-composite loader
    (`torch.equal`, not a tolerance): the composite adds one delta to the base
    in the same order `LoRALinearLayer.forward` did. Load and unload share one
    target enumerator (`_zimage_lora_targets`), so restore iterates what is
    actually installed rather than what a dict remembers. The wrapper class
    name ends in `Layer`, so the block offloader's `endswith("Linear")`
    selection still sees the base at `<target>.original_module` and the branch
    weights at `<target>.branches.<i>.lora_{down,up}` — measured identical in
    count and in per-block relative path set to the old wrapper's layout, with
    no module enrolled twice. `count_adapter_wrapper_roots` counts a composite
    as ONE root, so the runtime-INT8 conversion still refuses a LoRA'd
    transformer (16 roots, not 16 composites + 32 branches) instead of casting
    the adapter's own branches.
  - **Not gated on Z-Image:** the legacy FP8 path
    (`_quantize_transformer`) deep-copies the transformer and casts every
    `isinstance(m, nn.Linear)` weight, which includes each LoRA branch's
    `lora_down`/`lora_up`. Lens gates exactly this with
    `_lens_quantization_with_lora`; Z-Image has no equivalent, before or after
    composite adoption. The copy is local to `move_zimage_transformer_to_gpu`'s
    caller and is not written back into `zimage_components`, so the wrapper
    bookkeeping is not stranded — the damage is confined to that generation's
    branch precision.
  - **Stale block offloader**: `transformer._block_offloader` is attached per
    block-swap generation and NEVER cleared (`_zimage_cleanup` says so, and the
    transformer's `forward` consults the attribute whenever present). The INT8
    hook therefore passes a `precheck` that TEARS IT DOWN rather than refusing —
    refusing would be the LTX-2.3 false-advice defect, since the offloader is
    stale by construction at that point and a block-swap request overwrites it a
    few lines later anyway. The teardown runs only on a request that really
    converts.
  - **Loader**: `_swap_zimage_quantized_linears` (int8 and e4m3 detected
    independently, both swaps run — an int8 artifact is MIXED) runs on the
    meta-device module before the `strict=True, assign=True` load, verified by
    `verify_quantized_swap`. Because the load is `assign=True`, a pure float8
    cast (float8 weights, no `.weight_scale`) is passed through
    `cast_float8_tensors` first — assignment would otherwise install float8
    parameters. A quantized file in the ComfyUI fused-qkv layout is REFUSED: the
    comfy→official rewrite row-splits `attention.qkv` and would split a per-row
    `.weight_scale` by the same rule.
  - **Export prefix is a requirement, not a convention**: `EXPORT_LAYOUTS["zimage"]`
    uses the empty live prefix because `detect_model_type` recognises a Z-Image
    safetensors by four `startswith` probes (`cap_embedder`, `t_embedder`,
    `context_refiner`, `x_embedder`/`all_x_embedder`), and a
    `model.diffusion_model.` prefix is claimed EARLIER by the SD/SDXL branch.
  - **Offline route is scoped to official-layout sources.** `_zimage_config`
    refuses a fused-qkv source and points at `POST /models/export-quantized`: the
    qkv split is `(n_heads*head_dim, n_kv_heads*head_dim, n_kv_heads*head_dim)`,
    which a per-key `source_transform` cannot see, and it is equal thirds only
    while `n_kv_heads == n_heads`. The runtime export is unaffected — it reads the
    live module, which the loader has already converted to official layout.
  - **CENSUS IS CONFIG-DERIVED, NOT MEASURED.** There is no Z-Image checkpoint on
    this machine, so unlike every other arch here the numbers were produced by
    building `ZImageTransformer2DModel` on the meta device from the published
    `transformer/config.json`, not by reading a safetensors header: **276
    `nn.Linear` / 6.1539 G 2-D parameters / 521 state-dict keys**; every shape
    8-aligned (nothing lost to the GEMM-alignment filter); **37 below the runtime
    min-work gate holding 0.1278 G — 13.4% of layers for 2.08% of parameters**, of
    which 32 are the 256×15360 AdaLN modulation Linears that are the exact shape
    class Anima's roll-up measured as a net loss. Hence
    `skip_below_work_gate: True`. No timing run on Z-Image exists, and no artifact
    of this arch has been produced from a real checkpoint.
- **flux2** — Repo implementation uses a Qwen3 causal LM text encoder (not the
  upstream FLUX text stack); concatenates Qwen3 hidden states from layers 9/18/27.
  Distilled checkpoints inject a guidance vector instead of running CFG. VAE always
  pulled from the Apache-2.0 4B store regardless of transformer variant.
  - **Weight-only INT8**: FLUX.2 is in `RUNTIME_INT8_ARCHS`, so
    `unet_quantization: "int8"` converts the loaded transformer in place
    (`Flux2Mixin._flux2_runtime_int8`, before the block offloader is built and
    before staging — `move_flux2_transformer_to_gpu` is only reached in the
    NO-block-swap branch, so quantizing there would skip every block-swapped
    generation). The FP8 values still go through `move_flux2_transformer_to_gpu`
    /`_quantize_transformer`, which now short-circuits on an already-quantized
    module instead of deep-copying it. `model_loader._swap_flux2_quantized_linears`
    reads a quantized checkpoint back (int8 and e4m3 detected independently, both
    swaps run); only the diffusers key layout is accepted for one. The dtype cast
    is done BEFORE the swap, and the post-load cast skipped, because a later
    `.to(bf16)` would convert the e4m3 weight BUFFERS — not a correctness problem
    (bf16 represents all 256 e4m3 codes exactly and the dequant path still applies
    the scale; measured forward error identical) but it doubles those buffers and
    permanently drops `Fp8Linear`'s `_scaled_mm` fast path, which gates on the
    weight dtype. The swap count is then verified against the checkpoint's own
    quantized-key census (`quantized_checkpoint_guard.verify_quantized_swap`,
    shared with anima): a scale-less INTEGER or path-mismatched quantized file is
    refused instead of falling through to the plain `strict=False` load.
  - **A pure float8 CAST is not a quantized checkpoint** and loads normally on
    all four archs. `quantized_checkpoint_guard.scaled_quantization_report`
    narrows the census before any loader branches on it: float8 `.weight`s with
    NO `.weight_scale` anywhere (the dominant ComfyUI "fp8" release shape) are
    bf16 rounded to 8-bit floats, meant to be read by casting back — which every
    loader already does, exactly (e4m3's range and 3-bit mantissa sit inside
    bf16). So such a file skips the swap, is not refused for its key layout on
    FLUX.2, and loads as it did before the guards existed; Anima additionally
    casts the tensors first because its load is `assign=True`. Scale-less
    INT8/uint8 weights stay refused: those are codes, and casting them measured
    103020% error.
  - **Offline artifact**: `quantize_transformer_fp8.py --arch flux2 --format int8`
    accepts a BFL/Comfy *or* a diffusers source and always emits diffusers keys —
    the arch's `source_transform` runs diffusers'
    `convert_flux2_transformer_checkpoint_to_diffusers` per key (fused
    `img_attn.qkv`/`txt_attn.qkv` fan out to q/k/v; per-row scales make split-then-
    quantize identical to quantize-then-split). Geometry comes from the pinned
    `core/models/flux2/single_file.FLUX2_DEFAULT_CONFIG` (Klein 4B: 5 double + 20
    single blocks), NOT from a hub download; an unrecognised block count is
    refused rather than guessed, and `--config` overrides it.
    Measured on `flux-2-klein-base-4b.safetensors` (149 source tensors → 169
    diffusers keys, exactly the model's state-dict key set): 109 Linears, 3.8755 G
    2-D parameters, **109/109 selected int8, zero e4m3 fallbacks**, geomean
    int8-over-e4m3 weight-error advantage 2.742x, worst layer advantage 1.565,
    highest mean per-row crest 7.38 (`proj_out`) against the 12.0 threshold. Only
    3 Linears sit below the runtime min-work gate (0.04% of the parameters), which
    is why `skip_below_work_gate` is off for flux2.
  - **Runtime export** (`POST /models/export-quantized`): the flux2 metadata block
    propagates `base_model_repo` and `is_distilled` from the LOADED config when it
    has them (the loader puts both there), and omits them otherwise (the offline
    tool's route, which has only the pinned geometry). They are the only metadata
    keys the loader reads back, and `is_distilled` alone flips
    `do_classifier_free_guidance`; a full-FT save exported without them would be
    re-detected as `klein-base-4B` — its 20 single blocks match none of the
    probe's 24/36/48 arms — and silently regain CFG.
  - **FLUX.2 is on `CompositeAdapterLayer`, PER COMPONENT.** Each target Linear
    is covered once by a composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two FLUX.2 LoRAs over the same
    module SUM instead of being refused, in either selection order, each at its
    own strength; `lora_stacking_unsupported` is gone along with the
    `already_wrapped` status `_flux2_apply_lora_branch` used to tally. A single
    LoRA is bit-identical to the pre-composite loader (`torch.equal`, not a
    tolerance), asserted for BOTH components separately.
    **The two components have DIFFERENT LIFETIMES**, which is why per-component
    is not a formality here: `_restore_flux2_te_lora` tears the Qwen3 encoder's
    composites down in the `finally` of EVERY generation (`a968cfa3`) while the
    transformer's survive it, so the text encoder keeps its own recorded slot
    list — one entry per slot, not per branch — and restores only what is
    installed there. `a968cfa3`'s per-component zero-target refusal survives
    unchanged and now covers a case it could not reach before: a second LoRA
    carrying only `lora_te_*` keys leaves the transformer out of the accounting
    entirely rather than reporting it as a failed component.
    Load and unload share one enumerator per component
    (`_flux2_transformer_lora_targets` / `_flux2_te_lora_targets`), so restore
    iterates what is installed rather than what a dict remembers — and unlike
    Z-Image, driving it from originals-map membership instead really does fail a
    gate here, because this map is never cleared, so a second unload re-restores
    every recorded key. The transformer enumerator selects by BLOCK CLASS NAME
    (`Flux2Attention` / `Flux2ParallelSelfAttention` / `Flux2FeedForward`), which
    neither a composite, its base nor its branches carry, so Anima's path-shape
    collision has no analogue here. Its one int slot (`Flux2Attention.to_out.0`)
    goes through `set_module_slot`.
    **`_load_lora_flux2` now restores unconditionally at its top**: the stacking
    refusal had been the accidental backstop for a wrapper that outlived its
    request, and a generation killed between the wrap and its cleanup leaves
    exactly that.
  - **FLUX.2's two quantization gates both still fire over a composite.** The
    runtime INT8 refusal reads `lora_wrapped_count`, which counts a composite as
    ONE root, so a two-LoRA stack reports one root per target rather than one per
    branch and the conversion is still refused. `_flux2_te_quantization_with_lora`
    reads the text encoder's recorded slot list, so it still drops text-encoder
    quantization while a TE LoRA is applied — and it comes back once
    `_restore_flux2_te_lora` has run. Recorded but NOT fixed: the LEGACY FP8
    transformer path (`unet_quantization: fp8_e4m3fn`/`fp8_e5m2`, through
    `move_flux2_transformer_to_gpu` → `_quantize_transformer`) deep-copies and
    casts every `isinstance(m, nn.Linear)` weight, which includes each LoRA
    branch's — the same pre-existing gap Z-Image and Anima have and Lens does
    not, present before and after this change.
  - **FLUX.2 block swap, measured on the 2-block stub** with the offloader's own
    `linear_weight_dtypes`: 8 Linears per block bare, 24 with one branch, 40 with
    two; per-block path sets uniform at every stage, nothing enrolled twice, and
    the base at `<target>.original_module` exactly as under the old wrapper.
    Neither `CompositeAdapterLayer` nor `LoRALinearLayer` ends in `Linear`, so
    the offloader's `endswith("Linear")` selection never sees the wrapper itself;
    the branch weights are new paths, and what carries is that the per-block sets
    stay identical ACROSS blocks, since the swap pairs Linears between blocks by
    name and the rename is uniform.
- **ideogram4** — Only architecture bundling two transformers (conditional +
  unconditional); asymmetric CFG zeroes the unconditional text branch. FP8
  weight-only Qwen3-VL and FP8 transformer linears; head_dim 256 keeps it on native
  attention. VAE is `AutoencoderKLFlux2` at 32 latent channels. The mathematical
  audit of its separate-branch training and the distinction from caption dropout is
  in `docs/guides/CFG_UNCONDITIONAL_TRAINING.md`.
  - **Weight-only INT8**: Ideogram 4 is in `RUNTIME_INT8_ARCHS`, and it is the
    largest target here — **279 Linears holding 9.2779 G 2-D parameters per
    transformer, times two transformers** = 558 Linears / 18.5559 G parameters,
    all shapes 8-aligned. `unet_quantization: "int8"` converts BOTH branches in
    one call (`Ideogram4Mixin._ideogram4_runtime_int8` ->
    `vram_optimization.apply_runtime_int8_quantization_multi`), from
    `_ideogram4_stage_transformers`, before the per-transformer block offloaders
    are built and before the `->GPU` move (the block-swap branch never performs
    that move at all). The MULTI entry point is not a convenience: the
    `_runtime_int8_converted` latch is per manager, so two single-module calls
    would convert the conditional branch, latch, and silently leave the
    unconditional one bf16 — the two halves of one asymmetric-CFG step at
    different precisions. `arch_capabilities` still lists `unet_quantization` as
    unsupported for ideogram4 (its FP8/nf4 story is checkpoint-format driven) and
    carries `int8` in `ARCH_SUPPORTED_VALUES`, the krea2 treatment.
    `skip_below_work_gate` is ON: 38 of the 279 Linears are below the runtime
    min-work gate and 34 of them are 512x18432 AdaLN modulation Linears — the
    shape class Anima measured as a net loss — for 3.52% of the parameters. That
    is Anima's measurement applied to a matching shape class plus Ideogram 4's own
    census, NOT a timing run on Ideogram 4.
  - **Ideogram 4 is on `CompositeAdapterLayer`, PER BRANCH.** Each target
    Linear is covered once by a composite and each selected LoRA adds a NAMED
    branch (`"<request index>:<file basename>"`), so two Ideogram 4 LoRAs over
    the same module SUM instead of being refused, in either selection order,
    each at its own strength; `lora_stacking_unsupported` is gone and
    `ideogram4_lora.apply_lora_group` returns a plain applied count instead of
    `(applied, occupied)`. A single LoRA is bit-identical to the pre-composite
    loader (`torch.equal`, not a tolerance), asserted for BOTH transformers
    separately. `iter_ideogram4_lora_targets` is the single enumerator for load
    and unload, so restore iterates what is installed; its one int slot
    (`attention.to_out.0`) goes through `set_module_slot`.
    **The two transformers are two independent composite lifecycles.**
    `apply_lora_group` is called once per branch with that branch's own key
    namespace (`lora_unet_*` / `lora_uncond_*`), its own originals map and its
    own wrapped-key set, so a stack on the conditional half never reaches the
    unconditional one, and `5d80c042`'s per-branch reload gate still drops
    exactly one branch's bookkeeping. `lora_uncond_unavailable` (a file carrying
    only unconditional keys with no unconditional transformer loaded) survives
    unchanged. **`_load_lora_ideogram4` now restores unconditionally at its
    top**, like the other composite archs: `_ideogram4_cleanup` swallows restore
    failures, and a leaked wrapper that used to be caught by the stacking
    refusal would now silently double-apply.
    The INT8 refusal still fires: `lora_wrapped_count` ->
    `count_adapter_wrapper_roots` counts a composite as ONE root, so a two-LoRA
    stack over a 16-target stub reports 16 roots per transformer (not 16
    composites plus 32 branches) and `apply_runtime_int8_quantization_multi`
    refuses the whole set before either branch is converted.
    Block swap is unaffected -- measured on `transformer.layers`, the list the
    offloader swaps: the base sits at `<target>.original_module` under a
    composite exactly as under the old wrapper, the per-block
    `endswith("Linear")` weight-module count is 8 bare / 24 with one branch
    (identical to the old wrapper) / 40 with two, the per-block relative path
    set is IDENTICAL ACROSS BLOCKS in every layout (which is what
    `_build_weight_swap_jobs` needs, since it pairs the two blocks' Linears BY
    NAME -- zero unpaired names on a two-branch stack), and nothing is enrolled
    twice. The branch weights move one level deeper than under the old wrapper
    (`<target>.branches.<i>.lora_{down,up}` rather than
    `<target>.lora_{down,up}`); that changes the names uniformly across blocks,
    so the pairing is unaffected. Ideogram 4 has **no FP8 deep-copy generation
    path** to gate (its FP8 is checkpoint-format driven, loaded as `Fp8Linear`),
    so the Z-Image/Anima gap does not exist here.
  - **Loader**: `_swap_ideogram4_quantized_linears` now detects int8 and e4m3
    independently and runs both swaps (it used to call only the FP8 half, which
    would have mis-loaded an int8 file), after the nf4 branch — a bitsandbytes
    checkpoint has uint8 weights and `.quant_state` siblings, no `.weight_scale`.
    The swap count is then checked against the checkpoint's own quantized-key
    census (`quantized_checkpoint_guard.verify_quantized_swap`); the same check
    was added to the Krea 2 loader, where a scale-less or path-mismatched
    quantized file also used to fall through to the plain load. Measured on the
    published FP8 checkpoint: 279 scale keys = 279 quantized weights = 279
    swappable Linears, per transformer.
  - **Offline artifact / export**: `EXPORT_LAYOUTS["ideogram4"]` is the only
    multi-component entry — `transformer.` + `unconditional_transformer.` into
    ONE `ShardWriter`, because two files would not be a single-file artifact and a
    conditional-only file would load (the loader skips a missing unconditional
    branch with a print) and then generate with one branch quantized. The offline
    tool plans one pass per component and accepts either a published model ROOT
    (`<root>/transformer/` + `<root>/unconditional_transformer/`) or a combined
    single file; a single component directory is refused. Its `source_transform`
    splits the fused `layers.N.attention.qkv` (13824x4608) into `to_q`/`to_k`/`to_v`
    and renames `attention.o` -> `to_out.0`, delegating to the SAME per-key rule
    `ideogram4_loader._convert_fused_qkv_to_split` uses, because the loader splits
    before the quantized swap so the checkpoint keys are not module paths.
    Measured on `<MODEL_ROOT>/ideogram4/ideogram4`: 669 source keys -> 805 canonical
    keys per component, set-EQUAL to the meta-built module's state-dict keys plus
    its 279 scale siblings (0 either way), and the `tensor=None` key pass equals
    the per-tensor pass. Selection: 241 quantized / 38 skipped per transformer,
    482 / 76 in total.
  - **No int8 artifact exists for the local checkpoint**, and cannot: the only
    Ideogram 4 checkpoint here is the FP8 one, and the offline tool now REFUSES an
    already-quantized source (its weights are rounded once already, and its
    `.weight_scale` keys would collide with the new ones). A dry run reports the
    refusal and still prints the selection. The int8 path is for a bf16
    Ideogram 4 — a release or a sushiUI full-FT save.
    The refusal takes the same TWO pieces of evidence the loader-side census
    does: a `.weight_scale` key OR a `.weight` whose stored dtype is
    int8/uint8/float8, read from the safetensors HEADER (zero tensor bytes) with
    the dtype set imported from the guard. The scale test alone missed the
    commonest already-rounded source there is — a scale-less ComfyUI fp8 cast,
    whose keys remap onto module paths like any other, so nothing else refused
    it. Verified against the four real sources (ideogram4 482/76, flux2 109/109,
    krea2 263/1, anima 232/283): all still accepted.
- **lens** — GPT-OSS mxfp4 text encoder permanently holds ~9.7 GB VRAM while loaded
  (packed FP4 buffers untracked by PyTorch, cannot be moved to CPU). VAE falls back
  to the shared FLUX.2-klein-4B vae store when the model ships none.
  - **TRANSFORMER quantization is dropped while LoRA wrappers are live**
    (`5d80c042`, `_lens_quantization_with_lora`). `move_lens_transformer_to_gpu`
    → `_anima_quantize_fp8` DEEP-COPIES the transformer and casts every
    `nn.Linear` weight to FP8, which on a wrapped tree includes the adapter's
    own `lora_down`/`lora_up`; the copy also strands
    `_lens_lora_original_modules` on modules no longer in the tree, so unload
    could not put the base back. The LoRA wins and the request is warned
    (`quantization_fallback`), so VRAM use is higher than requested. Same
    precedence as FLUX.2's `_flux2_te_quantization_with_lora`, which drops
    TEXT-ENCODER quantization for the same deep-copy reason.
  - Generation previously applied only Lens's DEFAULT LoRA scope, so a
    mod-scope LoRA lost its modulation tensors. LoRAs were also loaded outside
    the `try`, with attention-backend and processor setup in between, so an
    exception there carried wrappers into the next generation; restore now
    runs in the `finally` of every entry point, guarded so a restore failure
    cannot replace the real error.
  - **Lens is on `CompositeAdapterLayer`.** Each target Linear is covered once
    by a composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two Lens LoRAs over the same
    module SUM instead of being refused, in either selection order, each at its
    own strength; `lora_stacking_unsupported` is gone and
    `apply_lora_group` returns a plain applied count instead of
    `(applied, occupied)`. A single LoRA is bit-identical to the pre-composite
    loader (`torch.equal`, not a tolerance). `iter_lens_lora_targets` is the
    single enumerator for both load and unload, so restore iterates what is
    installed; its three int slots (`attn.to_out.0`, `img_mod.1`, `txt_mod.1`)
    go through `set_module_slot`. A hand-rolled `setattr(parent, 1, ...)` raises
    `TypeError` on those — measured, and NOT the silent no-op the adoption
    recipe warned about: `setattr(module_list, "1", m)` really does replace the
    child, because `nn.Module.__setattr__` files a Module in `_modules` under
    the string key `ModuleList` indexes by.
    **`_load_lora_lens` now restores unconditionally at its top**, like the
    other three composite archs: the outer `finally` swallows restore failures,
    and a leaked wrapper that used to be caught by the stacking refusal would
    now silently double-apply.
    The FP8 gate still fires: `_lens_quantization_with_lora` reads
    `lora_wrapped_count` -> `count_adapter_wrapper_roots`, which counts a
    composite as ONE root, so a two-LoRA stack reports one root per target and
    still drops the request's quantization (`quantization_fallback`).
    Block swap is unaffected — measured: the base sits at
    `<target>.original_module` under a composite exactly as under the old
    wrapper, and the per-block relative set of `endswith("Linear")` weight
    modules stays identical across blocks (36/block bare or single-branch), with
    nothing enrolled twice.
- **minit2i** — Pixel-space MM-JiT: default variants have no VAE and decode is a
  tensor→image passthrough (`is_latent=False`); a latent VAE variant exists. x0
  (sample) prediction under flow matching. b16 head_dim 64 routes tq; l16 head_dim
  52 pads to 56 and stays native. `scratch:minit2i:<variant>:<vae_type>` sentinel
  builds from scratch in memory.
  - **Text-encoder LoRAs now ACT** (`5d80c042`). They were applied AFTER the
    prompt had already been encoded and removed before the next generation, so
    a MiniT2I text-encoder LoRA reported a nonzero applied count and changed
    nothing at all. The load is split: `_minit2i_prepare_loras` +
    `_apply_te_lora_minit2i` run BEFORE `_minit2i_encode`, while the
    transformer pass (`_load_lora_minit2i`) stays after transformer staging,
    where the block-swap offloader captures its Linears. The per-file verdict
    is deferred to the transformer pass so it can judge both halves together —
    a file binding nothing in EITHER component refuses.
  - **MiniT2I is on `CompositeAdapterLayer`, PER COMPONENT.** Each target
    Linear is covered once by a composite and each selected LoRA adds a NAMED
    branch (`"<request index>:<file basename>"`, computed in
    `_minit2i_prepare_loras` so both passes of one file carry the same name), so
    two MiniT2I LoRAs over the same module SUM instead of being refused, in
    either selection order, each at its own strength;
    `lora_stacking_unsupported` is gone and `_apply_group` returns a plain
    applied count instead of `(applied, occupied)`. A single LoRA is
    bit-identical to the pre-composite loader (`torch.equal`, not a tolerance),
    asserted for the transformer and the text encoder separately. The pass
    ordering above is unchanged: the TE composites are installed by
    `_apply_te_lora_minit2i`, BEFORE `_minit2i_encode`.
    **One bookkeeping map pair still serves both components, deliberately.**
    Transformer keys are bare module paths and text-encoder keys carry
    `TE_NAMESPACE` (`te::`), which no module path can contain, so the partition
    is total: `_minit2i_lora_state` drops exactly one component's half on a
    reload, and `restore_originals` restores each component from what is
    installed there. Splitting the map in two would rename state without
    changing any observable behaviour. `_unload_lora_minit2i` no longer
    early-returns when the transformer is absent, so text-encoder composites are
    still restorable when only the TE is loaded.
    **`_minit2i_prepare_loras` now restores unconditionally at its top**:
    `_minit2i_cleanup` swallows restore failures, and a leaked wrapper that used
    to be caught by the stacking refusal would now silently double-apply.
    Block swap is unaffected -- measured on `model.net.double_blocks`, the only
    list the offloader swaps (`block_list=` in `_minit2i_setup_block_swap`): the
    base sits at `<target>.original_module`, the per-block
    `endswith("Linear")` weight-module count is 10 bare / 30 with one branch
    (identical to the old wrapper) / 50 with two, the per-block relative path
    set is IDENTICAL ACROSS BLOCKS in every layout (zero unpaired names between
    two blocks on a two-branch stack), and nothing is enrolled twice.
    MiniT2I is in neither `RUNTIME_INT8_ARCHS` nor `QUANTIZED_LINEAR_ARCHS` and
    its generation path has no FP8 deep-copy either, so it has no quantizer gate
    to keep and no ungated cast to record.
- **anima** — Cosmos-Predict2-style DiT with AdaLN-LoRA; Qwen3-0.6B TE plus a
  6-layer LLM Adapter (T5 tokenizer produces the adapter's target input ids).
  Training can be restricted to the LLM Adapter only; TE and Qwen-Image VAE frozen.
  Inference attention routes tq via conduit; training `attn_mode` (torch/flash)
  blocks tq.
  - **Anima is on `CompositeAdapterLayer`.** Each target Linear is covered once
    by a composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two Anima LoRAs over the same
    module SUM instead of being refused, in either selection order, each at its
    own strength; `lora_stacking_unsupported` is gone. Two LoRAs over DISJOINT
    scopes still stack as before. The applied scope is still derived per file
    from its own keys (`derive_scope_from_keys`); unload enumerates
    `FULL_SCOPE`, because the installed set spans whatever scopes the applied
    checkpoints derived. A single LoRA is bit-identical to the pre-composite
    loader (`torch.equal`, not a tolerance).
    **Anima has the most int slots of any arch on the composite**:
    `adaln_modulation_{self_attn,cross_attn,mlp}.{1,2}` and
    `llm_adapter.blocks.<N>.mlp.{0,2}` are `nn.Sequential` children whose only
    address is the index, so load and unload both go through
    `get_module_slot` / `set_module_slot`.
    That index is also why `iter_anima_lora_targets` now SKIPS any path
    containing `.branches.` or `.original_module`: its second pass selects by
    path shape, and `adaln_modulation_mlp.1.branches.1` ends in "1" exactly like
    the target it sits under, so a stacked composite would otherwise enumerate
    targets INSIDE the adapter it just installed. Both passes are also
    materialised before any slot is replaced, since they walk `named_modules()`.
    Block swap is unaffected — measured: the base sits at
    `<target>.original_module` under a composite exactly as under the old
    wrapper, and the per-block relative set of `endswith("Linear")` weight
    modules stays identical across blocks (48/block with one branch, 80 with
    two), with nothing enrolled twice.
    **Not gated on Anima, before or after adoption:** the legacy FP8 path
    (`_anima_stage_transformer` -> `vram_optimization._anima_quantize_fp8`,
    block-swap branch) deep-copies the transformer and casts every
    `isinstance(m, nn.Linear)` weight, which would include each branch's
    `lora_down`/`lora_up`. It runs BEFORE `_load_lora_anima` in the same
    request, so it can only meet a wrapper that leaked from an earlier one —
    exactly the residual window Lens closes with
    `_lens_quantization_with_lora`. Anima has no equivalent, same
    pre-existing gap as Z-Image. The in-place runtime INT8 path IS gated
    (`count_adapter_wrapper_roots`, which counts a composite as one root).
  - **Weight-only INT8 (W8A8)**: Anima accepts a mixed int8/e4m3 checkpoint
    produced by `subapps/fp8_quantize/quantize_transformer_fp8.py --arch anima
    --format int8 --skip-below-work-gate`. `anima_loader.load_anima_dit` detects
    int8 and fp8 INDEPENDENTLY and runs both swaps (`Int8Linear` / `Fp8Linear`),
    then loads with `assign=True`, which preserves the stored dtypes. The W8A8
    integer GEMM itself is opt-in per process (`SUSHI_INT8_MM=1`,
    `GET/POST /api/v1/system/int8-mm`) or per generation (`quantized_gemm_mode`).
  - **Runtime INT8 (no pre-built artifact)**: `unet_quantization: "int8"` on an
    ordinary bf16 checkpoint of any arch in `RUNTIME_INT8_ARCHS` (Anima, Krea 2,
    FLUX.2, Ideogram 4, LTX-2.3) converts the loaded transformer IN
    PLACE, once, at the first generation after the model load
    (`vram_optimization.apply_runtime_int8_quantization` ->
    `core/models/common/int8_runtime_quantize.quantize_linears_in_place`). The
    selection rule is the SAME module the offline tool imports, and the layer
    selection is gate-tested against the committed offline audits
    (`tmp/int8_runtime_anima_gate.py`): Anima 232 quantized (231 int8 + 1 e4m3) /
    283 skipped, Krea 2 263 quantized (259 int8 + 4 e4m3) / 1 skipped — identical
    names, identical per-layer format, measured errors matching to <4e-9.
    Measured on an RTX 6000 Ada with the module on CPU and the quantization math
    on GPU: Anima 2.1 s / 0.31 GB GPU peak (3.895 GB -> 2.327 GB of weights),
    Krea 2 11-16 s / 4.22 GB GPU peak (23.879 GB -> 11.948 GB). No second copy of
    the model is made (each source weight is dropped as its replacement is built),
    unlike the SD1.5/SDXL `_original_unet` path.
  - **HOST RAM cost of the runtime conversion is ~1.6x the source module, for
    the session** — the module bytes fall, the process's RSS does not.
    `tmp/int8_runtime_host_memory.py` (20 Hz RSS sampler, real Anima): RSS 0.959
    GB after load -> 6.159 GB peak -> **6.159 GB steady after `gc.collect()`**,
    against 2.327 GB of resulting module bytes and a 3.895 GB source. The
    safetensors mapping of the source stays resident because the 283 skipped
    Linears and every non-Linear parameter still reference it. Extrapolated by
    the Krea 2 figures above, a 23.9 GB bf16 Krea 2 transformer needs roughly
    **36 GB of host RAM** held until the model is reloaded: fine on a 64/96 GB
    box, not viable on 32 GB. Per-layer GPU working set (float32) is small — 0.31
    GB Anima, 4.22 GB Krea 2 — and a layer that hits `torch.cuda.OutOfMemoryError`
    is retried on the weight's own device (CPU) instead of aborting; the fallback
    list is in the returned audit under `oom_fallback_layers`.
  - The conversion is ONE-WAY until the model is reloaded: a later `null`/fp8
    request keeps the quantized transformer and returns a
    `runtime_quantization_persistent` warning. **Recovery is
    `POST /models/load` with `force=true`** (the model selector's Load button
    sends it when the selected model is the loaded one, and reads "Reload
    Selected Model"): without it, `_load_model_locked` early-returns on the same
    model id and resets nothing. `keep_hot.compute_model_key`
    normalises the quantization component to `"int8"` once converted, so the
    resident set does not thrash between generations.
  - An already-quantized CHECKPOINT sets its OWN latch,
    `_runtime_int8_from_checkpoint`, not `_runtime_int8_converted`. Keep-hot keys
    the two identically (both mean "the resident transformer is quantized"), but
    only a real in-place conversion emits `runtime_quantization_persistent` —
    nothing was converted and a reload would produce the same model, so saying
    otherwise is false. It matters most on Ideogram 4, whose published
    checkpoints are ALL FP8/nf4: with a shared latch, one `int8` request made the
    false one-way warning fire on every subsequent generation.
  - Refusals, each leaving the transformer exactly as it was: an already
    weight-only quantized CHECKPOINT (`quantization_superseded`); weights already
    cast to float8 by an FP8 generation earlier in the same session
    (`quantization_superseded` — quantizing e4m3-rounded weights to int8 measured
    0.04400 relative RMS against 0.00394 for a direct conversion, 11.2x, i.e.
    worse than either format alone); a LoRA-wrapped module
    (`quantization_fallback` — wrappers hide Linears and would silently change
    the selection, so both backends call the converter before LoRA application);
    and `int8` on any arch outside `RUNTIME_INT8_ARCHS`, refused before any
    `copy.deepcopy` is paid for.
  - A conversion that dies part-way (CUDA OOM at layer 120/263 is the realistic
    case) leaves the module PARTIALLY converted, which cannot be undone. It is
    NOT latched as converted: the manager gets `_runtime_int8_partial`, the
    response carries `quantization_partial` with the layer count, the keep-hot
    fingerprint becomes `"int8_partial"`, and the next `int8` request RESUMES —
    selection walks `nn.Linear` and a converted layer is no longer one. The
    checkpoint-provenance branch is suppressed while partial so it cannot claim
    those modules came from the file. A conversion that converts ZERO layers also
    does not latch the flag.
  - **PARTIAL conversion + block swap is the real narrow hazard here — not
    `weight_scale` desyncing from the block-swap stream.** Traced: block swap
    ALWAYS moves `weight_scale` correctly, on any arch, converted or not.
    `prepare_block_devices_before_forward` (`block_offloading.py`) does
    `block.to(device)` first — a whole-module move, which carries `weight_scale`
    (an `Int8Linear`/`Fp8Linear` buffer/attribute) with it — and both
    `weighs_to_device` and `swap_weight_devices` afterward touch only `.weight`,
    never `.weight_scale`, so the scale stays wherever the block move put it and
    the pair never desynchronises. The coalesced H2D-only path needs a single
    dtype per swappable block and self-disables (falls back to standard staging
    swap) the moment a block is mixed-dtype — see the LTX-2.3 "MEASURED COST"
    note below for a full-conversion example of that self-disable; it is
    correct, not a hazard, and it is arch-independent.
    The actual hazard was narrower, and is **FIXED** (`DtypeSplitGuardMixin` in
    `block_offloading.py`, inherited by `TransformerBlockOffloader` and
    `FluxBlockOffloader`): a conversion that dies part-way (CUDA OOM at layer N)
    leaves blocks STRUCTURALLY heterogeneous — the same module path is
    `Int8Linear` in one block and still `nn.Linear` in another — and
    `swap_weight_devices` used to pair modules by NAME and SHAPE only; an
    `Int8Linear`'s int8 `.weight` and a same-shaped `nn.Linear`'s bf16 `.weight`
    passed that check identically, and the staging copy then wrote int8 codes
    into bf16-typed storage (or vice versa) with no error and no warning. The
    quantized module kept computing: `Int8Linear._dequant_forward` accepts a bf16
    weight, so the corruption was silent rather than the loud self-disable a full
    conversion gets. **A COMPLETE conversion puts the same split in the
    checkpoint**, because the int8-vs-e4m3 choice is per layer and made from that
    layer's own weights: the shipped audits diverge on `blocks.0.mlp.layer2` for
    Anima (1 e4m3 among 231 int8) and on `transformer_blocks.27.attn.to_v` /
    `.ff.down` for Krea 2 (4 among 259); FLUX.2's 109/109 int8 has no split at
    all. **Neither of those two is reachable today**: Anima's diverging path is in
    block 0, which stays permanently resident in inference (`transformer_registry`
    clamps `blocks_to_swap` to `num_blocks - 1`, and the forward-only rotation
    only touches the last `blocks_to_swap` blocks) — it is pairable only in
    `supports_backward` mode, which swaps blocks `0..blocks_to_swap` — and Krea 2
    has no block-swap streaming at all (`pipeline_backends/krea2.py`). The
    reachable cases are the PARTIAL conversion on any block-swapping arch, and
    plausibly LTX-2.3, whose conversion is mixed by design (unverified: no LTX
    audit on disk). **The partial case alone is why the guard DEFERS the split
    paths rather than refusing the swap** — a partial conversion is a recoverable,
    resumable state, and refusing would turn it into a dead generation. Mixed
    dtypes WITHIN a block are not affected: pairing is per module path.
    The guard resolves, once per offloader and on the FIRST swap (so LoRA
    sub-Linears added after block-swap setup are seen), the set of Linear paths
    whose dtype is not the same in every block of a class; those paths are
    excluded from the paired staging swap and each side is moved to its own
    target device individually, dtype unchanged, while every other path keeps the
    paired swap. It is loud: a `[BlockOffloader]` block naming the paths and
    dtypes, plus a `block_swap_dtype_split` generation warning. A mismatch that
    appears AFTER resolution (module tree changed) raises `RuntimeError` instead.
    Resolving the set ONCE, over all blocks, rather than per pair is load-bearing:
    the cached staging buffers are allocated from the first swap's job list, so a
    job list whose length depended on which two blocks are swapping would be
    zipped against shifted buffers. The "all blocks" it resolves over is only the
    blocks the rotation can actually pair (`pairable_block_indices`), so a
    divergence confined to a permanently resident block — Anima's — is not
    excluded and emits no warning.
    **EXPECTED COST (derived, not measured):** the deferred move allocates a fresh
    PAGEABLE CPU tensor per excluded path per swap and its `.to(cpu)` is a
    host-blocking sync, instead of recycling the pinned/staging storage — it runs
    on the executor worker so it never stalls the model, but it drains that swap's
    overlap. A conversion that stopped BETWEEN blocks splits every path, leaves
    `weight_swap_jobs == []`, and serialises the whole swap into pageable moves;
    that is also why the empty-list guard on `released_pinned_buffer` is
    load-bearing (without it the pinned strategy raises `IndexError` there).
    This is cross-arch: every `RUNTIME_INT8_ARCHS`
    member that also supports block swap (ltx2, flux2, ideogram4, anima, zimage)
    shares those two offloaders, so all of them inherit the guard.
    `backend/tests/block_swap_dtype_split_test.py` holds the functional
    regression (including the pre-fix mechanism), and
    `quantized_capability_parity_test.BlockSwapDtypePairingParityTest` requires
    every offloader class that defines `swap_weight_devices` to inherit the mixin
    so a third offloader cannot re-derive the pairing without it.
  - `--skip-below-work-gate` is **required** for Anima, unlike Krea 2 — a
    per-arch knob that now lives in
    `int8_runtime_quantize.ARCH_QUANT_POLICY` (the CLI flag defaults to it and
    can still override it explicitly with `--skip-below-work-gate` /
    `--no-skip-below-work-gate`). The
    conversion skips **283 of the DiT's 515 Linears** (168 AdaLN modulation
    layers, 56 cross-attention k/v projections, the LLM-adapter projections, the
    timestep and final-layer Linears), leaving 232 quantized. Those 283 can never
    clear the runtime min-work gate at any `m`, so quantizing them would make
    them run `Int8Linear._dequant_forward` forever — slower than the `F.linear`
    the bf16 checkpoint runs. Cost of skipping them: ~369 MB of saving
    (2.4987 GB shipped vs ~2.13 GB fully quantized, against a 4.1822 GB bf16
    source — i.e. −40% instead of −49%).
  - Measured effect, **Linear-only** and to one significant digit. Harness:
    `tmp/anima_int8_rollup_probe.py` (RTX 6000 Ada sm_89, bf16, batch 1, per
    denoise pass; real layer census from the artifact's audit JSON; weights
    rotated over 6 buffers to defeat L2; clock-aware warmup — the card idles at
    210 MHz and a short loop measures fiction). Against the bf16 checkpoint:

    | resolution | 384² | 512² | 640² | 768² | 1024² | 1328² |
    |---|---|---|---|---|---|---|
    | with the flag | ~1.3x | ~1.6x | ~1.8x | ~1.9x | ~2x | ~2x |
    | naive all-int8 | ~0.9x | ~1.2x | ~1.4x | ~1.6x | ~1.8x | ~1.8x |

    What is robust across every harness tried: the filtered artifact is **faster
    than the naive one at every resolution**, and the naive one **regresses**
    below break-even at low resolution. What is *not* robust is the magnitude,
    and at ≤512² not even the sign: a separately written audit harness reported
    the filtered arm at 0.90x/0.98x for 384²/512² where this one measures
    1.3x/1.6x. Treat ≤512² (which includes Anima's **default** 512²,
    `pipeline_backends/anima.py`) as "break-even to modestly positive,
    harness-dependent". The spread is dominated by fixed per-call cost: on this
    host a CUDA launch is ~8 µs, an `F.linear` ~20 µs and an `Int8Linear.forward`
    ~60 µs regardless of size, so the small-`m` layers are dispatch-bound rather
    than arithmetic-bound.
  - These figures are a **Linear-only** roll-up. Attention (SDPA), norms, RoPE,
    the Qwen3 TE and the Qwen-Image VAE are excluded and are identical between
    the arms, so the **end-to-end** speedup is strictly closer to 1.0 than any
    number above.
  - Some quantized layers are permanently on the dequant path and are kept only
    for the VRAM: both tokenizers pad to `max_length=512`, so
    `llm_adapter.blocks.N.mlp.2` sits at mkn = 2.15e9 < the floor at every
    resolution, and both `t_embedder` Linears run at m=1. CFG does not raise `m`
    — Anima runs conditional and unconditional as two separate passes
    (`anima_pipeline_ops.py`).
  - The runtime min-work gate (`_MIN_WORK_K/N/MKN`) is left **unchanged**, but
    that is a scope decision, not a measurement: the constants are Krea-2-derived
    and shared by every arch that uses `int8_linear`. For Anima the floor is
    measurably a little too high. Counterexample (harness
    `tmp/anima_int8_gate_counterexample.py`, same host/method as above), forcing
    `_MIN_WORK_MKN = 0` and comparing against the dequant path each shape is
    actually routed to:

    | shape | mkn | int_mm/dequant | verdict |
    |---|---|---|---|
    | m=576 k=n=2048 (384², the 168-layer group) | 2.42e9 | **1.20x** | refusal costs ~20% on those layers |
    | m=512 k=4096 n=1024 (`llm_adapter…mlp.2`) | 2.15e9 | **1.06x** | marginal loss |
    | m=480 k=n=2048 | 2.01e9 | 0.90x | refusal correct |
    | m=400 k=n=2048 | 1.68e9 | 0.80x | refusal correct |

    Break-even therefore sits near 2.2e9, not 2.5e9. Lowering it is a change to a
    **shared** constant and must not be shipped without re-validating Krea 2
    (whose artifact and gate behaviour are the reason the constant has its
    current value); that re-validation has not been done, so the constant stands.
    Note also that the original Krea 2 sweep predates the clock-aware timing used
    here, which is a further reason any retune must re-measure both arches rather
    than edit the number.
  - Block swap composes with the quantized layers (verified, incl. the pinned
    staging path): the offloader keys on class names ending in `Linear`, moves
    only `weight`, so the float32 `weight_scale` stays GPU-resident. The
    `block_swap_h2d_only` coalesced path needs one dtype per block and therefore
    disables itself on a quantized DiT with a printed message.
  - Training is dequant-only: `training/ops/anima_ops.load_components` calls
    `disable_int8_mm` + `disable_scaled_mm` on the transformer and text encoder.
  - **Full fine-tuning a quantized Anima checkpoint is refused**
    (`AnimaFullParameterAdapter`, `NotImplementedError`). `Int8Linear`/`Fp8Linear`
    hold `weight` as a *buffer*, so `requires_grad_(True)` is a no-op on them and
    `named_parameters()` skips them — a full FT would silently train only the 283
    skipped Linears (measured: 405 M of the DiT's 2.09 B weight elements remain
    trainable, i.e. **80.6% of the weights are frozen**;
    `tmp/anima_int8_fullft_guard_probe.py` ARM 0) while the loss still fell.
    LoRA on the same checkpoint is
    fine and stays allowed (the adapter wraps the quantized module). Same guard
    as `Ideogram4FullParameterAdapter`, but conditional: the bf16 Anima
    checkpoint full-fine-tunes normally.
  - `vram_optimization._anima_quantize_fp8` (the legacy per-call full-weight
    dequant patch, 0.50–0.96x vs 16-bit) is **superseded** and refuses to run on
    an already-quantized checkpoint, emitting a `quantization_superseded` warning.
- **krea2** — Single-stream MMDiT with rectified flow. UI `cfg_scale` maps to Krea
  `guidance = cfg_scale - 1`; the distilled/turbo checkpoint sets guidance 0 (no
  CFG). Qwen3-VL-4B TE is always frozen and TE training is explicitly rejected;
  train_runner forces bf16.
  - `unet_quantization` is honoured for exactly ONE value, `"int8"` (the in-place
    runtime conversion described in the Anima row; `_krea2_runtime_int8` runs it
    before the transformer is staged). The FP8 story stays checkpoint-format
    driven, so `arch_capabilities` still lists `unet_quantization` as unsupported
    for krea2 and carries `int8` in `ARCH_SUPPORTED_VALUES` — the panels read
    that matrix and offer only the values the arch applies (and normalise a
    persisted value the loaded arch does not offer back to null, so the selector
    can never hold a value that is not among its options).
  - Host RAM: a runtime INT8 conversion of the 23.9 GB bf16 transformer holds
    roughly 36 GB of host RAM for the session (source mapping + quantized
    module); see the measured Anima ratio in the Anima row.
  - **Krea 2 applies LoRAs at generation at all only since `10f470d5`.** The
    parser, apply and restore helpers existed in `core.models.krea2.krea2_lora`
    but the generation backend never read `params["loras"]`, so selecting a
    Krea 2 LoRA in AddLoRA was a silent no-op. It is wired into all three
    generation paths AFTER the INT8 runtime conversion, because the wrappers
    copy the base module's device. Restore runs unconditionally in each inner
    `finally` AND again at the top of the loader, so a restore that failed in
    an earlier request cannot leak wrappers into a later generation; a failed
    restore is reported rather than swallowed. Zero matched targets, an
    unresolvable path and a file with no usable keys refuse before denoising.
    `apply_to_text_encoder` is absent by
    design (Krea 2's TE is frozen); `unet_layer_weights` and a non-default
    `step_range` are reported as ignored. Keep-models-hot residency stays
    disabled while LoRAs are present, matching every other architecture.
  - **Krea 2 is on `CompositeAdapterLayer`.** Each target Linear is covered once
    by a composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two Krea 2 LoRAs over the same
    module SUM instead of being refused, in either selection order, each at its
    own strength; `lora_stacking_unsupported` is gone. A single LoRA is
    bit-identical to the pre-composite loader (`torch.equal`, not a tolerance).
    `iter_krea2_lora_targets` is the single enumerator for both load and unload,
    so restore iterates what is INSTALLED rather than what the originals map
    remembers — the previous `restore_originals` wrote every map entry back over
    the full scope whether or not a wrapper was there. Its one int slot
    (`attn.to_out.0`) goes through `set_module_slot`.
    Krea 2 has no block-swap streaming, so the swap pairing question does not
    arise; the layout was measured anyway and matches the old wrapper's
    (base at `<target>.original_module`, 24 `endswith("Linear")` weight modules
    per block, nothing enrolled twice). Krea 2 has no FP8 deep-copy path to gate
    either — its `unet_quantization` is the in-place INT8 conversion, which runs
    BEFORE LoRA application and is refused over a wrapper by
    `count_adapter_wrapper_roots` (a composite counts as one root).
- **ltx2** — Video (+ optional audio) generation, not part of the 10-architecture
  image roster; loaded/routed separately from `model_loader.py`'s image-model
  detection. All speed/lightweight features below are opt-in (default OFF) and
  apply to both txt2vid and img2vid.
  - **Generation, block swap** (`blocks_to_swap`, `backend/core/pipeline_backends/ltx2.py`,
    `backend/core/models/ltx2_block_loop_wrapper.py`): streams `transformer_blocks`
    CPU↔GPU during the denoise loop via `Ltx2BlockLoopWrapper` + `TransformerBlockOffloader`
    (`h2d_only=True`, inference-only, `supports_backward=False`). Mutually exclusive
    with FBCache and Spectrum (a block-swap-active transformer cannot take a
    cache-hit/forecast-skip early return without desyncing the swap prefetch
    rotation).
  - **Generation, FBCache** (`fbcache_enable`/`fbcache_threshold`/`fbcache_warmup_steps`,
    `_ltx2_build_fbcache`): first-block-cache over the joint (video, audio)
    residual. Disabled whenever `blocks_to_swap > 0` or `spectrum_enable` is set
    (Spectrum takes precedence, same redundancy target).
  - **Generation, Spectrum/SFF** (`spectrum_enable` + `spectrum_m/lam/w/w_decay/
    delta_cap/warmup_steps/window_size/flex_window/tail/max_cache`,
    `_ltx2_build_spectrum`): Chebyshev output forecasting for both the video and
    audio streams, hosted in `Ltx2BlockLoopWrapper`; takes precedence over FBCache.
    Mutually exclusive with block swap; also disabled if Spatio-Temporal Guidance
    (`stg_scale`/`audio_stg_scale`) is set, since forecasting assumes exactly one
    transformer call per step. `w_decay`/`delta_cap` are separately opt-in (0.0 = off).
  - **Training, block swap + ring-buffer 8-bit optimizers**
    (`backend/core/training/base_trainer.py::_fused_backward_target_module`):
    block swap and `adamw8bit_ringbuffer`/`lion8bit_ringbuffer` now compose for
    LTX-2.3 (and other DiT archs without a `self.unet`); previously the fused
    backward path crashed on `self.unet is None`.
  - **Training, TREAD token routing** (`tread_enable`/`tread_drop_ratio`/
    `tread_start_block`/`tread_end_block`, `backend/core/training/ops/ltx2_ops.py`):
    drops/routes tokens through a reduced-token span (arXiv 2501.04765); the
    LTX-2.3 implementation is exact for its per-sample-scalar timestep (broadcast
    modulation) and gathers only `video_rotary_emb`. Only installs
    `Ltx2BlockLoopWrapper` for training when an AP3 feature (TREAD or BlockSkip)
    is enabled. Composes with block swap; mutually exclusive with BlockSkip.
  - **Weight-only INT8**: LTX-2.3 is in `RUNTIME_INT8_ARCHS`, so
    `unet_quantization: "int8"` converts the video DiT in place
    (`LTX2Mixin._ltx2_runtime_int8`, called at the top of ALL THREE generate
    paths — `_generate_txt2vid_ltx2`, `_generate_img2vid_ltx2`,
    `_generate_vidoutpaint_ltx2` — and before `_ensure_ltx2_swap_and_offload`,
    because the block offloader captures the blocks' Linear modules and the
    conversion replaces them; a live offloader raises a `RuntimeError`, not an
    `assert`). The image endpoints already refuse an LTX-2.3 model, so those
    three are the whole generate surface.
  - **Census, and what the DiT actually is.** Enumerated from
    `LTX2VideoTransformer3DModel` on the meta device: **1660 `nn.Linear`
    modules holding 18.9777 G 2-D parameters**, all 8-aligned (nothing lost to
    the GEMM-alignment filter). Selection with the arch policy
    (`skip_below_work_gate: True`): **1360 quantized / 300 skipped**; the 300
    hold 0.0362 G, i.e. **0.19%** of the DiT's Linear parameters, and 288 of
    them are the per-attention `to_gate_logits` projections whose
    `out_features` is 32, so the runtime gate (k>=2048, n>=1024) can never admit
    them at any `m` and they would always run the slower dequant path. The
    filter therefore costs almost nothing here (contrast Ideogram 4's 3.52% and
    Anima's ~9%). PROVENANCE: shape census + Anima's measurement on a matching
    shape class — **not** a timing run on LTX-2.3.
  - **34.33 G is NOT the DiT.** An earlier census over the whole published
    directory reported 34.3396 G of 2-D tensors and 99.1% gate-reachable. Split
    by component: `transformer` 18.9824 G, `text_encoder` 12.1855 G (Gemma-3 —
    `language_model.*` alone is 11.7653 G over **48 decoder layers**, plus a
    0.4158 G vision tower), `connectors` 3.1717 G, both VAEs and the vocoder
    ~0. **Only the DiT is quantized.** The bundled LLM is excluded
    STRUCTURALLY, not by a name heuristic: both enumerations walk the DiT
    module tree (offline: an `init_empty_weights` build; runtime:
    `named_modules()` of `pipeline.transformer`), and neither can reach a text
    encoder that is a different component object in a different directory.
    `text_encoder_quantization` is separately declared unsupported for ltx2.
  - **Keys are module paths.** Verified against the distilled 8-shard index:
    4186 checkpoint keys vs 4186 keys in a meta build from the same
    `config.json`, **zero difference in either direction**. So `EXPORT_LAYOUTS`
    uses the identity `source_transform` and an empty prefix — unlike FLUX.2
    (BFL remap) and Ideogram 4 (fused qkv).
  - **Loader**: LTX-2.3 is diffusers-DIRECTORY only (no single-file variant), so
    `ltx2/loader.py` censuses the `transformer/` component's shard HEADERS first
    (zero tensor bytes — the alternative is materialising 37 GB to find out),
    runs the census through `scaled_quantization_report`, and only for a SCALED
    quantized file rebuilds the DiT (`init_empty_weights` +
    `_swap_ltx2_quantized_linears` + `verify_quantized_swap` +
    `load_state_dict(assign=True)`) and hands it to `from_pretrained` as a
    pre-built component. A plain float8 CAST with no scales takes the untouched
    original path, which reads it correctly; scale-less int8 stays refused.
  - **Export**: `EXPORT_LAYOUTS["ltx2"]` writes `<root>/transformer/` and
    junctions/copies the rest of the pipeline root beside it — including the two
    loose FILES `model_index.json` and `transformer/config.json`, which
    `link_siblings` copies (directories are still junctioned). An `unwrap` hook
    exports the inner DiT when the generation path has left an
    `Ltx2BlockLoopWrapper` in `ltx2_components["transformer"]`.
  - **MEASURED COST: INT8 turns the coalesced block-swap path OFF.**
    `block_offloading._h2d_setup` builds one flat pinned CPU master per
    swappable block, which requires a SINGLE dtype across that block's Linear
    weights; a mixed set falls back to standard staging-buffer swapping
    (`"[BlockOffloader] H2D-only disabled: mixed Linear weight dtypes"`). An
    int8-converted LTX-2.3 block is int8 + e4m3 + bf16 by construction — the
    conversion is mixed on purpose (high-crest layers stay e4m3) and the 300
    below-gate Linears stay bf16 — so `h2d_only` is ALWAYS off after a
    conversion. This is the combination the feature targets (block swap is the
    standard mode for a 37 GB model), so the H2D win and the INT8 win do not
    compose: you get one or the other. Correct, not a bug — but not free, and
    not measured on LTX-2.3 (the mechanism is arch-independent; the dtype-set
    argument above is what is verified).
  - **Capabilities / LoRA / training**: `arch_capabilities` keeps
    `unet_quantization` listed unsupported (the FP8 values genuinely are) and
    carries `int8` in `ARCH_SUPPORTED_VALUES`, the krea2/ideogram4 treatment.
    ltx2 is also in `QUANTIZED_LINEAR_ARCHS`, which grants it `quantized_gemm`,
    so `quantized_gemm_mode` is threaded through all three video routes
    (`/generate/txt2vid`, `/generate/img2vid`, `/generate/outpaint/video`) and
    the resolved path is recorded as `fp8_gemm` in the video's metadata —
    `extract_fp8_gemm_info` now derives `<arch>_components` from that tuple
    instead of a hand-written map that had already gone stale for FLUX.2.
    `ltx2_adapter.iter_ltx2_lora_targets` uses `is_lora_wrappable_linear`, not
    `isinstance(x, nn.Linear)` — `Int8Linear` is not an `nn.Linear` subclass and
    the naive test drops every quantized target silently. `ltx2_ops
    .load_components` calls `disable_scaled_mm` + `disable_int8_mm` on the
    transformer, the text encoder and the connectors: training is dequant-only.
  - **LTX-2.3 now HAS a generation LoRA loader** (`70dad40c`,
    `core.models.ltx2.ltx2_lora`), on all three routes it serves
    (`/generate/txt2vid`, `/generate/img2vid`, `/generate/outpaint/video`).
    Before this it had a working training adapter and no generation loader at
    all, so a trained LTX-2.3 LoRA could never be used; the
    `arch_capabilities` entry declaring LoRA unimplemented is gone, since it
    produced a false "ignored" warning on a correct request. Targets come from
    the trainer's own iterator and are flattened forward into key space, so
    the two sides cannot drift. The trainer's feed-forward branch tested a
    predicate that EXCLUDES the wrapper class, so a wrapped slot vanished from
    the iterator — restore missed those targets and a second application would
    have wrapped the adapter's own branches.
  - **LTX-2.3 is on `CompositeAdapterLayer`.** Each target Linear is covered
    once by a composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two LTX-2.3 LoRAs over the same
    module SUM instead of the second being refused, in either selection order,
    each at its own strength; `lora_stacking_unsupported` is gone and
    `apply_lora_group` returns `(applied, unmatched)` rather than
    `(applied, unmatched, occupied)`. A single LoRA is bit-identical to the
    pre-composite loader (`torch.equal`, not a tolerance).
    `ltx2_lora.iter_lora_slots` is the single enumerator for load and unload,
    so restore iterates what is INSTALLED: the trainer's iterator, plus the
    installed composite roots found by `isinstance`, minus everything
    underneath one. That subtraction is load-bearing here rather than defensive
    — the trainer's feed-forward branch walks `ff.named_modules()` and only
    skips past a `LoRALinearLayer` subtree, so over a composite it descends and
    offers the adapter's own `lora_down`/`lora_up` as targets (measured, and
    pinned by a test). The exclusion is a prefix match against real composite
    paths, not a path shape, because `branches.<i>` collides with the index
    slots this architecture genuinely has (`to_out.0`, `ff.net.2`).
    **`_load_lora_ltx2` now restores unconditionally at its top**: the stacking
    refusal had been the accidental backstop for a wrapper that outlived its
    request, and this loader (unlike ACE-Step's) did not restore first, so
    without it a leak would silently sum into the next generation.
  - **LTX-2.3's block-swap offloader persists across generations** (it is
    torn down only by a change of `blocks_to_swap`), unlike FLUX.2's and
    MiniMax-H3's which are rebuilt per generation. That makes three
    interactions with LoRA load-bearing, all handled in
    `_ltx2_sync_block_swap_after_lora` / `_ltx2_invalidate_block_swap_caches`:
    - **Every offloader cache is invalidated on BOTH apply and restore.** The
      H2D masters hold module references and a flat layout; the standard
      swap's staging buffers are sized from the FIRST job list and then
      `zip`-paired with every later one. A wrap adds two Linears per target
      and renames the base to `.original_module`, so a stale list mispairs a
      buffer with a differently shaped tensor and drops every job past its
      end. Cost of the drop: rebuilding the H2D masters re-pins one flat CPU
      buffer per swappable block while the old ones are still referenced, i.e.
      a transient ~2x pinned host footprint on the first forward afterwards.
    - Masters built over the pre-LoRA tree are dropped so the next forward
      rebuilds them; otherwise adapters stay on the host while their block
      runs on GPU.
    - A LoRA covering only SOME swapped blocks makes them structurally
      unequal, which the coalesced H2D path asserts against, so that path is
      disabled for the generation with `ltx2_lora_h2d_disabled` naming the
      cost, rather than letting the assert fire mid-denoise.
    - **Under the composite the module set changes once per LoRA ADDED, not
      once per request.** Measured on the 2-block stub with the offloader's own
      selector (`linear_weight_dtypes`): 10 Linears per block bare, 30 with one
      branch, 50 with two; per-block relative path sets uniform at every stage,
      no weight enrolled twice, and the base at `<target>.original_module`
      exactly as under the old wrapper (so the swap's pairing key is unchanged).
      The reconciliation stays correct because it runs after the LAST file of
      the load loop and no forward runs in between, so per-file invalidation
      would buy nothing; what it must not become is per-request-and-cached.
      A second LoRA covering only SOME blocks is newly REACHABLE (it used to be
      refused as fully shadowed) and is exactly what the H2D uniformity check
      catches: measured footprints `[1920, 1280]` against `[1920, 1920]` for
      full coverage.
  - **Training, DiT-BlockSkip** (`blockskip_enable`/`blockskip_front`/`blockskip_back`,
    LoRA and full-parameter trainers only, arXiv 2603.20755): dual-stream
    (video + audio) folded-precompute — a no-grad full pass captures the
    skipped front/back blocks' residual, a grad pass runs only the middle
    blocks. Skipped blocks are gradient-starved (no retained backward
    activations), not optimizer-excluded. Requires `blocks_to_swap == 0`;
    mutually exclusive with TREAD and with stochastic-depth (`block_skip_rate`).
- **minimax_h3** — Joint video+audio generation (`t2va` from a prompt, `fl2va`
  from keyframes placed at named frames and/or an audio track the video is
  generated against, `ref2va` from an ordered list of image, video and audio
  references), plus temporal outpaint. Second video arch,
  loaded and routed separately from the image-model detection like ltx2. The
  denoise loop is repo-owned (`core/models/minimax_h3/h3_pipeline_ops.py`) —
  upstream ships a Modular pipeline only — over vendored, frozen model classes
  (`core/models/minimax_h3/vendor/`). Every number below is measured on an
  RTX 6000 Ada 48 GB (sm_89) with 93.6 GB RAM.
  - **Two schedules, two grids.** The loop steps the video rows on the shift-12.0
    sigma grid and the audio rows on the shift-3.0 grid, once per iteration —
    the diffusers reference shape, exact on each stream's own grid. (ComfyUI
    integrates the video grid alone and scales the audio velocity by
    `dσ_a/dσ_v` because its sampler knows one schedule; the two agree to first
    order, and that slope was verified against fp64 autograd. The design
    document specified the ComfyUI shape; the shipped code follows diffusers,
    and this row follows the code.) Conditioning rows are pinned for every step
    — `max(t_video, 0.999)` for visual anchors, `1.0` for audio references — and
    the loop only ever writes generated rows. Anchors are built slightly noised
    (`keyframe_noise_aug`), because the released model was trained that way and
    an exactly-clean anchor is off-distribution.
  - **A keyframe anchor addresses an exact pixel frame, and that is measured
    rather than documented.** The packed sequence's time axis is pixel-frame
    time: an anchor's rotary coordinate is `num_text_tokens + (5/3)·f` for any
    frame `f`, so `"first"` and `"last"` are two evaluations of one function and
    `build_packed_layout` takes an integer index (`h3_pipeline_ops.
    _anchor_rotary_time`; the two string branches are kept verbatim because
    `"last"` is numpy's pairwise sum and differs from `(5/3)·(T−1)` in the last
    float64 ulp). `POST /generate/img2vid` exposes it as
    `input_image_frame_index` / `keyframe_images` + `keyframe_frame_indices`,
    with `-1` meaning the clip's last frame after the `17n+5` snap;
    `last_frame_image` is a live alias for an anchor at `-1`.
    - **What was measured**, against a pre-registered criterion (argmin within
      ±2 frames of the requested frame, anchored min RMS ≤ 25, no-anchor
      control ≥ 60): an anchor at frame 60 of a 124-frame clip is the per-frame
      RMS argmin exactly, at **640×384** (min 6.47, control ≥ 73) and at the
      production canvas **1344×768** (min 4.69, control 77.19); three anchors at
      {0, 60, 123} each land on their own frame (per-anchor interior RMS 8.50).
      Anchors bind on the `ref2va` partition too when laid out from its
      post-reference rotary origin (min 11.27, control 67.43), with the image
      reference still binding (CLIP-image cosine −0.0179 against the control,
      +0.0004 outside the anchor's ±8-frame neighbourhood).
      **Replicated through the shipped route** at 640×384 × 124 frames, 6
      steps, one seed (12345): first/mid-60/last/3-anchor {0,60,123} all
      reproduce the harness's argmin-exact result (min RMS 6.44–7.05) and the
      no-anchor control stays far away (min 72.89); the `-1` sentinel and
      `keyframe_images`/`keyframe_frame_indices` resolve to the frames the
      design says they do (`keyframe_resolved_frames` in the response).
      Protocols, numbers and the one substitution it required (the no-anchor
      control has no `/generate/img2vid` request shape and used
      `/generate/txt2vid` instead, per that route's own refusal message).
    - **The scope of that measurement**, stated because it is narrower than the
      feature: one prompt family, seeds 12345/4242, **6 sampling steps** at both
      canvases (the shipped default is 20 — the anchor rows are never denoised
      at any step count, so the mechanism has no step dependence, but that is an
      argument, not a measurement), and video only.
    - **None of it is in MiniMax's model card**, which documents `fl2va` for
      zero, one or two input images at the first and last frame. These are
      properties of the released `fl2va`/`ref2va` weights, measured here;
      nothing asserts a future release preserves them. A request that places an
      anchor at an intermediate frame or sends more than two anchors returns one
      `minimax_h3_undocumented_conditioning` entry in `warnings[]` naming that
      scope, and the timeline control states the same sentence once.
    - **Placement is refused, not approximated, where it is unmeasured.**
      `/generate/img2vid` still answers 400 on a loaded `ref2va` checkpoint,
      because this endpoint carries no reference fields to lay anchors out
      after; the combination lives on `/generate/ref2vid`, whose
      `keyframe_images`/`keyframe_frame_indices` lay anchors after every
      reference block (measured to bind — see the anchor-and-reference
      measurement above). And `/generate/outpaint/video` still refuses a
      mid-timeline clip placement —
      its reason is that the outpaint SHAPE (a preserved clip anchored mid-span
      with exact preservation around it) is unmeasured, not that the
      architecture cannot address a frame.
    - **The geometry rule follows the frame, not the list position.** The anchor
      at frame 0 is stretched onto the canvas (it is the model's geometry
      anchor); every other anchor is aspect-preserving centre-cover-cropped.
      That is a change of rule from "the packed-first anchor is stretched", and
      it leaves video outpaint's own anchors untouched because they arrive
      already at `(width, height)` from `center_crop_resize_frames`.
  - **An uploaded audio track can drive the video (ia2v), whole clip only, and
    that is measured rather than documented.** `AUDIO_COND_TIMESTEP` is 1.0 and
    the forward process is `x_t = t·x0 + (1−t)·noise`, so an audio row supplied
    at t = 1 is **exactly clean** — the literal analogue of the outside of an
    i2i mask. The generated clip's own audio rows already sit on the target's
    rotary clock, so pinning the whole track needs **no layout change at all**:
    `build_packed_layout(pin_target_audio=True)` moves
    `num_condition_audio_rows` from 0 to every audio row, `build_row_timesteps`
    pins them, and `denoise` is left an empty slice to write. Exposed as
    `POST /generate/img2vid`'s `input_audio`.
    - **What was measured**, against the pre-registered A2 criterion (own-track
      flow-energy correlation beats the other track's in ≥ 3 of 4 arms;
      transient → nearest contact ≤ 2 frames for ≥ 8 of 12): at **1344×768 ×
      124 frames, 6 steps**, image + pinned track scored **4/4** and **12/12**,
      and pinned track with **no image at all** scored **4/4** and 9/12.
      Replicated **through the shipped
      route** at **640×384 × 124 frames, 4 steps**, two seeds × two synthetic
      transient tracks: image + track **4/4** own-beats-other (own r
      +0.347…+0.508, other −0.117…+0.014) and 11/12 transients within 2 frames;
      imageless **4/4** (own r +0.230…+0.585, other −0.148…+0.168), where the
      contact metric is reported as PARTIAL rather than as a pass — the blob
      tracker found the ball in under a quarter of the frames in both
      seed-12345 imageless arms, so only 2 of 4 arms produced a number at all
      (4 of 6 transients over those two).
    - **The scope of that measurement**, stated because a user will assume more:
      the tracks were **impulsive** — sharp broadband transients over silence,
      three per track. **Speech, pitch and timbre were not measured at all**,
      and nothing here says the model follows them. Video only; one prompt
      family; seeds 4242/12345; 4 and 6 sampling steps against a shipped default
      of 20; no run at 20 steps and no peak-VRAM figure for the C3 canvas (it
      was not captured — see the results note rather than assuming C0's).
    - **Whole clip only, and that is the row layout rather than a policy.**
      `num_condition_audio_rows` is a PREFIX count and the audio rows are
      CHANNEL-MAJOR, so pinning "half" of them pins one stereo channel's entire
      timeline, not half the clip in both channels. Partial-timeline placement
      needs the counts generalised to index sets (in the layout dict and in
      `build_row_timesteps`) plus its own measurement; it is refused with that
      reason, not approximated. The UI draws the lane full width and gives it no
      offset handles for the same reason.
    - **A short track is a 400, not a pad.** The required length is the clip's
      audio GRID — `round(T/24·40)` latents × 800 samples — or the video's own
      duration, whichever is longer (124 frames: 165 600 samples = 5.175 s
      against 5.167 s of video). Padding the remainder with silence would build
      a half-pinned, half-silent timeline, which is a shape nothing has
      measured. A longer track is trimmed to the clip, head-aligned.
    - **The output is the SOURCE waveform, not a decode.** The pinned rows are
      never written, so decoding them would only round-trip the upload through
      the audio VAE; `trim_audio_to_video` slices the uploaded samples instead.
      That exactness is of the HANDOFF, and it is asserted by test rather than
      measured: the mp4's audio is **AAC** (`utils/video_utils.py`, as it is for
      a generated soundtrack), so A2's "sample-for-sample" clause is not
      measurable in the file and was rescoped. What the file shows instead, over
      the eight C3 runs: alignment exact at lag 0, RMS deviation 0.0010 (track
      B) / 0.0195 (track A, whose deviation sits inside a full-scale broadband
      impulse) against **0.060 versus the other track**, digitally silent
      stretches preserved as exact zeros, and the decoded audio identical across
      seeds and across the imageless/keyed cases — one hash per uploaded file,
      which generated or decoded audio could not be.
    - **The noise draw is unchanged.** All three draws happen in the recorded
      K0.6 order and the audio draw is DISCARDED after the fact, so the video
      noise is bit-identical to a free-audio run at the same seed. This is kept
      **by construction**, not measured live (C0 recorded the same disposition):
      `minimax_h3_ia2v_test.test_the_draw_is_structurally_unconditional` reads
      the shipped function's AST and fails if the draw acquires a conditional
      ancestor, if its arguments mention the track, if anything else in the
      function draws from the request generator, or if the substitution stops
      following the draw. It was validated against the mutant it names (skip the
      draw when the track is pinned, draw video/condition noise separately),
      which fails it.
    - **`input_image` is not required with a track.** The design assumed it was
      and the assumption was wrong: the original ia2v probes had no keyframe at
      all, and pure a2v passes the same criterion. `/generate/img2vid` therefore
      accepts `image`, `input_audio`, or both, and refuses only a request that
      uploads no media (which is `/generate/txt2vid`). `image` stays required on
      LTX-2.3, whose image-to-video pipeline has no other conditioning input.
    - **None of it is in MiniMax's model card.** A request that sends
      `input_audio` returns one `minimax_h3_undocumented_conditioning` entry in
      `warnings[]` — the same entry placement uses, folded together so a
      request that does both is warned once — and the control states the scope
      in one sentence, including that richer audio is unmeasured.
  - **No CFG and no negative prompt, structurally.** Guidance is distilled into
    the weights: there is no unconditional branch and the sampler takes no
    guidance scale, so a step is one forward pass. Both keys stay in the shared
    video request schema and are **accepted-and-warned**, never a 400 — and the
    warning fires only on a **non-default** value, because the frontend always
    sends a full parameter object. `check_arch_capabilities` is passed the
    RESOLVED per-arch video defaults for exactly that reason
    (`api/arch_capabilities.py`, `api/param_defaults.video_defaults_for_arch`);
    the same fix retroactively makes LTX-2.3's video-key warnings honest.
  - **Frame geometry is a hard grid, and there are two different floors.** Valid
    lengths are `17n + 5`; `latent_frames(T) = ceil(T/17)*5 − 3` for `T ≥ 2`
    (`1` at `T = 1`, the spatial-only image-conditioning path). `T = 5` is on the
    grid but **cannot be decoded** through the multi-chunk path — that floor is
    **22 frames / 0.917 s**. `T = 1` is the one exception: `_decode` special-cases
    a lone latent frame (mirroring `_encode`'s own `T = 1` branch) and decodes it
    directly, bypassing the chunk-walk — this is the still-image request
    (`TemporalSpec.allows_single_frame`, see below), not a smaller version of an
    ordinary clip. The production floor is **124**; there is **no enforced
    maximum** — `max_frames` is `None`. **362 is `trained_max_frames`, an
    ADVISORY (not enforced) top**: ComfyUI's node states the trained range as
    "~124–362, longer is untested"; 362 = 17·21+5 = 15.083 s is the grid point
    at that stated top (an earlier version of this bound used 345 =
    17·20+5 = 14.375 s — the largest grid point *below* 15 s, read off the
    README's "output 4–15 s" prose as a strict ceiling — which undersold
    ComfyUI's own stated top by one grid step; 362 is the correction, not a
    relaxation). 362 is not a hard limit: RoPE is computed on the fly (no
    learned position table, no mask, no baked sequence literal), so nothing
    structural stops a longer clip — only the 17n+5 grid is structural. A
    request past 362 is accepted and generated; it only gets an unconditional
    `warnings[]` entry stating the length is untested (no env gate needed to
    reach it, unlike the smoke-side `SUSHI_TEMPORAL_SMOKE` floor override,
    which still exists). An
    invalid `num_frames` (off-grid, or below the 124 floor) is snapped UP to
    the next valid length with a `warnings[]` entry naming the rule — which is
    what the model's own `align_num_frames` does, so a snap never drops
    requested content — **except `num_frames = 1`**
    (`TemporalSpec.allows_single_frame = True`), which is left exactly as sent:
    a still-image request, exempt from the 124 floor entirely (still gets an
    unconditional `warnings[]` entry stating it is below the trained range),
    with `audio_enable` forced to `false` server-side. `POST /generate/txt2vid`
    is currently the only route this reaches (`is_still_image_video_request`,
    `api/generation_utils.py`).
    **fps is fixed at 24** and a different `frame_rate` is forced back with a
    warning. All of this is declarative in `MINIMAX_H3_TEMPORAL`
    (`core/models/components/wiring.py`), read by route validation, bucketing,
    the video loader, the clip-cache key and the `video_constraints` block of
    `GET /schema/arch-capabilities` — there is no `if arch ==` in shared code.
  - **The T=1 decode has an optional, higher-fidelity VAE.** The base video
    VAE's own T=1 branch (`AutoencoderKLMiniMaxH3._decode`) is measured 14-18
    dB PSNR below a second, independently fine-tuned checkpoint trained
    specifically for T=1 reconstruction
    (`minimax_h3_t1_image_vae_step1597.safetensors`, from
    `https://huggingface.co/Mamad8/MiniMax-H3-Image-VAE`; measured at 512x512
    fp16, production normalization, encode/decode through the real production
    pipeline (`h3_pipeline_ops.encode_visual_condition`/`decode_video`), 9
    test images — 5 synthetic patterns plus 4 real generated PNGs from
    `outputs/`). Both load through the
    same `AutoencoderKLMiniMaxH3` class. This checkpoint is OPTIONAL and not
    part of the official release: `detect_minimax_h3_layout`/`_layout_from_root`
    resolve it into an `image_vae` layout/component slot
    (`MINIMAX_H3_IMAGE_VAE_PATTERNS`, `backend/core/models/minimax_h3/loader.py`)
    that is never in the required-component check, so every install without
    it keeps loading exactly as before; a PRESENT but malformed file degrades
    to `image_vae = None` (logged) rather than failing the whole model load.
    Adds ~5.2 GB host RAM to every H3 load when the file is present, including
    training and geometry-probe loads that never decode a frame — there is no
    lazy-load, so a host RAM budget that assumes the pre-image-VAE footprint
    needs revisiting once this file is installed. `select_minimax_h3_decode_vae`
    (`backend/core/pipeline_backends/minimax_h3.py`) prefers `image_vae` for a
    `latent_frames == 1` decode when the install has it and its embedded
    contract metadata (`h3_t1_format`, `h3_t1_output_slice`) matches this
    build's `frame_pre_padding`; otherwise it falls back to the video VAE and
    emits ONE `warnings[]` entry (`minimax_h3_still_image_default_vae_fallback`)
    stating the measured gap. Any `latent_frames != 1` (ordinary video) request
    always decodes through the video VAE and never triggers this warning. The
    Mamad8 model card states only "the applicable MiniMax H3 license and
    terms," with no further concrete license text.
  - **`num_inference_steps` counts sigma GRID POINTS, so N steps = N−1 model
    evaluations**, and the vendored scheduler refuses `N = 1`. The minimum is
    validated at the route next to the geometry check, because leaving it to the
    sampler turned a bad request into an HTTP 500 that had already paid for a
    full text encode. **There is no official step count for this model**: MiniMax
    publishes none (their reproducible scripts are HTTP calls to their own server
    and expose no sampler knobs) and the 50 in the diffusers examples is that
    library's generic template default. The shipped 20 is a **community
    baseline** and is described as exactly that everywhere it is user-visible
    (`VIDEO_GEN_ARCH_OVERLAYS["minimax_h3"]`).
  - **Shipped weight formats, and why.** The released checkpoints are the
    "pruned" variant: they carry **no `time_embedder.*` keys at all** and instead
    an `adaln_t_table [1025, 8]` buffer plus per-block `adaln_proj.linear` of
    width 8. Upstream diffusers implements only the full-modulation AdaLN, so the
    curve lookup was **ported from ComfyUI** (Apache-2.0, attributed) into the
    vendored transformer and is **bitwise identical** to ComfyUI's lookup on all
    1025 grid points, all 1024 midpoints and the endpoints (K0.2). Two traps the
    loader honours: the SiLU is **baked into the table** (applying it again is
    silently wrong) and `adaln_proj` runs in fp32. The transformer config is
    therefore **synthesised from the file's own header**: the published
    `transformer/config.json` describes the full-modulation variant and must not
    be applied to a pruned file. The generation file is `*_pruned_fp8_scaled` (21 GB,
    weight-only FP8): its 200 quantized tensors become **300 live `Fp8Linear`
    modules** because the loader splits each fused qkv (both counts are printed
    on load; quote them rather than deriving one from the other).
  - **Two opposite QKV conventions in one distribution.** The DiT single file is
    already `[q|k|v]` CONTIGUOUS and must NOT be de-interleaved (this contradicts
    the upstream conversion script's premise); the video VAE decoder's `to_qkv`
    IS per-head interleaved and MUST be. Both were discriminated by measured RoPE
    row-norm signatures. Getting either backwards produces a model that loads
    perfectly and generates noise. Also at load: SwiGLU halves are swapped
    (`[gate; up]` → `[hidden; gate]`), the audio VAE's pre-folded weight norm is
    removed from 172 modules first (else 268 missing / 134 unexpected keys), and
    a three-rule prefix rewrite maps the text encoder onto transformers'
    `Qwen3VLForConditionalGeneration` with exactly two missing keys
    (`lm_head.weight`, `model.language_model.norm.weight`), neither of which the
    layer-50 read uses. All four component loads pass through
    `models/common/quantized_checkpoint_guard` before any tensor is installed.
    The DiT loader accepts only the released `int8_tensorwise` ConvRot contract
    (groupsize 256); unsupported declarations and quantized TE/VAE files remain
    refused rather than silently mis-loaded.
  - **W8A8 is off for the whole architecture, permanently for this file.** The
    fp8 sidecars are per-tensor SCALARS (broadcast at load, not the
    `(out_features,)` vector `Fp8Linear` expects); 50 of the 200 quantized
    tensors — exactly the 50 `mlp.fc2` — carry
    `{"format":"float8_e4m3fn","full_precision_matrix_mult":true}`, i.e. the
    writer declares their product must not be computed in fp8; and the other 150
    carry an `input_scale` this repo's `Fp8Linear` does not read. The loader
    therefore calls `disable_scaled_mm` over the whole DiT, which outranks the
    `SUSHI_FP8_SCALED_MM` env flag and the `quantized_gemm_mode` request alike, so
    `"w8a8"` is accepted and resolves to dequant with a `quantization_fallback`
    warning naming the resolved path. `minimax_h3` is in `QUANTIZED_LINEAR_ARCHS`
    (hence its LoRA target predicate goes through `is_lora_wrappable_linear`, not
    `isinstance(x, nn.Linear)`, which would silently drop all 300 `Fp8Linear`
    targets) but deliberately **not** in `RUNTIME_INT8_ARCHS`: the shipped DiT is
    already quantized, so there is no unquantized transformer to convert. The
    reason is recorded in `ARCH_QUANT_POLICY["minimax_h3"]` rather than left as an
    absence.
  - **Packed W4A8 checkpoints use a separate runtime contract.** Their 200
    source Linears are packed INT4 plus FP8 group scales, FP32 channel scales,
    a 16-entry codebook and ConvRot metadata. QKV expansion produces 300 live
    `W4A8Linear` modules. The loader applies the same output-row split or
    SwiGLU half-swap to every row-indexed sidecar and executes them through
    Comfy-Kitchen 0.2.28 without expanding the stored weights to BF16. Inference
    uses its packed operator; LoRA backprop dequantizes only the live layer for
    an autograd-visible `F.linear`. ReLoRA is refused because merging a dense
    delta into packed W4A8/FP8 storage requires format-specific requantization.
  - **INT8 ConvRot checkpoints retain rotated weights.** Their 200 source
    Linears carry per-output-row FP32 scales and exact `.comfy_quant` markers;
    QKV expansion produces 300 live `ConvRotInt8Linear` modules. Inference uses
    Comfy-Kitchen's online input rotation without reconstructing a dense BF16
    weight. The autograd path un-rotates only the live layer so LoRA input
    gradients remain correct. The marker stays in module state so the rotation
    contract cannot be silently lost.
  - **Quantized inference, API-verified** (640x384x124, two schedule points =
    one model evaluation, seed 12345, Flash Attention, audio decode off):

    | checkpoint | denoise | denoise peak | recorded operator |
    |---|---:|---:|---|
    | FP8 scaled | 6.901 s | 21.265 GB | `dequant` |
    | W4A8 mixed | 3.923 s | 13.394 GB | `w4a8_int8(comfy-kitchen)` |
    | INT8 ConvRot | 2.351 s | 21.266 GB | `convrot_int8(comfy-kitchen)` |

    W4A8 saves 7.871 GB because it stores 4-bit weights. ConvRot and FP8 both
    store 8-bit weights, so their equal resident footprint is expected; the
    ConvRot win is its fixed online-rotation GEMM rather than lower weight bits.
    All three gallery rows recorded `attention_backend=flash`, proving the
    global/per-request backend reaches the H3 attention conduit.
  - **Quantized ref2va outpaint stays proportional to packed rows.** Extending
    a 124-frame 640x384 clip by a 124-frame generated span produced 19,920
    packed rows, including 9,120 conditioning rows. W4A8 peaked at 15.176 GB,
    only 1.782 GB above its target-only run; FP8 peaked at 23.048 GB, 1.783 GB
    above target-only. The former ~60 GB behaviour is not reproducible after
    keeping the source reference on the requested canvas instead of upscaling
    it to the reference model's maximum canvas.
  - **Generation, measured** (seed 0, the official t2va prompt, `num_frames=124`,
    20 steps = 19 evaluations, fp8 DiT resident, no block swap, one discarded
    warm-up then the median of 3 runs, driven through
    `POST /generate/txt2vid` on **native SDPA** — no attention backend was
    registered yet at that point):

    | point | median wall | text encode | denoise | s/eval | decode | peak VRAM |
    |---|---|---|---|---|---|---|
    | 960×544×124 | **431.5 s (7:12)** | 27.5–33.3 s | ~353 s | 18.6 | ~20 s | **24.25 GB** |
    | 1344×768×124 | **1052.5 s (17:32)** | 33.8–36.8 s | ~939 s | 49.5 | ~38 s | **28.73 GB** |

    The text-encode peak (1.85 GB) is canvas-independent by construction. The
    denoise peak is ~21 GB of resident fp8 weights plus a transient of ~3.2 GB
    and ~7.7 GB respectively. The shipped default canvas is 1344×768×124 and is
    not capped.
  - **Attention conduit, measured** (960×544×124, 20 steps, same protocol, one
    process, the backend that actually ran read off the conduit's own log line):
    flash **−13.7 % wall / −14.9 % denoise**, sage **−18.9 % wall / −23.3 %
    denoise**, both against native SDPA. Peak VRAM is 23.04 GB for all three —
    the peak is resident weights plus packed-sequence activations, not the
    attention workspace. **The default is still `normal` (native)**: sage is an
    INT8 kernel and flash-2 reassociates the softmax accumulation, and that phase
    measured speed, not image quality.
  - **Block swap costs no measurable step time here** (same point, sage
    throughout): `blocks_to_swap` 25/50 → **14.52 GB peak (−37 %)**, 40/50 →
    **9.07 GB (−61 %)**, with every denoise figure — swap and no-swap — landing
    inside the 300.7–313.1 s no-swap spread. At ~15 s per model evaluation the
    PCIe transfer hides completely. It stays **opt-in and off by default**,
    because the DiT fits resident at both registered canvases. `h2d_only` is
    deliberately off: a block mixes `float8_e4m3fn` `Fp8Linear` weights with a
    float32 `adaln_proj.linear`, so the coalesced flat master would be refused for
    mixed dtype anyway. The offloader is built and torn down **per generation**,
    because the DiT leaves the GPU at the end of every generation (the video
    VAE's 36-layer ViT decoder and the DiT do not fit together).
  - **FBCache is opt-in approximate acceleration with H3-specific guards.** The
    first implementation used one global mean over every generated video row,
    allowed unlimited hit chains and protected no tail step. At thresholds
    0.08/0.12/0.20 it skipped 42%/63%/84% of evaluations and changed the
    same-seed trajectory substantially (best LPIPS 0.263 / SSIM 0.656), although
    blind re-review of the 0.08 clips found no subject loss, freeze, black frame
    or structural collapse. The restored path keeps the public threshold and
    warmup controls but adds three fixed safety rules: max-per-latent-frame
    relative-L1 must also pass, at most two consecutive hits are allowed, and
    the final evaluation always runs. The indicator excludes reference/keyframe
    rows; a hit reuses the entire packed-state residual so video and audio share
    one decision. It is disabled with Block Swap and Spectrum. `0.08` is the
    recommended safe starting threshold; the shared UI default `0.12` is more
    aggressive on H3. LPIPS/SSIM are trajectory-distance diagnostics for this
    explicitly approximate option; release evaluation first rejects integrity
    failures, then uses blind prompt/motion/consistency review against speed. A
    640x384x124, 20-step W4A8 + Flash smoke at threshold `0.08` reduced denoise
    from 62.689 s to 46.631 s (25.6%) while retaining SSIM 0.9912, PSNR 39.33 dB
    and LPIPS-Alex 0.0175 mean / 0.0240 max across all 124 decoded frames.
  - **Spectrum/SFF is opt-in approximate acceleration.** The H3-owned denoise
    loop forecasts final video and audio velocities with two forecasters on one
    shared anchor schedule; a forecast skips the whole transformer call while
    both schedulers still advance. At 640x384x124, 20 steps, W4A8 + Flash
    Attention, 11 actual forwards plus 8 forecasts cut denoise from 62.481 s to
    36.884 s (41%). Same-seed LPIPS 0.325 and RGB SSIM 0.671 record substantial
    trajectory divergence, but a visual re-review found the requested red cube,
    dark background and continuous slow rotation intact, with no black frame,
    freeze, subject loss or geometry collapse. The 18-forward/1-forecast arm
    measured LPIPS 0.259 / SSIM 0.770 and saved only 2.468 s, so it is coherent
    but not a useful Pareto point. LPIPS/SSIM remain diagnostics for same-seed
    reproducibility, not a quality veto for an explicitly approximate mode.
    Release evaluation uses hard integrity failures first, then blind prompt
    adherence, subject consistency, temporal coherence and usability
    non-inferiority against the speedup. Spectrum defaults off and is mutually
    exclusive with block swap: a skipped forward cannot service the offloader's
    per-block prefetch rotation.
  - **The video VAE's tiling policy is load-bearing, not a memory knob.** With
    the same weights and the same input, flipping only the shipped tiling flags
    moved the **latents by rel-RMS 0.355** (384×384) / **0.0952** (640×384) and
    the **decode by rel-RMS 0.212**. The policy is therefore PINNED in the loader
    (`MINIMAX_H3_VAE_TILING_POLICY`, 256 px tiles / 64 px overlap), reported in
    the component dict, and is **part of the training clip-cache key**
    (`LatentCache.compute_clip_hash(..., tiling_policy=...)`) so cached latents
    cannot silently disagree with what generation produces. It is **not** the
    user-facing `vae_tiling` generation parameter and must never be wired to it:
    that one trades peak VRAM, this one changes the output. Any A/B on this VAE
    has to hold tiling fixed or it measures tiling instead of the thing under
    test — which is how the fp16-vs-fp32 decode comparison was run: fp16 weights
    are **77.74 dB PSNR / 2.764e-04 rel-RMS** against fp32 weights on a real
    decode (2.2 s / 5.19 GB vs 7.3 s / 13.33 GB), so fp16 is the shipped dtype.
    Still open and not claimed: upstream keeps fp32 weights under
    `torch.autocast(float16)`, which is a different computation from casting the
    weights, and that comparison has not been run.
  - **A SushiUI-trained MiniMax-H3 LoRA is loadable at generation for the
    first time** (`9aed62ab`). The generation loader parsed only the ComfyUI
    key convention and documented dropping the SushiUI one, so a LoRA trained
    here matched ZERO targets and silently did nothing. The native convention
    (`lora_unet_transformer_blocks_<N>_*.lora_down.weight`) now parses too,
    with its leaf table derived from `minimax_h3_adapter`'s own `_ATTN_LEAVES`
    / `_FF_LEAVES` constants so the two sides cannot drift. The fused-QKV
    split, the `fc1` half swap and the ComfyUI scaling are unchanged.
    - **Alpha resolution consults file metadata on the NATIVE path only.**
      ComfyUI checkpoints bake their effective scale into `lora_B` as a flat
      multiplier and drop alpha, so applying a metadata alpha ratio there
      would attenuate them a second time. The real turbo checkpoint escapes
      that today only because its `ss_network_alpha` reads `"Dynamic"` and
      fails to parse.
    - A wrong-partition LoRA was documented as a hard refusal but its error
      was caught by a blanket handler and downgraded to a warning; the whole
      staging phase also sat outside the `try`, so a refusal or an
      out-of-range block-skip left the model wrapped and GPU-resident. A
      declared `fl2va`/`ref2va` mismatch now really refuses, carrying
      `minimax_h3_lora_variant_mismatch` (the retired
      `minimax_h3_lora_not_found`, `minimax_h3_lora_targets_unresolved` and
      `minimax_h3_lora_load_failed` codes are gone; the shared
      `lora_not_found` / `lora_load_failed` / `lora_incompatible` /
      `lora_partial` taxonomy replaces them).
      A native stem missing one of its halves was dropped without a word.
    - The existing conversion test builds a 50-block stub needing tens of
      gigabytes, so the new behaviour is covered by a cheap 3-block file
      (`backend/tests/minimax_h3_lora_apply_cheap_test.py`) instead.
  - **MiniMax-H3 is on `CompositeAdapterLayer`.** Each target Linear is covered
    once by a composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two MiniMax-H3 LoRAs over the same
    module SUM instead of the second being skipped, in either selection order,
    each at its own strength; `lora_stacking_unsupported` is gone along with
    `apply_lora_group`'s `shadowed` out-parameter. That holds across the two key
    conventions as well — a fused-QKV ComfyUI file and a SushiUI-trained one
    resolve to the same vendored targets and add branches beside each other. A
    single LoRA is bit-identical to the pre-composite loader (`torch.equal`, not
    a tolerance). Gates in
    `backend/tests/minimax_h3_lora_roundtrip_cheap_test.py`.
    - **The branch stays a `MiniMaxH3LoRALinearLayer`.** This architecture's
      forward runs WITHOUT `torch.autocast` and needs that subclass's per-call
      activation cast; the composite drives every branch through `forward_delta`
      and never inspects its class, which is what makes the mixed algebra work.
    - **Target enumeration is KEY-DRIVEN, not a tree walk.** Both
      `apply_lora_group` and `restore_originals` resolve the CHECKPOINT's own
      module paths through `minimax_h3_adapter._resolve_leaf`, so they cannot
      disagree about which slot a target lives in, and neither Anima's
      path-shape collision nor LTX-2.3's descend-into-the-composite trap has an
      analogue here. Restore is driven by what is INSTALLED at each recorded
      path, so a second unload is a no-op. `_resolve_leaf` already returns an int
      slot for `attn.to_out.0` / `ff.net.2`, which `set_module_slot` handles.
    - **The branch carries the scale-DEFINING pair, not its own tensor rank.**
      `normalise_lora_state_dict` now emits `alpha` and `scale_rank` alongside
      `scale_ratio`, and `apply_lora_group` writes that pair onto the branch, so
      `add_branch(..., strength=)` recomputes `alpha / scale_rank * strength` —
      bit-identical to the `scale_ratio * strength` it replaces, because it is
      the same division and the same multiply. Using the branch's own rank would
      be wrong after a COMPACT qkv split, where the ratio belongs to the fused
      stem and the piece's rank is smaller (module docstring, (c)).
    - **Alpha precedence is unchanged and still branch-dependent**: comfy is
      per-key `.alpha` then rank and never the file's metadata (those
      checkpoints bake a flat multiplier into `lora_B`); native is per-key, then
      file metadata, then rank.
  - **Adoption makes `lora_wrapped_count` non-zero for MiniMax-H3 for the first
    time, and nothing consumes it.** `MiniMaxH3LoRALinearLayer` is deliberately
    absent from `_ADAPTER_WRAPPER_CLASS_NAMES`, so the count was zero however
    many modules a LoRA wrapped; a composite root is counted, so it is not any
    more. Both readers of that count — `quantize_linears_in_place`'s
    `LoraWrappedError` and `apply_runtime_int8_quantization`'s pre-flight, the
    latter being the former's only non-test caller — sit behind
    `RUNTIME_INT8_ARCHS`, and `minimax_h3` is not in it (its FP8/W4A8 Linears
    come from the CHECKPOINT, swapped in by the loader, and `swap_linears_to_w4a8`
    runs at load time, long before any per-generation LoRA wrap). So no refusal
    newly fires; the count and the absence of a consumer are pinned together in
    the gate file, because it is that pairing rather than either half that makes
    the adoption safe here.
  - **MiniMax-H3 block swap, measured on the 3-block stub** with the offloader's
    own `linear_weight_dtypes`: 6 Linears per block bare, 18 with one branch, 30
    with two; per-block path sets uniform at every stage, nothing enrolled twice,
    and the base at `<target>.original_module` exactly as under the old wrapper.
    Neither the composite nor `MiniMaxH3LoRALinearLayer` ends in `Linear`, so the
    offloader's `endswith("Linear")` selection never sees the wrapper itself. The
    rank-variation warning (`minimax_h3_lora_rank_varies_with_block_swap`) is
    unchanged; it is computed per FILE, so two stacked files whose ranks differ
    from EACH OTHER do not trip it — and do not need to, since the branches sit
    at different paths (`branches.0` / `branches.1`) and pair per path.
    Non-uniformity across blocks is a PRE-EXISTING hazard rather than one
    adoption creates: a LoRA covering only some blocks already produced unequal
    per-block sets before this change (measured on the stub: 18/6/6 for a single
    block-0-only file), and stacking merely lets a second such file do it too
    (30/18/18). Not fixed here.
  - **LoRA training** (`arch/minimax_h3.py` + `ops/minimax_h3_ops.py` +
    `adapters/minimax_h3_adapter.py`). Targets are the per-block attention
    projections (`to_q/to_k/to_v/to_out.0`) and the SwiGLU FFN linears
    (`ff.net.0.proj`, `ff.net.2`) across all 50 blocks — **300 modules /
    83.1 M trainable parameters at rank 16** (measured; that this equals the
    number of live `Fp8Linear` modules is a coincidence of 6 leaves × 50 blocks,
    not the same set). Permanently excluded,
    with reasons, not deferred: the modality I/O heads
    (`proj_in`/`audio_proj_in`/`proj_out`/`audio_proj_out`, structurally
    load-bearing for the packed-sequence split), the 2-layer `token_refiner`
    (its output conditions both modality heads and upstream documents no training
    formulation for it), and AdaLN (a frozen table plus a projection). Measured on
    the registered matrix (batch 1, gradient checkpointing, fp8-resident base with
    dequant inside the forward, AdamW lr 1e-4): **384×640×22 → 5.15 s/step median
    and 23.08 GB peak** over a 100-step run (a single step measured 22.45 GB
    peak / 4.9 s), and all four registered cells fit — 384×640×39 8.63 s /
    24.11 GB, 512×768×22 7.93 s / 23.89 GB, 512×768×39 14.47 s / 25.63 GB. Cost
    is close to linear in packed-sequence length (~2.9 ms per row per step,
    ~+0.53 GB peak per 1000 rows). No memory-escalation rung was needed;
    gradient checkpointing is what makes dequant-in-forward affordable, and the
    two together are the load-bearing interaction. A 100-step numerics smoke on
    identical repeated inputs produced no non-finite value, no dead block group,
    and loss −20.95 %; a saved adapter reloaded onto a freshly built model
    reproduced the pre-save forward **bitwise**.
  - **`audio_loss_weight` (default 1.0) is a joint objective, not a mixing
    knob.** H3 is one stream: every LoRA-targeted weight is shared by the audio
    path, so a video-only objective still moves audio behaviour. The loss is
    `video_mean + audio_loss_weight * audio_mean` with each modality's velocity
    MSE averaged over tokens, channels and samples **before** weighting, so the
    weight's meaning does not depend on the ~20× difference in row counts. 1.0 is
    what the design's pre-registered three-regime experiment selected (200 steps
    per regime, fixed dataset, fixed evaluation draws): joint real-audio loss
    reached a held-out VIDEO loss 0.44 % better than the video-only regime
    (inside its "not worse by 2 %" bar) while its held-out AUDIO loss was 19 %
    lower. `0.0` reproduces a video-only objective and is exposed because a
    dataset whose audio is voiceover, music or editing artefacts is a real case.
  - **The per-modality split of that combined loss is charted, not just the
    total.** `train_step` logs `h3_video_loss`, `h3_audio_loss` and
    `h3_audio_present` (the batch fraction that carried a real audio track
    rather than the zero-weighted fallback) through the extra-metrics
    mechanism (`metric_registry.EXTRA_METRIC_DEFS`, `WS_PROTOCOL.md`), not as
    DB columns — a flat-zero `h3_audio_present` explains a flat-zero
    `h3_audio_loss` instead of leaving it mysterious. A standalone
    `item_type=="audio"` dataset item has no encode path on a video arch (its
    audio comes from a paired video item's own track) and is refused at
    trainer setup, before any GPU work, rather than failing mid-run on a PIL
    "cannot identify image file" error; the guard is generic over both video
    archs. Short end-of-clip audio windows carry a row-level validity mask, so
    batch-shape padding is not supervised as real silence.
  - **Aligned Full fine-tuning is experimental** through
    `MiniMaxH3AlignedFullParameterAdapter`. The shared pre-load contract requires
    an unquantized DiT, train_unet enabled, frozen text/image encoders,
    paired_spatial and a bundled target RGB codec. Fresh bases require a VAE
    swap; native aligned bundles restore their codec and bridges. The official
    dense DiT is 20.1 B parameters. One API training step, caption/latent encoding
    and bundle/optimizer save passed on a 48 GB GPU with block swap and fused
    8-bit updates. GPU optimizer resume and recognizable-object generation
    remain unaccepted. ReLoRA remains refused. See
    `docs/guides/VAE_SWAP_MIGRATION_DESIGN.md` for the measured boundaries.
  - **Training clips use the grid, not the production bounds.** Default clip
    lengths are `(22, 39)`; bucketing validates against the grid plus the 22-frame
    decodable floor, so a short training bucket is not a violation of the
    124-frame production floor (there is no enforced maximum; 124–362 is the
    DOCUMENTED, advisory-only generation range). Clip sampling on this arch is
    **timestamp-based** because
    `fps_fixed` is set — target frame *i* is the source frame nearest
    `start_time + i/24`, and the audio window is cut by the same timestamps, so
    A/V stay aligned by construction. The clip-cache key carries `source_fps`,
    `target_fps`, `resample_policy`, `start_time`, the tiling policy and an audio
    prep version; LTX-2.3's legacy seven-argument keys are byte-identical to
    before.
  - **Image datasets train natively at `T_lat = 1`, and the transfer to video is
    unvalidated.** A still is encoded as a 1-frame clip
    (`ops/minimax_h3_ops.vae_encode`: `[-1,1]` → ImageNet-normalised `[0,1]`,
    posterior **mode**, `[1, 24, 1, H/16, W/16]`) and goes through the same 5-D
    `train_step` as a clip. `_pixel_frames_for` returns 0 pixel frames at
    `T_lat = 1`, so a still carries **0 audio rows** rather than the 74 the
    17n+5 grid inversion produced, and the audio term is the exactly-zero branch.
    Measured facts: a `T = 1` encode and latent frame 0 of a real 22-frame clip
    agree to rel-RMS 0.0005 with per-channel correlation 1.0000 (the encoder is
    causal with `frame_pre_padding = 3` and `temporal_compression_ratio = 4`, so
    latent frame 0 is a function of pixel frame 0 alone); `n_aud = 0` survives
    the DiT forward, with finite loss and finite nonzero gradients in all five
    block groups; 384×640 `T_lat = 1` costs **1.06 s/step and 23.75 GB peak**
    against 4.36 s / 25.01 GB for `T_lat = 7` in the same process — 4.1× cheaper
    in time and 1.25 GB lower, because the resident base and the per-forward FP8
    dequant dominate and neither scales with sequence length. **Not measured:**
    whether a stills-trained LoRA transfers to `t2va`/`fl2va` output, and whether
    it reduces motion. At inference the
    video block is always `T_lat ≥ 7`, so a `T_lat = 1` block is a 304-row
    sequence where training on clips is 1818 rows; whether attention behaves
    comparably at that length is untested.
  - **`audio_enable=false` is H3-specific**: it skips the audio VAE decode and
    the mux. The audio rows still ride the packed sequence and still influence
    video through self-attention, and the flag does not perturb the noise draw
    order (one draw per visual condition in packed order, then the video noise
    as a 5-D latent, then the audio noise directly in ROW layout — drawing it
    per-channel and permuting gives different numbers from the same seed) —
    verified by hash for t2va, fl2va with 1 and 2 keyframes, and
    `audio_enable=False`. On
    LTX-2.3 the same flag only discards audio after the pipeline returns it.
    H3's audio is not independently addressable, so `/generate/txt2aud` refuses
    an H3 model with that reason rather than the generic "no ACE-Step model".
  - **The conditioner's vision path owes `Qwen3VLModel.forward` three things**,
    and a hand-written decoder loop drops two of them by default: the merged
    vision rows scattered into the embeddings at the `<|image_pad|>` /
    `<|video_pad|>` placeholders; **deepstack**, three intermediate tower feature
    maps ADDED to the visual rows after each of the first decoder layers; and
    **mrope**, the 3-D `(t, h, w)` positions `get_rope_index` builds for a
    sequence containing a vision block, in place of `arange`. All three are
    implemented in `h3_pipeline_ops.encode_prompt`. **Omitting either of the last
    two produces finite, correctly-shaped and silently wrong conditioning**, so
    the K0.7 probe — which spliced merged vision rows in and ran plain 1-D
    positions — does not stand as verification of this path, which is the thing
    it was meant to rule out. What K0.7 does establish is the layer-streaming
    measurement: `functional_call` off the mmap at **49.82 GB flat RSS and
    13.5 s/prompt**, against **73.08 GB peak, pagefile growth and 46 s/prompt**
    for the `layer.to(cuda)`/`layer.to(cpu)` shape, on this box.
  - **Omni-reference generation (`ref2va`) runs on a SECOND transformer, and
    which file is loaded IS the workflow.** `POST /generate/ref2vid` conditions a
    generation on an ordered list of image, video (each with an optional
    positional soundtrack) and standalone audio references; the request surface,
    the per-modality and total limits and every refusal are in `openapi.yaml`,
    the limits themselves are constants at the top of
    `core/models/minimax_h3/h3_references.py`, and the media normalisation lives
    in that module. It is a dedicated endpoint rather than more files on
    `/generate/img2vid`: that route pins 1–2 keyframes to the ends of the
    generated clip on its canvas and both video archs serve it, while this one
    takes heterogeneous files of three modalities at their own resolutions and
    rates and only one transformer partition implements it.
    - **The variant is read off the filename because nothing else distinguishes
      the two files**: both released DiTs are exactly 20,958,205,608 bytes, both
      have their config synthesised from their own header, and neither carries
      metadata. `detect_minimax_h3_layout` puts `fl2va`/`ref2va` in
      `layout["variant"]`, the loaded components carry it into
      `current_model_info`, `GET /models/current` reports it as
      `model_info.variant`, and `/generate/ref2vid` refuses any other variant by
      naming the file to load instead — a mismatch cannot be detected from the
      weights and would produce a bad video rather than an error. `GET /models`
      expands an H3 tree into one entry per DiT file carrying `variant` (the
      MiniT2I treatment) instead of listing the tree once and silently resolving
      to the first file. **Caveat:** that expansion only runs for a tree sitting
      directly under a configured models directory (`settings.models_dir` plus
      the user's `model_dirs`), and it has not been exercised live here, where
      the tree is outside those directories and the file is loaded by path.
      Detection itself does not need a root `model_index.json`:
      `_looks_like_minimax_h3` also accepts a `diffusion_models/` folder holding
      a DiT with the key signature.
    - **The reference ORDER is semantic, twice over**, so nothing sorts or
      regroups a request: it numbers the `<Picture i>` / `<Audio j>` /
      `<Video k>` labels the prompt refers to, and it lays the references out on
      the packed sequence's shared rotary clock.
    - **Layout**: `[text | reference blocks in request order | target audio |
      target video]`. Each block advances one shared clock — an image by exactly
      1.0 (a single integer slot, not a latent frame's 5/3), a standalone audio
      block by its latent count on the target width grid, and a video reference
      by `max(audio_latents, video_span)`, with its soundtrack rows packed
      immediately BEFORE its own video rows from the same clock origin.
      `build_ref2va_packed_layout` was established the way K0.3 established the
      `t2va`/`fl2va` layout — against an independent port of ComfyUI's
      `PackedLayout`, on seven configurations, comparing sequence length, ORDERED
      index tensors, conditioning row counts and the float64 position grid
      (≤1e-4 after the shipped fp32 cast) — and is pinned as literals in
      `backend/tests/minimax_h3_layout_test.py` alongside reordering and
      soundtrack-placement controls. Because every reference row precedes every
      generated row of its OWN modality, `video_indices`/`audio_indices` still
      lead with their conditioning rows, so **`build_row_timesteps` and the
      denoise loop needed no change at all**.
    - **A reference is not free, and a video reference cannot be made cheap** —
      its rows ride through every sampling step. `reference_image_size` (default
      `max`, the released recipe) governs IMAGES only: `max` puts each image on a
      2048-pixel short edge of its own, upscaling included and with no area cap,
      so a square one contributes 4,096 rows against the 8,880-row target of a
      640×384×124 generation, while `match` scales it down to the generation's
      pixel area. A video reference is put on the 768-short-edge canvas its own
      aspect ratio resolves to (`resolve_canvas_size`) regardless of source size,
      upscaling included, so a 124-frame 16:9 one is 37 latent frames × 1,008
      rows = **37,296 rows, more than the target itself**, and no parameter
      reduces it.
    - **Two refusals rather than approximations**: an audio reference cannot be
      the only kind sent (a standalone soundtrack never reaches the Qwen3-VL
      conditioner, so such a request conditions the vision stream on nothing),
      and a reference video shorter than 22 frames once resampled to 24 fps and
      truncated to the generated length is refused rather than snapped —
      upstream's `max(1, (n−5)//17)*17+5` claims 22 frames while feeding fewer,
      and the floor comes from two directions at once (the video VAE's 17n+5
      chunk grid, and the conditioner needing ≥13 frames to fill one merged
      vision block).
    - **Measured** (four live generations through the endpoint at 640×384×124 on
      the ref2va file, `blocks_to_swap=0`, fp8 DiT on the dequant path, empty
      `warnings[]`; two were timed): one image
      reference at 6 steps (5 evaluations) **190 s wall / 22.65 GB peak**; one
      image + one video
      reference with its soundtrack, at 4 steps (3 evaluations) and
      `reference_image_size=match`, **177 s / 23.65 GB**. **These two are not a
      like-for-like pair** — different step counts and different image sizing —
      so they bound the observed cost rather than isolating a video reference's.
      Loading the ref2va file took 26 s, with system RAM peaking at 64.1 GB used.
  - **Temporal outpaint conditions on ONE boundary frame**, and the endpoint's
    shape is entirely that fact. H3 has no analogue of
    `LTX2VideoCondition.index` (no index-addressable conditioning) and no
    denoising-strength video-to-video path, so a clip sitting in the MIDDLE of a
    longer timeline cannot condition what is generated around it: the endpoint
    serves exactly **extend-forward, extend-backward and bridge**, and refuses
    any other placement with that reason instead of approximating it. Two
    consequences: the preserved frames are **not generated at all** (the output
    is a concatenation, so exactness is by construction rather than by a
    corrective paste, and the `17n+5` rule binds the generated span only), and
    the anchor frame is not emitted twice (extending a P-frame clip by a G-frame
    span yields `P + G − 1` frames; a bridge drops both ends).
    **Limitation, stated plainly because the measurement says to:** the model
    receives that one boundary frame and never the motion or context behind it,
    so **subject identity across and beyond the join is not guaranteed**, and a
    defocused, motion-blurred or occluded boundary frame is a weak anchor. In the
    registered seam review (3 clips fixed and hashed before any H3 outpaint code
    existed, extend-forward 124→248, seed 0) the **seam itself was invisible in
    all three clips** to an owner reviewing them unmarked; the one drift that was
    noticed happened **inside the generated span** after a focus excursion, which
    the registered optical-flow metric treats as interior baseline and, by
    construction, never tests. That metric has live error in both directions — it
    failed a clip whose seam was fine (a camera event near the boundary raises
    its delta) while being structurally incapable of seeing a subject-identity
    break a few seconds later — so any future seam metric needs an appearance
    term as well as a motion term, and should measure the whole generated span.
    **No seam-hider is added**, and reference conditioning (`ref2va`, now
    implemented — see the omni-reference bullet above) is still not offered as
    the fix for this: what was measured there is that reference conditioning
    reaches the model, not that it holds identity across a join, and it is a
    different feature that would have to earn that claim on its own measurement.
  - **`/generate/outpaint/video` accepts `reference_images` on `ref2va`,
    `extend_forward` only, after a gate that failed and a decision made past
    the failure.** A registered acceptance gate (A-V8: boundary-anchor bind,
    reference bind, K5's seam criterion) was run twice on this exact endpoint.
    Attempt 1 shipped a different mechanism (routed to `/generate/ref2vid`,
    regenerating every frame) and was reverted because two of the three
    criteria had no preserved/generated boundary to read. Attempt 2 ran on the
    actual `extend_forward` surface with every criterion evaluable:
    boundary-anchor bind passed
    (5.226 RMS against a bar of 25), reference bind passed (CLIP-L/14 mean
    cosine 0.96466 vs the no-reference arm's 0.85961), paste exactness passed
    (max\|diff\| 0), and **the seam criterion failed** — 0.526 against the
    arm's own interior p95 of 0.428. Per the registered disposition the
    feature did not ship on that result, and the prior "permanently out of
    scope" boundary was reinstated. **Measured context, not a mitigation**:
    the same seam metric
    at the same protocol rejects the untouched no-reference extend even
    harder on this clip (0.909 against its own p95 of 0.255) — the metric
    does not discriminate the feature from the baseline it was added to, but
    the registered criterion was against each arm's own interior p95, and the
    reference arm exceeded it, so this does not reverse the fail.
    The repo owner then reviewed three `extend_forward` clips by eye, without a
    numerical threshold, and judged the
    no-image-reference arm (source clip carried as the sole video reference)
    good; the arm with an added image reference showed the reference acting
    as a keyframe at the head of the extension, which was traced to the image
    reference landing 1.0 rotary-clock unit before the boundary anchor,
    inside its measured ~3.33-unit binding radius, and fixed by packing image
    references away from that instant. A rerun after the fix moved the
    boundary-anchor RMS from 28.679 to 5.0703 and removed the reference-snap
    signature the owner had named. **The owner then accepted the shipped
    surface on that visual review — A-V8 itself remains failed and closed;
    the feature did not ship because a gate passed.** `reference_images` is
    gated to `ref2va` + `extend_forward` only (`extend_backward` and `bridge`
    with references are refused, unmeasured); no UI or doc text claims the
    reference holds character identity across the join — only that the model
    reads it (criterion 2's own scope).
  - **`POST /generate/inpaint/video` regenerates a contiguous mid-clip span and
    pastes the rest of the input back exact after decode** — the complement of
    temporal outpaint's boundary-only shape above. `fl2va` only (same partition
    gate as `/generate/img2vid` and `/generate/outpaint/video`); the requested
    `[regenerate_start_frame, regenerate_end_frame)` range is expanded OUTWARD
    to the video VAE's latent-group boundaries, exposed declaratively as
    `video_constraints.latent_chunk_pattern` (`[1, 4, 4, 4, 4]` on this
    architecture) so a client-built request already matches what the server
    runs. Full parameter surface and behavior: the route's own docstring in
    `backend/api/routes.py` and `openapi.yaml`.
  - **Attribution**: the UI displays this architecture as "MiniMax H3", which the
    model's license requires (`archDisplayName` in `frontend/src/utils/api.ts`,
    `_ARCH_DISPLAY_NAMES` in `int8_runtime_quantize.py`).
- **sensenova** — SenseNova-U1.5-8B-MoT, vendored under `models/sensenova/vendor/`
  the same way as MiniMax-H3 (model classes only; SushiUI owns the denoise
  loop, driving the vendored `NEOChatModel` from `sensenova_pipeline_ops.py`
  rather than calling upstream's `t2i_generate`). Apache-2.0,
  `github.com/OpenSenseNova/SenseNova-U1` branch `feat/u1.5`.
  - **Sampling direction is the trap**: `t=0` is noise and `t=1` is clean —
    the OPPOSITE of Z-Image/FLUX.2's convention in this repo. img2img/inpaint
    follow MiniT2I (the other pixel-space, no-VAE arch), not flux2: img2img is
    SDEdit from `t_start = 1 - denoising_strength`, inpaint is RePaint
    (re-pins the known region each step against noise drawn once).
  - **Ships already int8-quantized**: the conversion script
    (`quantize_transformer_fp8`-adjacent, arch-specific) quantizes exactly the
    588 Linears of both MoT branches — 42 layers x {q,k,v,o}_proj + their
    `_mot_gen` twins + both MLPs — to per-row int8 weight-only; `lm_head`,
    embeddings, all norms, the flow-matching pixel head and both vision patch
    embeds stay bf16. Source 46.8 GiB -> converted 17.6 GiB, 5 shards. In
    `QUANTIZED_LINEAR_ARCHS` but deliberately NOT `RUNTIME_INT8_ARCHS` — no
    per-generation converter is wired for SenseNova; `unet_quantization` remains
    unsupported. Official native BF16 shard indices are also accepted without
    conversion (1,116 BF16 tensors, all shapes checked against the native tree).
  - **W8A8 is off for the whole architecture, permanently for this file, for
    a DIFFERENT reason than `minimax_h3`'s.** The checkpoint carries none of
    `minimax_h3`'s declared-semantics markers (no `full_precision_matrix_mult`,
    no per-tensor `input_scale`) and the offline weight-quantization audit is
    unremarkable (crest_mean tops out at 10.68 of 588 quantized tensors, well
    under the 12.0 int8-vs-e4m3 crossover). The pin
    (`_swap_sensenova_quantized_linears` calls `disable_int8_mm` on every
    `Int8Linear`) is instead an empirically confirmed W8A8 numerics
    regression: a fixed-seed 2048x2048 A/B, 5 replays per arm, deliberately
    re-run against a backend carrying `e77b1dd7` (the fix for an unrelated,
    probabilistic uninitialized-flash-KV-cache-tail bug this same denoise
    loop had, which an earlier single-trial A/B could have confounded) —
    every dequant replay was byte-identical to every other, every w8a8 replay
    was byte-identical to every other (17x the dequant arm's high-frequency
    pixel energy), fully deterministic in both directions. That rules out the
    probabilistic uninitialized-memory bug as the cause; the actual mechanism
    is not isolated. `quantized_gemm_mode='w8a8'` is accepted (SenseNova is in
    `QUANTIZED_LINEAR_ARCHS`) and resolves to dequant with a
    `quantization_fallback` warning naming the resolved path, same contract as
    `minimax_h3`. See `ARCH_QUANT_POLICY["sensenova"]` and
    `models/sensenova/loader.py`'s QUANTIZATION section for the full account.
  - **A second, opt-in ConvRot int8 checkpoint exists and IS covered by a
    passed measurement gate** (`<MODEL_ROOT>/sensenova/sensenova_int8_convrot.safetensors`,
    selected like any other checkpoint via its file path on `POST
    /models/load` — there is no separate API parameter). It is a Hadamard-rotated
    `int8_tensorwise` file, the same on-disk contract `minimax_h3`'s DiT
    reads (`core.models.common.convrot_marker`), quantizing the same 588
    Linears (both MoT branches, groupsize 256, 0 excluded) the plain int8
    file quantizes as plain per-output-row int8. Loading it swaps those
    layers to `ConvRotInt8Linear` instead of `Int8Linear`, and **the pin
    above does not reach it**: `disable_int8_mm` is `isinstance(Int8Linear)`-based, and
    while it does flip the inherited `_allow_int8_mm` flag on a loaded
    `ConvRotInt8Linear`, that flag is inert there — `ConvRotInt8Linear.forward`
    never reads it and always dispatches to comfy-kitchen's fused W8A8
    kernel. Selecting this file therefore always runs W8A8, unconditionally,
    deliberately re-entering the risk class the plain file's pin above exists
    to close; it reports `fp8_gemm: convrot_int8(comfy-kitchen)` where the
    plain file reports `int8_dequant`. A debug-only env var
    (`SUSHI_SENSENOVA_CONVROT_DEQUANT`, comma-separated layer groups or
    `"all"`) can force selected groups back onto the dequant path for
    ablation; it is not a shipped configuration knob.
    - **G0 (per-layer oracle, real captured activations)**: 240 captures (5
      decoder layers x 6 groups x first/middle/final-5 steps) against a bf16
      reference. Fused ConvRot: mean rel-L2 9.01e-3, worst 2.28e-2
      (`layers.29.self_attn.o_proj_mot_gen`). The plain dequant path was
      strictly lower on all 240/240 captures (mean 5.69e-3), so the extra
      error is activation quantization, not the rotation. Error does NOT grow
      at late steps — the worst case falls monotonically (2.28e-2 -> 2.06e-2)
      even as activations get heavier-tailed (mean absmax 16.9 -> 21.0,
      max/mean channel-absmax ratio 30.8 -> 38.6), consistent with the rotation absorbing
      channel concentration. `o_proj` is the worst group on both branches
      (~1.7-2x qkv/mlp). A random-activation oracle run first UNDERSTATED the
      tail relative to real captures (higher mean 1.33e-2, lower worst-case
      1.72e-2), so the gate was re-run on real activations before being
      trusted.
    - **G1 / G1-burst (fixed-seed A/B/C, 24 runs)**: txt2img (1024x1024 and
      768x1280), img2img, inpaint, and reference-image (it2i) editing, plus
      both VRAM toggles below and an 8-step-LoRA run; every step's
      mean/std/max-abs/NaN logged and the final 5 steps of every run decoded
      and inspected individually. No NaN/Inf, no step-over-step statistic
      jump, and no late-step noise burst in any arm-C run in any mode — the
      plain-checkpoint W8A8 regression the pin above exists for did not
      reproduce on the rotated path. A negative control (all six groups
      forced to dequant via the debug env var) was clean too, so no
      dequant-group carve-out ships: the fully fused configuration is the one
      that runs. `sensenova_mot_phase_eviction` and
      `sensenova_kv_cache_streaming` are bit-identical to the unrotated run
      under this checkpoint (they change memory placement only) and still
      reduce VRAM the same way (18.60 -> 17.72 GiB eviction, -> 18.23 GiB
      streaming, -> 17.67 GiB both).
    - **G2 (clean timing, no instrumentation, 3 reps, median, both arms
      pinned at the same 240 W cap)**:

      | config | plain int8 s/step | ConvRot s/step | speedup |
      |---|---:|---:|---:|
      | txt2img 1024x1024 | 0.863 | 0.428 | 2.02x |
      | txt2img 768x1280 | 0.808 | 0.414 | 1.95x |
      | img2img 1024x1024 | 0.866 | 0.435 | 1.99x |
      | it2i 1024x1024 (1 ref) | 1.093 | 0.646 | 1.69x |
      | txt2img 8-step LoRA | 0.470 | 0.262 | 1.80x |

      it2i is the weakest because the reference-image vision tower is not
      ConvRot-quantized (a fixed, unaccelerated cost in both arms). Peak VRAM
      is identical between the two checkpoints (19.61 GiB global peak) —
      ConvRot costs no extra VRAM for its ~2x step-time reduction. Model load
      time is unaffected (~8.8 s both). Confirmed live through the real
      backend: `POST /models/load` on the ConvRot file followed by
      generation reports `fp8_gemm: convrot_int8(comfy-kitchen)` on both
      txt2img and it2i, where the plain file reports `int8_dequant`.
    - A loader defect (fixed in `2956d3fe`) blocked this checkpoint from
      loading at all before the fix: the export stores `weight_scale` as
      `[out, 1]` while `Int8Linear` (the base class `ConvRotInt8Linear`
      extends) registers `(out_features,)`, so the loader now reshapes the
      ConvRot scales at load.
  - **8-step distillation LoRA**: applied over the already-int8-quantized base
    via `Int8Linear`-aware LoRA (an `isinstance(x, nn.Linear)` predicate would
    silently drop every target), never merged, restored in the same `finally`
    that tears down the KV caches. Targets exactly the 294 gen-branch Linears
    the conversion quantizes. `cfg_scale <= 1` is what drives the 8-step path
    (upstream's own `needs_cfg = cfg_scale > 1` collapses CFG to a single
    branch); there is no separate mode flag.
    - **Application now defaults to BOTH branches** (`e811e461`), so a
      gen+und LoRA trained by Phase U loads whole. Before that, `apply_lora_group`
      enumerated generation targets only, and an understanding entry in the file
      was **never looked up — the applied count just came out lower, with no
      error**. A shortfall is now reported rather than inferred:
      `check_lora_application` cross-checks the file's module count against
      what applied AND against the `lora_targets` metadata scope, surfacing
      the shared `lora_partial` code on the generation response. The
      existing generation-only file is unaffected — application is
      lookup-driven, so its 294 still reach 294 and the und slots simply miss.
    - **A LoRA that cannot be applied now refuses** (`41093c5b`). A missing
      file (`lora_not_found`), a loader exception (`lora_load_failed`) and a
      wrong-format file matching zero modules (`lora_incompatible`) each raise
      before denoising; previously all three printed to the console and
      generated the base model's image anyway. Alpha precedence is
      per-key tensor, then safetensors file metadata, then rank — SenseNova's
      own trainer writes per-key alphas, so its checkpoints are unaffected.
      SenseNova clears its wrapper map on EVERY unload and drives restore from
      what is INSTALLED rather than from map membership; 588 stale entries
      previously survived a model switch and spliced the previous model's
      Linears into the new tree.
    - **SenseNova is on `CompositeAdapterLayer`.** Each of the 588 target
      Linears is covered ONCE by a composite and each selected LoRA adds a
      NAMED branch (`"<request index>:<file basename>"`), so two SenseNova
      LoRAs over the same module SUM at each branch's own strength instead of
      the second being refused; `lora_stacking_unsupported` is gone, and
      `apply_lora_group` no longer reports a `shadowed` list. A single LoRA is
      bit-identical to the pre-composite wrapper, asserted per MoT half with
      `torch.equal` against a reference built from the checkpoint's own
      tensors. Selecting the same file twice is two branches, not a
      duplicate-name error.
    - **The two MoT halves are separate stacks sharing ONE bookkeeping pair,
      deliberately.** A generation key always carries the `_mot_gen` marker and
      an understanding key never can, so the partition of
      `_sensenova_lora_orig` / `_sensenova_lora_keys` is total and splitting
      the maps would rename state without changing an observable (the MiniT2I
      shape, not Ideogram 4's). Both halves live in the one `transformer`
      component, so there is still exactly one weakref key. Gated: two
      generation-only files stack on the generation half while every
      understanding target keeps the same bare Linear object.
    - **MoT phase eviction still routes a stacked branch with its own half.**
      `mot_weight_selector` classifies by `"_mot_gen" in path` and separates a
      base from an adapter by `".lora_down"`/`".lora_up"`, so the composite's
      renaming decides which half its tensors travel with. Measured two
      branches deep: the base is yielded at `<target>.original_module` ONLY
      (`named_modules` de-duplicates the branch's alias of the same object, and
      `CompositeAdapterLayer.__init__` assigns `original_module` before
      `branches`), branch weights land at `<target>.branches.<i>.lora_{down,up}`,
      both keep the target's marker, and neither the composite nor its
      `branches` list owns a tensor of its own — 0 misrouted over 588 targets,
      halves equal in size and disjoint. The TRAINING selector
      (`require_exact_symmetry=True`) never sees a generation-side wrapper, and
      raises identically over a composite tree and over a plain-wrapper one.
    - **Generation block swap snapshots the adapter graph.** SenseNova installs
      `FrozenBranchedLayerOffloadConductor` after adapter wrapping; its recursive
      bundles carry both quantized base sidecars and branch factors. It remains
      mutually exclusive with MoT phase eviction because both would own the
      same weights. SenseNova is absent from
      `RUNTIME_INT8_ARCHS` (its int8 comes from the checkpoint), so the
      `lora_wrapped_count` refusal never fires for it; the count is asserted
      anyway (588 roots over a 1176-branch stack) because that is the number a
      future gate would read.
    - **Still absent, before and after adoption:** a shape check.
      `apply_lora_group` assigns the file's tensors into a branch built from
      the base's `in_features`/`out_features` without comparing them, so a
      dimensionally wrong file fails inside the denoise loop rather than being
      skipped with `lora_partial`. Only Z-Image has that check.
  - **Resolution**: free, not bucketed; only the structural /32 token grid
    (patch 16 x merge 2) is enforced by snapping. The 11 upstream ~4 MP
    training-resolution buckets ship as UI presets (starting points, not
    restrictions); an off-bucket size warns (`sensenova_resolution`) and
    generates anyway.
  - **Reference-image editing (`ref_images`) is implemented**, as upstream's
    `it2i_generate`: references are preprocessed by the vendored
    `load_image_native` (**ImageNet** normalization — NOT the 0.5/0.5 the
    generation branch uses), read by the *understanding* vision tower
    (`transformer.vision_model`, distinct from the per-step
    `vision_model_mot_gen`), and spliced into the prompt as
    `<img><IMG_CONTEXT>xN</img>`. It is a prefix-phase concern, so it composes
    with txt2img, img2img (SDEdit) and inpaint (RePaint) alike rather than
    being a separate mode. `img_cfg_scale` selects the branch count: 1 branch
    when both scales are 1, 2 when only one exceeds it, 3 otherwise
    (InstructPix2Pix form). A `negative_prompt` rides the uncond branch when
    one exists and otherwise the img_cond branch, which is the blend's
    baseline at the default `img_cfg_scale=1`
    (`sensenova_negative_prompt_on_img_cond`) — a deliberate deviation from
    upstream, which conditions that branch on the images alone.
    - **Measured** (5 refs, 2048x2048, 3-branch): peak **~39.2 GB** of 48 GB;
      prefix cost **+5.17 s** for 5 references vs no references.
    - **Reference count is capped at 5**, upstream's largest demonstrated
      count, as a typed 4xx.
    - **References are downscaled to 1.05 MP** before encoding
      (`REFERENCE_IMAGE_MAX_PIXELS_CAP`), where upstream would allow up to
      `min(2048², 4096²/n)` (~3.36 MP at n=5). This is a cost knob, not a
      model limit: the 39.2 GB measurement above was taken **with** the cap in
      place, so raising it needs its own measurement rather than an inference
      from that number. The deviation is warned
      (`sensenova_reference_downscaled`) rather than silent.
  - **Served operating point (`steps`=50, `cfg_scale`=4.0) is resolved
    server-side, not by the shared schema default.** `GENERATION_DEFAULTS`
    (the base schema shape, `backend/api/param_defaults.py`) documents
    `steps`=20/`cfg_scale`=7.0 for every image architecture; a per-architecture
    overlay (`IMAGE_GEN_ARCH_OVERLAYS`/`image_defaults_for_arch`, mirroring the
    pre-existing `VIDEO_GEN_ARCH_OVERLAYS` pair) resolves those two fields to
    `SENSENOVA_GENERATION_DEFAULTS`'s 50/4.0 when the loaded model is
    SenseNova, filling only whichever of the two a request OMITS
    (`Form(None)` sentinels on all four image routes: txt2img/img2img/
    inpaint/outpaint). An architecture with no overlay entry — every other
    architecture today — resolves to the base map unchanged. Exposed to
    clients via the `image_arch_overlays` block of
    `GET /schema/generation-defaults`. Before this overlay existed, every
    SenseNova request was served the shared 20/7.0 regardless of the
    documented reference point.
  - **`cfg_norm`** (API string, default **`global`**,
    `SENSENOVA_GENERATION_DEFAULTS`): a CFG-overshoot clamp applied to the
    predicted velocity before the Euler step (`_cfg_combine`/
    `_cfg_combine_refs` in `sensenova_pipeline_ops.py`) — scales `v_pred` by
    `clamp(||v_cond|| / ||v_pred||, 0, 1)`, so it can only ever shrink an
    overshoot, never amplify one. Modes `none`/`global`/`channel`. It exists
    for SenseNova specifically because SenseNova is pixel-space and decodes
    no VAE to partly absorb CFG overshoot, unlike the latent-space
    architectures (where `cfg_rescale_snr_alpha` plays the analogous role in
    the shared U-Net sampling loop that SenseNova's standalone Euler loop
    never enters). The vendored `generate()` signatures default to `"none"`;
    `"global"` is this repo's own choice. The vendored `it2i_generate`
    (3-branch reference-editing path) accepts only `none`/`global`/`channel`;
    `t2i_generate` also accepts a fourth value, `cfg_zero_star`, which is not
    part of this API's surface — an unrecognized mode falls through to an
    unclamped blend rather than raising.
    - **Visual gate finding (RTX 6000 Ada, fixed seed 424242, 1024x1024,
      50 steps fixed): the `cfg_scale` 7.0 -> 4.0 change is what resolved the
      reported oversaturated/"overbaked" symptom, not `cfg_norm`.** A 5-arm x
      3-surface matrix (txt2img, style-guide reference, it2i reference; 15
      generations) was judged visually by the repo owner: A=(7.0, none)
      reproduces the reported symptom, B=(4.0, global) is the shipped
      default, C=(7.0, global), D=(4.0, none), E=(4.0, channel). Verdict: B,
      D and E all look roughly equivalent and all acceptable — `cfg_norm` at
      the shipped `cfg_scale` measured as **near-inert**. It ships anyway as
      overshoot insurance for a user who raises `cfg_scale` manually, not
      because it is what fixed the symptom. Supporting measurements (plain
      txt2img surface): mean edge energy (mean abs neighbouring-pixel luma
      difference) A=16.00, B=8.56, C=15.13, D=8.27, E=8.45; HSV mean
      saturation A=191.3, B=201.7, C=196.6, D=202.9, E=201.9; RGB std
      A=96.1, B=88.2, C=94.5, D=88.9, E=88.1 — the clamp at `cfg_scale`=7.0
      (arm C) does not rescue 7.0 either. The style-guide reference surface
      was confirmed still active after the change (its output diverges from
      plain txt2img by mean-abs 38-54 per channel, comparable to the
      it2i-reference surface's 52-65) — the fix did not disable the style
      feature.
    - **Two regressions caught before this landed**, kept here as part of the
      honest record: (1) converting `steps`/`cfg_scale` to `Form(None)`
      sentinels initially left the route's LOCAL variables `None` after
      resolution, which mutates only the params dict — img2img/inpaint/
      outpaint compute `int(steps * denoising_strength)` from the local, so
      an omitted `steps` would have raised `TypeError` for every
      architecture; caught in review, the routes now re-read both locals from
      `params` after resolving. (2) the frontend overlay effect initially
      wrote only the keys the newly-loaded arch's overlay carried (copied
      from an audio-defaults precedent where that is correct); for
      `steps`/`cfg_scale` — fields every architecture uses — that meant
      loading SenseNova then switching to SDXL silently left SDXL generating
      at `cfg_scale`=4.0. Caught by an independent audit; the panels now
      revert both fields to the base default when leaving an
      overlay-carrying architecture.
    - **Known gap, not yet a bug in practice**: `OutpaintRequest` inherits
      `GenerationParams` via `openapi.yaml`'s `allOf`, so the flattened schema
      advertises `cfg_norm`, `timestep_shift` and `img_cfg_scale` on
      `POST /generate/outpaint`, but `generate_outpaint` declares no `Form()`
      parameter for any of the three, so FastAPI silently drops them
      regardless of architecture. Currently moot for SenseNova specifically
      because `/generate/outpaint` refuses SenseNova outright
      (`_reject_if_sensenova_unsupported`, see "Refused, with a typed error"
      below); pre-existing for `timestep_shift`/`img_cfg_scale`, this unit
      extended the same gap to `cfg_norm`. Relevant again the day spatial
      outpaint support for SenseNova ships.
  - **A ControlNet-shaped "structural reference conditioning" feature
    (control image -> preprocessor -> it2i-style prefix token splice,
    surfaced as a `controlnets[]` UI entry) was considered and rejected**,
    not deferred. First, it adds no new conditioning mechanism: a user can
    already run the existing standalone preprocessors
    (`backend/core/extensions/controlnet_preprocessor.py` — canny, depth,
    openpose) manually and feed the resulting map in as an ordinary `ref_images`
    entry with a text instruction, which is exactly what a `controlnets[]`
    wrapper would do internally. Second, and more importantly, presenting it
    as `controlnets[]` would misrepresent its capability: that name implies
    pixel-aligned structural control, but mechanically a spliced reference
    image only enters through `forward_und` as prefix tokens
    (`_embed_reference_images`/`_splice_reference_image_tokens` in
    `sensenova_pipeline_ops.py`) — soft semantic guidance via the
    understanding branch, with no spatial residual injected into the
    denoiser the way real ControlNets inject one.
  - **Training-free reference-style transfer is supported** (`f41ed959`,
    `99009179`): the shared KV-injection mechanism
    (`backend/core/inference/reference_style.py`), reached through
    `controlnets[]` with `is_style_transfer: true` — the same surface
    Krea2/SDXL/FLUX.2/Lens/Anima/MiniT2I/Ideogram4/LTX-2.3 use, no
    SenseNova-specific API. Pixel-space (the reference goes through
    `image_to_tensor`, not a VAE encode) and resized outright to the target
    resolution, since capture and inject must yield the same image-token
    count; a non-matching aspect ratio is resized and warned
    (`sensenova_style_reference_resized`). Injection is armed on EVERY CFG
    branch here, unlike the other seven archs — see the root-cause bullet
    below. The reference Key is frequency-scaled
    with `axes_dims=(64, 32, 32)` (Qwen3Attention's t=`head_dim//2`,
    h=w=`head_dim//4` split) and `rope_layout="rotate_half"`, the GPT-NeoX
    pairing `frequency_scale_vector` grew a parameter for; the interleaved
    default remains what the other seven archs use. Each style-active step
    runs a full extra 42-layer forward
    (capture), re-noising the reference to that step's t with a
    per-generation fixed `eps_ref`.
    - **Measured on the ConvRot int8 checkpoint, 512x512, seed-fixed, CFG
      active**: marginal per-step cost 0.1934 s/step off vs 0.3145 s/step on
      — **1.63x** (slope between 8-step and 32-step runs, isolating the
      fixed prefix/model-move overhead a naive 16-step total-time ratio
      would dilute into 1.26x). Peak VRAM +110 MiB at this resolution.
    - **Gated by optimization-invariance, not a full A/B**: with style
      active, output is bit-identical across all 4 combinations of
      {KV-cache-streaming on/off} x {MoT phase-exclusive eviction on/off},
      and differs from the style-off output — verifies the feature is
      active rather than a silent no-op, which matters given this arch's
      cache machinery has produced two real bugs before. Determinism (same
      seed twice, style active) is also confirmed identical. The off state
      was verified inert by code inspection plus a diff audit (zero
      deletions, a single `is None` check) rather than by a pre-commit A/B.
      Setting BOTH `ref_k_strength=0` and `adain_strength=0` is bit-identical
      to style-off (measured), exercising `inject_kv`'s no-op fast path.
    - **Late-step and CFG coverage** (50-step runs, 1024x1024 and 1280x768,
      against a style-off control): per-step high-frequency energy decays
      smoothly and monotonically, with no discontinuous late spike — none of
      this arch's known TV-static / late-noise-burst signature. At
      `cfg_scale=1` there is no uncond branch, so the injection applies
      un-CFG-scaled: style still affects the output (hashes differ) but, under
      the then-current cond-only injection, more mildly than at `cfg_scale=4`
      — the dose gap the all-branch fix below removes. An it2i reference and a style
      reference used simultaneously (3-branch, `cfg_scale=4`/
      `img_cfg_scale=2`) produce an output distinct from either alone, with
      no tripwire or token-count failure.
    - **Efficacy is real but not clean at default knobs.** Each reference
      produces a distinct, correctly-directed effect, and `adain_strength`
      responds smoothly; `ref_k_strength` is monotone but jumps sharply past
      ~0.75, where the reference's CONTENT replaces the subject rather than
      restyling it. Recurring artifact under the original cond-only
      injection: neon-edge fringing and garbled texture in high-frequency
      repetitive regions (tree trunks, knitwear), across several
      reference/prompt pairs — root-caused and largely fixed, two bullets down.
    - **The all-ones frequency vector was NOT the cause.** The leading
      hypothesis was that SenseNova skipped `frequency_scale_vector`
      (`axes_dims=None`) so nothing damped the high-frequency reference-Key
      band. Wiring the real rotate-half curve did not fix the artifact.
      Measured A/B/C, 1024x1024, 30 steps, `cfg_scale=4`, `cfg_norm=global`,
      seed 424242, anime-cel reference x landscape prompt, both arms
      regenerated on identical code except the curve: the neon-edge banding
      on the cabin and the left-hand trunks survives at comparable intensity
      and saturation. Broad-area fringing (distant forest, water, mountains)
      does look cleaner, so the curve is doing something, but the headline
      artifact is not high-frequency reference-Key content — the real cause is
      the CFG coupling in the next bullet. A fine-detail photo-grade reference shows no
      over-suppression (style influence unchanged), so the curve is not too
      aggressive either. Evidence: `outputs/sensenova_style_freq_fix/`.
      Note the shipped `high_scale_end=0.0` now really does drive the
      top frequency band to zero by the final step for SenseNova.
    - **FIXED — the fringing was the cond-only injection riding the CFG
      delta.** The CFG combine is affine with coefficients summing to 1, so a
      shift present only in the cond forward sits entirely inside
      `(v_cond - v_uncond)` and is MULTIPLIED by `cfg_scale`. SenseNova is
      pixel-space with a terminal `clamp(-1, 1)` and no VAE to absorb
      overshoot, so the multiplied shift clipped pixels outright — the
      neon-edge fringing. This file's earlier claim that cond-only injection
      means style does NOT ride the CFG delta was backwards, and is why the
      artifact was misattributed first to the frequency curve, then to AdaIN.
      Fix: `StyleTransferConfig.inject_all_cfg_branches` arms every forward
      feeding a step's CFG combine (cond + img_cond + uncond), making the
      shift common-mode so it passes the combine once, unscaled. Implemented
      in `_euler_run` (`sensenova_pipeline_ops.py`); default True for
      SenseNova alone
      (`SENSENOVA_GENERATION_DEFAULTS["style_inject_all_cfg_branches"]`),
      False for the seven other archs sharing the config. Internal wiring, no
      route parameter — `adain_strength` remains the only user-facing style
      knob.
      - **Measured** (1024x1024, 30 steps, seed 424242, `cfg_norm=global`,
        anime-cel reference x landscape prompt; clip-% = fraction of pixels
        with any channel at 0 or 255; style-attributable = arm minus its own
        style-off baseline): at cfg=4, 0.222% off / 13.386% cond-only /
        1.108% all-branch → attributable 13.16 pp → 0.89 pp; at cfg=6,
        1.751% / 22.479% / 6.149% → 20.73 pp → 4.40 pp. Style efficacy
        retained ~86% (mean-abs divergence from the style-off control
        31.15 → 26.56, much of the lost divergence being the artifact).
      - **The residual is not zero, by construction.** Cancellation is
        approximate: AdaIN and `make_ref_value` are evaluated against each
        branch's own statistics, so the injected shift is near-identical, not
        bit-identical, across branches. Two named exceptions to the sum-to-1
        algebra: `cfg_norm="cfg_zero_star"` leaves a residual factor
        `alpha + cfg*(1 - alpha)`, and `cfg_norm` `global`/`channel` apply a
        further <=1 norm rescale after the blend.
      - **A strong negative prompt enlarges the residual** (measured):
        style-attributable clipping +7.58 pp (8.066% against a 0.490%
        style-off + negative control) versus +0.89 pp with an empty negative
        prompt, and the clipped pixels are more spatially concentrated.
        Common-mode cancellation is exact only where the branches are
        otherwise similar; a strong negative makes cond and uncond diverge, so
        part of the injection re-enters the cfg-multiplied delta. The negative
        prompt itself still works correctly — this is a residual, not a
        regression.
      - **Arming all three branches (it2i + style) is algebraically required,
        not merely preferable.** Arming cond+uncond only would leave a
        residual `(1 + cfg_scale - img_cfg_scale)*s` in `_cfg_combine_refs`,
        worse than doing nothing at typical settings. Confirmed at
        `cfg_scale=4`/`img_cfg_scale=1.5`: the all-branch arm's style
        contribution is cfg-invariant across cfg 2/4/6 (spread 0.65 pp) while
        the cond-only arm's swings 7.9 pp non-monotonically. clip-% cannot
        adjudicate fringing in this scenario — the 3-branch extrapolation
        saturates it (~54% clipped with style entirely disabled) — so the
        txt2img numbers above are the clean evidence.
      - The flag-off path is bit-identical to the pre-change archive across 8
        image pairs, and SenseNova generation is bit-reproducible across
        backend restarts at a fixed seed.
    - **FIXED — style freq-curve knobs are now reachable on the JSON
      routes.** `ControlNetConfig` (`backend/api/routes.py`) now declares
      `style_high_scale_start`, `style_high_scale_end`, `style_low_scale_start`,
      `style_transfer_type`, `style_combine_mode` and `style_guidance_scale`
      (all `Optional[...] =
      None`, no literal defaults — `style_config_from_dict`'s dataclass
      defaults still own the actual numbers). The stale `style_high_scale`
      field (declared but never read by `generation_utils.py`) was removed,
      along with its unused frontend type/passthrough references. txt2img/
      txt2vid type `controlnets` as `List[ControlNetConfig]`, so previously
      Pydantic silently dropped the undeclared keys; they now round-trip the
      same as on the Form-based img2img/inpaint routes.
    - **Cosmetic**: a style-active request used to emit the blanket
      `unsupported_param` warning "ControlNet is not supported for
      SenseNova U1.5" (shared with Krea2 and LTX-2.3), because style entries
      ride the same `controlnets[]` array the rejected feature above would
      have used. Fixed: `_is_user_set` now counts only non-style entries, and
      archs supporting neither feature (acestep, minimax_music3, minimax_h3)
      warn about style transfer by name instead of going silent.
  - **Refused, with a typed error, not warned**: spatial outpaint
    (`_reject_if_sensenova_unsupported`), deferred because it layers on the
    img2img/inpaint entry points rather than for lacking a mapping. VQA and
    `think_mode` have no route anywhere in this codebase, so their absence is
    a documentation fact, not a refusal; multi-turn conversational editing is
    deferred (re-uploading a result as a new reference covers iteration today).
  - **`negative_prompt` is a real, working feature, not just upstream's
    default**: `encode_prompt()`'s uncond branch is one call through the same
    `_build_t2i_query`/`_build_t2i_text_inputs`/`_t2i_prefix_forward` path as
    the cond branch — upstream always feeds it `""`, but there is nothing
    structurally special about that string. Substituting a caller-supplied
    `negative_prompt` was verified empirically (1024x1024/20-step A/B sweep +
    a 2048x2048/50-step production confirmation, same int8 checkpoint): a
    strong, orthogonal negative concept ("photorealistic, photograph,
    realistic, photography" against an unstyled photo prompt) produces a
    visible, `cfg_scale`-dose-scaling suppression effect (output shifts from
    photographic toward illustrative rendering) at `cfg_scale` 4 and 6, with
    contrast and midtones progressively flattening and visible posterization
    already present at 6, worsening into the classic CFG-too-high
    degradation (background detail loss, contrast burn, broken fine
    structure) at `cfg_scale` 8. A
    weak single-word negative that directly contradicts an explicit, specific
    positive descriptor (`negative_prompt="red"` against "a bright RED
    apple") showed little visible effect across a `cfg_scale` 2-6 sweep of
    its own — expected CFG
    behavior (a strong positive dominating a mild negative), not evidence the
    mechanism is broken. Default `cfg_scale` stays 4.0 for both the
    plain-uncond and real-negative-prompt cases (see
    `SENSENOVA_GENERATION_DEFAULTS` in `backend/api/param_defaults.py`) rather
    than switching the default conditionally on whether `negative_prompt` is
    set, which would reintroduce the same class of prefix/loop `cfg_scale`
    mismatch this integration already guards against elsewhere
    (`SenseNovaPrefix.encode_cfg_scale`, the `sensenova_cfg_mismatch`
    warning). `negative_prompt` has NO effect at `cfg_scale<=1` (no uncond
    branch is built at all there — the single-branch/8-step-distillation-LoRA
    operating point); this is warned, not silently dropped
    (`sensenova_negative_prompt_no_cfg`, in `encode_prompt()`), and is a
    function of `cfg_scale` alone, not of whether a LoRA happens to be
    loaded — a LoRA run at `cfg_scale>1` still gets a real uncond branch and
    a working negative prompt.
  - **Measured, RTX 6000 Ada 48 GB, int8, SDPA**: 2048x2048, 50 steps, CFG
    (two prefix-KV-cache branches) — 5.488 s/step, 275.1 s wall, prefill
    0.74 s, peak 24.51 GiB. 2048x2048, 8 steps, `cfg_scale=1.0`, distillation
    LoRA (294/294 modules applied) — 2.675 s/step, 22.0 s wall, prefill
    0.61 s, peak 24.58 GiB (per-step cost roughly halves because the single
    branch drops the uncond forward). Peak VRAM scales roughly linearly with
    pixel count; 3008x3008 (9.05 MP) at 43.68 GiB is the largest arm that
    completed on the 48 GB card, and 3162x3162 (10.0 MP) failed after the
    checkpoint was resident with no traceback or OOM message — exhaustion
    inferred from the VRAM trend, not read from an error. int8 vs bf16 at a
    fixed seed was visually indistinguishable (same composition, framing,
    lighting; differences confined to fine detail), so plain int8 stands and
    ConvRot was not needed FOR WEIGHT-QUANTIZATION ACCURACY. The ConvRot
    checkpoint documented above exists for a different reason (a ~2x W8A8
    step-time win, passed on its own gate) and is a separate, opt-in file,
    not a replacement for this conclusion.
  - **Phase 1 LoRA training is implemented**; `"sensenova"` is one of
    `ARCH_REGISTRY`'s 15 entries (`training/arch/__init__.py`). The base
    checkpoint is converted UNMERGED from the 8-step distillation LoRA
    specifically to keep the trainable lineage canonical, which is what makes
    that lineage trainable here. Shape of the implemented envelope:
    - **Targets**: 294 generation-branch Linears
      (42 layers x {q,k,v,o}`_proj_mot_gen` + `mlp_mot_gen.{gate,up,down}_proj`),
      plus 294 understanding-branch ones (the same layout with plain names:
      `self_attn.{q,k,v,o}_proj` + `mlp.{gate,up,down}_proj`) when
      `train_text_encoder` is set. Both are enumerated by the SAME
      `iter_sensenova_lora_targets(branch=...)` the inference LoRA uses — one
      enumerator, three branches (`gen`/`und`/`both`) — and the adapter
      refuses any other count per branch. Both vision towers, `embed_tokens`
      and `lm_head` stay frozen regardless.
      - **Understanding-branch training** uses the same LLM half for LoRA and
        full-parameter training. LR rides the `text_encoder_1_lr` →
        `text_encoder_lr` → `unet_lr` chain (the und half registers as
        `text_encoder_1`, not `unet`).
      - **5 of the 294 und targets are structurally unreachable** and that is
        the model's shape, not a defect: a prefix keeps `past_key_values` and
        discards `last_hidden_state`, so layer 41's `q_proj`, `o_proj` and all
        three MLP projections receive no gradient, while its `k_proj`/`v_proj`
        do (generation layer 41 consumes their K/V). Enumeration keeps all 294
        for symmetry; `und_gradient_unreachable_paths()` names the five so a
        census expects **289 of 294 by name** instead of failing on them.
        Measured on the real checkpoint.
      - Combining `train_text_encoder` with `sensenova_mot_phase_eviction` is
        **refused by the training contract**, not silently disabled — both are
        opt-in, so dropping either breaks a contract the user set. The message
        says it is a scope limit of this implementation, not a fundamental
        incompatibility.
    - **Two-pass step**: the prompt prefix is built by a `no_grad`
      `forward_und` pass (**differentiable, under autocast, when
      `train_text_encoder` is set**) and consumed as an immutable KV cache by
      the gradient-carrying `forward_gen` pass, which reads it through the
      `update_cache=False` concat path. `ops/sensenova_ops.py` asserts
      structure (layer count, non-empty K/V, no inference flash buffers, no KV
      streamer) unconditionally, then asserts **detachment when the und branch
      is frozen and the OPPOSITE — every layer's K/V carrying a `grad_fn` —
      when it is trainable**; a relaxed-but-not-inverted assert would let a
      prefix accidentally built under `no_grad` train nothing while the loss
      fell normally. A trainable prefix builds its cache from **checkpoint
      outputs** via an opt-in vendor `return_kv` seam, because a cache write is
      a side effect a non-reentrant recompute would duplicate. Gradient
      checkpointing runs through a SenseNova-specific per-layer
      non-reentrant loop, not the stock `GradientCheckpointingLayer`, which
      would replace `past_key_values` with `None` and silently drop the
      prefix conditioning.
    - **Accepted base** (`_assert_supported_quantized_training_base`,
      `0c9ea86b`): all 588 decoder Linears must be ONE quantized flavour, and
      that flavour must be `Int8Linear` or `ConvRotInt8Linear` — i.e. either
      shipped int8 checkpoint, plain or ConvRot. The census keys on
      `type(m) is cls`, never `isinstance`, because `ConvRotInt8Linear`
      subclasses `Int8Linear` and an isinstance census would fold a ConvRot
      base into the plain-int8 count and accept a MIXED base silently.
      `Fp8Linear`/`W4A8Linear` are censused for the diagnostic message but
      NOT accepted (no such SenseNova base exists, so accepting one would
      ship an untested path), an unknown subclass of a known quantized class
      refuses by name, and a mixed, off-count or unquantized bf16 base
      refuses too.
      - **ConvRot carries a train/inference activation-quantization skew;
        the plain-int8 checkpoint does not.**
        `ConvRotInt8Linear.forward` branches on
        `self._force_dequant or (torch.is_grad_enabled() and x.requires_grad)`,
        so once a LoRA contribution enters the activations essentially every
        Linear takes the differentiable dequant arm (W-int8 / A-bf16) during
        training, while INFERENCE always runs the fused W8A8 kernel —
        `disable_int8_mm` is inert on this class, whose `forward` never reads
        the flag. A ConvRot LoRA is therefore fitted against a base that
        differs from the deployed one by the activation-quantization error.
        **This skew is unmeasured**: nobody has A/B'd a ConvRot-trained LoRA
        under the fused inference kernel, so it is recorded as a known
        constraint, claimed neither harmful nor harmless. Autograd itself is
        consistent — the fused arm only runs where no gradient is required,
        and the non-reentrant checkpoint recompute evaluates the same
        predicate as the first pass. The plain-int8 checkpoint has no such
        skew: `disable_int8_mm` does bite on a true `Int8Linear`, and its
        W8A8 path is pinned off anyway (see the W8A8 bullet above), so
        training and inference both run dequant.
      - **Resuming a full fine-tune is a DIFFERENT gate**
        (`accept_resume_shaped_base`, reachable only from the resume path).
        It accepts the run's own checkpoint when the loaded tree is the
        residency layout that branch was already training in — `gen`/`und`:
        294 float `nn.Linear` on the trained half plus 294 plain `Int8Linear`
        on the frozen one (what `mixed` writes); `both`: all 588 float (what
        `bf16` writes, and what `mixed` degenerates to there). Both round-trip
        byte-identically, so this is the only lossless resume the `both`
        branch has — `int8` requantizes the trained half on every save. The
        **class census on the constructed tree decides**; the checkpoint's
        `sensenova_trained_branch` / `sensenova_save_format` metadata is a
        required cross-check that refuses when absent or contradicting, so it
        can only narrow acceptance. Base substitution (`model_path` for a NEW
        run) is unchanged: plain int8 only.
        **What is measured, and what is not.** The write/read round trip is
        byte-identical for BOTH layouts — 294/294 for `mixed` and 588/588 for
        `both`+`bf16`, SHA-256, production reader, separate process
        (`SENSENOVA_TRAINING_DESIGN.md` 13.4 U-2-5). A real RESUME has been run
        for **`gen` + `mixed` only** (8.3.4: step, epoch/batch, Adafactor state
        and LR-scheduler position all continued, trained half 294/294
        byte-identical). That `both` + `bf16` also resumes is an **inference**
        from the same write/read pair feeding the same acceptance — not a
        measurement. `und` and resolutions above 64px are unmeasured for resume
        as well, and no quality claim attaches to any of it.
    - **Loss**: pixel-space flow matching in the arch's own `t=0` noise /
      `t=1` clean direction, `v = (x - z)/(1-t).clamp_min(t_eps)` MSE, with
      `noise_scale` taken from the inference `compute_noise_scale` rather
      than reimplemented.
    - **Refused before the model loads**: `full_finetune`, `relora` and
      `controlnet` (`arch_capabilities._add_training_unsupported`), so a
      client filters its method dropdown from the same source. Full
      fine-tuning has no bf16 base to run on — every one of the 588 decoder
      Linears holds its weight as an `Int8Linear` BUFFER, so
      `requires_grad_(True)` is a no-op on it (the Anima/Ideogram 4 guard
      class).
    - **Preflight contract** (`train_runner._apply_sensenova_training_contract`):
      `network.type` must be `lora`; `batch_size` must be 1 (effective batch
      via gradient accumulation — the prefix lengths of two items do not
      match and there is no padding mask / varlen attention on the gen
      flash path); `blocks_to_swap` must be 0 (`setup_block_swap` raises);
      `use_reference_images` is type-normalized but **no longer refused**
      (`7a09af52`); `train_text_encoder` is accepted but **refused in
      combination with `sensenova_mot_phase_eviction`** (`e811e461`); text and
      pixel encoding are forced to `onthefly_gpu`. `training_dtype`/`weight_dtype`
      are forced to bf16 by `_is_bf16_native_base_model`. `sample_every` is
      NOT clamped (it was forced to 0 until `dc91bef1`, see the next bullet).
      A non-zero `attention_dropout` is refused once und training is armed
      (`assert_understanding_training_supported`): the vendor applies dropout
      in `train()` mode, so a checkpointed prefix **recompute** would not
      reproduce the K/V of its own forward. Upstream's default is 0.0, so this
      refuses nothing that exists today.
    - **Training-time sampling (`dc91bef1`)**: `arch/sensenova.py::sample`
      delegates to `ops/sensenova_ops.generate_sample`, which drives the
      inference module's own prefix + Euler loop
      (`sensenova_pipeline_ops.normalize_resolution` -> `encode_prompt` ->
      `denoise_loop` -> `tensor_to_image`); nothing about the denoise is
      reimplemented, `timestep_shift`/`cfg_norm` come from
      `SENSENOVA_GENERATION_DEFAULTS`, and the YAML's width/height/steps are
      used as given (an off-grid size is snapped and warned). The LoRA under
      training needs no separate apply — its `LoRALinearLayer` wrappers ARE
      the modules the generation forward calls.
      - **Attention mode must be re-stamped `TRAINING` in a `finally`.**
        Generation is stamped `AttentionMode.INFERENCE` explicitly (otherwise
        `set_attention_backend` infers the mode from `torch.is_grad_enabled()`),
        and nothing re-stamps these modules after load —
        `ops/sensenova_ops.setup_attention_backend` runs once — so an
        INFERENCE stamp left behind would silently persist for the rest of the
        run. `train()` state and the prefix caches are restored in the same
        `finally`.
      - **A failed sample prints its traceback and returns `None`** instead of
        propagating: neither `base_trainer` sample block guards the call
        (`:9101`, `:11782`), so an exception would take the run down.
      - **With `sensenova_mot_phase_eviction` on**, sampling drives the evictor
        through the same `enter_prefix`/`enter_denoise` transition pair a
        training step uses, so the two halves still never co-reside. The
        evictor is deliberately left in whichever of those two states the call
        ended in; the next step's `encode_prompt` transitions out of either
        legally.
    - **`debug_latents` dumps pixel-space previews.** SenseNova's "latent" is
      already `[-1,1]` RGB, so `target`/`noisy`/`pred_x0` go through
      `tensor_to_image` with no decode, and the `.pt` stays scalar-only. The
      filenames are the ones the existing `visualize_debug_latent` endpoint
      already derives (`latents_t<ts>.pt` ->
      `decode_t<ts>_{target,noisy,pred_x0}.webp`), so no API or frontend
      change was needed. Before `dc91bef1` the `is_sensenova` branch of
      `_execute_forward_backward` did not pass the debug fields at all and the
      option was silently inert.
    - **Reference-conditioned training (Phase 3, `7a09af52`..`611a4a24`)**:
      `use_reference_images` now admits SenseNova, and per-item
      `reference_images` may be mixed with reference-free items in one run.
      The mechanism is **not** FLUX.2's: a reference is opened inside
      `ops/sensenova_ops._load_reference_images` and handed to the vendor's
      `load_image_native` untouched (per-reference smart-resize + ImageNet
      stats through the understanding tower), then spliced into the prompt
      prefix as `<IMG_CONTEXT>` tokens. It never reaches `encode_image`.
      - **Two of the six `use_reference_images` gates stay FLUX.2-only on
        purpose** (`base_trainer.py`, the two `use_reference_images and
        self.is_flux2` branches): those are the VAE-latent path, and
        SenseNova is released from them by having its own entry, not by being
        added to them. A test pins that occurrence count at exactly 2
        (`sensenova_reference_training_test.py`), so "widening" them to
        include SenseNova is a test failure, not a fix.
      - `train_step`, the immutability assert, the checkpoint loop and the
        phase evictor are unchanged — a longer prefix is all they observe.
      - `SenseNovaTrainingPrefix.text_length` became `indexes[0].max()+1`
        (the next **t index**), which coincides with `input_ids.shape[1]`
        only on the text-only path. Getting this wrong misplaces the image
        tokens' t coordinate with **no shape error**.
    - **Full-parameter training** supports either MoT half or both. The exact
      preflight, trainable scope, checkpoint formats, and measured boundary are
      maintained in `docs/guides/SENSENOVA_TRAINING_DESIGN.md`.
  - **`sensenova_mot_phase_eviction`** (API boolean, default **off**,
    `SENSENOVA_GENERATION_DEFAULTS`): MoT phase-exclusive half-weight
    eviction. Each of the 42 layers carries two halves — "understanding"
    (plain names) and "generation" (`_mot_gen`), exactly 50/50 at
    386,221,056 bytes/layer (15.11 GiB total, 7.55 GiB/half) — and each
    generation phase uses exactly one: the prefix phase (KV-cache build)
    takes `forward_und`, the denoise phase (Euler loop) takes `forward_gen`.
    When enabled, the idle half is staged to pinned CPU per phase, driven by
    the previously no-op `_notify_layer_offload_phase` hook: three
    half-transfers per generation (~22.6 GiB PCIe) — generation half D2H at
    the start of prefix; understanding half D2H then generation half H2D at
    the start of denoise, in that order (**the eviction must precede the
    load at the denoise transition** — reversing it co-resides both halves
    on GPU for one window and the saving vanishes). Implementation:
    `backend/core/models/sensenova/mot_phase_eviction.py`, wired in
    `backend/core/pipeline_backends/sensenova.py`.
    - **Selection trap**: "owns no `nn.Parameter`" is not a safe
      "not a weight" test for this split — `Int8Linear` (588 of the 588
      quantized Linears) registers weight/weight_scale/bias as BUFFERS and
      owns zero Parameters, so a buffer-only rule silently selected only
      RMSNorm (~0.21 GiB) and made the feature inert with no code-level
      signal; it shipped that way twice before a full GPU measurement gate
      caught it. The real discriminator is persistence (a rotary
      embedding's `inv_freq` is a non-persistent buffer, int8 weight
      buffers are persistent), and a sanity check now warns
      (`sensenova_mot_phase_eviction_selection_suspect`) if either half
      comes in under 1 GiB or the halves differ by more than 2x.
    - **Measured, RTX 6000 Ada 48 GB, fixed seed 424242, 50 steps, cfg 4.0**:
      9.05 MP txt2img (3008², no refs) — off 43.82 GB / 1226.7 s (cold-start
      first arm after a restart, not a clean wall-clock baseline), on
      36.19 GB / 1045.6 s, on (repeat) 36.23 GB / 1046.9 s. 5-ref 2048² it2i
      — off 30.96 GB / 563.4 s, on 23.41 GB / 564.1 s. VRAM: **-7.63 GB**
      (9.05 MP) and **-7.55 GB** (5-ref it2i). Wall-clock: **+0.12%** on the
      it2i pair, the clean comparison (the txt2img pair's apparent speedup
      is a cold-start artifact of run order, not a measurement of the
      feature). Output bit-identical at fixed seed on both workloads (max
      abs channel diff 0, 0.000000% pixels differing).
    - **Host RAM cost is the reason the default is off**: pinned CPU
      tensors are never explicitly un-pinned after a generation — torch's
      caching host allocator pools freed pinned blocks rather than
      returning them to the OS, and an explicit unpin only adds a pageable
      clone on top of the still-reserved pool (measured: a net increase,
      not a release). Measured: RSS rises **~21.7 GiB** once eviction first
      engages (15.11 GiB pinned — 7.55 live + 7.55 pooled — plus pageable
      staging), flat across repeats (no leak), but **never returned to the
      OS**: it persists for the process lifetime, including into later
      generations run with the toggle off. The measured peaks already fit a
      48 GB card without this feature (worst case 43.82 GB); it is for
      operators who are VRAM-constrained and have host RAM to spare.
    - **Generation now has branch-aware rolling block swap.**
      `FrozenBranchedLayerOffloadConductor` follows the layer-outer,
      branch-inner call order without registering SenseNova in the legacy
      transformer registry. It transfers only branches selected by each call,
      uses a fixed two-slot ring, and refuses simultaneous MoT phase eviction.
      Runtime VRAM and throughput have not yet been measured; see the unified
      offload validation audit before making savings claims.
    - **A separate TRAINING implementation of the same concept exists**
      (`training/sensenova_phase_eviction.py`, `TRAINING_DEFAULTS`
      boolean of the same name, opt-in, default off). It reuses this
      feature's layer-selection logic (persistence, not `nn.Parameter`
      ownership) but not its inference callbacks: a
      `full`/`prefix`/`denoise` state machine CPU-stages the generation
      half for the `no_grad` prefix pass and the understanding half for the
      LoRA forward/backward, always evicting before loading at a transition
      so the two halves never co-reside, and holding the generation half
      GPU-resident across forward/backward/optimizer/save. A partial
      transfer failure poisons the evictor rather than being retried. The
      training preflight refuses it together with
      `num_optimizer_groups > 0` or `block_swap_h2d_only`. Its measured
      OFF/ON numbers, and what that measurement does and does not settle,
      are summarized in `SENSENOVA_TRAINING_DESIGN.md` rather than duplicated
      here.
    - **`sensenova_mot_pageable_staging`** (API boolean, default **off**,
      requires `sensenova_mot_phase_eviction`): stages the evicted half to
      ordinary pageable host memory instead of pinned. The pinned pool's
      high-water is sticky for the run (the caching host allocator never
      returns a pinned block to the OS; see `SENSENOVA_TRAINING_DESIGN.md`);
      this trades that stickiness for host RAM the OS can reclaim, at an
      unmeasured transfer-time cost.
    - **`sensenova_mot_overlap_transfer`** (API boolean, default **off**,
      requires `sensenova_mot_phase_eviction`, refused together with
      `sensenova_mot_pageable_staging`): issues a swap's outgoing and
      incoming legs on two CUDA streams instead of back to back, so the
      independent H2D and D2H copy engines can run concurrently. The
      transfer term's arithmetic ceiling drops from `d2h + h2d` to
      `max(d2h, h2d)`; **a real full-FT run reached none of it on an
      RTX 6000 Ada — 6.1025 s/step vs 5.9947 s serial at 64px, 1.8%
      slower, with per-direction busy times essentially unchanged. The
      cause was not isolated, so this is "no benefit appeared here", not a
      disproof of the mechanism; the flag stays default-off because of it.**
      Costs at most four modules of transient extra device residency — each
      incoming destination is allocated on the DEFAULT stream, so it can
      still be handed the block its outgoing twin just freed; a side-stream
      allocation could not be, and the cost would be a whole half (measured:
      `reserved - allocated` stayed at 1.257 GiB with the flag on AND off).
      Falls
      back to the serial path on a pinned-allocation failure, and says so
      once and runs serially without CUDA.
      `SENSENOVA_TRAINING_DESIGN.md`.
  - **`sensenova_kv_cache_streaming`** (API boolean, default **off**,
    `SENSENOVA_GENERATION_DEFAULTS`): collapses the persistent per-layer
    flash-KV prefix cache into a **2-slot GPU ring shared across every layer
    and branch**, streaming each slot's prefix head from a pinned CPU master
    with 1-layer lookahead on its own dedicated CUDA stream and pinned pool
    (deliberately not shared with `sensenova_mot_phase_eviction`'s — that
    feature's phase-boundary GB-scale transfer would head-of-line-block a
    per-layer prefetch). `prepare_flash_kv_cache` normally allocates one
    buffer per layer per branch, shape `(B, prefix_len + current_len, H, D)`;
    collapsing to 2 slots is valid because the denoise loop is
    branch-outer/layer-inner (`_predict_v_branch` is a full 42-layer pass per
    branch), so only one `(branch, layer)` buffer is ever live. `adopt()`
    deliberately bypasses `prepare_flash_kv_cache` entirely and builds the
    pinned master directly from each layer's existing `keys`/`values`, one
    layer at a time — building the full buffer set first and then freeing it
    would hit the very peak this feature exists to remove. Implementation:
    `backend/core/models/sensenova/kv_cache_streaming.py`, wired in
    `backend/core/pipeline_backends/sensenova.py` (3 install + 3 teardown
    sites), with the per-layer hookup in
    `backend/core/models/sensenova/vendor/modeling_qwen3.py` and
    adopt/begin_branch/teardown calls in
    `backend/core/models/sensenova/sensenova_pipeline_ops.py`.
    - **Design trap**: the flash KV buffer is ONE tensor with TWO regions of
      OPPOSITE lifecycle. The head `[:prefix_len]` is write-once/read-many
      (the prompt/reference prefix — immutable, the only part worth
      streaming). The tail `[prefix_len:]` is REWRITTEN IN PLACE by every
      layer on every denoise step (`vendor/modeling_qwen3.py:722-723`, the
      `update_cache=False` live path) immediately before that same layer
      reads it — it is per-step scratch, not a cache, and streaming it back
      would feed a stale tail and change outputs. The saving comes from
      collapsing the buffer COUNT, not from offloading the tail; slot
      reassignment between denoise steps is numerically inert precisely
      because of this write-then-read ordering, which the change leaves
      untouched — that is the load-bearing safety property.
    - **Trap found by audit before the feature ever ran**:
      `layer.is_initialized` is a bool SEPARATE from `keys`/`values` being
      `None`. transformers 5.1.0's `DynamicLayer.get_seq_length()` is
      `if not self.is_initialized or self.keys.numel() == 0: return 0`, so
      nulling the adopted GPU tensors without also clearing that flag makes
      it dereference `None.numel()`. Every denoise step reaches this path,
      because `_t2i_predict_v` calls the LM without `cache_position`
      (`vendor/modeling_qwen3.py:1198-1199` and the identical code in
      `modeling_qwen3_moe.py:431-432`). The fix sets `is_initialized = False`;
      the resulting `prefix_len -> 0` divergence on that call is inert on
      this path because `forward_gen`'s RoPE keys off `indexes`
      (`cache_position` appears only in its signature, never its body) and
      the flash branch's `attention_mask` is always the dict
      `{"full_attention": None}`, which skips mask construction entirely
      (`modeling_qwen3.py:1208`, takes the `else` at `:1231`).
    - **Measured, RTX 6000 Ada 48 GB, fixed seed 424242, `cfg_scale=4.0`,
      10 steps, backend restarted before the run** (peak VRAM is
      allocation-driven and reproduces `sensenova_mot_phase_eviction`'s
      recorded 3008² baseline of 43.82 GB almost exactly at 43.808 GB, so
      the peaks below are comparable across step counts even though
      wall-clock is not): 3008² t2i, 2 branches — off 43.808 GB, on
      40.882 GB (**-2.926 GB**). 2048² t2i, 2 branches — off 24.614 GB, on
      23.246 GB (**-1.368 GB**). 3-ref 2048² it2i, `img_cfg_scale=1.5`, 3
      branches — off 30.784 GB, on 26.803 GB (**-3.981 GB**). Same it2i
      workload with BOTH toggles (this feature + MoT eviction) on — 19.249 GB
      against the 30.784 GB plain baseline (**-11.535 GB**). Output is
      **bit-identical at fixed seed on every pair** (max abs channel diff 0,
      0.000000% pixels differing), including the both-toggles-on cell against
      the plain baseline — independently re-verified from the saved PNGs, not
      only self-reported. **Additivity is near-exact**: the measured combined
      -11.535 GB matches -11.531 GB predicted from MoT eviction's documented
      -7.55 GB plus this feature's own -3.981 GB on the same workload, with
      both features' `_active` warnings present.
    - **Staged pinned-CPU bytes scale with reference count (prefix size), NOT
      with output resolution** — 45.1 MiB for t2i; 1058.7 MiB across 3
      branches (~353 MiB/branch) for 3-reference it2i — whereas the VRAM
      saving scales with resolution via the `(res/32)²` tail. This asymmetry
      is the single most useful predictive fact for an operator deciding
      whether to enable the toggle: it helps most at high resolution and
      costs more host RAM with more references.
    - **Wall-clock is within noise on most cells** (it2i -1.01%, both-on
      +1.28%, 2048² +2.94%). The 3008² `cfg_scale>1` pair reproducibly ran
      ~10% FASTER with streaming on (off: 265.1 s cold, 233.5 s / 240.0 s
      warm; on: 209.8 s / 211.7 s). Since output is bit-identical the
      computation is provably identical, so this is a memory-system effect,
      not skipped work — the plausible mechanism is relief of allocator
      pressure near the card ceiling (43.8 GB on a 49.1 GB card), offered as
      unconfirmed, not as a benchmarked speedup claim.
    - **Host RAM cost, same class as `sensenova_mot_phase_eviction`'s**:
      RSS rose **~1.42 GiB** on first engagement — far more than the
      45.1 MiB staged for t2i — consistent with pinned-pool granularity (the
      same caching-host-allocator behavior already documented for MoT
      eviction). Flat across repeats and across a cancel/recovery cycle (no
      leak), but not returned to the OS; no release is claimed.
      Cancellation was explicitly tested: cancelled at step 12/40, clean
      error transition, backend stayed healthy, RSS flat, and the next
      streaming-on generation succeeded with no stale-state or
      slot-mismatch errors.
    - **Default is off for the same reason as `sensenova_mot_phase_eviction`**:
      the measured peaks already fit the 48 GB reference card, so an
      on-by-default would be an unmeasured default for the sub-48 GB
      population.
    - **Composes with `sensenova_mot_phase_eviction`**: disjoint tensors,
      hook points, cadences, and CUDA streams, with no shared coordinator.
      KV-cache streaming also composes with branch-aware block swap because it
      owns prefix K/V activations rather than weights. MoT phase eviction and
      block swap themselves are refused together.
    - **No applicability to `train_step`**: a training step is a
      single-timestep forward/backward with no multi-step denoise loop, so
      there is no persistent read-many KV cache to stream; training-side
      offload belongs to `LayerOffloadConductor`. What DID transfer is the
      MoT half-eviction CONCEPT, and it has since been built: Phase 1 LoRA
      training freezes the understanding branch and CPU-evicts the idle half
      per phase through its own state machine
      (`training/sensenova_phase_eviction.py`), reusing this module's
      layer-selection logic and not its streaming machinery. This streamer
      DOES apply to a training-time sample, which runs the same multi-step
      denoise loop as a standalone generation, gated on its own
      `sensenova_sample_kv_cache_streaming` flag
      (`ops/sensenova_ops.py::_maybe_install_sample_kv_streaming`).
  - **2026-08-22 production incident: rare non-deterministic output
    corruption ("TV static"), MoT eviction and KV streaming both OFF.** A
    live report of an off-bucket (768x1152) generation producing garbage,
    with EVERY later generation in that backend process also corrupted
    (including at the 1024x1024 default) until a restart, was reproduced
    live and traced as far as it could be: a full audit of every position-
    index/RoPE/grid construction path in this arch (`_build_t2i_image_indexes`,
    `get_thw_indexes`, both `Qwen3RotaryEmbedding` instances, the vision
    tower's `NEOVisionEmbeddings`/`build_abs_positions_from_grid_hw`) found
    no hardcoded bucket assumption and no table sized smaller than a
    realistic resolution could reach (`max_position_embeddings`/`_hw`/
    `_vision` are all >=10000 against grids that never exceed a few hundred)
    — that whole class of cause is ruled out. Direct reproduction attempts
    showed the corruption is genuinely **non-deterministic**: identical
    (prompt, seed, resolution, step count, cfg_scale) request sequences,
    replayed on a fresh backend, were clean in 4 of 5 controlled attempts and
    corrupted in 1; a control of six back-to-back SAME-resolution requests
    (no resolution change at all) never corrupted, but the one reproduction
    that succeeded followed several resolution CHANGES in the same process.
    The corruption pattern itself — structured per-pixel noise with the
    underlying composition still faintly visible, not a crash, not a
    black/NaN image — is the signature of a genuinely uninitialized GPU
    memory read, not an out-of-bounds index (which errors) or a smooth
    all-zero region (which a pure under-write bug would produce). The one
    concrete allocation matching that signature is
    `prepare_flash_kv_cache` (`vendor/modeling_neo_chat.py`): it builds each
    layer's flash K/V buffer with `torch.empty` and relies on
    `forward_gen` writing the `[prefix_len:total_len]` tail every step
    before it is read back — a precondition this incident's evidence
    suggests doesn't always hold, for a reason not fully isolated. Applied
    as defence in depth (not a resolution-based refusal, which the evidence
    does not support: the "safe" 1024x1024 default was hit in the one
    reproduction, and 768x1152 was clean in every other attempt, so no
    resolution boundary could be drawn that would actually prevent it):
    `_zero_uninitialized_flash_cache_tail` in `sensenova_pipeline_ops.py`
    zeroes that tail immediately after `prepare_flash_kv_cache` returns, a
    no-op in the normal (correctly-overwritten) case. The equivalent
    `torch.empty` ring-buffer slots in `kv_cache_streaming.py` were NOT
    hardened the same way (that feature was off in every reproduction, per
    this incident's own scope) — flagged as a follow-up if this recurs with
    streaming enabled. If "TV static" corruption resurfaces after this fix,
    the next step is instrumentation (`CUDA_LAUNCH_BLOCKING=1`, a
    controlled multi-generation stress loop with memory debugging) rather
    than another blind allocation audit.
- **yue2** — YuE2 text-to-music generation is exposed only through
  `POST /generate/txt2aud` and the existing audio mode in `Txt2ImgPanel.tsx`.
  - **Prompt contract**: `prompt` is the music/style description and `lyrics`
    must be non-empty structured lyrics. `yue2_cot` selects `full`, `melody`,
    or `off`; the first two can generate ABC or consume caller-supplied
    `yue2_abc`, while `off` rejects supplied ABC. There is no score-only API.
  - **Owned staged lifecycle**: AR ABC/semantic generation, chunked NAR
    acoustic solving, and VAE decode are sequential residency phases. The NAR
    solver is fixed to 32 midpoint steps and preserves the whole-song seeded
    FP32 noise draw. The VAE always computes in FP32; `vae_decode_mode="full"`
    falls back to exact-boundary tiled decode on CUDA OOM, and tiled is the
    default (`vae_tile_frames=1024`, fixed 16-frame halo).
  - **Load contract**: only a complete single-file safetensors checkpoint is
    accepted. Header preflight validates every tensor mapping and any ConvRot
    marker before teardown; the tokenizer and VAE must be bundled. Both the
    inference-only ConvRot INT8 file and SushiUI's canonical dense-BF16 training
    file use this same namespace. `core.models.yue2.repack_dense` creates the
    latter from the official 628-tensor BF16 core plus the VAE/tokenizer in an
    existing complete file; it copies `model.norm` into a separately stored
    frozen NAR norm because the official release shares that final norm.
    Directory loading, sibling completion, external tokenizer/VAE selection,
    and component hot-swap are not implemented.
  - **Capability boundary**: ConvRot is a checkpoint format, not a runtime
    `quantized_gemm_mode` toggle; YuE2 is intentionally absent from
    `RUNTIME_INT8_ARCHS`/`QUANTIZED_LINEAR_ARCHS`. Caller negative prompts,
    non-LoRA adapters, reference audio, generic block swap, shared attention
    selection, ControlNet, NAG, Spectrum, FBCache, TREAD, and BlockSkip are
    refused. Ordinary SushiUI LoRA is supported for the ABC planner and is
    activated only for the ABC generation stage. `full_finetune` accepts only
    the complete dense-BF16 file and trains all 2,165,957,632 AR-planner
    parameters under the same masked causal-LM objective. The earlier
    2,173,992,284 header-element estimate incorrectly included NAR auxiliary
    parameters and the non-parameter latent-position buffer; the executable
    `ar_modules` census is pinned by test. The route refuses ConvRot
    INT8 before loading, freezes NAR/VAE, requires checkpointing, physical batch
    1, a memory-bounded optimizer, and stochastic BF16 rounding, and saves a
    complete resumable dense single file. Semantic AR, acoustic NAR, ReLoRA,
    and audio-VAE training remain refused. `keep_models_hot` is not wired.
  - **Artifacts**: the FLAC's ordinary generation metadata is accompanied by
    `.yue2.json` and `.yue2.npz`; generated ABC also produces `.abc`. These
    record exact ABC IDs, semantic codes, acoustic latents, effective settings,
    truncation flags, timing, hashes, and model identity. They do not enable
    audio extend/repaint.
  - **Provenance**: the vendored implementation is adapted under Apache-2.0
    from `multimodal-art-projection/YuE` commit
    `88da114a67df892af0329472073b96a5ef700b93`; weights are CC BY-NC 4.0.
    See `docs/legal/THIRD_PARTY_PROVENANCE.md`.
- **minimax_music3** — Full implementation account, including every measured
  number and the audit history behind them, is
  `docs/guides/MINIMAX_MUSIC3_DESIGN.md`; this entry states only the facts an
  arch-maintainer needs at a glance.
  - **Refusals, and why each is a model property, not an unimplemented
    feature** (`arch_capabilities.py`): `negative_prompt` (the flow-stage
    unconditional branch conditions on zeros; there is nothing to negate
    against); `audio_reference_conditioning` — no voice/timbre/instrument
    reference audio can condition generation, because the RVQ tokenizer's
    *encoder* (turns audio into semantic codes) is not published, so no audio
    can be turned into the AR stage's own input alphabet, and the DiT
    conditions on LM hidden states, not on audio directly; `controlnets`;
    `nag`; `advanced_cfg`; generation-time `lora` (the pipeline backend never
    reads `params["loras"]`); `unet_quantization` (checkpoint-format driven,
    like Ideogram 4/Krea 2, not a runtime toggle — see below). `vae_override`
    is refused: the "VAE" here is a decode-only vocoder with no swappable
    counterpart in this repo's override mechanism.
  - **Modality surfaces**: `POST /generate/txt2aud` (text-to-music, real
    audio); `POST /generate/outpaint/audio` with `extend_forward` only
    (forward continuation by AR-resume from the frame-code sidecar; backward
    extension is not possible — the LM is causal); `POST /generate/aud2aud`
    with `mode="repaint"`, two sub-modes (`regenerate`: AR-resume with a new
    tail, content changes, everything before the cut point preserved exactly;
    `rerender`: redraw the flow stage over a kept-codes window with a new
    seed, timbre/mix change, lyrics/melody/timing do not). Mid-span infill
    with a preserved tail is refused (causal LM, no infilling contract) —
    same style as MiniMax-H3's placement enumeration above.
  - **Per-generation state contract**: every `txt2aud` generation writes a
    sidecar (frame codes, sample/frame rates, prompt, lyrics, seed) next to the
    audio file. Extend and repaint both require it — a song generated by an
    older build without one cannot be extended or repainted. Storing the
    sidecar's frame codes rather than the AR stage's `frame_hiddens` is a
    ~4,000x size reduction (144 KB vs. ~590 MB for a six-minute song, bf16) —
    the hidden states are exactly recoverable from the codes by a
    teacher-forced replay.
  - **A seed is not portable across text-encoder sources.** The full-vocabulary
    and pruned-vocabulary text encoders sample DIFFERENT frame codes from the
    same seed even when fed bit-identical restricted logits, because
    `torch.multinomial`'s RNG consumption depends on the sampled category
    count (200,000-wide vs. 16,385-wide). Songs stay reproducible by their
    stored frame codes regardless of which text encoder generated them; a seed
    alone does not reproduce a song across a `text_encoder_file` change.
  - **Quantization residency, per format, measured** (see the design doc for
    the full methodology and audit trail): Q8_0 (`GGUFQ8_0Linear`) keeps a
    dense mirror co-resident once a layer is touched — VRAM saving during the
    AR stage is **zero by construction**, because the language model and depth
    decoder must be dense to compute at the AR loop's per-frame call rate; the
    saving is host RAM / disk only, **~42.7%** (header-only tensor-byte
    arithmetic: 9.589 GB vs. 16.707 GB for the same 328 tensors), not the
    ~49% a since-corrected process-RSS measurement first reported. INT8
    ConvRot (`ConvRotInt8Linear`, reused unchanged from MiniMax-H3) never
    materializes a dense mirror at all — measured on a real 4096×4096 layer,
    resident weight **50.05% smaller** (16.794 MB vs. 33.554 MB) and the
    forward-call peak-memory delta below a single dense weight's own size —
    but that number is layer-local; AR-stage KV cache and activation memory
    were not measured for either format. The flat "FP16" DiT is bit-exact
    under `official.bfloat16().half()`, not `official.half()` directly — it
    carries bf16 precision under an FP16 label, so it gains nothing over
    loading `official/` at this loader's bf16 default. The "BF16" GGUF DiT is,
    at that same bf16 default, the **worse** of the two flat sources for ~40%
    of its tensors (up to 2⁻⁸ extra rounding from a double cast), not a wash.
  - **`MiniMax Music 3` is not in `RUNTIME_INT8_ARCHS` / `QUANTIZED_LINEAR_ARCHS`
    (`core.models.common.int8_runtime_quantize`)**, deliberately: those tables
    advertise a runtime `unet_quantization`/`quantized_gemm_mode` toggle, and
    this architecture's quantized-Linear builders (Q8_0, ConvRot) are all
    reached only by a load-time checkpoint-format choice, with no live
    runtime-conversion path behind them.
  - **The component-switch catalog** (`component_catalog.py`,
    `POST /models/current/components/switch`) was **not** extended for this
    architecture — it needs a per-architecture unload-first adapter this
    architecture does not have. The generic `{slot}_origin` reporting still
    works without one (`selected_external` for a `text_encoder_file`
    override), so component selection works at load time via
    `POST /models/load`'s `text_encoder_file` but not as a post-load hot-swap.
  - **`keep_models_hot` is not wired for this architecture** — see the
    "VRAM management" section above.
  - **Frontend**: txt2aud and extend (`/generate/outpaint/audio`) UI shipped.
    **Repaint's UI branch is not implemented** — blocked on a shared-worktree
    conflict in `Img2ImgPanel.tsx` at the time this phase landed. The backend
    and API (`POST /generate/aud2aud` with `mode="repaint"`) are complete and
    reachable by direct API calls; there is no UI path to reach them today.
    The `text_encoder_file` selection has no frontend surface either, for the
    same reason — it is reachable today only via `POST /models/load`.

- **acestep** — ACE-Step 1.5 (2B audio DiT + Oobleck VAE + Qwen3-Embedding TE);
  no row in the facts table above, which covers the image and video
  architectures. Generation-time LoRA facts:
  - **On `CompositeAdapterLayer`.** Each target Linear is covered once by a
    composite and each selected LoRA adds a NAMED branch
    (`"<request index>:<file basename>"`), so two ACE-Step LoRAs over the same
    module SUM instead of the second being refused, in either selection order,
    each at its own strength; `lora_stacking_unsupported` is gone. A single
    LoRA is bit-identical to the pre-composite loader (`torch.equal`, not a
    tolerance). The shape-mismatch skip runs BEFORE anything is installed, so a
    skipped target keeps its bare Linear rather than gaining an empty composite.
  - **One enumerator, `_acestep_lora_targets`, for both the sd-scripts apply
    pass and the restore**, and it is deliberately TWO halves. The trainer's
    own `iter_acestep_lora_targets` supplies the codec (imported from the
    training adapter since `e95b3595` so the key spelling cannot drift), but
    its predicate rejects a `CompositeAdapterLayer`, so an occupied target
    would vanish from it exactly when a second LoRA needs it. The second half
    finds every installed composite structurally (`isinstance` over
    `named_children`, never a path shape), which also covers the
    `encoder.lyric_encoder.layers.*` leaves the diffusers/PEFT remap can reach
    and the trainer's scope never names — that is what lets restore find them
    without a second hand-written traversal.
  - The diffusers/PEFT path stays key-driven (it is a foreign codec, so it
    resolves its own remapped paths through `_acestep_walk_module_path`), but
    it installs through the same `_wrap_with_lora_acestep` and its composites
    are discovered structurally at restore, so load and unload cannot disagree.
  - **Generation block swap uses recursive frozen bundles.** It is installed
    after LoRA and runtime-INT8 handling over `dit.decoder.layers`, so composite
    adapter branches are packed with their owning layer. Runtime-INT8 still refuses a LoRA'd
    DiT: `count_adapter_wrapper_roots` counts a composite as ONE root
    (verified: 1 root over 2 branches), and `_acestep_runtime_int8` still runs
    after the LoRA gate.
  - `_restores_acestep_lora` (the `functools.wraps` decorator each generate
    entry point carries, which keeps `inspect.getsource` resolving to the
    wrapped method) is unchanged, as are `lora_not_found`, `lora_incompatible`,
    `lora_partial` and the weakref-keyed bookkeeping.

## Anchors used

- `backend/core/model_loader.py` — detection, prediction config, zimage/flux2
  single-file loaders, comfy→official conversion.
- `backend/core/attention/registry.py` — per-arch attention backend routing
  (conduit vs diffusers dispatch, head_dim constraints, tq/flash/sage/native).
- `backend/core/pipeline_backends/{flux2,ideogram4,lens,minit2i,krea2,zimage,anima,ltx2}.py`
  — CFG conventions, text encoding, VAE staging.
- `backend/core/models/ltx2_block_loop_wrapper.py` — `Ltx2BlockLoopWrapper`
  (block swap, FBCache, Spectrum for generation; TREAD/BlockSkip attach points
  for training).
- `backend/core/training/ops/ltx2_ops.py` — LTX-2.3 training forward, TREAD/
  BlockSkip config attach/detach per step.
- `backend/core/models/minimax_h3/loader.py` — MiniMax-H3 component loading:
  header-driven config synthesis, the two QKV conventions, SwiGLU swap, audio
  weight-norm fold, TE prefix rewrite, the pinned VAE tiling policy and the
  fp8 dequant-only quantization policy. `h3_pipeline_ops.py` is the repo-owned
  denoise loop, both packed-layout builders (`t2va`/`fl2va` and `ref2va`), the
  layer-streamed `encode_prompt` (placeholder scatter + deepstack + mrope) and
  both decodes; `core/models/minimax_h3/vendor/` holds the frozen model classes
  (transformer with the ported AdaLN curve, both VAEs, the scheduler).
- `backend/core/models/minimax_h3/h3_references.py` — the `ref2va` media side:
  the released checkpoint's reference limits, the canvas and 2048-short-edge
  rules, the 24 fps / 32 kHz normalisation, the VAE-grid refusal for short
  reference videos, and the labelled `<Picture i>` / `<Audio j>` / `<Video k>`
  presentation the conditioner reads.
- `backend/core/models/minimax_h3_block_loop_wrapper.py` — block-loop
  re-ownership for block swap, guarded FBCache and gradient checkpointing.
- `backend/core/models/components/wiring.py` — `TemporalSpec` /
  `TEMPORAL_SPECS`: the per-video-arch clip-length, frame-rate and canvas
  contract read by route validation, bucketing, the video loader, the clip-cache
  key and `GET /schema/arch-capabilities`.
- `backend/core/training/{arch,ops,adapters}/minimax_h3*.py` — LoRA and experimental aligned Full training
  path (target set, joint video+audio objective, `audio_loss_weight`).
- `backend/core/inference/custom_sampling.py` — SD/SDXL CFG short-circuit at cfg==1.0.
- `backend/core/models/{lens,ideogram4,minit2i,krea2,anima}/*_loader.py` — component
  classes, completion sources (sibling dirs / hub fallbacks / env overrides).
- `backend/core/training/adapters/{sd15,sdxl,zimage,flux2,ideogram4,lens,minit2i,anima,krea2}_adapter.py`
  — TE-frozen policies, dual-transformer training, LLM-Adapter-only mode.
- `backend/core/training/MODEL_ARCHITECTURES.md` — SD1.5/SDXL/Z-Image component
  specs, forward-pass signatures, schedulers.
- `backend/core/inference/context_tiled_decode.py`,
  `backend/core/inference/global_group_norm.py` — the two tiled-decode options
  (`vae_tile_mode`, `vae_tile_global_norm`); install/uninstall via
  `PipelineManager._apply_vae_tiling`.
- `backend/core/keep_hot.py` — `keep_models_hot` model_key computation, VRAM
  guard, resident-set tracking, shared by `pipeline.py` and the 7 DiT
  `pipeline_backends/*.py` files (not `ltx2.py`).
- `backend/core/models/minimax_music3/loader.py` — directory/file detection,
  the `official/`-tree load, flat/GGUF DiT and 4-way text-encoder-builder
  dispatch (`detect_minimax_music3_text_encoder_source`), the header-only
  quantization/pruned-vocabulary censuses. `vendor/` holds the ported
  diffusers-PR model classes; `flat_remap.py` / `pruned_text_encoder_remap.py`
  / `convrot_remap.py` are the checkpoint-key remaps; `vocab_view.py` resolves
  full- vs. pruned-vocabulary AR dispatch by the loaded `language_model`'s own
  shape. `backend/core/pipeline_backends/minimax_music3.py` is the AR + flow +
  vocode generation loop (txt2aud, extend, repaint). See
  `docs/guides/MINIMAX_MUSIC3_DESIGN.md` for the full account.
- `backend/core/models/yue2/{loader,pipeline,artifacts}.py` — complete-file
  preflight/load, staged AR/NAR/VAE generation, and reproducibility sidecars;
  `vendor/{modeling_yue2,modeling_vae,protocol,sampling,nar}.py` holds the
  adapted checkpoint-compatible implementation.
## SenseNova SDXL Chimera

- Architecture id: `sensenova_sdxl_chimera`.
- Artifact: a directory containing `chimera.json`, `config.json`, and one or
  more safetensors shards. It pins an external SenseNova understanding source
  by content hash and bundles the selected SDXL donor VAE, or its saved aligned
  replacement codec after a VAE swap.
- Prediction formats: format 2 is v1 direct flow velocity; format 3 records the
  v2 endpoint-observable residual or direct-velocity contract; format 4 is v3
  `polar_tangent_flow` and includes an artifact-owned scalar radial head,
  calibrated latent mean/moment, polar path, and solver constants. Format 5 is
  v4 `destruction_coordinate_polar_flow`: it retains the v3 Beta(3,2) states,
  predicts tangents per unit destruction coordinate, gates native-prefix and
  pooled conditioning by clean-alignment energy, and integrates angle with
  `delta_d` while radius remains in `delta_t`. Formats are
  not relabel- or resume-compatible across prediction versions.
- Generation: four-channel SDXL-shaped U-Net, `t=0` noise / `t=1` clean time,
  SenseNova three-axis RoPE, SDXL time IDs, sequential or batched CFG, public
  timestep shift, and a generation-local post-RoPE cross-attention K/V cache.
  v1/v2 use Cartesian velocity integration. v3 feeds unit centered direction
  plus log-radius to one U-Net evaluation, guides only the projected tangent
  field, anchors the scalar radial speed to the positive branch, and advances
  radius/direction with exponential polar Euler. Production and training
  previews consume the same prediction contract and sampler controls.
  v4 preserves that radial/CFG split, but uses mixed-coordinate polar Euler and
  makes cond/null identical at the noise endpoint without suppressing the
  context-free U-Net field.
- VAE swap: experimental Full FT in the `unet`/`joint` stage, with RGB target
  codec bundling and `paired_spatial` initialization. All v1–v4 flow boundaries
  keep the target codec grid; native U-Net width is max(source,target channels).
  Source/target statistics, bridges and codec identity are restored without
  recalibration. Polar v4 adds a time-drift loss and integrates both `delta_t`
  drift and `delta_d` tangent; its artifact pins that additional contract.
  Small native CPU training, generation and optimizer continuation are verified;
  official full-weight training/quality acceptance remains pending. See
  `VAE_SWAP_MIGRATION_DESIGN.md` for the current boundary.
- Source-image editing: img2img uses deterministic flow SDEdit. Inpaint uses
  RePaint-style latent pinning with white meaning generate and black meaning
  preserve, followed by pixel-space source compositing; spatial outpaint uses
  the shared inpaint orchestration and its final exact preserved-region paste.
- Conditioning: the trainable bridge preserves all `L` rows of the frozen
  understanding prefix as `L x 2048` hidden states, its attention mask, and
  original `(t,h,w)` positions, plus a `1280` pooled vector. Ragged batches are
  right-padded and use packed variable-length attention. A separate 77-row head
  is used only for CLIP-teacher alignment. `_mot_gen`, the flow head, and the
  refiner are never materialized.
- Training: full-parameter only. `bridge_align` trains only the bridge; `unet`
  trains the complete donor-equal U-Net; `joint` trains both. Understanding and
  VAE stay frozen. A transplanted U-Net requires an aligned bridge; scratch
  diffusion training with an unaligned bridge requires an explicit override.
  `chimera_bridge_align_steps=N` optionally runs bridge-only for the first `N`
  completed steps before switching to `unet` or `joint`; the optimizer group
  census stays stable across the boundary and resume.
- v3 training: the diffusion loss is scalar radial MSE plus projected tangent
  MSE, exactly matching full-vector error in the orthogonal basis. The expected
  unit-RMS noise-end tangent target energy is about `pi^2`; this is an intended
  irreducible floor, not evidence of divergence. Adaptive timestep is therefore
  limited to `off` or `observe` until measured v3 runs show that it does not
  chase that floor. v3 always starts from a format-4 artifact at global step
  zero; v1/v2 checkpoints and controller state cannot be resumed into it.
- v4 training: radial MSE remains in `dt` units and projected tangent MSE is in
  Beta(3,2) destruction-coordinate units, avoiding division by `d'(t)`. It
  starts at step zero from a format-5 artifact. The supported v3 warm start
  inherits trunk/bridge/radial/REPA state, resets `conv_out`, and never imports
  optimizer or adaptive-controller state.
- Prefix scheduling: live-conditioning stages prefetch the next batch's frozen
  raw hidden/KV/mask/positions by default (depth 1), then run the current bridge
  on the main thread. `auto` uses a CUDA stream when off-device weights plus
  10 GiB headroom fit and pinned CPU otherwise. Ordinary `unet` uses the
  stronger complete-conditioning cache
  and therefore does not start the redundant prefix worker.
  Header-derived payload is about 24 KiB/token. A real
  `sensenova_int8.safetensors` probe on RTX 6000 Ada measured 19--22-token text
  prefixes at 0.45--0.52 MiB/sample and 88 ms steady-state GPU capture (the
  first call, including kernel warmup, was 609 ms; 2026-09-17).
- REPA: pixel-teacher representation alignment is supported for `unet` and
  `joint`, using the SDXL-shaped U-Net's deepest-down/mid/first-up spatial tap
  menu and the shared projector sidecar. `bridge_align` and `latent_stem` are
  refused before model load.
- Text output: i2t and text-instructed i2t use the frozen understanding-only
  path. Generation-time adapters are not applied to that path.
- Real bootstrap: `sensenova_int8.safetensors` plus
  `Illustrious-XL-v2.0.safetensors` produced the machine-local scratch artifact
  at `<PRIVATE_PATH>`. Its U-Net has 2,567,463,684 parameters;
  the embedded VAE identity is `d1851686c0205724` with scaling factor 0.13025.
- Dtype boundary: the measured runtime uses bf16 for the U-Net/bridge and fp16
  for the VAE. The artifact stores its VAE tensors in fp32, and training saves
  preserve those exact tensors rather than casting them to bf16; VAE inputs are
  cast at encode/decode boundaries.
- Measured smoke: resumed step-6 txt2img at 256x256 / 2 steps / CFG 1.0 peaked
  at 10.064 GiB. Joint training save/resume through step 2 peaked at 31,714 MiB
  (30.97 GiB); the resumed run, including checkpoint completion, took 88.5 s.
- Deferred gates: held-out alignment thresholds, reference-ti2i quality
  evidence, and v3 GPU acceptance measurements (checkpoint continuation,
  equal-state radial-CFG invariance, full-rollout radial boundedness, angular
  displacement, endpoint loss floors, VRAM, and equal-NFE quality). Reference-
  ti2i is not advertised before its independent image-conditioned bridge/joint
  gate passes, and transplant diffusion training remains refused while the
  bridge is unaligned.


### Iris hybrid boundary feature fusion

Optional `fusion: full_rank` is restored through the public hybrid factory for
both trunk and packed PiT streams; omission remains central-default none.
Iris CPU evidence covers independent three-field convolution/gradient math,
fitted6-family LoRA/full artifacts, strict optimizer continuation and generation
ownership restoration. Widths2560/4096 add19,660,800/50,331,648 parameters per
boundary; these counts are not a measured GPU memory cost. See
[the Iris implementation table](IRIS_3B_DESIGN.md) for bounded receipts and gates.


### Iris native RGB crop auxiliary loss

Iris applies opt-in crop reconstruction loss directly to predicted/target RGB,
using L1/MSE/YCbCr-DC or frozen VGG LPIPS. Crop side is measured in pixels;
VAE decode margin is inapplicable. Its SNR band uses actual shifted sigma.
CPU FP32 numerical and native full/LoRA continuation receipts, plus L1/MSE/DC
hybrid continuation, are recorded in [IRIS_3B_DESIGN.md](IRIS_3B_DESIGN.md).
Official-weight GPU quality/performance and owner UI/build remain pending.


### Iris multi-grid initialization

Public hybrid initialization accepts up to3 additional square resolutions via
central defaults, the strict REST request and the JSON settings panel. Iris
prepares native RGB and separate teacher trajectory buckets per grid, cycles
ordered grids per phase without changing update counts, and retains exact old
single-grid weights and lineage. CPU generation/full/LoRA continuation and
transactional restoration are verified; official-weight GPU quality and owner
UI acceptance remain open. See [the implementation table](IRIS_3B_DESIGN.md).


Iris initialization phases also accept the recorded compressed-skip LR multiplier
from main bede3ecd. Default1 preserves uniform updates; reduced rates affect skip
capture/restore modules only. Float/ConvRot CPU update scaling, REST lineage,
full/LoRA continuation and rollback are verified. It does not set later training
rates or establish GPU quality. See the latest Iris implementation-table section.


### Iris native control training runner

The public runner selects the Iris-specific frozen-base LLLite trainer.
Paired RGB and self-supervised RGB/RGBA outpaint, native artifacts, inventory
path weight initialization and MNT/GAS batch-boundary continuation have bounded
CPU receipts. Seam rings use pixels rather than SD latent cells. Frontend/schema
contracts expose its required settings. Canonical source preprocessing and validated pre-generated caches are connected
for static resize-aligned datasets, with paired-reference priority and restored
seed selection. Classical processors have bounded CPU receipts; learned detector
success, online augmentation/crop alignment and Standard native control remain pending. Full worker/HTTP, official-weight control GPU and
owner UI/build receipts remain open. See the latest
[control design](IRIS_3B_CONTROL_TRAINING_DESIGN.md).


Iris now has an independent Standard DiT control branch and strict native
artifact/inventory/info handling with bounded CPU receipts. It preserves saved
residual/hybrid U-Net topology; copy/random initialization starts with zero
block outputs. Public Standard training/preview, packed copy, branch checkpoint
management and official-weight GPU acceptance remain pending.


Iris Standard control is now connected to the public runner, optimizer/artifact
continuation and training previews alongside LLLite. Copy/random Standard,
paired/generated conditions and RGB/RGBA outpaint have bounded CPU receipts.
Full-worker/live HTTP, packed copy, branch memory controls, official-weight GPU
and owner UI/build remain open; see the latest control design.


Iris Standard control now honors branch gradient checkpointing, trunk prefix
limits, checkpoint-input CPU offload and training attention/query-chunk settings.
Copied initialization uses an independent meta-to-floating branch instead of
overwriting random physical weights. CPU replay/gradient and saved-tensor-volume
receipts exist; physical GPU memory/transfer benefit and packed copy remain open.


Standard copied initialization now accepts INT8, ConvRot INT8 and both FP8
formats, constructing an independent floating branch while preserving the packed
base. CPU receipts cover dtype/storage, artifacts, residual/hybrid topology and
public-runner update/resume; full-worker/live HTTP and official-weight control
GPU acceptance remain pending. See the latest control design and385-row census.


Native Iris Standard/LLLite ControlNet now has bounded public generation API
acceptance for txt2img/img2img/inpaint/outpaint: RGB/RGBA, direct/base64 conditions,
PNG/gallery publication and failure recovery. The capability table accepts native
controls. Native RGB reference style now has bounded CPU acceptance through all
four image routes, with ordered references, per-evaluation main attention capture,
conditional CFG injection, step gates and late release. Loaded block bounds are
validated before generation; active style guards Spectrum/FBCache. Separate style
guidance, nonzero reference RoPE offset and reserved frame RoPE remain refused.
See IRIS_3B_STYLE_GENERATION_CPU_AUDIT_2026_10.md for CPU composition and open
GPU/frontend gates. Bounded CPU public training create/start/
stop/update, real worker/manager/log monitoring and v2 history retention also pass
for Standard/LLLite (iris_3b_control_training_api_lifecycle_test.py). Interrupted
cleanup preserves metrics without a synthetic step-0 loss. Official-weight control
GPU, live TCP, production GPU coordination and owner UI/build acceptance remain
open; see the latest control design and iris_3b_control_job_api_test.py.

Iris Standard/LLLite Control also accepts matching explicit inherited residual/hybrid
topologies through public request/YAML/edit restoration and actual update/save/latest
continuation. The training panel shares header inspection, graph/preview and retry;
validation is scoped to model and method. Control requires a saved frozen base: new
structures must be saved with Full first, and configure is refused through request,
raw YAML and direct construction. See
`IRIS_3B_CONTROL_PUBLIC_TOPOLOGY_CPU_AUDIT_2026_10.md`; owner UI/build and official
GPU acceptance remain pending.

Frozen Iris Control eval bases now honor requested checkpoint replay/input
offload during autograd without enabling unrelated training-mode features.
CPU oracles prove independent base/Standard branch mutable ownership and grouped
optimizer continuation. Public native Control Block Swap/group constructor,
sampling and resume are CPU verified with floating/ConvRot bases; Standard needs
groups or fused backward, while LLLite adapters remain resident. Physical CUDA
transfer and official-weight Control acceptance remain pending.
See iris_3b_control_memory_test.py and the latest control design.


Native Iris TREAD also supports sequential region Full/LoRA and Standard/LLLite
Control. Local indices are selected once per region and shared with the batch,
Control branch and full-canvas auxiliary replay. Only actively routed spans are
excluded from the shared dropout mask; mixed/no-op regions retain ordinary dropout.
Gradient, sampler/save/latest, global-summary and crop/regularization CPU subsets
are in `IRIS_3B_PARTITION_TREAD_CPU_AUDIT_2026_10.md`. Region REPA/Block Swap and
folded/residual/hybrid routing remain refused; official GPU and owner UI remain
pending.

Native Iris folded BlockSkip now supports sequential RGB region Full/LoRA and
Standard/LLLite Control, including crop/SNR-Energy/seam canvas replay and global
summary updates. Core/condition/bridge gradient comparisons, front/back/both-edge
folding and actual sample/save/latest CPU subsets are recorded in
`IRIS_3B_PARTITION_BLOCKSKIP_CPU_AUDIT_2026_10.md`. Region REPA/Block Swap and folding with TREAD or
residual/hybrid remain refused; official GPU and owner UI remain pending.

Native Iris Standard/LLLite Control region training is CPU verified for aligned
full-canvas conditions, weighted/normalized outpaint maps, 2/4 regions and actual
update/sample/save/resume. Partition outpaint seam-gradient loss now includes cross-region boundary pairs;
official-weight GPU memory/quality remains pending. See the latest Control design.


Iris Standard/LLLite online Control images now derive preprocessing or outpaint
conditions from the same retained source as their RGB targets. Real collector
CPU decoding/drain with mocked networking, RGBA alignment and trainer continuation
are verified; paired-only online recipes without a processor are refused before
loading. Live-network/learned-detector/official-weight GPU acceptance remains open.


Iris native Control crop geometry records the target's executed PIL operations
and replays them on paired/generated conditions; outpaint uses the transformed
target RGB. Center/random crops and seeded epoch crop planning have bounded CPU
update/sample/save/resume receipts. Legacy SD outpaint geometry gates remain.
See the latest IRIS_3B_CONTROL_TRAINING_DESIGN.md section for exact scope and
pending physical GPU/owner UI acceptance.


### Iris Full and LoRA text encoder training

Iris optionally trains the dense Qwen3-VL language decoder in Full or LoRA, with
independent `text_encoder_1` optimizer/LR ownership. Full bundles decoder weights;
LoRA saves decoder attention/MLP factors and configuration identity. The default remains frozen. TE-only and DiT+TE training, MNT/GAS,
preview/save/latest continuation and live CFG/guidance null states have actual
tiny-Qwen CPU receipts. Trainable text modes execute live each step. Tokenizer
and architecture assets remain local companions. Six TE adapter families have
actual tiny-Qwen shared-trainer save/generation/latest receipts. TE1-specific LR
precedes the common TE LR and preserves explicit0. Vision/reference training remains refused; official 4B GPU acceptance and
owner UI/build are pending. See the latest TE sections in
[IRIS_3B_DESIGN.md](IRIS_3B_DESIGN.md).


### Iris ReLoRA effective-weight EMA foundation

Public ReLoRA is available on floating bases. Its EMA path averages the FP32 dense
`base + LoRA delta` weights across merge/reinit, with ordinary EMA for auxiliary
structural/REPA parameters. EMA companions carry the averaged base and zero-delta
adapters; full shadow/RNG/optimizer continuation and dense decoder exports are
verified on tiny models. Shadow storage costs four bytes per averaged parameter,
and EMA checkpoints/rollback require additional disk. CUDA/fused/offload and
official-weight acceptance remain pending. See [IRIS_3B_DESIGN.md](IRIS_3B_DESIGN.md).


Iris ReLoRA fused foundation additionally has CPU resident/fused Adafactor and
grouped AdamW parity through real mutable-transfer-engine hooks, native/residual
U-Net, dense EMA, pruning and step6 continuation. Merge/reinit invalidates cached
slot mappings; EMA waits for master transfers. Factored Adafactor moments are
pruned and random-mask order is stable across optimizer grouping. Physical CUDA/official-weight acceptance remains pending. See
`iris_3b_relora_fused_offload_test.py` and the Iris design audit.


Native Iris Control artifacts can optionally include a dense Qwen decoder.
Generation installs it for the request before TE adapters and restores the live
decoder on success/cancellation/failure; different decoder bundles conflict.
The info API/detail UI reports this component. Actual joint tiny Control+Qwen
updates, generation and next-step restoration are verified at the artifact
boundary. Public Control TE shared-trainer support remains pending; see
`iris_3b_control_text_artifacts_test.py` and the Iris design audit.


Iris Control's public shared-trainer TE path has disjoint decoder
ownership/LR, floating decoder checkpointing, dense save/validated resume,
learned frozen pretrained decoder retention, first-save/EMA budgeting and actual
local Qwen update/preview/step2-to4 continuation evidence. Explicit Iris resume
now reads ordinary EMA sidecars from the source checkpoint. Public request/YAML
and actual runner construction preserve the TE flag and TE1 LR. Conditioning
identity and complete-bundle latest/run contracts are enforced; GPU acceptance
is pending. See the Iris design audit and
`iris_3b_control_text_training_test.py`.


Iris native Control prompt identity: new shared-trainer exports carry a validated semantic conditioning declaration (tokenizer processing/vocabulary digest, prompt token recipe, hidden-layer selectors, output dimensions/length, padding and overflow/special-token policy). Generation, pretrained creation and resume compare it before weight mutation; selected-TE resume requires it. Legacy generation/pretrained artifacts remain compatible but do not prove semantic identity. Real tiny-Qwen CPU evidence: `backend/tests/iris_3b_conditioning_contract_test.py`. Public Control TE remains refused pending complete-bundle latest/run contracts and broader acceptance; see `IRIS_3B_DESIGN.md`.

Iris Control selected-TE continuation now requires a durable SHA-256 completion receipt for weights, training state/RNG, named optimizer ownership and optional EMA; latest falls back to an earlier complete compatible set and refuses when all existing TE candidates are incomplete. TE ownership is also recorded in the weight header. Weights-only pretrained initialization remains separate. CPU evidence: `backend/tests/iris_3b_control_resume_bundle_test.py`; per-run/extended-option public acceptance, auxiliary-state wiring and official-weight GPU verification remain pending. See `IRIS_3B_DESIGN.md` for cost and same-step failure semantics.

Iris Control TE pending gradients: receipt v2 now hashes and validates the optional occurrence gradient/scaler sidecar, while v1 remains compatible without it. Real tiny-Qwen Standard/LLLite exposure2 + GAS3 + MNT2 step2-to8 CPU continuation includes EMA on/off and input/final RNG parity. Iris checkpoints record the outer RNG of occurrence scopes; explicit gradient restore binds to the source directory. Shared CPU GradScaler next-update and refusal/cleanup evidence is in `backend/tests/occurrence_checkpoint_validation_test.py`. Public Control TE, auxiliary optimizer artifacts, full extended-option acceptance and physical/official GPU acceptance remain pending.

Iris native Control REPA: projector now has its shared owned optimizer group/LR, atomic step/epoch-bound sidecar, pre-component-mutation validation and actual resume restoration. Selected-TE receipt v3 includes ordinary/EMA projector files and projector optimizer/shadow ownership; v1/v2 non-REPA compatibility remains. Checkpoint sizing/pruning and DB primary-entry selection account for the auxiliary file. CPU evidence: `backend/tests/iris_3b_control_repa_training_test.py` (tiny teacher, actual local Qwen, Standard/LLLite, TE on/off, MNT2/GAS2 continuation). Official teacher/GPU and remaining per-run/extended-option combinations remain pending; public Control TE is enabled with the receipt/conditioning contract described below.

Iris native Standard/LLLite Control now exposes optional dense Qwen decoder training through the public API/YAML/UI. The generator no longer silently forces the selected flag off and preserves TE1-specific LR; the Iris trainer resolves those generated rates before constructing owned groups. Tiny real Qwen public-runner update/preview/optimizer/EMA/RNG continuation and isolated API create/start/stop/latest-resume lifecycles are covered by `iris_3b_control_public_text_training_test.py` and `iris_3b_control_training_api_lifecycle_test.py`. The transformer remains frozen; local tokenizer/config identity and complete continuation receipts remain required. Official 4B GPU and owner frontend build/type-check are pending.

Iris public ReLoRA now retains ordinary adapter rank/dtype and merge/reset settings when editing generated YAML. Native floating-base merge/reinit, optional decoder adapters, complete-bundle save/resume and effective-weight dense EMA are public; frozen packed transformer bases are refused before training even for decoder-only runs because merged companion publication requires floating weights. Public request/YAML/actual-runner CPU continuation is covered by `iris_3b_relora_public_training_test.py`; foundation tests no longer bypass public capability checks. Retain the adapter and companion merged base together for generation and the complete bundle for continuation. Official-weight GPU and owner frontend build/type-check remain pending.


Iris Reference Guide now projects native RGB state after each flow solver step,
using fixed private reference noise and next-sigma blending in entry order.
Signed strength [-2,2], effective-step bounds, source reuse and known-mask
restoration are supported. Nonzero configured Guide disables Spectrum/FBCache;
Style capture remains separate and Guide adds no transformer forwards. Public
Base64/direct uploads across all four image operations and image-operation reuse
have CPU ASGI/gallery evidence; frozen conductor and packed/residual/hybrid
compositions have bounded CPU evidence. Physical GPU and owner UI/build remain
pending. See IRIS_3B_DESIGN.md and the Reference Guide CPU audit; reference/vision
training flags are not enabled by this generation feature.


Iris Txt2Img/Img2Img support opaque cached `latent_id` responses for
loop_decode=none, carrying typed clean float RGB rather than VAE latents.
Img2Img input_latent_id preserves float precision or resizes in float RGB;
full/cheap publish an RGB image. Cache is CPU/process-local, 32-entry/256 MiB LRU,
with detached copies and RGB/VAE refusal. CPU actual API chains and native/
residual/hybrid packed compositions are verified; owner UI/build, GPU acceptance
remain pending. Loaded axis-specific loop dimensions are implemented using
native patch stride and cumulative main/pixel U-net reductions; nested residual
rectangles and isotropic hybrid geometry have CPU API evidence. See the RGB loop
and loop-geometry CPU audits and latest IRIS_3B_DESIGN.md table.


Iris generation consumes use_torch_compile via request-scoped main/pixel block
forwards, preserving native module/parameter keys and eager sampler/U-net/transfer
ownership. CUDA graphs are disabled. Compiler failures warn once and continue
eager, with Torch RNG restored before a Dynamo retry; cancellation and native
errors propagate. CPU AOT evidence is distinct from pending GPU Inductor and
owner frontend acceptance. See the generation compile CPU audit.

Iris public Full reference conditioning and optional dense Qwen Vision training
now accept use_reference_images/train_vision_encoder through API/YAML/runner,
including Vision-only scope. Vision requires references; other methods, external
Vision path and Vision gradient routing remain refused. Actual tiny local
Qwen/Iris CPU training, continuation and ordered shared previews no longer
substitute admission. UI controls are wired and statically reviewed; official
weights/GPU, owner build/type-check/browser, ordinary generation prefix and
Vision-bundle loading remain pending. See
[the public Full audit](../audits/IRIS_3B_PUBLIC_REFERENCE_FULL_CPU_AUDIT_2026_10.md).

### Ordinary reference bundle generation loading (2026-10-11)

The public Iris loader now recognizes learned Vision bundles and restores their
strict dense decoder/Vision/processor recipe for ordinary text generation.
Compatible text-encoder overrides retain learned Vision and atomically restore
the original bundle on reset; mismatched processors refuse. Single/sharded
Txt2Img/Img2Img/Inpaint and override ownership have actual tiny-Qwen CPU evidence.
See [the generation-loading audit](../audits/IRIS_3B_REFERENCE_GENERATION_LOADING_CPU_AUDIT_2026_10.md). This supersedes the earlier
ordinary-loader refusal; public ordered image-prefix generation API/UI transport
and official-weight GPU acceptance remain pending.

### Public ordered image-prefix generation (2026-10-11)

Existing ref_images multipart inputs now condition the positive Qwen prefix in
Txt2Img/Img2Img/Inpaint/Outpaint. Native sources are promoted without replacing
learned/runtime-packed decoder parameters; learned Vision bundles retain their
recipe/budget. Negative CFG/NAG is text-only. All three image panels have ordered
uploads, persistence and queue/loop File snapshots; owner UI/build is pending.
See [the public reference generation audit](../audits/IRIS_3B_REFERENCE_GENERATION_API_CPU_AUDIT_2026_10.md) for the 134-case
CPU receipt, temporary promotion RAM cost and remaining composition/GPU gates.
Earlier public image-prefix generation transport refusals are superseded.

### Selective native reference source (2026-10-11)

Native image-prefix generation now constructs the Qwen parent on meta, retains
the existing learned/runtime-packed decoder, and loads source Vision only.
Safetensors avoids language tensor reads and language-only shards. PyTorch zip
uses mmap; old non-zip fallback still reads full source storage. FP16/BF16
nonpersistent rotary buffers match the full loader.120 CPU cases passed;
official source RSS/GPU and owner UI acceptance remain pending. See
[the selective-source audit](../audits/IRIS_3B_SELECTIVE_REFERENCE_SOURCE_CPU_AUDIT_2026_10.md). Earlier duplicate-decoder promotion
cost notes are superseded for Safetensors sources.


### Public reference LoRA training (2026-10-11)

Iris now admits public reference-conditioned LoRA for transformer/decoder or
mixed scope with frozen Qwen Vision. Shared training, ordered HTTP previews,
all six adapter pairs and latest EMA/moment/RNG continuation have bounded tiny
CPU evidence. Dense Vision stays Full-only. Earlier Full-only/public-LoRA-pending
notes are superseded by [the public LoRA audit](../audits/IRIS_3B_PUBLIC_REFERENCE_LORA_CPU_AUDIT_2026_10.md).
Official-weight GPU, owner build/type-check/browser and reference ReLoRA/Control
remain pending.


### Public reference ReLoRA (2026-10-11)

Iris ReLoRA now supports frozen-Vision image prefixes with transformer/decoder
or mixed targets. Merged and EMA bases retain the complete reference conditioner;
reference loaders preserve decoder merged-base identity. Complete-base exports
increase disk/I/O cost even for transformer-only training. Actual shared CPU
merge/reset, active-branch generation, ordered preview and latest semantic
continuation evidence is scoped in [the ReLoRA audit](../audits/IRIS_3B_PUBLIC_REFERENCE_RELORA_CPU_AUDIT_2026_10.md).
This supersedes reference-ReLoRA refusal notes; dense Vision remains Full-only.
Reference Control, official GPU and owner UI acceptance remain pending.


### Public reference Control (2026-10-11)

Iris Standard/LLLite Control now admits frozen-Vision image prefixes through
public API/YAML, ordered shared previews and frontend controls. Dense decoder
training is optional; the RGB transformer and Vision remain frozen. Control
headers record the reference recipe and frozen Vision identity. Retain matching
original Qwen source or a learned reference bundle: Control does not bundle Vision.
Reference runs require schema-v4 complete continuation receipts even with a
frozen decoder. LoRA and Control selections share one compatible prefix budget,
and generation checks Vision before installing a private decoder.
See [the implementation table](../audits/IRIS_3B_PUBLIC_REFERENCE_CONTROL_CPU_AUDIT_2026_10.md).
Earlier reference-Control refusal/pending notes are superseded. Official-weight
GPU, real subprocess/live TCP, owner UI/build/type-check, external Vision
paths/routing and complete content/window receipts remain pending. Existing
386-option status counts are unchanged; this is bounded CPU acceptance.


### Reference Control real runner (2026-10-11)

The Control main runner now forwards reference/Vision settings to trainer.train.
Previously it reset dataset reference conditioning to false while reference
previews still rendered, producing incomplete continuation declarations. See
[the real-worker audit](../audits/IRIS_3B_REFERENCE_CONTROL_WORKER_CPU_AUDIT_2026_10.md)
for actual manager/subprocess/DB acceptance and precise remaining gates. Other
reference methods' worker lifecycles and live TCP remain pending. Source review
also found Control worker parameter-tracking/priority forwarding still missing.


### Iris Control priority and parameter tracking (2026-10-11)

Control runner now forwards priority/tracking options. The tracker measures the
trained branch and selected decoder, with dedicated Control update/drift metrics;
frozen RGB/Vision are excluded. Public stop before the current batch's first MNT
step no longer skips that batch on restart. See [the implementation table](../audits/IRIS_3B_CONTROL_PRIORITY_TRACKING_CPU_AUDIT_2026_10.md).
This supersedes the Control forwarding-gap note. Priority's central None default
adds its evaluation to the census (387 rows); broader epoch/crop priority
accounting, GPU, uninterrupted equivalence and owner frontend gates remain.


### Priority bucket/crop epoch plans (2026-10-11)

Iris priority now retains assigned canvases and complete crop/reference metadata
for prefix and normal tail. Crop per-epoch counts include repetitions and bucket
rounding before scheduler/DB/save setup; saved-epoch count selection preserves
mid-epoch continuation. A shared loop fix keeps configured batch size intact
after small tails. Full/LoRA and variable-count batch2 CPU receipts are in
[the implementation table](../audits/IRIS_3B_PRIORITY_CROP_BUCKET_CPU_AUDIT_2026_10.md).
Resolution curriculum priority, other methods' crop/epoch workers, GPU and
owner frontend gates remain pending. This supersedes the ordinary bucket/crop
priority accounting gap, not the broader composition gates.


### Priority resolution curriculum plans (2026-10-11)

Iris priority now counts repeated buckets in warmup and normal resolution phases,
rounds warmup against its repeated MNT plan, and initializes accurate epoch/step
targets. Path-seeded selection matches phase re-bucketing and saved-epoch counts
avoid false structure-change resumes. Native Full/LoRA max/random and checkpoint
suffix receipts are in [the implementation table](../audits/IRIS_3B_PRIORITY_CURRICULUM_CPU_AUDIT_2026_10.md).
This supersedes that fixed-dataset accounting gap. Control/ReLoRA workers,
reference/Vision/hybrid, changed recipes, GPU and owner frontend gates remain.


### Control priority crop/curriculum and constructor continuation (2026-10-11)

Iris Control now inherits a constructor checkpoint request into train() unless
the call explicitly overrides it, matching Full/LoRA continuation behavior.
Standard/LLLite priority crop/bucket and max/random curriculum run real RGB
condition oracles, frozen-base checks and Control weight continuation comparisons.
See [the implementation table](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_CPU_AUDIT_2026_10.md).
This supersedes the native in-process Control transform acceptance gap; real
workers, decoder/reference/Vision combinations, ReLoRA, GPU and owner UI remain.

### ReLoRA priority crop/curriculum continuation (2026-10-11)

Native ReLoRA step-unit merging now has 12 CPU continuation cases for priority
crop/bucket and resolution curriculum. Exact RGB suffixes, phase/merge counts,
merged base and adapter states match continuous training. ReLoRA frontend
fallbacks now read startup API defaults. See
[receipt](../audits/IRIS_3B_PRIORITY_RELORA_CPU_AUDIT_2026_10.md) for scope and remaining worker/GPU/UI gates.

### Control priority transforms through the public worker (2026-10-11)

Standard/LLLite crop and resolution curriculum each pass public manager/runner
stop/latest continuation with priority repeat2 and MNT2/GAS2. Four cases verify
actual condition RGB, crop windows, phase canvases, frozen base and persistent
metrics through12 worker launches. See [receipt](../audits/IRIS_3B_PRIORITY_CONTROL_TRANSFORMS_WORKER_CPU_AUDIT_2026_10.md).
Live WebSocket, official-weight GPU and broader compositions remain separate.

### Public reference gradient routing (2026-10-12)

Full/LoRA/ReLoRA/native Control now accept gradient_routing_ve with references.
Production batch-wide decoder freezing retains Vision/RGB/Control gradients;
plain/CFG-null batches retain decoder learning. Semantic receipt v2 records the
policy, treating legacy v1 as false. Frontend checkbox/submission and API defaults
are wired. See [CPU acceptance](../audits/IRIS_3B_GRADIENT_ROUTING_TRAINING_CPU_AUDIT_2026_10.md) for the tested scope,
checkpoint recomputation memory constraint and remaining worker/GPU/UI gates.

### Native Control reference-routing worker acceptance (2026-10-12)

Standard/LLLite reference routing now has public API/DB/process-manager evidence:
six real workers preserve exact decoder weights at priority steps2/4, then update
the decoder on ordinary data at step6. Persisted TE metrics are0,0,positive;
latest checkpoints retain semantic receipt v2/routing=true. Two routing cases
pass in82.40s; two routing-disabled reference regressions pass in81.46s.
See [worker receipt](../audits/IRIS_3B_GRADIENT_ROUTING_CONTROL_WORKER_CPU_AUDIT_2026_10.md).
Full/LoRA/ReLoRA routing workers, live WebSocket, official GPU and owner UI
acceptance remain pending; this does not establish worker numerical continuation parity.

### Public routing worker completion and ReLoRA entry fix (2026-10-12)

Full/LoRA/ReLoRA and Standard/LLLite Control now have bounded actual worker
routing receipts: priority decoder freeze, normal-data recovery, SQL TE metrics,
public stop/latest continuation, ordered previews and v2 policy persistence.
ReLoRA's worker passed uninitialized priority_training/concept_batch_order;
the runner now reads both from YAML/central defaults and preserves legacy paths.
Four matrix cases pass before that branch-local fix; corrected ReLoRA passes1
with a merge at6. Routing-disabled worker regressions pass2; related shared
regressions pass21. See [all-worker receipt](../audits/IRIS_3B_GRADIENT_ROUTING_ALL_WORKER_CPU_AUDIT_2026_10.md)
for failed-run history and exact scope. Live TCP/WebSocket, dense Vision workers,
worker numerical parity, official GPU and owner UI remain separate gates.

### Separate compatible Qwen Vision training source (2026-10-12)

Public Full/LoRA/ReLoRA/native Control accept vision_encoder_path with references.
Only Vision weights come from the compatible local Qwen3-VL directory; decoder,
tokenizer and conditioning recipe are retained. Shared training/save/latest,
Full learned-Vision reload, frozen-weight resume guards and request/YAML/edit
have bounded CPU receipts. Frontend source input/defaults/submission is wired.
See [source receipt](../audits/IRIS_3B_TRAINING_VISION_SOURCE_CPU_AUDIT_2026_10.md).
Public generation now accepts the same Vision directory per request and restores
the loaded source on success, failure or cancellation. Adapter identity is checked.
See [generation source receipt](../audits/IRIS_3B_GENERATION_VISION_SOURCE_CPU_AUDIT_2026_10.md).
Real frozen-Vision source workers now pass Full/LoRA/ReLoRA/Standard/LLLite
public stop/latest acceptance (5 CPU cases, 15 worker launches). See
[worker source receipt](../audits/IRIS_3B_TRAINING_VISION_SOURCE_WORKER_CPU_AUDIT_2026_10.md).
Mixed Full dense Vision now passes public worker stop/latest, learned-Vision
restoration/generation and ve parameter tracking after fixing source reset on
resume. See [dense worker receipt](../audits/IRIS_3B_DENSE_VISION_RESUME_WORKER_CPU_AUDIT_2026_10.md).
Broader worker scopes, official GPU/compositions and owner UI remain pending.


### Vision-only public Full worker (2026-10-12)

Explicit frozen denoiser/decoder/bridge with dense Vision now passes public
create/stop/latest worker acceptance after fixing the adapter-only admission
rule. Ordered references in every update retain a Vision gradient path; native
RGB/decoder remain frozen. Vision metrics, complete bundles and learned-Vision
generation are CPU verified. OpenAPI example and UI guidance agree. See
[Vision-only worker receipt](../audits/IRIS_3B_VISION_ONLY_PUBLIC_WORKER_CPU_AUDIT_2026_10.md).
Broader combinations, official-weight GPU and owner UI remain pending.


### Vision source changes on resume (2026-10-12)

Full reference resume preserves all checkpoint Vision tensors, frozen or learned;
the separate source is an initializer with compatibility validation. Frozen
LoRA/ReLoRA/Standard/LLLite Control resume refuses changed Vision weight identity.
Real CPU workers verify checkpoint preservation or refusal without advancing
metrics/artifacts, plus manager/coordinator cleanup. API detail/status preserve
the diagnostic; TrainingList/TrainingMonitor expose failed-run reasons and a new
start clears the previous error. See [source-change worker receipt](../audits/IRIS_3B_VISION_SOURCE_CHANGE_WORKER_CPU_AUDIT_2026_10.md).
Official code, Iris weights and Qwen3-VL-4B-Instruct cards were reconfirmed as
Apache-2.0. Broader GPU/compositions, source restore-and-retry and owner UI remain
pending.


### Frozen Vision recovery worker acceptance (2026-10-12)

LoRA/ReLoRA/Standard/LLLite now have a real-worker recovery receipt: restore the
original source after the identity refusal, start the same run without editing,
stop at4 and resume latest to6. Error detail/status clear, original artifacts
remain intact and loss steps stay contiguous. Four CPU cases pass (16 worker
launches). See [recovery receipt](../audits/IRIS_3B_VISION_SOURCE_RECOVERY_WORKER_CPU_AUDIT_2026_10.md).
This closes the earlier source restore-and-retry CPU gap for these fixtures;
official GPU, broader combinations and owner UI/build remain pending.


### BF16 reference Full CPU acceptance (2026-10-12)

Six actual trainer cases cover Vision-only, Vision+decoder and mixed DiT/decoder/
Vision scopes, with BF16 weights/training/export and autocast off/on. Exact CPU
checkpoint/optimizer/EMA/RNG continuation and learned-reference generation pass.
See [BF16 receipt](../audits/IRIS_3B_BF16_REFERENCE_CPU_AUDIT_2026_10.md).
Owner run176 was active; official CUDA, public BF16 workers, broader compositions
and owner UI/build remain pending.


### Saved summary Full base → additive LoRA (2026-10-12)

The earlier refusal is superseded: Full summary weights stay frozen and LoRA
trains a separate zero-output summary payload. Generation and resume validate
the recorded summary-base identity. Six adapter families, native/residual/hybrid
partition continuation and a genuinely trained native Full-to-LoRA lifecycle
pass CPU checks; OpenAPI/API and UI guidance agree. See
[additive-base receipt](../audits/IRIS_3B_GLOBAL_ADDITIVE_BASE_CPU_AUDIT_2026_10.md).
Official GPU, public workers, packed conversion/reference combinations and owner
UI/build remain pending.


### Packed saved summary bases (2026-10-12)

A 26-case CPU matrix accepts INT8/ConvRot/FP8 E4M3/E5M2 original summaries with
separate floating additive payloads. Direct LoRA/LoHa/LoKr and native/residual/
hybrid shared LoRA continuation, plus native training-time FP8 companions, pass.
The summary output layer is genuinely packed; frozen bytes and matching converted
base identity are verified. See [packed summary receipt](../audits/IRIS_3B_GLOBAL_PACKED_BASE_CPU_AUDIT_2026_10.md).
Official GPU, BF16 packed compute, public workers, reference/swap compositions and
owner UI/build remain pending; earlier packed-composition CPU pending notes are
superseded only for this matrix.


Iris region REPA follow-up: native/residual/hybrid Full/LoRA and Standard/LLLite
Control use one full-image teacher grid per canvas pair and area-weighted core
student taps, with restored coarse grids, shared projector groups/sidecars and
latest optimizer restoration. The CPU gradient/scaler/crop/regularization and
public Control MNT/GAS scopes are recorded in
`docs/audits/IRIS_3B_PARTITION_REPA_CPU_AUDIT_2026_10.md`; earlier region REPA
refusals are superseded. Tap compatibility guards, region Block Swap/fused
refusals and broader composition/GPU/owner UI acceptance remain unchanged.


Iris current-main U-Net integration: main `7d24f293` is merged with Iris native
RGB trunk/PiT geometry, strict fusion/artifact, multigrid and CPU offload
contracts retained. Full-rank region REPA gradient/scaler/regularization and
Full/LoRA/Standard/LLLite projector continuation CPU scope is recorded in
`docs/audits/IRIS_3B_MAIN_UNET_MERGE_CPU_AUDIT_2026_10.md`. Anima measured
candidates and codec/trend measurements retain their own architecture scope.
Official GPU and owner frontend acceptance remain pending.


### Iris region Block Swap follow-up (2026-10-12)

Native/residual Full/LoRA and Standard/LLLite region training now uses host
gradient accumulation with fixed weights until the conventional optimizer
boundary. MNT/GAS save/latest continuation and token-threshold full-frame
fallback have mutable CPU-engine receipts. Public Control memory forwarding
and frozen U-Net checkpoint replay are corrected. The Full REPA oracle now
unfreezes the entire body; earlier body-gradient evidence is superseded by its
strengthened rerun. See [CPU receipt](../audits/IRIS_3B_PARTITION_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Extra host buffers/blocking copies are required; AdamW/groups0 is the tested
optimizer scope. Hybrid/fused remains refused; physical CUDA, broader
compositions and owner UI acceptance remain open.


### Iris native folded-region swap follow-up (2026-10-12)

Native Full/LoRA and Standard/LLLite permit Folded BlockSkip with region Block
Swap using the conventional host-gradient accumulation path. Full/Control
stitched-core gradients and auxiliaries, MNT/GAS and threshold continuation,
summary/REPA updates and public setting restoration have bounded CPU evidence.
See [folded swap audit](../audits/IRIS_3B_PARTITION_FOLDED_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Non-region/foreign folded swap, residual/hybrid folding and fused region updates
remain refused. Host RAM/blocking copy costs persist; physical CUDA, broader
compositions and owner frontend acceptance remain pending. UI help is corrected.

## Packed region Block Swap acceptance (2026-10-12)

Four packed source formats now have native/residual Full/LoRA and native folded
CPU continuation evidence. Full explicitly materializes lossy floating weights;
LoRA retains frozen bytes. Native runtime FP8 conversion, MNT2/GAS2 save2→4,
checkpoint generation and exact adapter restoration on success/exception are
verified. See [packed swap audit](../audits/IRIS_3B_PARTITION_PACKED_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Physical CUDA, Control/reference/summary compositions and owner UI remain open.

## Packed Control region swap and UI recovery (2026-10-12)

Standard/LLLite now have four-format packed native/residual and native folded
CPU save/latest and generation evidence with REPA, crop and regularization.
Frozen base bytes remain unchanged; Standard writes back its trainable branch
and LLLite correctly has no base D2H writes. Iris UI explains region constraints
and offers explicit schema-default recovery for a carried H2D-only=true flag.
See [packed Control swap audit](../audits/IRIS_3B_PARTITION_PACKED_CONTROL_BLOCK_SWAP_CPU_AUDIT_2026_10.md).
Physical CUDA, broader compositions, full workers and owner UI remain open.

## Packed Control swap numerical continuation (2026-10-12)

Four packed formats and Standard/LLLite native/residual/native-folded profiles
now compare separate step2→4 resume with a continuous step4 shared-trainer run.
Control/projector, optimizer/scheduler and Python/PyTorch RNG match within the
stated CPU scope. Older optimizer sidecars are explicitly retained.
See [Control continuation audit](../audits/IRIS_3B_PARTITION_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md).
Physical CUDA, broader compositions/full workers and owner UI remain open.

## Common REPA auxiliary acceptance correction (2026-10-12)

Full/LoRA actual-projector helpers now initialize configured regularizers and
forward crop arguments to train. Public Standard/LLLite region helpers verify
positive crop/SNR/Energy execution, including native/residual/hybrid and scoped
swap/folding. Earlier constructor-only auxiliary claims are corrected;
production runner already had the wiring.
See [common REPA auxiliary audit](../audits/IRIS_3B_COMMON_REPA_AUXILIARY_CPU_AUDIT_2026_10.md).
Physical CUDA, broader compositions/full workers and owner UI remain open.

## Training memory recipe UI recovery (2026-10-12)

Iris memory settings now offer explicit checkpointing enable and region groups
schema-default reset, alongside H2D-only recovery. Canonical/legacy region flags
are recognized; readiness/loading guards and restored fields are preserved.
Region optimizer help now describes conventional groups0 updates. Served API
defaults and actual TSX predicates/callbacks pass16 Node cases; related runtime
regression passes17 Python cases.
See [memory UI recovery audit](../audits/IRIS_3B_TRAINING_MEMORY_UI_RECOVERY_AUDIT_2026_10.md).
Owner build/type-check/browser and physical CUDA extended acceptance remain open.

## Inspected Block Swap count (2026-10-12)

Iris UI uses inspected main/enabled-pixel counts and count-1 bounds, replacing
the fixed30 estimate. Stale/missing metadata has no guessed bound/percentage;
non-editor methods use scoped header inspection with cancellation/error/retry.
Backend stream widths/counts and preset selection honor pixel.enabled=false.
Six actual single/sharded package responses feed the TSX/helper tests;63 related
Python regressions and the final focused2 tests pass.
See [inspected count audit](../audits/IRIS_3B_INSPECTED_BLOCK_COUNT_UI_AUDIT_2026_10.md).
Owner build/type-check/browser and physical CUDA extended acceptance remain open.

## Patch-only RGB runtime acceptance (2026-10-12)

Pixel-disabled layouts now have12 Math SDPA FP32 CPU Full/LoRA native/residual/
hybrid and supported swap/folding cases: positive crop/SNR/Energy, MNT2/GAS2
save2→4 versus continuous state, checkpoint/LoRA generation through3 solvers,
source/mask preservation and sampler cancellation. Default CPU attention hybrid
Full exceeds the unchanged3e-7 continuation bound at3.3155e-7; it remains open.
See [patch-only CPU audit](../audits/IRIS_3B_PATCH_ONLY_TRAINING_CPU_AUDIT_2026_10.md).
Physical CUDA, packed/Control/reference/summary compositions and owner UI remain
open. Production attention/defaults are unchanged.

## Resident region optimizer guidance (2026-10-12)

UI now scopes CPU-capable optimizer requirements to active region Block Swap;
resident region updates use conventional backward/groups0 and the selected
optimizer device contract. Eight Full/LoRA canonical/legacy GPU-optimizer
request/YAML/preflight restoration cases pass without GPU updates. Related25
Python tests and16 served-default frontend cases pass.
See [resident optimizer UI audit](../audits/IRIS_3B_RESIDENT_REGION_OPTIMIZER_UI_AUDIT_2026_10.md).
Owner UI/build and physical GPU optimizer acceptance remain pending; owner
main GPU training is active. No production optimizer/default changes are made.

## Short native model inspection (2026-10-12)

Valid short native layouts now return physical inspection metadata without
requiring a configurable U-Net. initial_spec/hybrid_default_spec are null
when streams cannot satisfy existing topology bounds. OpenAPI/type parity and
editor null guards preserve native inspection and restored recipes. Depth1/2/3
with pixel on/off, actual header responses and TSX logic pass58 regressions.
See [small inspection audit](../audits/IRIS_3B_SMALL_NATIVE_INSPECTION_CPU_AUDIT_2026_10.md).
Owner UI/build and broader runtime/GPU acceptance remain open; topology minimum
and protected boundaries are unchanged.

## Iris loaded quantized export job (2026-10-12)

The shared API job now uses the strict Iris native writer for all four packed
formats, retains owned learned conditioner bundles and publishes only new
destinations. CPU API/round-trip/failure evidence passes135 tests plus12 subtests;
five actual TSX callback/count/error tests pass. Earlier UI export job pending
notes are superseded. Owner UI/build and official-weight GPU export remain open.
See [export job CPU audit](../audits/IRIS_3B_QUANTIZED_EXPORT_JOB_CPU_AUDIT_2026_10.md).

## Owned runtime FP8 decoder export (2026-10-12)

Ordinary and reference learned bundles now export a floating snapshot of the
runtime E4M3/E5M2 decoder without changing live packed modules. Eight FP32/BF16
CPU job reloads preserve exact decoder outputs; three policy/scale failures leave
no artifact. The combined suite passes146 tests plus12 subtests. The earlier
packed-decoder export refusal is superseded for this dequantized runtime scope.
Larger floating bundles and CPU staging are explicit; official CUDA/resource
measurements and owner UI/build remain pending.
See [runtime decoder export audit](../audits/IRIS_3B_RUNTIME_DECODER_EXPORT_CPU_AUDIT_2026_10.md).

## Packed export topology and CPU alignment (2026-10-12)

Actual API exports now cover native/residual/hybrid, four packed formats and
learned global summary on/off. Exact stored state/declarations and72 sampler
comparisons pass, with measured zero output difference in these CPU fixtures.
The loader repairs an unaligned floating Linear view discrepancy amplified by
ConvRot activation rounding, copying only affected packed-artifact CPU Linears.
The combined export suite passes162 tests plus12 subtests. Official CUDA, memory
measurements and owner UI/build remain open.
See [packed export topology audit](../audits/IRIS_3B_PACKED_EXPORT_TOPOLOGY_CPU_AUDIT_2026_10.md).

## Hybrid region Block Swap (2026-10-12)

Full/LoRA and inherited Standard/LLLite hybrid region recipes now admit Block
Swap with conventional backward/groups0 and no encoder replay. CPU gradient,
MNT/GAS/optimizer latest, REPA/crop/regularizer and four-format packed subsets
pass121 tests across the stated runs;14 frontend inspection/recovery tests pass.
Legacy aliases are preserved through API/YAML/edit without injecting omitted
canonical defaults. Earlier hybrid refusal notes are superseded for this scope.
Standalone non-region swap, replay/ReLoRA/folding/fused updates remain refused.
Physical CUDA and owner UI/build remain open.
See [hybrid swap CPU audit](../audits/IRIS_3B_PARTITION_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md).

## Hybrid packed Control numerical continuation (2026-10-12)

Eight Standard/LLLite hybrid cases cover four packed formats, MNT2/GAS2,
REPA/crop/SNR/Energy and six streamed blocks. Step2 explicit cross-directory
resume to4 matches continuous step4 Control/projector/optimizer/scheduler at
the existing3e-7 bound; Python/PyTorch RNG and frozen base bytes match exactly.
The earlier hybrid numeric-continuation pending note is superseded. Physical
CUDA, official-weight quality/resources and owner UI/build remain pending.
See [hybrid Control continuation audit](../audits/IRIS_3B_HYBRID_CONTROL_SWAP_CONTINUATION_CPU_AUDIT_2026_10.md).

## Full-frame hybrid Block Swap (2026-10-12)

Full/LoRA and inherited Standard/LLLite now use host gradient accumulation with
region disabled, conventional CPU-capable optimizers and groups0. Four packed
formats have actual update/continuation evidence.116 unique backend cases and18
frontend helper/callback cases pass across the stated runs. Saved topology is
resolved during Control preflight and UI inspection; default/readiness/error
guards retain valid recipes. The old region-enable requirement is superseded.
Replay/ReLoRA/folding/fused updates, physical CUDA and owner UI/build remain
refused or pending as specified.
See [full-frame hybrid swap CPU audit](../audits/IRIS_3B_FULLFRAME_HYBRID_BLOCK_SWAP_CPU_AUDIT_2026_10.md).

## Accumulated Adafactor and floating CPU alignment (2026-10-12)

Iris region and full-frame hybrid Swap now use ordinary Adafactor updates with
groups0; automatic fused selection no longer rejects this CPU-capable optimizer.
Floating CPU Linear checkpoint views receive the same alignment repair as
packed loads, resolving a residual Full continuation discrepancy without changing
optimizer algebra, attention or numerical bounds.83 backend and20 frontend
cases pass. Actual clipping guidance, inherited topology and old fused policies
are preserved. CPU-copy cost and physical CUDA/precision/owner UI acceptance
remain open.
See [accumulated Adafactor CPU audit](../audits/IRIS_3B_ACCUMULATED_ADAFACTOR_CPU_AUDIT_2026_10.md).

## Patch-only default CPU attention (2026-10-12)

The floating CPU Linear alignment repair also resolves the earlier default
attention hybrid Full continuation gap at the unchanged3e-7 bound.14 Full/LoRA
patch-only default-attention cases include hybrid Swap, positive crop/SNR/Energy,
MNT2/GAS2, saved generation with three samplers, masks and cancellation/rollback.
The combined default/inspection/rewiring suite passes45 tests. No Math SDPA is
forced, and production defaults remain unchanged. Physical CUDA, extended
compositions and owner UI/build remain pending.
See [patch-only default CPU audit](../audits/IRIS_3B_PATCH_ONLY_DEFAULT_CPU_AUDIT_2026_10.md).

## Hybrid conventional Swap EMA (2026-10-12)

AdamW/Adafactor with region off/on now has19 EMA CPU cases across Full/LoRA and
public Standard/LLLite Control. Update cadence, named FP32 shadows, complete
EMA generation artifacts and shadow/counter optimizer continuation are checked
with unchanged bounds. Control uses ConvRot, MNT2/GAS2 and auxiliary losses.
This adds scoped evidence; production EMA/default/API/frontend are unchanged.
Physical CUDA/precision, other formats/components and owner UI/build remain open.
See [hybrid Swap EMA CPU audit](../audits/IRIS_3B_HYBRID_SWAP_EMA_CPU_AUDIT_2026_10.md).

## MOSS checkpoint-input CPU storage

The existing CPU checkpoint controls reach selected joint-block and differentiable tile inputs for LoRA/Full/FP32 ReLoRA/native Control. Sync v1 keeps standard non-reentrant CPU storage. Async v2 stages D2H/H2D with the shared event-ordered bounded engine, sharing the existing pinned budget with async activation dispatch or owning the pool per complete forward/backward attempt. Cleanup precedes OOM retries; private checkpoint byte counters preserve dispatcher accounting, and old arena generations reject delayed backward. Active mode/budget bind exact continuation; older pinned-restore v1 states require a fresh run. CPU-only runs bypass CUDA allocation/query, and disabled defaults retain older recipes. Caption/Qwen/refiner activation policies stay unchanged. CPU protocol/gradient/training/continuation/compiler evidence and remaining real-CUDA/owner UI gates are recorded in `docs/audits/MOSS_IMAGE_ASYNC_CHECKPOINT_2026_10.md`; the original sync/pinned-restore milestone remains in `docs/audits/MOSS_IMAGE_CHECKPOINT_OFFLOAD_2026_10.md`.


### MOSS activation dispatch

Existing activation-dispatch controls now have CPU policy/integration acceptance across Full/LoRA/FP32 ReLoRA/native Control. Independent gradients, packed parent-hybrid/global-summary/live-Qwen pending continuation, fast/offload/proactive-split/fixed-batch decisions and retry-pool generations are exercised with synthetic CUDA telemetry and host-backed copies. CPU execution bypasses CUDA availability/allocator queries; UI defaults come from the schema. Physical GPU peaks, DMA, VRAM/speed/quality and remaining combinations stay pending. See `docs/audits/MOSS_IMAGE_ACTIVATION_DISPATCH_2026_10.md`.


### MOSS Control depth and learning rates

Native Control residual blocks now share the physical depth of their matching joint blocks for layer-wise LR decay; the conditioning encoder remains unscaled. Active Control depth semantics/factor bind exact continuation, with legacy unmapped states requiring a fresh run. Independent all-parameter AdamW deltas, nine actual Full/LoRA/Control schedules, ReLoRA restarts, base/zero component rates, packed U-Net/Qwen pending continuation and grouped Control are CPU verified. CUDA/quality and remaining combinations remain pending. See `docs/audits/MOSS_IMAGE_LEARNING_RATES_2026_10.md`.

### MOSS epoch crops

LoRA/Full/FP32 ReLoRA now apply the shared epoch crop plan to actual VAE input pixels. Bucketing is required; codec/U-Net alignment, on-the-fly latents and active-policy/grid continuation are enforced. MOSS has no SDXL time_ids. Native and packed parent-hybrid live-Qwen pending continuation is CPU verified. Online crop support is described in `docs/audits/MOSS_IMAGE_ONLINE_CROP_2026_10.md`; selected swapped-codec/REPA/auxiliary-loss combinations have later bounded audits, while GPU quality remains unaccepted. See `docs/audits/MOSS_IMAGE_CROP_AUGMENTATION_2026_10.md`.

MOSS Control epoch-crop follow-up: paired maps, detector inputs and outpaint known pixels now follow the same original-image crop as the VAE target. Condition caches bind crop geometry and active Control continuation records the policy. See `docs/audits/MOSS_IMAGE_CONTROL_CROP_2026_10.md` for CPU acceptance and remaining GPU/combination gates.

MOSS priority epoch-crop follow-up: priority and ordinary images preserve actual crop geometry and metadata; entry order/repetition use exact per-epoch counts and effective-policy continuation. Control priority YAML and noncrop paired-reference retention are wired. Curriculum is covered by the later crop audit; priority/online cross-product and GPU acceptance remain pending. See `docs/audits/MOSS_IMAGE_PRIORITY_CROP_2026_10.md`.

MOSS crop curriculum follow-up: normal/warmup grids use lcm(64, physical codec/U-Net alignment) and exact cumulative warmup batch/MNT counts, including priority repetitions. Active schedules bind continuation. Native/packed parent-hybrid all-method phase transitions and pending continuation are CPU verified; GPU and schedule extension/rebase remain pending. See `docs/audits/MOSS_IMAGE_CURRICULUM_CROP_2026_10.md`.

MOSS ordinary ReLoRA full-reset continuation now retains intentional empty moments with strict named reset metadata, avoiding accidental fresh-group LR rewarmup. Full/partial empty states preserve checkpoint groups/LR; altered or absent legacy proof refuses. Existing grouped-reset proof stays separate. See `docs/audits/MOSS_IMAGE_CURRICULUM_CROP_2026_10.md`.


MOSS selected inherited calibrated-codec epoch crops now have CPU acceptance with resolution curriculum and pixel REPA across Full/LoRA/FP32 ReLoRA/native Control. Selected MSE auxiliary-loss, priority and outpaint cases retain frozen codec state, train the projector and reproduce model/optimizer/pending gradients after continuation. Trained artifacts generate with matching codec geometry and identity metadata. Public create/edit/params/YAML/preflight accepts the combined existing options. This matrix uses tiny floating FP32 fixtures and a synthetic frozen teacher; official-weight GPU/quality, real teacher domains and remaining combinations stay pending. See `docs/audits/MOSS_IMAGE_CODEC_CROP_OBJECTIVES_2026_10.md`.


MOSS `concept_batch_order` now composes with resolution curriculum when epoch crop augmentation and bucketing are enabled; CPU acceptance uses resize bucketing. Warmup counts actual focus/background/replay and fixed/uniform multiplied batches per physical crop grid, times MNT. The loaded checkpoint's concept seed is read before grid planning; the active concept hash/seed and effective schedule bind continuation. Per-epoch saved batch counts follow the actual concept plan. Priority remains refused; online concept ordering uses journaled crop or ordinary geometry, as described in `docs/audits/MOSS_IMAGE_ONLINE_CONCEPT_2026_10.md`. Noncrop concept curriculum now has separate support described in `docs/audits/MOSS_IMAGE_CONCEPT_RESOLUTION_2026_10.md`. See `docs/audits/MOSS_IMAGE_CONCEPT_CURRICULUM_2026_10.md` for CPU evidence and limits.


MOSS concept resolution curriculum also works without epoch crops: resize bucketing uses deterministic per-item/epoch max/random geometry, or disabled bucketing uses the shared original-size area fit. Actual focus/background/replay/multiplier counts determine the complete warmup epoch and total epoch-based steps. Phase geometry is applied before latent caching; disk caches generate missing shapes per epoch, while swap/immediate encoding keep their existing modes. Disk latents retain the shared center-crop pixel policy, including regeneration; the exercised immediate/swap path uses resize. Active grid, geometry, pixel policy, seed, concept and count digest bind exact continuation. `resolution_precompute` reports planning progress without advancing training steps. See `docs/audits/MOSS_IMAGE_CONCEPT_RESOLUTION_2026_10.md` for bounded CPU evidence and remaining cross-products.

MOSS online epoch-crop follow-up: ready images are captured at epoch planning into owned compressed objects and immutable combined batch journals. Native/packed parent-hybrid LoRA/Full/FP32 ReLoRA/Control CPU continuation, REPA and artifact generation are verified. Keep `.moss-online` with training checkpoints; unrecorded future epochs collect fresh inputs. Online concept ordering now uses a journaled combined source/exposure pool with epoch crops/bucketing (see `docs/audits/MOSS_IMAGE_ONLINE_CONCEPT_2026_10.md`); resolution curriculum has recorded-count support described in `docs/audits/MOSS_IMAGE_ONLINE_CURRICULUM_2026_10.md`. Noncrop online behavior is unchanged. See `docs/audits/MOSS_IMAGE_ONLINE_CROP_2026_10.md`.

MOSS online crop curriculum follows actual recorded ordinary/injected batches times MNT and switches only after a completed warmup epoch. Compact phase/base-count/cumulative proof survives pruning of old journals. Future epoch totals estimate ordinary data until collection; explicit step limits stay fixed. Native/packed parent-hybrid all-method CPU pending continuation, REPA/Control and artifact generation are covered in `docs/audits/MOSS_IMAGE_ONLINE_CURRICULUM_2026_10.md`. Shared bucket generation excludes zero axes after alignment, fixing a small-grid/large-alignment crop failure. GPU and remaining cross-products are pending.

MOSS online collector query selection now uses a private run-seed/domain RNG, bound to runtime and crop-journal contracts. Transport-mocked real worker threads preserve training RNG and support all-method CPU pending continuation/REPA/curriculum/generation; drawn-seed strict signatures now track the validated restored seed. Old online checkpoints without that contract require fresh training for exact continuation. Live service, unrecorded future arrival equivalence, GPU and owner UI acceptance remain pending. See `docs/audits/MOSS_IMAGE_ONLINE_RNG_2026_10.md`.

MOSS online concept ordering now composes with epoch crops/bucketing, including resolution curriculum. Captured tags and ordinary sources feed the final shared classification/replay/exposure plan; canonical identities and recorded source/caption/occurrence proofs bind moved-folder continuation. A newly eligible label can merge partial ordinary batches, so effective batch deltas are signed. Priority plus concept ordering remains refused; noncrop online concept plans now use recorded ordinary max/random/no-bucket geometry described in `docs/audits/MOSS_IMAGE_ONLINE_RESOLUTION_2026_10.md`. See `docs/audits/MOSS_IMAGE_ONLINE_CONCEPT_2026_10.md` for the tested matrix and remaining acceptance.

MOSS noncrop online concept ordering now has a deterministic combined source/exposure plan on ordinary bucketing or aligned area-fit geometry. Recorded original/selected dimensions, canonical identities and saved latent windows bind moved-folder continuation. Resolution warmup uses observed combined complete-epoch counts. Ordinary nonconcept noncrop online injection stays volatile. See `docs/audits/MOSS_IMAGE_ONLINE_RESOLUTION_2026_10.md` for exact CPU acceptance and remaining boundaries.

MOSS ordinary online-concept Control also supports encode-time random pixel crops, including paired maps, generated conditions and outpaint. Exact resized-canvas geometry follows latent windows through checkpoints; dynamic condition pre-generation becomes on-demand caching. See `docs/audits/MOSS_IMAGE_DYNAMIC_CROP_2026_10.md` for CPU verification and remaining scope.

MOSS Control center/random pixel fitting also works in ordinary or priority training without online collection/concept ordering. Standalone random-crop runtime state owns saved window geometry; center geometry derives from the original source canvas. See `docs/audits/MOSS_IMAGE_ORDINARY_CONTROL_FIT_2026_10.md` for bounded CPU acceptance.

MOSS native Control supports offline disk latents for resize/center-crop fitting, including priority ordering. A versioned transform/device-specific namespace separates the new producer from legacy center-only caches. Source/transform-seeded posterior draws preserve global RNG and reproduce missing latents during setup or training. Random/epoch crops and online collection still require on-the-fly encoding. See `docs/audits/MOSS_IMAGE_CONTROL_DISK_LATENTS_2026_10.md` for CPU acceptance boundaries.

MOSS native Control REPA follows exact target bucket pixels for recorded random-crop latent windows and offline resize/center disk latents. Saved resized-canvas geometry reconstructs the teacher view, including upscaled source crops. The versioned Control transport binds continuation; older affected Control REPA optimizer/runtime states require fresh compatible training. Other architectures keep their shared refusal. See `docs/audits/MOSS_IMAGE_CONTROL_REPA_PIXELS_2026_10.md` for CPU acceptance and remaining scope.

MOSS journaled online Control REPA can reopen owned source images for immediate or windowed latents, including resize/center/random pixel fitting, combined concept exposures and resolution warmup. Its startup notice distinguishes owned journals from ephemeral injected images. Ephemeral swap prefill reads ready-image bytes; released pixels retain the injected-only REPA skip policy, while Outpaint-retained pixels remain usable by the teacher; warning emission no longer depends on a later conditional import. See `docs/audits/MOSS_IMAGE_ONLINE_CONTROL_REPA_2026_10.md` for CPU scope and remaining acceptance.

MOSS native Control frozen-FP8 follow-up: E4M3FN/E5M2 quantize the native DiT
while Control and Qwen retain established precision. Floating-Qwen text DoRA is
allowed. Artifacts bind the source/function and exact continuation; generation
owns base executors over Control strength/start/end windows and rejects active
incompatible base policies. CPU acceptance includes pending continuation,
ConvRot parent-hybrid sources, calibrated codecs/global summaries, actual
pipeline PNG receipts and cancellation restoration. See
`docs/audits/MOSS_IMAGE_FP8_CONTROL_2026_10.md` for boundaries; GPU acceptance
remains pending.
MOSS frozen FP8 training can use H2D-only block swap. Code/scale/bias buffers
retain their dtype while adapter/structural leaves remain resident; existing
FP8 and frozen-ownership runtime contracts bind exact continuation. CPU
host-backed transfer and training evidence is bounded in
`docs/audits/MOSS_IMAGE_FP8_SWAP_2026_10.md`; physical CUDA transfer, quality and
memory/throughput acceptance remain pending.
MOSS frozen FP8 bases also support ordinary mutable adapter slots under existing
fused/grouped optimizer, GAS1/no-EMA/topology rules. Code/scale/bias stay frozen.
Control workers now receive block/pinned/group/reconstruction constructor
options, and actual conductor/mode selection is CPU verified for native and
both FP8 variants. Physical GPU transfer and quality remain unaccepted. See
`docs/audits/MOSS_IMAGE_FP8_MUTABLE_SWAP_2026_10.md`.

MOSS partial Full and ReLoRA also use ownership-v2 frozen FP8 complements.
Optimizer updates and ReLoRA merges retain floating targets; Qwen and structural
precision are unchanged. Full files store exact decoded F32 frozen weights and
row scales, recovering original FP8 bits at load. Fresh scope changes may expand
frozen weights without changing RNG; resume requires the same FP8/ownership
policy. INT8 inference export verifies the frozen function and removes active
FP8 declarations/scales. CPU evidence and remaining boundaries are recorded in
`docs/audits/MOSS_IMAGE_FP8_FULL_2026_10.md`; fully mutable all-FP8 Full remains unaccepted. Conventional mixed streaming has
the bounded CPU acceptance recorded below.


MOSS frozen FP8 complements also compose with conventional Full host-gradient
and ReLoRA merge-refresh streaming. CPU slot oracles compare resident outputs,
input/parameter gradients and updates with E4M3FN/E5M2 planes intact. Folded
BlockSkip full-frame/partitioned pending continuation, previews and cumulative
generation have separate integration coverage. Refiner-only Full quantizes all
frozen native DiT Linear weights; partial joint refiner training preserves
floating update targets. Qwen/EMA, stored FP8 functions and Full restoration
are covered by `docs/audits/MOSS_IMAGE_FP8_OWNED_SWAP_2026_10.md`. CPU transfer
substitutes do not prove physical CUDA transfer/performance or new fused/grouped
mixed-owner graphs.


MOSS block compilation composes with Block Swap through eager transfer hooks
and host-gradient ownership. Only native caption/joint math is compiled; root
orchestration, Qwen, Control and local refiners stay eager. Streamed v2 recipes
force CUDA graphs and compile-time weight freezing off, even for modes whose
ordinary options enable graphs, so reused slots and ReLoRA merges stay live.
Host, H2D-only, fused/grouped, FP8 and refiner CPU checks are recorded in
`docs/audits/MOSS_IMAGE_COMPILE_SWAP_2026_10.md`. Physical CPU Inductor is distinct
from unaccepted CUDA transport/performance and broader graph products.

MOSS target-channel Gaussian artifacts may explicitly omit an exactly-zero,
frozen output R through offline retirement (`output_noise_disabled=true`).
Input noise, its prior and spatial halos remain. Packed FP32/BF16 math,
refiner contract/history rebinding, fresh Full/LoRA/FP32 ReLoRA/Control
continuation, EMA/sharded checkpoints, INT8 re-export and CPU generation are
covered by `docs/audits/MOSS_IMAGE_OUTPUT_R_RETIREMENT_2026_10.md`. This does
not migrate pre-edit optimizer history or establish nonzero-R removal quality.

MOSS native-sigma LMS integrates its flow velocities directly with up to four
observed derivatives and CPU-double quadrature scalars; no VP input scaling is
applied. Partial starts warm up from their available history. All three grids,
four image operations, parent-hybrid LoRA/Control streaming protocols, CFG/NAG,
public sampler choices and four-method preview/pending-gradient continuation
have CPU coverage in `docs/audits/MOSS_IMAGE_LMS_2026_10.md`. Prior six-sampler
CUDA receipts do not establish LMS CUDA/official-weight quality acceptance.

MOSS DPM2 integrates native flow velocities at a geometric native-sigma midpoint.
DPM2 ancestral uses a deterministic down-step plus rescale/fresh noise matching
the VE-ratio noise budget without forming infinite sigma at s=1. Its pure-noise
startup and both methods' zero-noise final step are first order. Actual
midpoint/down/scale/noise coefficients are saved. CPU numerical, all-operation,
packed-codec summary/batch, CFG/NAG/cache and four-method preview/continuation
scope is recorded in `docs/audits/MOSS_IMAGE_DPM2_2026_10.md`; physical GPU and
official-weight speed/VRAM/quality remain pending. These are MOSS flow-coordinate
ports, not raw SD epsilon schedulers.

MOSS exposes all twelve shared sampler IDs through architecture-specific choices.
DDIM eta0 is algebraically native Euler and uses its exact update. DDPM has the
normalized-VP fixed-small posterior expressed in native flow coordinates.
PNDM is an explicit native-flow PRK4/variable-PLMS analogue: up to three
nonterminal bootstrap intervals, observed history from partial starts, and
actual sigma-grid quadrature coefficients. It is not raw VP-epsilon PNDM;
MOSS's linear-flow transfer degenerates to an affine update. Stage/variance/
history receipts distinguish these semantics. See
`docs/audits/MOSS_IMAGE_VP_SAMPLERS_2026_10.md`; official-weight GPU quality,
VRAM and throughput remain pending and no universal advantage over LMS is claimed.

MOSS stochastic training previews use the deterministic
`moss-preview-ancestral-v1` seed domain for Euler-a, DPM++ SDE, DPM2-a and DDPM.
The actual derived ancestral seed is stored alongside the initial seed for
replay. Deterministic methods retain their unused initial seed. This avoids
repeating initial-noise bytes from identically seeded separate generators;
preview/checkpoint continuation and training/global RNG remain separately
verified in the VP sampler audit.


MOSS plain native codec IO follow-up: explicit offline conversion can seed flat
legacy spatial-bridge checkpoints into target-channel patch projections, with
bound codec identity/normalization and physical stride but without a latent
bridge. Central initialization is approximate: output bias, spatial halos and
noise R are discarded. Full checkpoint restoration, generation and fresh
residual/hybrid U-Net attachment have CPU coverage; selective optimizer migration and
official-weight quality remain pending. Offline teacher IO regression now has
disjoint-manifest validation, rollback, receipt/PNG and Full continuation CPU
coverage; see `docs/audits/MOSS_IMAGE_NATIVE_IO_CALIBRATION_2026_10.md`. Target-channel
U-Net transitions also synchronize their grid-bound saved identity while retaining
learned coefficients. See `docs/audits/MOSS_IMAGE_PLAIN_NATIVE_IO_2026_10.md`.


MOSS plain native IO migration is now exposed through run-scoped REST jobs and
the stopped/completed Full training monitor. Persistent PID/creation-time
verification gates resume/delete/config/export, and cancellation requires the
observed job ID. Optional manifest/ridge fitting retains the offline source
boundary and fresh-optimizer requirement. CPU/API/UI/static/build evidence and
the corrected development CUDA-bootstrap incident are recorded in
`docs/audits/MOSS_IMAGE_NATIVE_IO_API_2026_10.md`; official-weight quality, native
codec adapter/Control/refiner and selective optimizer migration remain pending.


Plain native MOSS codec training now has CPU acceptance for latent-space additive
adapters, floating DoRA, FP32 ReLoRA, paired Control and Full local refiners,
including selected packed/hybrid/partition/global-summary combinations. Native
codec identity is checked on DiT/caption adapter install/continuation, and the
refiner contract binds the bundled target codec and physical grid without an
alignment bridge. Old experimental plain adapters missing the new binding refuse.
See `docs/audits/MOSS_IMAGE_NATIVE_IO_TRAINING_2026_10.md` for tested boundaries;
Exact cross-codec continuation and official-weight/GPU quality remain pending; selective shared-moment warmstart is described below.


MOSS plain-codec composition has selected CPU acceptance for live Qwen ownership,
Full EMA export/continuation, LoHa/LoKr/floating DoRA text branches, pixel REPA,
depth, joint refiners and residency replay. A runtime depth/Block Swap mismatch
now resolves the constructor count consistently with preflight/conductor setup.
Control depth now has separate CPU acceptance in the Control depth audit. CPU transport fixtures and a
synthetic REPA teacher do not establish GPU transfer or official quality; see
`docs/audits/MOSS_IMAGE_NATIVE_IO_COMPOSITION_2026_10.md` for the matrix.


MOSS Control depth follow-up (2026-10-19): native Control now supports image
TREAD, combined Control/DiT stochastic residuals and folded BlockSkip on flat
and equipped U-Net paths. Folded ownership excludes outer Control blocks while
keeping the shared encoder trainable; dense generation retains all blocks.
Artifacts and runtime recipes bind the versioned training policy. H2D-only
conventional streaming is supported; GPU/official quality acceptance remains
pending. See `docs/audits/MOSS_IMAGE_CONTROL_DEPTH_2026_10.md` for CPU evidence.


MOSS saved-structure plain codec conversion (2026-10-19): existing residual,
gated and hybrid U-Net parameters and compatible Full local-refiner weights
can now pass through legacy-to-plain IO conversion. Native config/topology and
refiner codec/feature signatures are rebased; historical refiner resize hashes
are archived in the migration receipt. Calibration targets the base prediction
before the retained refiner. The existing public CPU migration job accepts these
structures. A new run is required, with optional shared-moment warmstart below; reversible source-grid conversion, with native-grid Parent and preserve-N/D hidden grids covered below,
exact cross-codec continuation and official-weight GPU quality remain pending. See
`docs/audits/MOSS_IMAGE_NATIVE_IO_STRUCTURE_2026_10.md`.


MOSS optimizer follow-up (2026-10-19): plain-codec conversion can export a
separate named AdamW/Adafactor moment seed. A new resident Full run selects it
explicitly; unchanged active/parked DiT/Qwen/refiner moments and ages transfer
after semantic/configuration/initial-weight checks, while changed IO and new run
state stay fresh. Normal resume restores its own checkpoint and no longer needs
the seed file. CPU state initialization covers FP32/FP16/BF16; end-to-end seeded
training/continuation is FP32. Exact cross-codec continuation, streamed warmstart,
other algorithms and official GPU/quality remain pending. See
`docs/audits/MOSS_IMAGE_OPTIMIZER_WARMSTART_2026_10.md`.


MOSS native-grid Parent legacy-to-plain conversion is now available offline and
through the existing CPU job, with saved residual/hybrid structure and compatible
local refiners. Learned fine input and clean phase bias are folded; those moments
reset in shared AdamW/Adafactor seeds. Parent output calibration fits native phase
selection/averaging with a 4*hidden-width FP64 design. It remains approximate and
uses more host memory. Preserve-N/D hidden grids are covered below. Reversible source-grid transport
and complete cross-codec continuation remain pending. See `docs/audits/MOSS_IMAGE_NATIVE_IO_PARENT_2026_10.md`.


MOSS preserve-N/D `hidden_grid` legacy sources now convert offline and through
the public CPU job when the alignment, Parent lattice and physical codec strides
agree. The conversion receipt retains source/target scale and token-stride
geometry and reload binds the target scale. Actual codec factors2/16, bundled/
locator restore without the old VAE, calibrated Hybrid/refiner conversion,
selected Full/LoRA/ReLoRA/Control/LyCORIS continuation and generation are CPU
verified. Target-channel sources are covered in the next follow-up. Reversible source-grid
transport and exact cross-codec source-run continuation remain pending. See
`docs/audits/MOSS_IMAGE_NATIVE_IO_HIDDEN_GRID_2026_10.md`.


MOSS auto/target `target_channels_v1` checkpoints now support the existing plain
codec conversion job. Learned central input-halo and clean-bias coefficients
fold into patch projections; Parent fine/phase values stay in target coordinates.
Corrected global summaries become plain FP32 biased K/V/Q projections, with
backward-compatible metadata and complete teacher calibration/rollback. IO-owner
moments reset in optional seeds; unchanged trunk/refiner/summary-output states
may initialize a new run. Actual codec restore, selected Full/LoRA/ReLoRA/Control/
LyCORIS continuation, retired-R/refiner history and INT8 ConvRot artifact/CPU
runtime are verified. Quality and other products remain bounded. See
`docs/audits/MOSS_IMAGE_NATIVE_IO_TARGET_CHANNEL_2026_10.md`.


MOSS CPU plain-IO calibration retains one expanded pixel image at a time after
full split/hash preflight, revalidates bytes before encoding, and checks
cancellation between sigma cases. The 32-image/1024px isolated pixel-stage probe
preserves case hashes and reduces measured peak working-set growth; full model,
latent and regression memory remains separate. Expanded readout directions have
independent CPU gradient/update evidence against main's native-basis requirement.
See `docs/audits/MOSS_IMAGE_NATIVE_IO_PIXEL_RESIDENCY_2026_10.md`.


MOSS public/CLI plain-IO calibration also uses owned temporary disk packets for
clean/text tensors and teacher outputs, with deterministic per-sigma noisy-state
regeneration and cleanup on normal completion, exceptions and cooperative
cancellation. Canonical case hashes replace quadratic overlap comparisons.
Resident/disk CPU fit parity covers legacy/target IO, Gaussian corrections,
global summaries and independently loaded residual/hybrid local refiners. This
bounds tensor residency by the active case, not total model/regression memory;
see `docs/audits/MOSS_IMAGE_NATIVE_IO_STORAGE_2026_10.md`.


MOSS optional clean-head artifacts use `sample_v1` in their target-channel
alignment declaration. Native pretrained checkpoints remain velocity models.
The public CPU conversion option `output_prediction=sample` keeps calibrated
input/global and Parent/U-Net structure, fits `[h,sigma*h]` and removes output R.
It requires manifest/ridge, fresh optimizer and a target-channel source without
a velocity refiner. Training regresses q against clean latents, including sigma0;
generation converts q to physical velocity. Fresh refiners use x0 ports; Control
and continuation bind the output clock. Selected Full/adapter/ReLoRA/Control,
Qwen/EMA/global/partition/refiner continuation, three CPU forward dtypes, all
12 samplers, PNG metadata and INT8 ConvRot export are covered in
`docs/audits/MOSS_IMAGE_CLEAN_IO_2026_10.md`. GPU quality, legacy-source direct
conversion, velocity-refiner transfer and remaining option products are pending.


MOSS standalone VAE training (2026-10-19): `vae_decoder` model selection now
resolves native shared/bundled/located codecs and saved non-native RGB 2-D
codecs without loading DiT/Qwen. Raw FLUX.2 latents are 32 channels at 1/8 H/W;
2x2 packing belongs to diffusion IO, not VAE reconstruction training. Frozen
encoder/BN, selected CPU decoder updates/continuation/export and the official
64px decoder-output update are verified. Video/RGBA supervision and GPU/quality
remain pending. See `docs/audits/MOSS_IMAGE_VAE_DECODER_2026_10.md`.


MOSS standalone VAE follow-up (2026-10-19): saved Qwen/Qwen2.1 RGB/RGBA codecs
now train single static images through their native one-frame axis. Source
alpha is supervised by MSE/L1, RGB-specific losses exclude alpha, and 5-D KL
includes all latent axes. Source resolution follows the active codec's spatial
scale. Actual tiny codec updates/scopes, encoder gates, continuation, export,
public API and pixel-loop EMA/validation are CPU verified. Full video sequences
and physical GPU/quality remain pending. See `docs/audits/MOSS_IMAGE_VAE_FRAME_2026_10.md`.


MOSS decoder-only codec rebind (2026-10-19): a new CPU REST/CLI workflow proves
unchanged encoder/quant-conv/normalization state, embeds the trained decoder
and explicitly updates active codec/bridge/refiner identities while retaining
shared tensors and quantization codes/scales. Native replacements use plain
native IO with `identity_native=false`; source weights remain unchanged. Tiny
CPU native/sharded/ConvRot/frozen-FP8/legacy/Parent/clean/Qwen2.1 and generation,
PNG, new Full save, readback/cancel paths are verified. It does not migrate
optimizer/RNG/source-bound adapter histories. See
`docs/audits/MOSS_IMAGE_VAE_DECODER_REBIND_2026_10.md`.


MOSS decoder rebind UI (2026-10-19): completed/stopped VAE and MOSS Full run
monitors offer decoder export/checkpoint selection, manual paths, explicit new
output directory, global job identity/progress/cancel and output-path copy.
Encoder-trained/unknown-provenance exports are excluded from suggestions;
backend state/config equality remains authoritative. Canonical job paths bind
run mutation controls to the affected output directory. Deferred-response,
uncertain-submit, cancellation-ID and unmount/StrictMode behavior is hook-tested.
See `docs/audits/MOSS_IMAGE_VAE_DECODER_REBIND_UI_2026_10.md`; live-browser/GPU
acceptance remains pending.


MOSS native/plain clean-head follow-up (2026-10-19): explicit sample-head
conversion now accepts native external or embedded FLUX.2 codecs and saved plain
codec IO. Identity input corrections preserve coordinates; independent readout
regression fits the source teacher's clean estimate. Native VAE weights/BN and
shared DiT owners stay intact. Clean outputs retain codec-bound provenance;
plain conversion history becomes archived initialization evidence, not an active
plain-velocity contract. Fresh optimizer, held-out manifest/ridge and no velocity
refiner remain required. See `docs/audits/MOSS_IMAGE_CLEAN_IO_NATIVE_2026_10.md`
for CPU, API and frontend evidence and deferred GPU/quality acceptance.


MOSS native clean continuation follow-up (2026-10-19): native VAE clean bundles
now permit matched Parent hidden-grid/topology declarations while retaining
strict physical codec identity. The shared hidden-grid rebind contract follows
main `c5f7976f9` and refuses source-config/prediction/codec changes. Native clean
LoRA/LoHa/LoKr/floating DoRA/ReLoRA/Control, fresh refiner modes and actual Full
INT8 export have bounded CPU evidence, including pending continuation and
reload/generation. Native clean Parent/hybrid Full transitions retain compatible
named optimizer moments and ordinary continuation. See
`docs/audits/MOSS_IMAGE_CLEAN_IO_NATIVE_ADAPTERS_2026_10.md`; GPU/quality and
additional cross-products remain pending.


MOSS clean warmstart follow-up (2026-10-20): sample-head conversion accepts the
existing optimizer_state=shared option. A new resident Full run can retain
matching ordinary AdamW/Adafactor moments/ages from floating native, spatial,
target-channel or plain sources. The clean declaration and complete seed SHA
bind initialization; all IO/bridge/global projection owners and run-position
state reset. Ordinary checkpoint continuation does not reread the seed. This
is a new-objective warmstart, not exact source-run continuation or a quality
claim. See `docs/audits/MOSS_IMAGE_CLEAN_OPTIMIZER_WARMSTART_2026_10.md` for CPU,
public worker, frontend and remaining GPU/quality boundaries.


MOSS warmstart/refiner follow-up (2026-10-20): a seed without a refiner can
initialize a newly attached zero-output branch under the existing Full request.
Matching active moments transfer; refiner_only parks declared inactive base
moments/ages on CPU for later joint-boundary activation. New refiner/IO owners
start fresh, and loaded/trained refiners cannot claim fresh attachment. Codec,
topology, initial weights and SHA binding remain strict. See
`docs/audits/MOSS_IMAGE_WARMSTART_REFINER_2026_10.md` for CPU, resume, transport
and remaining GPU/quality boundaries.

### MOSS decoder pair proof (2026-10-20)

Decoder-only publication independently reopens source/target, proves canonical
FP32 frozen codec state and source-derived metadata, and compares every shared
non-VAE tensor byte before atomic publication. The CPU-only independent verifier
CLI is `tools/verify_moss_image_decoder_pair.py`; source-bound adapter conversion
remains pending. See [audit](../audits/MOSS_IMAGE_DECODER_PAIR_2026_10.md).

### MOSS decoder-bound adapter generation transfer (2026-10-20)

Explicit CPU REST/CLI conversion uses a verified decoder model pair and strict
source/target adapter loads, preserves all adapter tensor bytes and rebinds
codec/global/Parent/Qwen/materialization identities. This is generation weight
transfer; optimizer/runtime/cache/companion migration and a monitor form remain
pending. See [audit](../audits/MOSS_IMAGE_DECODER_ADAPTER_REBIND_2026_10.md).

### MOSS decoder-adapter monitor (2026-10-20)

Stopped/completed MOSS and explicit-path VAE monitors expose weights-only adapter
conversion through the existing CPU API, with explicit completed-pair selection,
SF checkpoint candidates, global status/cancellation and related-run protection.
Frontend contracts/static build and CPU REST have acceptance; browser and training
continuation remain pending. See [audit](../audits/MOSS_IMAGE_DECODER_ADAPTER_MONITOR_2026_10.md).

### MOSS decoder-rebound Control initialization (2026-10-20)

`controlnet_pretrained_path` accepts compatible converted Control for a new run,
with fresh optimizer/counters and bounded source SHA/step/decoder lineage. Its own
new checkpoint can resume without the seed; raw converted artifacts cannot borrow
old resume state. Selected CPU FP32 AdamW/Adafactor, Qwen frozen/trainable, EMA/GAS,
codec/Parent and public transport acceptance are recorded in the
[audit](../audits/MOSS_IMAGE_CONTROL_INITIALIZATION_2026_10.md). Source-run state
migration, LoRA/ReLoRA initialization and GPU/browser acceptance remain pending.


### MOSS frozen inherited LoRA Qwen (2026-10-20)

New ordinary LoRA runs may initialize matching DiT/caption factors while keeping
inherited Qwen adapter factors frozen (`train_text_encoder=false`). Frozen factors
remain in self-contained paths-v2 exports, outside optimizer groups. Text cache
and runtime recipes bind their payload, original base/tokenizer, scope, sequence
length and precision. Normal resume cannot switch text ownership; a new initializer
can re-enable Qwen training. Selected floating/ConvRot, Parent/materialized ReLoRA
source and decoder-rebound cases have CPU acceptance. Frozen inherited Qwen now also supports ReLoRA with independent text rank/alpha;
see the follow-up below. GPU and live-browser acceptance remain pending.
See [audit](../audits/MOSS_IMAGE_LORA_FROZEN_TEXT_2026_10.md).


### MOSS frozen Qwen through ReLoRA merges (2026-10-20)

Fixed inherited Qwen factors are excluded from ReLoRA merge, reinitialization
and optimizer reset targets. Paths-v2 artifacts retain their original text factors
with `moss_text_rank` / `moss_text_alpha`; body factors alone grow cumulatively.
Text payload/cache identity stays constant across merges. The merged-base
companion binds the frozen conditioner recipe, and all fixed text tensors are
validated with body/structural state before restoration. Selected packed Qwen,
materialized joint/Parent sources, generation cleanup, fresh cumulative seeds
and seed-independent AdamW/Adafactor optimizer/EMA/MNT2/GAS3 continuation are
CPU verified. GPU and unlisted precision/offload combinations remain pending.
See [audit](../audits/MOSS_IMAGE_RELORA_FROZEN_TEXT_2026_10.md).


### MOSS fixed Qwen BF16 LoRA (2026-10-20)

Ordinary LoRA fixed-Qwen initialization now has CPU acceptance for BF16 base
and training precision with FP32 or BF16 factors and mixed_precision=false.
LoRA/LoHa/LoKr/floating DoRA cover all four text modes; INT8 ConvRot DiT and
packed Qwen combinations exclude DoRA and preserve codes/buffers. Native generation and optimizer/EMA/MNT2/GAS3
continuation are bit-exact in the selected cases. Factor casting occurs once
at new-run initialization; fixed payload/cache identity binds the selected dtype.
Normal continuation refuses changed weight or factor precision before new body
forwards. Public create/edit/YAML and the architecture preview dispatch are
verified. ReLoRA retains its FP32 contract; this does not enable BF16 ReLoRA.
See [audit](../audits/MOSS_IMAGE_FROZEN_TEXT_BF16_2026_10.md).


### MOSS fixed Qwen structural execution (2026-10-20)

Inherited equipped gated/hybrid/Parent-hybrid sources have selected CPU FP32
LoRA/ReLoRA acceptance with fixed Qwen, checkpoint input storage, partition
replay, logical block streaming and real AOT-eager graphs. Structural source and
adapter-factor CPU alignment removes a measured packed Parent-hybrid generation
difference while preserving tensor values and source files. AdamW/EMA and
pending MNT2/GAS3 continuation survive deletion of the initializer. Ordinary
LoRA uses frozen H2D-only streaming; ReLoRA requires conventional merge-refresh.
Pinned mode is CPU fallback. Physical GPU transfer/compiler/quality and unlisted
combined precision/algebra/optimizer paths remain pending.
See [audit](../audits/MOSS_IMAGE_FROZEN_TEXT_EXECUTION_2026_10.md).


### MOSS native-base gated/hybrid adapters (2026-10-20)

Native bases support configured gated/hybrid LoRA with self-contained structural
payloads and fixed inherited Qwen. Selected FP32/BF16 LoRA/LoHa/LoKr/floating
DoRA, packed DiT/Qwen, factor precision, AdamW/EMA pending MNT2/GAS3 continuation,
public settings and native-base generation have CPU acceptance. Release restores
exact tensor storage and bare-base output; malformed/missing payloads, duplicate
owners and late installation failure/cancellation leave a reusable session.
Selected FP32 logical stream/AOT cases retain the same partition reference;
physical CUDA, other products and official quality remain pending. Parent
adapters still require equipped bases; ReLoRA contracts are unchanged.
See [audit](../audits/MOSS_IMAGE_NATIVE_STRUCTURAL_ADAPTER_2026_10.md).


### MOSS configured native ReLoRA (2026-10-20)

Ordinary native bases support FP32 ReLoRA with configured residual/gated/hybrid
native grids, including the historical 42-layer gated preset. New native
initialization now defaults to fast coarse execution; saved declarations remain
unchanged. See [native initialization](../audits/MOSS_IMAGE_NATIVE_INITIALIZATION_2026_10.md). New gate/hybrid
payloads require DiT ownership; Parent and equipped bases inherit without edits.
Structural weights/moments stay outside Linear merges/resets. Selected floating/
materialized, live/fixed Qwen, MNT/GAS/EMA, stream/AOT, native-base generation and
automatic topology resume are CPU verified. New native structural initialization
is excluded from frozen-source identity so default automatic-seed continuation
remains bit-exact; topology/payload/frozen weights remain bound, and equipped
source fingerprints are unchanged. API/YAML resolve actual methods
consistently; the form exposes MOSS ReLoRA editing and accepts validated MOSS
LoRA/ReLoRA hybrid saves. FP32/materialization/strength contracts are unchanged;
physical CUDA, official quality, browser and unlisted products remain pending.
See [audit](../audits/MOSS_IMAGE_NATIVE_RELORA_2026_10.md).


MOSS native visual adapters (2026-10-20): `train_image_encoder` now also selects
native Qwen visual Linear LoRA/LoHa/LoKr/floating DoRA and Control adapters, with
independent `image_encoder_lr`, live explicit references and optional language
ownership. Patch convolution, position embeddings and norms remain frozen.
`moss_visual_adapter` records exact visual targets and packed decoded-base
execution scopes; generation uses the shared session with component/step/strength
gates and transactional restoration. CPU acceptance covers selected pending
MNT/GAS/EMA continuation, null-only exposures, frozen ordinary-LoRA/Control
inheritance and FP32/BF16 generation parity. Visual ReLoRA, standalone VE routing,
online/rebased references and GPU/browser acceptance remain open. See
`docs/audits/MOSS_IMAGE_VISION_ADAPTER_2026_10.md`.


MOSS visual ReLoRA follow-up (2026-10-20): native visual Linear ownership now
uses the existing ordinary FP32 merge/reinitialize/reset path. Visual-only
LoRA/Full/ReLoRA requests pass API scope validation with DiT/caption/language
disabled. Base identity and companion recipes include visual ownership; unowned
packed language remains frozen with declared decoded execution. Cumulative
inference uses the existing ReLoRA FP32 tolerance, independently checked against
effective visual weights; optimizer/EMA/pending-state continuation remains strict.
Selected native residual/hybrid structures, production generation and companion
corruption rollback are CPU exercised. GPU/browser, external VE, online reference
journals and broader cumulative initializer rank/algebra transitions remain open.
See `docs/audits/MOSS_IMAGE_VISION_RELORA_2026_10.md`.


MOSS native-reference rebase (2026-10-20): explicit `rebase_remaining` runs
put ordered reference-path/decoded-RGB identity into the shared batch ledger's
dataset history and batch-resolution hashes. Selection changes preserve completed
prefixes and avoid replay; retained/reselected reference changes in recorded ledger
history refuse. Epoch reload revalidates references and restores the private
identity field. Existing/strict runs keep their original global reference manifest;
old checkpoints do not silently acquire a rebase ledger. Four methods/encoding
modes, selected pending MNT/GAS/EMA and mutable visual continuation are CPU covered.
Native-reference online collection and broader/GPU/browser acceptance remain open.
See `docs/audits/MOSS_IMAGE_REFERENCE_REBASE_2026_10.md`.

MOSS native-reference online follow-up (2026-10-20): static explicit references
compose with owned, unpaired collected targets. Ordinary bucket/no-bucket geometry
now uses immutable epoch journals alongside existing crop/concept schedules.
Stable post/content sample identities preserve buffered latent continuation after
moving output folders. Runtime recipes bind this policy; online dataset rebase
remains refused. Recorded epochs replay; future unrecorded inputs are fresh.
See `docs/audits/MOSS_IMAGE_REFERENCE_ONLINE_2026_10.md` for acceptance and limits.
MOSS native Hybrid teacher initialization (2026-10-20): the existing public job
accepts native floating/ConvRot directory, single and indexed sources and uses the
manager device, including CPU with AdamW/native attention. Shared fitting owns only
new Hybrid parameters; source tensors and component locators survive publication.
Stochastic BF16 AdamW uses native per-tensor updates and the shared rounding context.
Initialization lineage reaches inspection; strict reload, prediction equivalence,
sampling/decode, skip/detail/multi-resolution and failure/cancel cleanup have CPU
acceptance. Parent/FP8 fitting and official GPU/browser/quality remain unaccepted.
See `docs/audits/MOSS_IMAGE_HYBRID_INITIALIZATION_2026_10.md`.

### MOSS mean/detail regions (2026-10-20)

The joint-stream port retains one mean and three Haar image details per 2x2
region group. Native blocks execute at fine resolution; temporary fourfold
caption copies preserve the original joint-attention measure at initialization.
Zero-initialized input gates introduce trainable detail without a teacher branch.
Native/Full/ConvRot restoration, selected Full continuation/EMA and equipped
adapter training have CPU verification; this is not official-weight quality or
GPU memory/speed acceptance. Full hidden/FFN and extra caption costs remain;
initial/live details accumulate in FP32. The public depth conversion API accepts
`phase_regions`, with strict existing source and region constraints. Native hybrid teacher initialization also preserves phase gates during export.
Operator replacement, Parent/nested phase, teacher replay and compressed encoder
replay combinations remain outside this port. See [phase audit](../audits/MOSS_IMAGE_PHASE_REGIONS_2026_10.md).

## MOSS performance measurement correction (2026-10-23)

Standalone50-step SFT/Base totals around260s included diagnostic HTTP callback
waits. The [performance audit](../audits/MOSS_IMAGE_GENERATION_PERFORMANCE_2026_10_23.md)
records corrected official SFT50 native48.575s and the identical old image hash,
with load/save and first/subsequent requests separated. Native-hot mean41.066s
is pixel-identical;37.193s applies only to the tested warm Flash+fusion+hot
profile. One prompt/seed is not a general speed or quality guarantee.

FLUX.2 and Z-Image generation/training previews share config-preserving flow schedule utilities, while model-specific mu/calibration remain native. CPU142 and fixed10 tiny CUDA cases pass; Z preview is accepted only with FP32-owned weights. Official-weight quality and BF16-owned Z updates remain unaccepted. See [flow sampling schedules](FLOW_SAMPLING_SCHEDULES.md).
