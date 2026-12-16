# ACE Music V1 Flash — SushiUI integration design (Phase 0)

Status: investigated 2026-12-15; implementation status in §11.

Sources:
- Upstream code `ACE-Music/ACE-Music-V1-Flash` commit `6a0c54cd3d9c` (Apache-2.0). Upstream paths start
  with `acemusic/`, `docs/`, `src/` or `pyproject.toml`; SushiUI paths start with `backend/` or `frontend/`.
- Weights: Hugging Face `ACE-Music/ACE-Music-V1-Flash` revision `24af681c6be5`, ACE Music v1 Flash
  Community License (LM derived from Qwen3.5-2B-Base, Apache-2.0, Exhibit B).

Evidence labels: **CONFIRMED** = read in code or weights, or reproduced by a probe in Appendix A;
**INFERRED** = follows from code but was not executed; **UNKNOWN** = not determinable from the release;
**CLAIM** = the upstream project's own published measurement, not measured on SushiUI hardware.

## 0. Summary

| # | Finding | Status |
|---|---|---|
| F1 | Upstream PyTorch inference modules (LM Transformers baseline, DiT, decoder, `nanovllm`) import in the SushiUI venv (Python 3.11.9, torch 2.10.0+cu130, transformers 5.17.0, triton 3.7.1); all 111 upstream Python files parse under 3.11 | CONFIRMED (A.1, A.3) |
| F2 | LM and the three DiT towers match transformers 5.17 `Qwen3_5*` module keys and shapes exactly; the only extra DiT tensors are 18 refiner buffers on layers 18–23 | CONFIRMED (A.2) |
| F3 | The vLLM path cannot run here: the Windows wheel is cp313 + torch 2.14 (`pyproject.toml:75-83`) | CONFIRMED |
| F4 | The release has **no audio→latent encoder and no audio→music-token tokenizer** | CONFIRMED (HF file list) |
| F5 | The PyTorch DiT refuses `cfg_scale != 1` (`acemusic/backend/pytorch/dit.py:377-378`); APG/CFG with learned null embeddings exists only in the MLX DiT (`acemusic/backend/mlx/dit.py:187-199,438-450`) | CONFIRMED |
| F6 | The default DiT solver is midpoint with 16 intervals = **32 network forwards per window** (`acemusic/solver.py:9-11`, `dit.py:417-420`); `docs/HOW_IT_WORKS.md` says 16 evaluations | CONFIRMED (doc/code mismatch) |
| F7 | The first streamed window is 256 frames, later windows are 768 frames (256 locked/redo context + 512 new) unless `fixed_window` is set (`acemusic/timeline.py:58-72`); the docs say the first window is 768 | CONFIRMED (doc/code mismatch) |
| F8 | The loop initial-state table differs by runtime (CPU torch seed 42, device torch seed 42, MLX key 42, NumPy seed 42), so a seed does not reproduce a song across runtimes | CONFIRMED (`lm_transformers.py:93-97`, `lm_loop.py:61-73`, `flash_loop.py:61-66`, `src/cpp/convert/convert_lm.py:20-22`) |
| F9 | Resident bf16 weights: LM 3.63 GiB + DiT 5.47 GiB + decoder 0.67 GiB (fp32); LM KV 16 KiB/token (384 MiB at the 24,576-token cap) + 24 MiB GDN state | CONFIRMED (header arithmetic) |
| F10 | LM context is capped at 24,576 tokens (prompt + plan + ABC + music) by the loop initial-state table (`lm_transformers.py:53,394`) | CONFIRMED |

Blockers:
- **B1**: no encoder or tokenizer (F4) blocks DiT training on real audio, LM music-stage training, and repaint/extend/cover of arbitrary uploaded audio (only score-based cover is possible).
- **B2**: license §5.3 forbids using outputs to train other models; training an encoder from Flash outputs needs an owner ruling.
- **B3**: the GDN fast kernel (`flash-linear-attention`) is not installed; the pure-torch path works.
- **B4**: score transcription for audio covers needs SheetSage2 (CC BY-NC 4.0), which is external.

Recommended phase order: P1 vendor + loader with upstream-as-oracle parity gates → P2 txt2music + sidecar → P3 retake / extend / repaint / score-cover → P4 UI (attribution) → P5 LM decode performance → P6 feature ports → P7 LM plan+ABC LoRA training → P8 DiT training (blocked by B1).

## 1. Release inventory

| Folder | Files | Params / dtype | Notes |
|---|---|---|---|
| `lm/` | `model.safetensors` (3,896,914,424 B), tokenizer, `config.json` (`Qwen3_5ForConditionalGeneration`, text tower only), `loop/{config.json,weights.safetensors}` | 1,948,436,288 bf16 (embedding 280,845×2048 = 575,170,560); loop 4,198,400 bf16 | keys `model.language_model.*`; no vision weights; `mtp_num_hidden_layers: 1` in config but no MTP tensors |
| `lm-int8/`, `lm-int4/`, `lm-fp8/`, `lm-mxfp8/`, `lm-mlx-*` | compressed-tensors / MLX variants | — | vLLM / nanovllm / MLX only; `compressed_tensors` is not installed in the venv |
| `drafter/` | `model.safetensors` 3.1 GB | 1,556,307,201 bf16 | DSpark (Qwen3, 5 full-attention layers) |
| `dit/` | `weights.safetensors` (5,875,962,576 B), `config.json`, `tokenizer/` | 2,936,634,950 (bf16, plus fp32 `silence_latents` and `refiner_scale`) | backbone 1,373,656,902; prompt encoder 752,393,024; lyric encoder 752,393,024; heads/embeddings 56,909,952 |
| `decoder/` | `weights.safetensors` (724,341,928 B), `config.json` | 181,083,522 fp32 | εar-VAE2-derived decoder only |

At investigation time only `decoder/`, `lm/loop/`, configs and tokenizers were local; LM/DiT/drafter headers were read by HTTP range request. The full bf16 release (`lm/`, `lm/loop/`, `drafter/`, `dit/`, `decoder/`, licenses) is now local; the compressed LM variants were not downloaded.

## 2. Architecture (exact)

### 2.1 Data flow
caption + lyrics → LM: plan (YAML in `<think>`), optional ABC score, then 25 Hz music tokens (codebook 32,768) → DiT: music tokens + plan caption + lyrics + metas → 128-ch latent at 25 Hz (flow matching) → decoder: complex spectrum → iSTFT → 48 kHz stereo.

### 2.2 Language model (Qwen3.5-2B text tower, looped)

| Item | Value | Ref |
|---|---|---|
| Layers | 24 physical: `[GDN, GDN, GDN, full]×6` | `lm/config.json` |
| Width | hidden 2048, MLP 6144 (SiLU gated), RMSNorm zero-centred (`1+w`), eps 1e-6 | transformers 5.17 `Qwen3_5RMSNorm` |
| Full attention | 8 q heads / 2 kv heads, head_dim 256, sigmoid output gate (`q_proj` → 4096), per-head q/k RMSNorm, partial RoPE 25 % (64 of 256 dims), θ 1e7; mRoPE sections collapse to 1-D for text | 5.17 `Qwen3_5Attention` |
| GDN | 16 k/v heads × 128, short conv k=4, `g = -exp(A_log)·softplus(a+dt_bias)`, β = sigmoid(b), q/k L2-norm, gated RMSNorm output, recurrent state fp32 (`mamba_ssm_dtype`) | 5.17 `Qwen3_5GatedDeltaNet` |
| Vocab | 280,845, tied head; music tokens `<|00000|>`…`<|32767|>` = ids 248,077…280,844 (contiguous); `<|endoftext|>` 248,044, `<|im_end|>` 248,046, `<think>` 248,068, `</think>` 248,069; `<abc>`/`</abc>` are plain text (3 tokens each) | CONFIRMED (A.4) |
| Loop layout | prelude 0–7, core 8–15 run `depth` times (1/2/3; default 2), coda 16–23 → 24/32/40 logical layers; each visit has its own KV/GDN cache | `lm_transformers.py:49-61,151-230` |
| Injection | before the first core layer of each visit. First visit: `write = P(h)·softplus(dt_bias)`, `state = initial_state[pos]`. Later visits: `state = h`. Then `retained = state·exp(-softplus(dt_bias)·exp(log_a))`; orthogonal injection removes `retained`'s component along `write` (eps 1e-6); `h = retained + write` | `lm_transformers.py:64-135`, `loop_boundary.py:4-13`, `lm/loop/config.json` (`orthoinj`) |
| Initial state | not shipped; PyTorch baseline = `randn(24576, 2048, CPU generator seed 42)/sqrt(2048)` | `lm_transformers.py:93-97` (see F8) |
| Depth selection | runtime env `ACEMUSIC_LOOP_DEPTH` (default `"2"`), not `loop/config.json:depth` | `acemusic/lm/loop_config.py:10-15` |

**Drafter (DSpark).** 5 Qwen3 full-attention layers. Its `fc` [2048, 10240] takes the target's hidden states at `target_layer_ids_by_depth` (depth 2: logical layers 1, 6, 23, 26, 29), plus a confidence head and a rank-256 Markov head; block size 8.
- Used by vLLM, MLX and C++ only.
- `nanovllm/dspark.py` implements it, but it is switched off because the verify pass cost more than it saved on gfx1200 (CLAIM, `acemusic/backend/README.md:225-237`).
- SushiUI: out of scope until P5+.

### 2.3 DiT (2B-class flow-matching transformer)

| Part | Definition | Ref |
|---|---|---|
| Text encoders | two causal Qwen3.5 towers (`prompt_encoder`, `lyrics_encoder`): hidden 1024, 24 layers `[GDN×3, full]×6`, MLP 3584, own embeddings 248,320×1024; the output is the final-normed hidden states of all tokens; prompt truncated at 512 tokens, lyrics at 2048 | `dit/config.json:text_tower`, `dit.py:151-180,298-305` |
| Tokenizer | `dit/tokenizer` (`Qwen2Tokenizer`, 248,077 tokens; loads in 5.17) | CONFIRMED (A.4) |
| Condition text | prompt: `# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{caption}\n\n# Metas\n- bpm: …\n- timesignature: …\n- keyscale: …\n- duration: {ceil} seconds\n<|endoftext|>\n`; lyric: `# Languages\n{code}\n\n# Lyric\n{lyrics}<|endoftext|>\n`; missing metas become `N/A` | `acemusic/lm/conditions.py:10-25,120-146` |
| Caption used | the LM plan's `caption` field when present, else the user caption | `stages.py:498-507` |
| Language | `zxx` when the lyrics hold only section tags; else the plan's first code; else `py3langid` over 50 training languages | `conditions.py:96-117` |
| Packed sequence | `[prompt_proj(prompt) ‖ lyric_proj(lyric) ‖ vocal_ref null token ‖ t-token ‖ audio rows]`, positions `arange(total)` | `dit_model.py:212-255` |
| Audio row | `proj_in(cat[target_proj(x_t), src_proj(source), mask_embed(chunk_mask), time_embed(mark)]) + ace_music_token_proj(ace_music_token_embed(code))`. `source` = tiled `silence_latents` [10000,128]; `chunk_mask` 1 = valid, 0 = padding; `mark = pos//5+1` every 5th frame (window-relative), else 0 | `dit_model.py:212-235,244-247`, `dit.py:383-387` |
| t-token | raw t∈[0,1] → 256-d sinusoid → MLP | `dit_model.py:15-68` |
| Backbone | 24 Qwen3.5 layers (hidden 2048, same layout as the LM); full attention **non-causal**; GDN scans **reversed on odd layers** (bidirectional by alternation); layers 18–23 add a "refiner": audio queries attend to 16 learned K/V rows after the mixer, scaled by `refiner_scale`, before the first residual | `acemusic/backend/pytorch/dit_tower.py:186-234,237-295` |
| Output | final norm → audio rows → `proj_out` (1×1) → `flow_head` 2048→128 = velocity | `dit_model.py:252-255` |
| Unused weights (PyTorch path) | `prompt_null_emb`, `lyrics_null_emb` [1,1024] (dropped at load, `dit.py:188-190`; used by MLX guidance); `vocal_ref_encoder` holds only `null_token` (no voice-reference encoder shipped) | CONFIRMED |

### 2.4 Flow sampler and guidance

| Item | Value | Ref |
|---|---|---|
| Convention | model input `x_t=(1-t)x0+t·ε`, t=1 noise → t=0 data; solver updates imply `v = ε − x0` | `dit_sampling.py:27-44` (target INFERRED) |
| Grid | `t = shift·u/(1+(shift−1)u)`, `u=linspace(1,0)`, shift 1.0 | `dit_sampling.py:16-24`, `dit/config.json:sampler.shift` |
| Samplers | `midpoint` (default, 16 intervals, 32 forwards), `ab3` (15 intervals, 16 forwards), `euler16`, `euler50`, `euler` | `solver.py:6-27`, `options.py:110-116` |
| Noise | Threefry2x32 port of MLX normal; same seed for every window | `dit_noise.py:11-35`, `pipeline.py:217-218` |
| Guidance | PyTorch: none (CFG must be 1). MLX: CFG or APG (momentum −0.75, η 0, norm threshold 2.5), uncond = null embeddings broadcast to text length, music tokens kept, `cfg_interval` [0,1). Config default `cfg_scale` 1.0; upstream evaluations say "no classifier-free guidance" | `dit/config.json`, `mlx/dit.py:187-199,407-450`, `docs/RESULTS.md` |
| Unused config | `sampler.num_steps: 50` is not read by the PyTorch DiT (only `shift` is) | `dit.py:110,419` |

### 2.5 Audio decoder
- Bottleneck1D 128→8192 → reshape to (1024 ch, T, 8 freq bins) → DecoderBlock 1024→2048 → split into L/R (one branch at a time) → 7 DecoderBlocks. Upsampling is ×4 in time and 8→2048 in frequency, with SnakeBeta per frequency bin.
- Output: 7×7 conv to 2 channels (real/imag) → zero Nyquist bin → `istft(n_fft 4096, hop 480, centered)` = 1920 samples per latent frame (`audio_decoder_model.py:15-48,245-300`).
- Decoded in 128-frame chunks with 32-frame overlap and a fixed ownership rule (`audio_decoder.py:112-133`).
- fp16 by default on CUDA, iSTFT in fp32 (`:81-87`); TorchInductor compile is on by default for the fixed 128-frame shape (`:92-96`).

### 2.6 Streaming windows vs whole song
- `Timeline.next_window` (`timeline.py:58-72`): first window [0,256), then [0,768), [512,1280), …
  - Every later window has 256 frames of overlap; `redo` (12/16/32, default 16) of them are re-sampled and the remaining overlap rows are locked.
- Locking happens inside the velocity callback: the locked prefix of the state is replaced by `(1−t)·ref + t·noise` (`dit.py:408-415`).
- After sampling, the locked rows are copied back and the redo rows are linearly blended (`dit.py:421-424`).
- PCM seams are linearly crossfaded (`timeline.py:82-119`).
- Whole song (`streaming=false`): a single DiT pass with `full_context=True`. Odd lengths get one silence row, and the last token is repeated (`pipeline.py:297-342`, `dit.py:383-387`).

### 2.7 Doc/code discrepancies (follow the code)
F6 (16 vs 32 forwards) and F7 (first window 256 vs 768). The `abc` default also differs: the CLI sends `false`, while `validate_options` defaults to `true` (`options.py:83`, `src/crates/acemusic/src/client/songs.rs:56`).

## 3. Dependencies and runtime choice

| Piece | Upstream path | Hard deps | Optional | Status in SushiUI venv |
|---|---|---|---|---|
| LM (vLLM) | `lm.py`, `lm_loop*.py`, `lm_plugin.py` | vLLM 0.33 cp313 / torch 2.14 (Windows) | DSpark | unusable (F3) |
| LM (Transformers baseline) | `lm_transformers.py` | transformers Qwen3.5 + `DynamicCache` | fla, causal_conv1d | imports (CONFIRMED); GPU run pending |
| LM (nanovllm) | `nanovllm/*` | torch + triton kernels (decode attention, GDN step, gated norm, silu_mul, int4/int8 GEMV) | fla, causal_conv1d, compressed_tensors | imports (CONFIRMED); validated upstream on ROCm gfx1200 only (`backend/README.md:88-118`) |
| DiT | `dit.py`, `dit_tower.py`, `dit_model.py` | transformers Qwen3.5 layers | fla (GDN chunk), causal_conv1d, flash_attn (backbone + refiner), bitsandbytes (encoders at 4/8 bit), torch.compile | imports (CONFIRMED); `fla`/`causal_conv1d` absent → torch fallbacks (`dit_tower.py:37-51`) |
| Decoder | `audio_decoder*.py` | torch | Inductor | CPU decode OK (CONFIRMED, A.3) |
| Language ID | `conditions.py` | `py3langid<0.4` | — | installed (0.3.0, owner approved 2026-12-15; `backend/requirements.txt`) |
| Cover transcription | SheetSage2 + MERT-v2 | separate env, CC BY-NC 4.0 | — | external |

GDN speed: upstream measured a 768-frame DiT window at 2.1 s on the torch path vs 1.35 s with fla on an RTX 3080 (CLAIM, `backend/README.md:45`).

Upstream also reports that safetensors' torch loader fails on files over 4 GiB on Windows with torch 2.14 (`dit.py:35-47`). The DiT file is 5.88 GB, so P1 must verify SushiUI's loader on it.

**Vendoring decision**: write a SushiUI-owned `backend/core/models/ace_music/vendor/qwen35_text.py`, derived from transformers 5.17 `modeling_qwen3_5` text classes (Apache-2.0). Contents:
- RMSNorm / RMSNormGated, GDN with pluggable kernels (torch chunk/recurrent by default; fla when importable), gated attention, MLP, decoder layer, 1-D partial RoPE.
- Explicit per-visit caches (KV + GDN conv/recurrent state, fp32 recurrent).
- Every attention call goes through `backend/core/attention/dispatch.py:124` (`dispatch_attention`). With head_dim 256, the registry already restricts this to `native`/`flash`; `sage`/`tq` are refused automatically.

Why this base:

| Candidate | For | Against |
|---|---|---|
| Use `transformers.models.qwen3_5` directly (MOSS-Image precedent) | least code | attention bypasses the conduit; depends on `DynamicCache` / `ALL_ATTENTION_FUNCTIONS` internals; upstream notes the `past_key_values`→`cache` rename in 5.24 (`lm_transformers.py:264-276`) |
| `nanovllm/` as the base | captured-graph decode, fused GDN step | inference-only (in-place fixed-address state, graph capture, packed quant) → cannot serve LoRA training; validated on ROCm only |
| **Vendored 5.17-derived module (chosen)** | one module serves the LM, both DiT text towers and the DiT backbone; trainable; conduit-routed; version-independent | must prove parity → upstream `lm_transformers.py` / `dit.py` run in the same venv as oracles (F1) |

The Flash-specific pieces are vendored from upstream (Apache-2.0):
- loop injection (`lm_transformers.py:64-135`, `loop_boundary.py`);
- `FlowText2Music` and the refiner tower (`dit_model.py`, `dit_tower.py`, rewritten onto the vendored layers);
- samplers and seeded noise (`dit_sampling.py`, `dit_noise.py`), plus the APG port (`mlx/dit.py:187-199`);
- the decoder (`audio_decoder*.py`, which carries its own EAR_VAE2 Apache-2.0 notice);
- the protocol (`lm/contract.py`, `lm/conditions.py`, the stage logic of `lm/stages.py`, `options.py` sampling defaults, `timeline.py` window math).

Record every vendored file in `docs/legal/THIRD_PARTY_PROVENANCE.md`.

P5 may add a model-local captured-graph decode path (ported from `nanovllm`) for single-token cached decode. That path cannot go through the conduit and must be declared in `MODEL_FACTS.md`.

## 4. Prompt, conditioning and sampling contract

| Item | Contract | Ref |
|---|---|---|
| User prompt | `# Caption\n{caption}\n\n# Lyric\n{lyrics or [Instrumental]}\n`, cut at 4096 chars; caption required; lyrics lines stripped; tag-only lyrics become `[Instrumental]` | `contract.py:48-72` |
| Chat | `<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {true|false}<|im_end|>\n<|im_start|>assistant\n` | `contract.py:20,75-86`, `stages.py:323` |
| Plan stage | YAML inside `<think>…</think>`; field order `bpm, caption, duration, keyscale, language, timesignature`; ≤1024 tokens; stops at `</think>`; up to 5 retries on invalid YAML with seed `seed + k·1,000,003` | `stages.py:27-29,414,481-492`, `contract.py:234-237` |
| Forced plan values | `bpm` / `keyscale` / `timesignature` / `duration` from the request are written into the plan; the plan is cut and re-prefilled at the first differing field | `stages.py:123-145,352-361,402-405,468-473` |
| Duration | request duration ≤ 600 s; budget `floor(d·25)` music tokens (SushiUI adds an end allowance, §11); automatic duration = plan duration clamped to [30, 600] | `contract.py:153-198` |
| ABC stage | prefix `…plan\n<abc>\n`; ≤8192 tokens; vocabulary limited to ids < 248,044 (text); stops at `</abc>`; an unclosed score is cut to its last complete bar | `stages.py:106-120,535-567`, `lm_transformers.py:359-377` |
| Music stage | prefix `…plan[\n<abc>\n{score}\n</abc>]\n\n`; vocabulary = music ids + `<|endoftext|>` / `<|im_end|>` | `stages.py:528,566`, `lm_transformers.py:371-375` |
| Given score (cover) | the score's `K:` / `M:` / `Q:` fill keyscale / timesignature / bpm unless the request sets them | `options.py:52-70,131-144`, `stages.py:516-531` |
| Sampling defaults | plan T1.0 k30 p0.9 penalty 1.0 window 0; abc T0.7 k30 p0.9 1.005/100; music T1.0 k100 p0.95 1.2/50; ranges T 0.05–2, k 1–1000, p 0.01–1, penalty 1–2, window 0–100 | `options.py:14-25` |
| Penalty / truncation | per stage history: logit ×penalty^count if negative, ÷ if positive; then temperature, top-k (ties to the lowest id), top-p | `lm_transformers.py:233-317,379-386` |
| Seeds | plan `seed(+retry stride)`, abc `seed`, music `seed+1`; a fresh `torch.Generator(device)` per stage call; DiT noise `seeded_noise(rows, seed)` | `stages.py:418-424`, `dit.py:388-401` |
| LM CFG | `UNCONDITIONAL_USER_PROMPT = "NO USER INPUT"` is defined but never used by any runtime | CONFIRMED (`contract.py:23`, grep) |
| `# Reference` field | always `none` in the release; other values UNKNOWN | `stages.py:323` |

## 5. Tasks: upstream behaviour → SushiUI algorithm

| Task | Upstream | SushiUI |
|---|---|---|
| Text→music (instrumental / lyrics) | full stage protocol | P2 `txt2aud` |
| Cover | **score-based only**: ABC from the request or from SheetSage2 transcription; no audio encoding into tokens (`docs/COVER.md`) | P3: `ace_music_score` field (user ABC) or the ABC stored in a SushiUI sidecar; SheetSage2 only by owner decision |
| Retake from t | `Session.fork` (`session.py:171-210`): cut at an even frame; keep the LM ids up to that music frame; continue with a new seed; DiT window starts 256 frames back with redo=0 (`timeline.py:128-142`) | P3 `aud2aud mode=repaint, ace_music_repaint_mode=regenerate_tail` |
| ABC retake | `Session.fork_score` (`session.py:212-235`): keep the score prefix that ends at a bar boundary; regenerate the rest of the score and all music | P3 |
| Extend forward | not an upstream operation (INFERRED to be composable from retake mechanics) | P3 outpaint `extend_forward` |
| Extend backward / prepend | impossible to condition on directly with a causal LM | outpaint `extend_backward`: sampled intros ranked by the LM likelihood of the original opening, join re-rendered by the DiT (below; MiniMax Music 3 still refuses) |
| Region repaint | not upstream | P3, below |
| Arbitrary uploaded audio (repaint / extend) | impossible: no encoder, no tokenizer (F4) | refuse with reason; cover only via a score |
| Voice / timbre reference | null `vocal_ref` token only | refuse |

All edits require the sidecar written at generation time. Proposed contents of `{stem}.acemusic.json` / `.npz`:
- options, loop depth, plan text, ABC text plus its token ids, the full music-stage LM ids;
- raw music tokens and the full latent (fp32 [N,128]);
- seeds, effective sampler, model identity hashes.

The **sidecar, not the seed, is the reproduction contract** (F8; same rule as `docs/guides/MINIMAX_MUSIC3_DESIGN.md`).

**Repaint [s, e) seconds** (frames: `fs=floor(25s/2)·2`, `fe=ceil(25e/2)·2`, context `C=256`):
1. `rerender` (default; keeps tokens). DiT over `R=[max(0,fs−C), min(N,fe+C))`, using full-context mode when `|R|>768`.
   - In the velocity callback, every row of R outside [fs,fe) is replaced by `(1−t)·Z_ref + t·noise`. This generalises the prefix lock at `dit.py:408-415` to two-sided masks.
   - Sample [fs,fe) with a new seed.
   - Copy back `Z_ref` outside the region and blend `redo=16` frames at both inner edges (generalising `dit.py:421-424`).
   - Decode `[max(0,fs−64), min(N,fe+64))`. 64 frames covers the decoder's 32-frame chunk overlap.
   - Splice PCM `[fs·1920, fe·1920)` with short crossfades, reusing the ACE-Step splice semantics (`backend/core/pipeline_backends/acestep.py:476-541`). Samples outside the region stay bit-exact.
2. `regenerate_range` (experimental).
   - Re-prefill `chat+plan(+abc)+"\n\n"+ids[:fs]`.
   - Sample exactly `fe−fs` music tokens. Masking the stop tokens until the count is reached is a deviation from upstream.
   - Splice the tokens `T[:fs] + new + T[fe:]`, then run step 1 with the spliced tokens.
   - The LM never sees the suffix, so continuity into `T[fe:]` and lyric placement are UNKNOWN; this mode needs owner listening acceptance.
3. `regenerate_tail` = upstream retake.

**Extend forward by X s** (implemented as below after A.16; the first version always joined at N):
1. Join frame J: `ace_music_extend_from_sec` floored to an even frame inside the song (the song's length = N); automatic (null) = the start of the song's ending when the saved music ids end with a stop token, else N. The ending starts after the last frame whose next 3 s (fewer at the end) have a mean power within 12 dB of the song's median such level, floored to an even frame; N when that is the last frame or more than 20 s before the end. On a song that ended with the stop token, a requested J after the ending start moves back to it (`join_source` moved_to_ending_start, warning `ace_music_extend_point_moved`; A.19: continued past its own ending, the LM wrote noise).
2. LM prefix = chat + plan with duration rewritten to `N/25+X` (`contract.py:222-231`) (+abc) + `"\n\n"` + music ids `[:J]`. Budget `floor((N/25+X+allowance)·25)` capped at 600 s; refuse when the prefix plus `floor((N/25+X)·25)` exceeds 24,576 (F10). Stop tokens are masked until `ceil((floor((N/25+X)·25) − J)/2)` new tokens exist (a SushiUI deviation; without it the LM stops at once after a finished song).
3. DiT over `[J−256, …)` with the 256-frame prefix locked (upstream continuation semantics); update the metas duration.
4. Decode from `J−64` and crossfade the last 0.1 s before J into the new audio, at any J (A.17; the first version used the 256-frame retake crossfade for J < N, a slow fade-in of the new music). A join at N keeps a trailing silence, so on a song that ends in silence the new music starts after it. When the song's recorded end fade (`ending` faded_at_budget/context) overlaps reused audio, that tail is re-decoded from the stored latents and mastered with the song's gain first.
5. Behaviour after an exhausted ABC score is UNKNOWN (acceptance by listening).

**Extend backward (intro) by S s** (`placement=extend_backward`, owner-approved 2026-12-15; `edit.extend_backward`; the length search and the lead-in replacement follow the owner's listening in A.19). The LM cannot condition on a future, so the intro is a search over forward samples:
1. Fs = S as an even frame count (S ≥ 2 s, total ≤ 600 s). L = the original's lead-in (`edit.lead_in`): the even frames before its 40 ms level first comes within 12 dB of the song's median frame level, at most 24 frames. A generated song opens like a song start (silence, a swell); behind an intro those frames were an audible gap (A.19). W = `ace_music_prepend_transition_sec` as an even frame count (≥ 2, < N − L). T = half a bar of the plan's bpm and time signature (2 s bar without them), clamped to 0.5-3 s, as even frames (`edit.meter_tolerance`). Intro lengths n ∈ {max(50, Fs−T), …, Fs+T} in steps of 2 (song ≤ 600 s); generated lengths l = L + n.
2. Plan duration rewritten to `N/25+S`; prefix' = the saved music prefix around that plan (as extend forward). With `ace_music_prepend_intro_tag` (default true), a song with sung words whose lyrics do not start with an intro tag gets an `[Intro]` section (a tag the release documents, `docs/PROMPTING.md`) before its lyrics: the chat is rebuilt with `chat_for` (only when the saved chat equals what `chat_for` builds from the stored caption and lyrics) and replaces the saved chat in prefix', the DiT lyric condition and the stored song. Without it, the intro of a lyric song is sampled after the full lyrics and can sing the opening lines the original then repeats. Refuse when prefix' + max l + the original ids after L exceed 24,576 tokens.
3. For c in 0..C−1 (`ace_music_prepend_candidates`): sample exactly max l music tokens after prefix' with seed `seed+c`, stop tokens masked (the min_new mechanism).
4. Score every (candidate, l): mean teacher-forced log-probability of the original ids `[L, L+K)` (K = min(`ace_music_prepend_score_sec`·25, N−L)) after prefix' + I_c[:l], under the music-stage vocabulary mask. `edit._score_lengths` walks one cache along I_c and restores it after each scoring pass (attention lengths; GDN conv and recurrent states, which the non-static forward replaces rather than writes in place), so a length costs one K−1-token pass; it equals `StageRunner.score` on fresh caches (CPU test, fp32). The best (c, l) wins: the intro ends where the LM finds the original's opening most likely; whether that tracks the beat is judged by listening (A.19). Record every candidate's best score and length and the chosen candidate's score per length.
5. New ids = I_best[:l] + the original ids from L (including its trailing stop token); new tokens likewise. The song grows by l − L frames.
6. DiT over `[0, min(l+W+256, l+N−L))` with the new duration in the condition: rows `[0, l+W)` sampled (seed), rows after them locked to the original latents from L+W (the rerender keep-mask path, min(`redo`, W) blend frames before the lock, so the blend never reaches the intro rows, whose reference is empty); one pass, full context above 768 frames.
7. Decode `[0, l+W)` (+64-frame margin), master with the original gain, 5 ms fade-in at sample 0, and reapply the song's recorded end fade against the new length where it reaches into the re-rendered span; then a 10 ms crossfade that ends at the join into the original from (L+W)·1920 on, shifted by (l−L)·1920 samples: the original from L+W on is unchanged; its frames `[L, L+W)` are re-rendered for the join and `[0, L)` are replaced.
8. The original's end fade stays where it was (kept audio); the sidecar holds the new plan, prefix, ids, tokens and latents, so later forward extends, retakes and rerenders work on the prepended song. `edit`: `requested_intro_frames`, `intro_frames` (l − L), `lead_in_frames`, `meter_tolerance_frames`, `candidates` [{seed, mean_logprob, intro_frames}], `chosen`, `chosen_scores` [[intro frames, score]], `transition_sec`, `score_sec`, `kept_from_sec` (original seconds), `dit_frames`, `intro_tag` (added, not_requested, instrumental, already_tagged or chat_mismatch).

Cost per candidate: one sampling pass of max l tokens (as music generation, CUDA-graph decode), one eager prefill of |prefix'| + min l, and per length a 2-token step plus one cached pass of K−1 tokens; logits only for the K scored rows (K × 280,845 in 128-row chunks). The DiT only renders the tokens: beat placement and the lead-in are decided by the LM tokens, which a latent blend at the seam cannot change.

## 6. Training feasibility

| Target | Objective / inputs | Feasibility | Memory (48 GB) |
|---|---|---|---|
| LM Phase-A LoRA (plan + ABC) | masked causal LM on the assistant turn `<think>plan</think>\n<abc>\n{score}\n</abc>`. Needs caption, lyrics, ABC (`.abc` sibling, YuE2 contract), bpm/key/metre from ABC headers, duration from the audio, language | **feasible**; mirrors YuE2 (`backend/core/training/ops/yue2_ops.py:29,141,223`). The exact plan text format must be captured from real plan outputs (UNKNOWN until P2) | frozen bf16 3.63 GiB + LoRA; logits over 280,845 vocab need chunked CE (a full 10K×280,845 fp32 = 11 GB); loop sharing makes core LoRA receive gradients from both visits (INFERRED feasible) |
| LM music-stage LoRA | needs music tokens of training audio | **blocked (B1)** | — |
| DiT LoRA on real audio | flow matching (v = ε − x0, INFERRED); training t-distribution UNKNOWN. Needs x0 latents (no encoder), frame-aligned music tokens (no tokenizer), condition text | **blocked (B1)** | backbone bf16 2.56 GiB; encoders (2×1.40 GiB) can be cached then offloaded; a 768-frame window plus ≤2.5K text rows is small; GDN backward through the torch chunk path is supported (INFERRED) |
| DiT LoRA on SushiUI-generated sidecars | latents + tokens + condition available | technically feasible; license allows (Model Derivative); usefulness limited to self-curation (INFERRED) | as above |
| Decoder / encoder | encoder training against the frozen decoder from Flash outputs | owner ruling on license §5.3 (B2) | — |

LoRA targets per tower: attention `q/k/v/o_proj` (6 layers), GDN `in_proj_qkv/in_proj_z/out_proj` (18), MLP `gate/up/down` (24). Start with `_ORDINARY_ONLY` rows in `backend/core/adapters/capability.py`.

Local dataset: 44 tracks, 2.27 h, 31.8–319 s. No tags, 1 track with lyrics, no captions or ABC. Each track is there as `.opus` and as an audio-only `.webm`; the scanner registers the `.opus` and skips the `.webm` as an unreadable video. Captions, lyrics and scores must be authored before even Phase-A.

## 7. SushiUI feature mapping

| Feature | Mapping |
|---|---|
| CFG / advanced CFG | default 1.0 (evaluated). APG/CFG port from MLX is P6 and experimental; advanced-CFG variants refused until then |
| Negative prompt / negative attention routing | refuse: the uncond branch is a learned null embedding with no negative-text contract |
| NAG | refuse initially (joint self-attention; no evaluated negative context) |
| LoRA (generation) | P6 via `backend/core/adapters`; LM-stage adapter scoping like YuE2 (`backend/core/pipeline_backends/yue2.py:95-110`) |
| Quantization (`unet_quantization`, `quantized_gemm_mode`) | refuse in P1–P4 (bf16 fits). LM weight-only int8/int4 decode is a P5 candidate with a registered bar; upstream compressed-tensors variants refused (no `compressed_tensors`) |
| Block swap / offload | not needed at 48 GB; staged residency (LM → DiT → decoder) like YuE2 (`backend/core/models/yue2/pipeline.py:45-169`) |
| keep_models_hot | P6 opt-in |
| Spectrum / FBCache / TREAD / BlockSkip | refuse until measured (32 forwards/window is the only lever) |
| Prompt schedules, reference guide, style transfer, ControlNet | refuse (no image-latent or prompt-schedule analogue) |
| Loop generation | refuse initially |
| Outpaint | `extend_forward` and `extend_backward` (intro search) (§5) |
| Inpaint | `aud2aud mode=repaint` (§5) |
| torch.compile | decoder fixed-shape compile (upstream default); DiT dynamic compile optional |
| Attention backend | conduit `native` / `flash` (head_dim 256) |
| Batch | sequential songs (Transformers baseline `max_batch=1`) |

## 8. SushiUI seams

| Surface | Existing seam (mirror YuE2 / MiniMax Music 3) |
|---|---|
| Detection | `backend/core/model_loader.py:12` (`ModelType` add `ace_music`), `:836-838` (YuE2 branch); detect the release root by `config.json` `"model": "ace-music-v1-flash"` + `lm/`, `dit/`, `decoder/`; header-only preflight (refiner check like `acemusic/dit_refiner.py:12-44`) before teardown |
| Load dispatch | `model_loader.py:2423-2425`, `:2907-2909` |
| PipelineManager | `backend/core/pipeline.py:50-66` (component tuple), `:234-236` (flags), `:334-337` (arch name), `:645-660` (YuE2 load result), `:3917` / `:3941` / `:3993` (txt2aud / aud2aud / outpaint dispatch) |
| Backend mixin | new `backend/core/pipeline_backends/ace_music.py` (shape of `yue2.py:7,112`) |
| Models | new `backend/core/models/ace_music/{loader,components,pipeline,artifacts}.py` + `vendor/` |
| Wiring | `backend/core/models/components/wiring.py:379` pattern: `te_out_dim=1024, latent_channels=128, latent_ndim=3, vae_scale_factor=1920` |
| Routes | `backend/api/routes.py:491` (`Txt2AudRequest` fields), `:822` / `:899` (audio route mapping and refusal), `:1154` (VRAM estimate), `:3648` (txt2aud), `:3788-3846` (sidecar write), `:3894` (aud2aud), `:4254` (outpaint/audio) |
| Defaults | `backend/api/param_defaults.py:2166` (`AUDIO_GEN_ARCH_OVERLAYS`), `:2277` (`AUD2AUD_GEN_ARCH_OVERLAYS`), `:2376` (`OUTPAINT_AUDIO_ARCH_OVERLAYS`) |
| Capabilities | `backend/api/arch_capabilities.py:230,280,2435-2442` (YuE2 refusal pattern) |
| Training | `backend/core/training/arch/__init__.py:32,57,68`; new `arch/ace_music.py`, `ops/ace_music_ops.py`, adapter; `backend/core/adapters/capability.py:78,110,267` rows |
| Frontend | `frontend/src/components/generation/Txt2ImgPanel.tsx:613,2069-2145,4080` (YuE2 audio branch); new `AceMusicAudioControls.tsx`; `frontend/src/utils/archConstraints.ts:373`; `frontend/src/utils/api.ts` |
| Docs | `MODEL_FACTS.md` row, `ADD_A_MODEL_ARCHITECTURE.md` / `AGENTS.md` counts, `docs/legal/THIRD_PARTY_PROVENANCE.md`, README attribution |

Proposed request fields (namespace `ace_music_*`; every default lives in `param_defaults.py`):
- `ace_music_abc` (bool), `ace_music_score` (ABC), `bpm`, `keyscale`, `timesignature`, `audio_duration` (≤600, upper bound), `ace_music_loop_depth` (1–3, default 2);
- per-stage sampling;
- `ace_music_sampler` (`midpoint` | `ab3` | `euler16` | `euler50`), `ace_music_render_mode` (`windowed` | `whole`), `ace_music_redo` (12/16/32);
- `ace_music_decoder_dtype`, `seed`, `ace_music_language` (`auto` | code).

## 9. Phased plan

| Phase | Scope (one commit each where possible) | Acceptance | Risks |
|---|---|---|---|
| P1a vendor | `vendor/` modules + provenance | CPU: key/shape parity on meta against headers (A.2); tokenizer music range; loop layouts 24/32/40; `inject` equals upstream on random tensors; `seeded_noise` bit-equal; samplers equal on toy velocity; decoder bit-equal to upstream on CPU random latents; tiny-config LM / DiT forwards equal to upstream classes | GDN numerics (fp32 recurrent decode) |
| P1b loader | detection, header preflight, load/unload, residency, VRAM table | detect the release dir; refuse a missing refiner / partial tree before teardown; GPU: load the >4 GiB DiT on Windows; greedy 48 LM tokens identical to upstream `lm_transformers` in the same venv; DiT window latent vs upstream `dit.generate` with the same noise (cos ≥ 0.9999); decoder PCM equality (fp32); announce the host-RAM budget and run one arm at a time | upstream oracle needs a pinned clone in an ignored dir (probe inventory) |
| P2 txt2music | mixin, routes, overlays, capabilities, openapi, sidecar + `.abc` | instrumental 30 s (abc off) and lyrics 60 s (abc on); same-process seed reproducibility; record LM tok/s, DiT s/window, decode s; owner listening | LM throughput unknown (R1) |
| P3 edit tasks | retake, ABC retake, extend_forward, repaint rerender / regenerate_range, score cover | outside-region PCM bit-exact; context-cap refusal; sidecar round trip; listening for the experimental modes | §5 continuity unknowns |
| P4 UI | controls, ABC view/download, "ACE Music" → https://acemusic.ai link visible on the audio create/play screens and gallery player, about/credits, README | `npm run verify` (+ `--build`); static review of contracts and defaults | — |
| P5 LM speed | static caches + CUDA-graph decode, fused GDN step; optional fla (owner) | greedy tokens identical; register a bar before measuring (e.g. ≥1.5× tok/s) | Triton on Windows CUDA unverified |
| P6 features | APG/CFG (experimental), generation LoRA, compile, keep_models_hot | per-feature bars; refusals documented | — |
| P7 training | LM plan+ABC LoRA (YuE2 Phase-A shape) | ~3-step smoke with finite loss; adapter save → generation load round trip; stage scoping | plan text format |
| P8 DiT training | blocked by B1 / B2 | — | — |

## 10. Open questions for the owner
1. Default render mode: `windowed` (upstream evaluated/streaming recipe) or `whole` (single pass; quality equivalence not reported). Resolved 2026-12-16 (owner listening, A.23): `whole` for txt2aud and for edits.
2. `ace_music_abc` default: `false` (CLI / headline "Flash" row) or `true` (Python default / "with score").
3. Add `flash-linear-attention` and/or `py3langid` to the venv?
4. Decoder dtype default: fp16 (upstream CUDA default, CLAIM 54.6 dB vs fp32) or fp32.
5. Should SushiUI warn or guard when ACE Music outputs enter datasets trained for other architectures (license §5.3)? (No unrequested filter is proposed.)
6. Ask upstream about releasing the music tokenizer and the εar-VAE2 encoder matching this decoder (C0=128)?
7. Integrate SheetSage2 as an external tool (CC BY-NC 4.0), or support user-supplied ABC only?
8. Training an encoder from Flash outputs: allowed under §5.3 / "Model Derivative" or not.
9. Is `regenerate_range` acceptable as an experimental mode?
10. Expose loop depth per request (cheap re-layout) or only at load?
11. Optional probe: does Flash's 25 Hz / 32,768 codebook coincide with YuE2's (`backend/core/models/yue2/vendor/protocol.py:13`)? It is testable by rendering a YuE2 sidecar's codes with the Flash DiT.
12. Attribution placement in the API/help output (license §3 item 4).

## 11. Implementation status

| Phase | State | Evidence |
|---|---|---|
| P1a vendor | done | A.5, A.6 |
| P1b loader | done | A.7 |
| P2 txt2music | done (API, sidecar, UI controls, gallery) | A.8 |
| P3 edits | rerender, retake and extend_forward done (API); extend join point, stop masking and song-ending controls fixed after the API test series and verified through the API; the review fixes of A.17 are API-verified; extend_backward (intro search) implemented; owner listening (A.19) found mixed retake continuations, noise past a finished song's ending, and intro gaps and beat breaks, fixed by the 0.1 s retake crossfade, the extend-point move and the lead-in replacement plus beat-fitted intro length; listening acceptance of the fixes pending; ABC retake, score-only cover UI and regenerate_range not implemented | A.9, A.16, A.17, A.18, A.19 |
| P5 LM speed | CUDA-graph single-token decode done (falls back to eager with a warning if capture fails); fused GDN step / fla not done | A.10 |
| P6 features | opt-in `keep_models_hot` for txt2aud (LM, text towers, DiT and decoder stay resident, 10.0 GiB; offloaded below 1.5 GB free VRAM or on any error); generation LoRA (stage-scoped, txt2aud only); compile and guidance ports not done | A.11 |
| P7 training | plan-stage LM LoRA done (API, UI, trainer, generation stage scope); P7b plan-stage full finetune done (trainer, LM overlay checkpoint, loader, resume, generation stage scope, API/UI); ABC-stage training not implemented; music-stage and DiT training blocked (B1) | A.12-A.14 |

Decisions taken in P2 (owner may revisit):
- The windowed render assembles the full latent and **decodes it once**. Upstream streams each window through the decoder and crossfades PCM over the 256-frame overlap. The single decode makes `decode(sidecar latent)` equal the saved audio, which P3 edits rely on.
- `ace_music_listening_master` (default on) applies the release listening export (`acemusic/audio_output.py`: BS.1770 gain to -16 LUFS, 4x-oversampled exponential soft knee from -2 dBFS toward -0.01 dBFS, then samples clipped to [-1, 1]; bit-equal to upstream, A.16). Sample peaks stay at or below 0 dBFS; inter-sample peaks can exceed 0 dBTP. Without it the decoder output is clipped to [-1, 1]. The gain is recorded in the sidecar.
- Song endings (A.16, A.17): for a fixed-duration song the music budget is `floor((duration + ace_music_end_allowance_sec)·25)` tokens, capped at 600 s (default allowance 10 s; 0 = the release budget); the plan keeps the requested duration. An auto-duration song keeps the release budget of its maximum (a non-default allowance is refused). When the budget or the 24,576-token context cap, not a stop token, ends the music stage, `ace_music_end_fade_sec` (default 2 s, 0 = off) applies a raised-cosine fade after the master. Every txt2aud song gets a fixed 5 ms raised-cosine fade-in. `effective_config` records `ending` (`model`, `faded_at_budget`, `cut_at_budget`, `faded_at_context` or `cut_at_context`), `end_fade_sec`, `fade_in_sec`, `end_allowance_sec`, `music_budget_tokens` and `music_stop_reason` (`stop`, `length` or `context`; `context` also adds a warning, for edits too). Retake and extend apply the same budget rule and fade to their new ending (the fade stays inside the new audio); edits replace any reused part of a recorded end fade with the unfaded tail re-decoded from the stored latents (`edit.end_fade_removed_sec`); a rerender that reaches the first or last samples re-applies the song's recorded fades there. The fades make the saved audio differ from `decode(latent)` in those samples; edits keep audio from the file except for that unfaded tail.
- `audio_duration` is the requested length by default; `ace_music_auto_duration` makes it the ceiling and lets the plan choose (upstream `duration` vs `max_duration`).
- The language model's plan often omits `language` or writes `unknown`. With words in the lyrics the DiT then needs py3langid (§10 Q3), now installed; on a server without it the request fails with a 400 naming `ace_music_language` before any generation rather than guessing a language.
- P3 edits run only on songs with a sidecar (`backend/core/models/ace_music/edit.py`):
  - `rerender` locks every DiT row outside `[s, e)` to the saved latent (a two-sided generalisation of the release prefix lock), uses `redo` blend frames inside each edge, decodes the range with 64-frame margins, applies the song's own master gain and splices with 10 ms crossfades that lie just outside each edge; samples more than 10 ms outside the range are the original file's (the API check after A.18 measured differences only within ±10 ms of the range).
  - `retake` follows `Session.fork`: keep the LM ids up to an even frame, sample the music stage with the request seed, re-render from the cut behind a 256-frame lock with redo 0, and crossfade the last 0.1 s before the cut into the new audio (as extend; until A.19 the old continuation after the cut was crossfaded into the new one over up to 256 frames, two performances mixed for up to 10.24 s). Upstream crossfades PCM only over the locked overlap before the cut, where both decodes share latents. Its budget covers the larger of the generation's fixed duration and the song's planned duration or current length, whichever is longer (an extended song plans past it; an allowance or a searched intro length can make a song longer than its plan), plus the end allowance; an auto-duration song whose maximum covers that length keeps that maximum without allowance. `repaint_end` is ignored and recorded as the song's length.
  - `extend_forward` keeps `[0, J)` (§5: J from `ace_music_extend_from_sec`, automatic = the start of a stopped song's ending), rewrites the plan duration to the song's length plus `extend_duration_sec`, continues after the kept ids with the stop tokens masked for half of the new planned tokens, renders behind a 256-frame lock, and crossfades the last 0.1 s before the join. `edit` records `join_seconds`, `join_source`, `source_ended_with_stop`, `stop_masked_new_tokens` and `lm_reason`.
  - `ace_music_edit_score` (retake, rearrange and `extend_forward`; refused for rerender and `extend_backward`): the music stage follows this ABC score from the edit point on. Its complete bars replace the song's stored score, or are added with the chat switched to `use_abc: true`, in txt2aud's given-score prefix layout; the kept music is not checked against the score's earlier bars. `edit.score` records `replaced` or `added`; empty keeps the song's score.
  - `rearrange` rewrites only [s, e) and keeps the song on both sides; `ace_music_reference_strength` pulls retake/rearrange toward the song's own tokens; `ace_music_rerender_strength` starts a rerender from the song's noised latents (A.21).
- Music-stage sampling is exposed through the shared `temperature`/`top_p`/`top_k`/`repetition_penalty` fields and `ace_music_penalty_window`; the plan and ABC stages keep the release recipe.

## 12. P7 plan-stage training (owner decision 2026-12-15: plan LoRA first, full finetune later)

Only the language model's plan stage is trainable from the available data (B1 blocks the music stage and the DiT).

- **Target.** `<think>\n` + `yaml.dump(fields, sort_keys=True, allow_unicode=True)` + `</think>`. This reproduces the model's own plans byte for byte. Fields: `bpm`, `caption`, `duration`, `keyscale`, `language`, `timesignature`; a field with no usable value is left out, as the model does (`backend/core/models/ace_music/plan_training.py`).
- **Example.** The prompt is `chat_for(caption, lyrics, use_abc)` with labels -100, followed by the target. `use_abc` is split evenly and reproducibly per item and epoch: the plan does not depend on it and generation sends either value. Loss is next-token cross-entropy on the target only; logits are computed only at the labelled positions (280,845-entry tied head).
- **Item fields.**
  - User caption (the request): the processed training caption, rebuilt every epoch through `reload_for_epoch`, so tag shuffle and tag/token dropout augment it. A request emptied by dropout uses the unaugmented caption for that epoch. Whole-caption dropout is refused before the scan (`_preflight_caption_dropout_contract`): generation always sends a caption and the plan stage has no null-condition branch.
  - Plan caption (the target): the caption of type `ace_music_plan_caption_type` when set and present, otherwise the training caption with only its deterministic processing (tag normalization, category order).
  - Lyrics: caption type `lyrics`.
  - Metadata: caption types `bpm`, `keyscale`, `timesignature` (numerator), `language`, from auxiliary caption types, e.g. JSON sidecar keys.
  - Duration: the audio item's duration, rounded to seconds.
- **Model.** The frozen bf16 LM at loop depth 2 with per-visit gradient checkpointing. LoRA targets are the attention and GDN projections, plus MLP with scope `attention,mlp`. Core layers 8-15 are shared by both loop visits. Keys are `lora_lm_layers_N_...` (`ace_music_lora.py`).
- **Adapter scope at generation.** Metadata `ace_music_apply_stages` (default `plan`); generation applies an adapter only while its stages run (`StageRunner.run(on_stage=...)`) and unloads it before the DiT. Files are read and checked before the LM moves to the device; a loop depth different from the trained one (`ace_music_lora_loop_depth`) and a file whose stages did not run (`ace_music_lora_stage_not_run`) are reported as warnings. Edits run only the music stage outside `StageRunner.run` and refuse LoRA.
- **Training path.** `ARCH_REGISTRY["ace_music"]` loads the LM and its tokenizer only (`load_ace_music_lm`); `LoRATrainer.train` hands off to `ops/ace_music_ops.train_plan_loop`, which runs the token-native loop shared with YuE2 (`ops/token_lm_loop.py`). The run contract is `train_runner._apply_ace_music_training_contract`.

## 13. P7b plan-stage full finetune

Same examples, loss and token loop as §12; `training_method=full_finetune` instead of LoRA (`AceMusicFullParameterAdapter`, `backend/core/models/ace_music/lm_finetune.py`).

- **Trained tensors.** Every LM parameter except the tied token embedding / output head (280,845 x 2048, 575M of 1.95B), plus the loop injection's `projection`, `scale` and `decay`, which the adapter turns from buffers into parameters: 322 tensors, 1,377,464,128 parameters. `ace_music_train_embeddings=true` adds the tied embedding. The loop's `initial_state` is the seeded table the release builds at load (it ships none), not a learned tensor, and stays fixed. The DiT, decoder and DiT tokenizer are not loaded.
- **Run contract** (`train_runner._apply_ace_music_training_contract`, before the model loads). `gradient_checkpointing=true` required; `optimizer_stochastic_rounding` forced on (an explicit `false` is refused; bf16 weights without an fp32 master); optimizer in {`adamw8bit`, `adamw8bit_ringbuffer`, `lion8bit_ringbuffer`, `adafactor`}, as for the YuE2 full finetune. Objective `plan` only. Every §12 inert-control refusal applies as well; `ace_music_train_embeddings=true` with LoRA is refused. A LoRA run accepts a finetune file as its base; the LoRA's metadata names it (`ace_music_base_finetune`), and a resume onto a different base is refused. The adapter refuses a trained tensor whose dtype differs from the release's (BF16), because the overlay would not load.
- **Checkpoint = LM overlay single file.** `<run>_step_N.safetensors` holds the trained tensors under the release's own names: `lm.` + the key in `lm/model.safetensors` (the module name comes from the loader's `checkpoint_key` rename of the header names) and `lm_loop.projection.weight` (copied unchanged by `LoopInjection.from_weights`). `from_weights` computes `scale = softplus(dt_bias)` and `decay = exp(-softplus(dt_bias) * exp(log_a))` in fp32 and rounds them to BF16. That is not invertible in BF16, so the overlay stores them as the module holds them, `lm_loop.scale` and `lm_loop.decay` (shape and dtype of `dt_bias`/`log_a`), and the loader copies them in unchanged. `LoopInjection.STORED`/`DERIVED` declare both groups. Metadata (all str): `model_type=ace_music`, `modelspec.architecture=ace_music`, `ace_music_training_scope=plan_full`, `ace_music_training_objective=plan`, `ace_music_training_protocol`, `ace_music_base_release` (absolute release root), `ace_music_base_release_digest`, `ace_music_apply_stages=plan`, `ace_music_loop_depth`, `ace_music_train_embeddings`, `step`, `epoch`, and the LoRA's license/source/revision fields. Frozen tensors are not written: 2.75 GB per save. A run whose base is itself an overlay also writes the tensors that overlay changed, so the new file is complete against the release; overlays never chain.
- **Loading.** `ModelLoader.detect_model_type` returns `ace_music` for a safetensors file whose metadata declares it, before any key heuristic. `load_ace_music_lm` and `load_ace_music_from_path` accept the file: they open the release named by `ace_music_base_release` and refuse (naming the path and the metadata key) when it is missing, incomplete or its digest differs. Every key must be in the release layout with the release shape and dtype; otherwise the load is refused before any weight is read. LoRA files (no `plan_full` scope) are refused as models. `model_identity` keeps `release=ace-music-v1-flash` (edits check it) and adds `finetune`, `finetune_step`, `finetune_scope` and `finetune_apply_stages`; the generation model hash is the file's sha256.
- **Resume.** `_load_checkpoint_as_base` loads the file through `ace_music_ops.load_components` (the release plus the overlay). `ace_music_ops.resume_full_weights` checks scope, protocol, objective, stages, loop depth, release digest and `ace_music_train_embeddings` against the run and takes the step from `_step_(\d+)`. Checkpoint listing and rotation treat the file like other single-file full-FT saves. LoRA resume is unchanged.
- **Stage scope at generation.** The objective supervises plan tokens only, while the weights are shared by the ABC and music stages, so the overlay applies only to the stages in `ace_music_apply_stages` (default `plan`), like a LoRA (§12). The loader keeps the overlay's tensors on the CPU (`StageOverlay`). Before each `StageRunner` stage, `generate` swaps the set that stage needs into the LM parameters in place, tensor by tensor, and the CPU then holds the other set. At rest (between generations, after any exception, with `keep_models_hot` on or off) the LM holds the base values. The swap keeps each parameter's storage, so the stage-scoped LoRA wrappers (which share the base Parameter objects) and the per-stage CUDA-graph capture are unaffected; the overlay hook runs before the LoRA hook. Cost: host RAM for one copy of the trained tensors (2.8 GB) and two host/device copies per stage change. When the stages cover plan, abc and music, the overlay is applied once at load and no copy is kept. Edits run the music stage outside `StageRunner.run` and use the overlay only when `music` is listed, restoring the base in `finally`. `effective_config.lm_finetune` names the file, its step, its stages and the stages that ran with it (for an edit, only the edit's own LM stage). A txt2aud at a loop depth other than the trained one (`ace_music_finetune_loop_depth`) and one that ran none of the file's stages (`ace_music_finetune_stage_not_run`) are reported as warnings.

## Appendix A — probes run (CPU / header only)
- A.1 Imported `acemusic.backend.pytorch.{dit_tower,dit_model,dit,lm_transformers,nanovllm}` and `acemusic.lm.{stages,conditions}` from a scratch clone in the venv: all OK; CUDA not initialised. 111 upstream files `ast.parse(feature_version=3.11)`: 0 failures.
- A.2 Built `Qwen3_5ForCausalLM` (LM text config) and `Qwen3_5DecoderLayer` stacks (DiT `tower`, `text_tower`) on meta in transformers 5.17 and compared them with the safetensors headers (range-fetched): LM 0 missing / 0 unexpected / 0 shape mismatches; DiT towers 0 missing, extras = 18 refiner tensors.
- A.3 Upstream `AceMusicFlashAudioDecoder` on CPU (fp32, compile off): 40 random latent frames → (76,800, 2) finite PCM; 2.0 s; RSS 3.33 GB.
- A.4 `AutoTokenizer` (5.17) loaded `lm/` (280,845, music ids 248,077–280,844) and `dit/tokenizer` (248,077).
- A.5 (P1a) Upstream `dit_tower.Tower.positions` passes 2-D position ids, which the 5.17 `Qwen3_5TextRotaryEmbedding` rejects (`IndexError`); upstream pins transformers 5.20. The upstream DiT therefore does not run unmodified in the SushiUI venv; the oracle probe expanded the ids to the three identical mRoPE axes.
- A.6 (P1a) CPU parity of `backend/core/models/ace_music/vendor/` against the upstream clone:
  - bit-equal: seeded noise, all samplers, chat prompt, plan/ABC helpers, condition text, window plan, decoder on the real weights (200 frames, full and suffix), text tower, and the DiT forward with refiner and reversed scans (real widths, random bf16 weights);
  - LM with the real tokenizer and a random 24-layer tiny tower: plan, ABC and music stage token sequences identical over 60/60/80 tokens; prefill logits within 1.1e-5 (fp32).
- A.7 (P1b) Real release, NVIDIA RTX 6000 Ada (48 GB), bf16, upstream run in the same venv (`ACEMUSIC_ENCODER_BITS=0`, compile off):
  - loader: preflight 1.0 s; memory-mapped load 4.6 s at 2.1 GiB RSS; the 5.88 GB DiT file reads on Windows with torch 2.10;
  - tokenizers: `AutoTokenizer` ids equal `tokenizers.Tokenizer.from_file(tokenizer.json)` ids for both tokenizers on mixed-script prompts, ABC and music tokens;
  - LM: prefill argmax agreement 100 %, logits rel. diff 5.8e-3; greedy plan tokens identical 96/96; sampled plan identical for 70 tokens, then bf16 drift;
  - DiT: 256-frame window cos 0.99998, 600-frame continuation cos 0.999993, locked rows bit-equal; 1.56 s vs upstream 2.03 s per window (32 forwards);
  - decoder: max |Δ| 1.8e-7 in fp32 and fp16 modes.
- A.8 (P2) `generate()` and `/generate/txt2aud` on the same GPU (LM ~28-30 tok/s is the bottleneck):

  | Song | Total | LM | DiT | Decode | Peak VRAM |
  |---|---|---|---|---|---|
  | 30 s instrumental, no ABC | 43 s | 34 s (plan 175 + music 750 tokens) | 5.2 s (2 windows) | 1.8 s | 3.9 GiB |
  | 45 s lyrics + ABC | 76 s | 64 s (plan 159, ABC 589, music 1121) | 7.2 s (3 windows) | 2.6 s | 4.1 GiB |

  The API run saved the FLAC, waveform PNG and the `.acemusic.json`/`.npz` sidecar; the sidecar round-trips, and gallery deletion removes it.
- A.9 (P3) API on a 30 s generated song: `aud2aud` rerender 8-14 s kept every sample outside the range after the FLAC round trip (the later check in A.18 measured differences within ±10 ms of the range: the splice crossfades lie just outside each edge); retake at 12 s kept every earlier sample (LM wrote 450 tokens to the 30 s budget, ~23 s); `outpaint/audio` extend by 10 s gave 40 s with the plan duration 40 and every sample before the 0.1 s join kept; a rerender of the extended song also ran. `mode=cover` and an arbitrary upload are refused with 400. Listening acceptance by the owner is pending.
- A.10 (P5) Eager decode launched ~2,600 kernels per token (~52 ms with sync, ~15 ms of GPU work). The static decode writes KV rows and GDN state in place at a position tensor and attends over the zero-initialised cache capacity with a mask; one CUDA graph per stage call replays it. Measured: first-step logits equal to eager, greedy plan identical 149/149, sampled music identical for 29 tokens then bf16 drift; music decode 29.6 -> 92.3 tok/s; a 45 s lyrics+ABC song 76 s -> 38.8 s (LM 64 s -> 25 s).
- A.11 (P6) 30 s instrumental, graph decode, four consecutive `generate()` calls (keep off, on, on, off): 20.4 s (first read of the memory-mapped weights), 15.9 s, 14.7 s, 15.7 s; 10.0 GiB stays allocated while kept and 0.1 GiB after the keep-off run. The staging cost saved per generation is about 1-3 s; no cleaner comparison was run.
- A.12 (P7) Same GPU, rank 8, AdamW lr 1e-3, bf16 autocast, checkpointing on, scope `attention` (114 LoRA modules). Three audio-only `.webm` items in a scratch dataset (the scanner change that registered them as audio was withdrawn: the local dataset holds each track as both `.opus` and `.webm`, so it would have scanned every track twice). Through `LoRATrainer.train`: losses 3.59, 2.52, 1.39 (one item per step), load 5.5 s, 3 steps 1.9 s, peak CUDA 3.98 GiB, peak host working set 5.7 GiB; one item's bpm and another's keyscale were left out and reported once. The saved file carried `model_type=ace_music`, `ace_music_apply_stages=plan`, loop depth 2 and the release digest. Loaded through `AceMusicMixin` for a 10 s instrumental: 114 modules applied for the plan stage, 0 for the music stage, none left after generation; the song was 10.0 s, finite. No listening or quality evaluation was made.
- A.13 (P7, API) Through the running backend and `train_runner`: a dataset of two 10 s songs generated by this release with `.txt` captions (caption type `natural_language`). With `caption_dropout_rate=0.1` the run failed before model loading with the §12 refusal. The first positive run stopped after step 1 with `TypeError: progress_callback() got an unexpected keyword argument 'lr'`; the token loop had passed `lr` since the YuE2 loop was written, so YuE2 runs through `train_runner` failed the same way (fixed in dcc9eff55). After the fix: 4/4 steps over 2 epochs, losses 5.00, 4.43, 4.29, 4.91; the second epoch reprocessed the captions; the LoRA held 342 `lora_lm_` tensors with `ace_music_apply_stages=plan`. A txt2aud with it applied 114 modules for the plan stage and 0 for the music stage; loop depth 3 raised `ace_music_lora_loop_depth`; an aud2aud with the LoRA returned 400.
- A.14 (P7b) Same GPU, the release at its local path. CPU tests (`backend/tests/ace_music_full_finetune_test.py`, 19) on a tiny release tree with real-format LM and loop files:
  - an untouched overlay reloads with every LM parameter/buffer and the logits bitwise equal to the base;
  - perturbed `loop.scale`/`decay`/`projection`, an `A_log`, a q_proj and the final norm reload bitwise;
  - stage swap, restore after an error in the plan or music stage, and LoRA composition through `pipeline.generate` and the mixin; edits; resume.

  GPU, through `FullParameterTrainer.train` with two in-memory examples (adamw8bit, lr 1e-5, checkpointing, stochastic rounding):
  - load 6.2 s, 3 steps 4.0 s, losses 2.52, 1.73, 0.85, peak CUDA 9.06 GiB, peak host working set 5.08 GiB;
  - one save of 322 tensors, 2,754,971,584 bytes (the optimizer-state save was stubbed out for the smoke).

  Reload with `load_ace_music_lm` (5.4 s, peak host 5.99 GiB): all 325 LM parameters/buffers were bitwise equal to the trained LM (the trained set plus the untouched embedding, `initial_state` and rotary), and the logits on an 8-token prompt were bitwise equal. The untouched-overlay round trip was not repeated on the real LM, to keep one save.

  `load_ace_music_from_path` (5.2 s), then one 10 s instrumental with plan-only scope and `keep_models_hot`:
  - the plan stage ran with the trained values; the music stage and the rest state had the base values (277 of the 322 written tensors differ from the base after 3 steps; 0 differed from it after generation);
  - `effective_config.lm_finetune.stages` was `["plan"]`;
  - 10.0 s of finite audio, 12.5 s total (LM 7.9 s), peak CUDA 12.74 GiB, peak host working set 11.38 GiB.

  No listening or quality evaluation was made. The scratch checkpoint was deleted.
- A.15 (P7b, API) Through the running backend and `train_runner`, the same two-song dataset as A.13: `full_finetune` with optimizer `adamw` and with `gradient_checkpointing=false` both failed in the run contract before model loading. A 2-step run (adamw8bit, checkpointing) completed with losses 5.14 and 2.44, 1,377,464,128 trainable parameters in 322 tensors with the tied embedding frozen, stochastic rounding attached; it saved one 2,754,971,584-byte overlay (322 tensors, none `embed_tokens`) carrying `ace_music_training_scope=plan_full`, `ace_music_apply_stages=plan`, loop depth 2 and the release digest, plus a 2,798,958,391-byte optimizer state. Loaded through `/models/load` as a single file, a txt2aud reported `lm_finetune.stages=["plan"]` with no warning; at loop depth 3 it raised `ace_music_finetune_loop_depth`.
- A.16 (P3 fixes after an API test series on the running backend) Measured defects, then the fixes (CPU tests in `backend/tests/ace_music_ending_test.py`; API re-verification pending):
  - Extend after a natural ending: `/generate/outpaint/audio` on a song whose music stage had ended with the stop token returned 400 "wrote no new music tokens" for every seed; the language model emits the stop token immediately after a finished piece. Joining at the end would also have left the old fade-out mid-song. Fix: the join point and stop masking of §5 (`ace_music_extend_from_sec`, null = automatic).
  - Cut endings: the music budget was exactly `floor(duration·25)` (upstream), so a fixed-duration song the model had not finished stopped mid-phrase with reason `length` (a 120 s song at 3,000 tokens). Fix: `ace_music_end_allowance_sec` (default 10) and `ace_music_end_fade_sec` (default 2) for txt2aud, retake and extend, plus a fixed 5 ms fade-in; songs started at sample 0 with |x| ≈ 0.04.
  - Spurious warning: every aud2aud and outpaint-audio response on ACE Music carried an `unsupported_param` warning for guidance_scale/cfg_scale although no client sent it. Both routes judged `check_arch_capabilities` against the image defaults, which have no `guidance_scale`, so the Form default counted as user-set. Fix: judge against the route's resolved defaults (`aud2aud_defaults_for_arch`, `outpaint_audio_defaults_for_arch`), as `/generate/outpaint/video` does; this applies to every audio architecture on these routes.
  - Listening master: with it on, true peak reached +1.41 dBTP while sample peaks stayed below 0 dBFS. `vendor/audio_output.py` matches upstream `acemusic/audio_output.py` line by line (4x oversampling, the same FIR, knee -2 dBFS, threshold -0.01 dBFS, `CONTEXT` 70) and its output was bit-equal to upstream on random and knee-driving inputs (synthetic noise with impulses at gain 6 reached 0.0 dBFS sample peak and +3.07 dBTP at 8x). The knee runs on the oversampled signal and the 48 kHz samples are then clipped, so inter-sample peaks above 0 dBTP are release behaviour; the descriptions now say so. No code change.
- A.17 (P3, API check of A.16 and review fixes) API on the running backend: an automatic extend of a song that ended with the stop token joined at `ending_start` 56.08 s, kept 0-56.08 s sample for sample, seam measure 0.86 (accepted); explicit points behaved as specified; the aud2aud/outpaint `unsupported_param` warning was gone; out-of-range allowances returned 400. An explicit "Song end" join on a song ending in silence started the new music after that silence (seam measure 9.28): a join at N keeps the whole song by definition. Defects found and fixed (CPU tests in `backend/tests/ace_music_ending_test.py`; API re-verification pending):
  - Extending (automatic or "Song end") a song faded at its budget joined at N, since such a song has no stop token, and the 0.1 s crossfade left the 2 s end fade mid-song (stub: level 0.5 to 0.003 over 2 s, back to 0.5 within 0.1 s); a retake point inside a recorded fade had the same, milder effect. Edits now re-decode the faded tail from the stored latents, master it with the song's gain and splice it in (10 ms crossfade) whenever reused audio overlaps the recorded end fade; `edit.end_fade_removed_sec` records it.
  - An extend joined inside the song crossfaded the old ending into the new audio over up to 256 frames (10.24 s), a slow fade-in of the new music. Extend now always crossfades the last 0.1 s before the join; retake keeps its 256-frame crossfade.
  - A retake without `repaint_end` returned 400 "Invalid repaint range"; the route now skips that check for an ACE Music retake and records the song's length.
  - Retake converted seconds to frames without the epsilon extend used (463 of 7,499 points on the 80 ms grid lost a frame pair, e.g. 2.32 s gave 56 instead of 58); both share `_frames`.
  - The end allowance applied to auto-duration songs; it now applies to fixed durations only (auto keeps the release budget of its maximum; a non-default value is refused).
  - A music stage stopped by the 24,576-token context cap was recorded as `length`/`faded_at_budget`; it is now `context` / `faded_at_context` with a warning (txt2aud and edits).
  - Img2Img retake and Outpaint extend did not send the allowance and fade; both panels now have the controls. A new clip resets Outpaint's extend point to Automatic.
- A.18 (P3, extend backward) `placement=extend_backward` on `/generate/outpaint/audio` (§5), with `ace_music_prepend_candidates` (default 4, 1-8), `ace_music_prepend_score_sec` (4.0, 0.5-20) and `ace_music_prepend_transition_sec` (2.0, 0.5-10) in the ACE Music outpaint overlay; the intro length is `extend_duration_sec` (at least 2 s). CPU tests (`backend/tests/ace_music_prepend_test.py`, stub LM/DiT/decoder and a tiny real LM): candidates are whole intros sampled with seeds seed..seed+C−1 and masked stop tokens; the highest mean log-probability wins and every score is recorded; `StageRunner.score` equals a brute-force full-sequence masked log-softmax (within 1e-5, fp32); ids, tokens, latents and the plan duration are assembled as specified; the original from W on appears unchanged, shifted by Fs; refusals (shorter than 2 s, over 600 s, transition not shorter than the song, out-of-range controls, other placements); the sidecar round-trips and a forward extend of the prepended song continues its ids with the grown plan.
  - API check on the running backend: the original after the join was kept sample for sample (shifted by the intro); seam measure 0.64-0.75; the same seed reproduced the result; about 3.1 s per candidate (sampling plus scoring); forward extend, retake and rerender of the prepended songs ran. A rerender differed from its source only within ±10 ms of the range (the splice crossfades), so the descriptions that said "unchanged outside the range" now state the crossfades. No listening evaluation yet.
  - Review fixes (CPU-tested; API re-verification pending): (1) the redo blend before the lock covered min(redo, Fs+W) rows toward the reference, which is empty (zeros) for intro rows, so with W < redo the last intro rows were scaled toward zero (real `denoise_keep` with a stub model, intro 50, W 12, redo 32: rows 31-49 scaled 0.968 to 0.387), an audible dip before the join that the sidecar kept; the blend is now min(redo, W) and the intro rows come out unscaled. (2) A recorded end fade reaching into the re-rendered span (short song, long fade, long transition) was not reapplied there, leaving a step at the join; edge fades are now applied against the new song's length. (3) `ace_music_prepend_intro_tag` (§5 step 2). (4) Wording: placement, intro length (floored to an even frame) and the rerender crossfades.
- A.19 (P3, owner listening of the A.16-A.18 test songs, 2026-12-15) Instrument realism: the six rendering variants per instrument (default, steps ×2, euler 50, whole-song render, no listening master, fp16 decoder) sounded alike to the owner; their spectra agree: steps ×2, euler 50 and the fp16 decoder differ from the default by under 0.25 dB per band on average (0-0.25, 0.25-2, 2-6, 6-12, 12-20 kHz), no master is a uniform gain (−1.7 / +3.4 dB), the whole-song render is another realization (2-4 dB frame-wise, +3.6 dB below 250 Hz for piano). A rerender (20-30 s) was heard as slightly noisy there: its 12-20 kHz band is +2.1 dB over the source at about −90 dB, 2-6 kHz +0.6 dB. Defects and fixes:
  - Retakes from 30 s and 2.32 s sounded confused for about 10 s after the point: `_continue` crossfaded the old audio after the cut (the old continuation) into the new one over up to 256 frames. Retake now crossfades the last 0.1 s before the cut like extend. API, same seeds and tokens as before: the output equals the source until 0.1 s before the cut (29.90 s and 2.22 s).
  - An explicit extend at the end (59.96 s) of a song the LM had ended continued past its own ending: the 20 s of new audio was noise (12-20 kHz share −20 to −35 dB against −50 dB in the music, spectral flatness 0.03-0.1 against 0.014-0.025), and a later extend of that song kept it. A requested point after the ending start of a stopped song now moves to it with a warning; API: join 56.08 s, `ace_music_extend_point_moved`.
  - Intros were cut at the join and off the beat. The original's opening is a song start (2 frames under −55 dB, or a 0.56 s swell from −53 dB), heard as a gap behind the intro (−49 dB frames at the join of a 6 s intro); the requested length (8 s at 77 bpm = 2.57 bars) fixed where the original's first beat landed. The intro now replaces the lead-in and its length is searched within half a bar (§5). API on the same sources and seeds: lead-in 2, 14, 2 and 0 frames; chosen intro lengths −12 to +42 frames from the request; the original after the join is kept sample for sample; join frame levels follow the original's own opening (no lead-in dip); sampling 5.6-13.5 s and scoring 7.9-17.2 s per request (4 candidates, 21-45 lengths). An onset-envelope beat-phase measure across the join could not judge the beat: inside the continuous source songs it already varies 0-0.49 beat between adjacent 4 s spans (slow piano with rubato), so beat acceptance is by listening.
  - The DiT side already follows image-inpainting practice: kept rows follow the reference along the noise path at every step and `redo` rows blend at the boundary. Beat placement, lead-ins and the continuation's content are LM tokens that the DiT renders, so the defects above were fixed in the token assembly, not in latent blending.
- A.20 (edge silence, owner proposal 2026-12-16: hold a short silent waveform fixed at the head or tail and generate the rest like an outpaint, instead of choosing among sampled openings) `ace_music_head_silence_sec` / `ace_music_tail_silence_sec` (txt2aud, default 0 = off, 0-2 s, rounded up to 40 ms frames; `render.py`). Every DiT window that starts at the first music frame gets that many rows of the DiT's silence latents before it (the last window after it), carrying the first / last music token, locked along the flow like kept rows (`denoise_keep`), with their own noise (seed + 1) and no blend into the music; the music rows keep the noise they get without edges, continuation windows keep the release prefix lock and redo blend, and a window over 768 rows runs as one whole pass. The decoder decodes with the same silent rows as context and the samples are trimmed, so the saved song keeps its length and its sidecar alignment. `effective_config` records `head_silence_frames` / `tail_silence_frames`; rerender, retake, extend and intro of the song apply them wherever they render or decode its first or last frame. With 0 every path calls what it called before (vendor `denoise` for txt2aud and continuation windows). Defect found by the API run and fixed: `denoise_keep` in a whole pass with an odd frame count (the pass pads one row) indexed the padded state with the unpadded keep mask and raised; this also affected rerender and intro renders longer than 768 frames with an odd count. API A/B on the same seed (first 2,000 music tokens identical): the opening of a song that started sounding at sample 0 (peak −19 dBFS in the first 5 ms) now rises from −59 dBFS to −11 dBFS over about 40 ms with 0.2 s of head silence (another song: −52 to −6 dBFS over 40 ms); the first ~30 s (the two windows that start at frame 0) are a different realization of the same tokens (difference −8 to −16 dB relative to the signal per 5 s, −24 to −28 dB later); a song stopped by its budget ends the same with 0.2 s of tail silence (its end fade decides the ending). Owner listening: the openings were judged good, so the head default became 0.2 s (2026-12-16); the tail stays 0.
- A.21 (rearrange and reference strengths, owner proposal 2026-12-16: arrange a repaint while the melody stays partly fixed, as the image reference guide does) Three controls on aud2aud repaint:
  - `ace_music_repaint_mode=rearrange`: the LM writes exactly the frames of [s, e) (s floored and e raised to even frames, or e = the song end; stop masked) after the song's music before s; the song's own music ids follow e; the DiT renders [s, e) between the kept latents on both sides (`_render_range`, shared with rerender) and the audio is spliced like a rerender. `ace_music_edit_score` applies to the range only (the sidecar keeps the song's score). Edit history: role `regenerated`, inputs `read` before s and `held`/`blend` as rerender.
  - `ace_music_reference_strength` (retake, rearrange; 0-20): `GuidedRunner` adds it to the logit of the song's own token at each written frame before the sampling recipe; `edit.token_agreement` records the share of unchanged tokens.
  - `ace_music_rerender_strength` (rerender; (0, 1]): SDEdit; the DiT starts at that flow time from the song's latents noised to it and integrates the schedule's later nodes (`render.flow_from`; the samplers read only `(1−t)x0 + t·eps`, so `x0 = 0, eps = state / t` starts them there). A first version that only locked the rows above that time did not keep the original (band difference to it 2.75 dB at 0.3 against 2.63 at 1): the integrator's own state followed the model's predictions, not the reference.
  API on a 4-minute song with a stored score: rearranging a 21 s solo kept every sample more than 10 ms outside the range; seam dips −2 to −4 dB, spectral change 1.35-1.47; unchanged tokens 3 % (strength 0), 27 % (3), 86 % (6); the strongest pitch class per frame matched the original in 74 %, 73 %, 79 % (a 19 s verse: 86 % at 0, 94 % at 6; the score already fixes the harmony). A retake from 88 s at strength 6 kept 89 % of 3,903 tokens. A rearrange of 8 bridge bars with a score moved to F major (B♭-Dm-Gm7-C) gave detected chords F, Gm, Dm, C in the range while the next bars (D major) and the final chorus (E major) stayed as they were. Rerender strength on a 19 s range: band difference to the original 1.29, 1.98, 2.32, 2.63 dB and waveform correlation 0.82, 0.47, 0.23, 0.10 at 0.1, 0.3, 0.6, 1.
- A.22 (reference phrases, owner request 2026-12-16: continue a song with a motif from elsewhere, guided but not copied, like the image reference guide; dependency-free sources only) The release has no audio encoder, so outside audio reaches the LM only as a score.
  - `POST /images/{id}/audio/reference-score` (`utils/ace_music_reference.py`, bar editing in `utils/abc_edit.py`, single-line pitch tracking in `utils/pitch_track.py`): takes the phrase from another gallery song's stored score (bars by audio time through the report's chord alignment) or from a recording of one line (YIN every 10 ms, segments split at gaps and 6 dB re-articulation rises, quantized to the song's L: grid at the recording's tempo); reduces it to `full` / `melody` / `skeleton` (the note at each beat) / `chords`; moves it onto the song's scale at that bar (one key signature = one scale, so relative keys and modes need no shift) and onto the register of the song's voice there; and writes it into the score (`insert` ends the score with it for an extend, `replace` keeps the later bars for rearrange/retake, with the song's metre, unit, tempo and key fields (M, L, Q, K) written back where the phrase left others). The phrase must be in the song's metre at that bar, and `replace` is refused where the song changes metre or tempo inside the replaced bars (the bars after the phrase would no longer meet the kept audio). A recorded line replaces only the melody voice: the other voices keep their bars (`replace`) or rest (`insert`). The response is the score and the edit's start (and end). Synthetic check: a sung line with ±34-cent vibrato gave all 9 notes within 40 ms; two same-pitch notes without a gap read as one.
  - API, 8 bars of a 4-minute song rearranged with the head of another song (F minor into D major, `melody`/`skeleton`, same seed): each reference note's pitch class ranked on average 2.0 of 12 in the result (88 % in the top 3) at `melody`, 3.6 (71 %) at `skeleton`, 4.6 (42 %) with no phrase and 4.3 (44 %) in the original. A synthetic recorded line (G major at 120 BPM, 17 notes) written into the song's instrumental break at `melody`: 1.3 (100 %) against 3.7 (71 %) without it.
  - `ace_music_reference_start_sec` (retake, rearrange, extend_forward): the reference tokens come from that passage of the same song, frame by frame. Toward a passage in the same key the share of written frames taking the reference token was 1 % at strength 4, 20 % at 8, 80 % at 12 (frame-aligned chroma similarity to the passage 0.950 with no reference, 0.962 at 8, 0.979 at 12); toward a passage in another key 0.4 % at 4: tokens carry absolute pitch and cannot be transposed, so another key goes through the score route. A passage start needs a strength above 0, and an extend from the song's end (no tokens of its own after the join) needs a passage start; both are refused otherwise rather than running unguided.
  Not offered: replacing the caption for an edit. Implemented and measured, then removed: a rearranged verse and a retake from 88 s to the end, both with a caption that asked for a quiet single instrument without drums or vocals, kept their level (−20.4 against −20.7 dB) and their vocals (CLAP vocal score 0.17-0.23 against 0.23); an instrumental jazz solo with a caption that asked for bass alone kept its low-band share (0.71 against 0.71); a rerender with the replaced caption differed from one without by 0.15 dB per band. Mid-song, the music before the edit and the lyrics decide the arrangement.
- A.23 (owner listening 2026-12-16: a long piano song drifted in reverb and stereo, with a sudden pan at about 1:33; a retake turned a held sung vowel into something like a guitar right after its cut; the owner asked for intermediate conditioning, as the image reference guide, rather than corrections afterwards)
  - Drift: the windowed render (the release recipe and the default) draws 512 new frames behind 256 locked ones, so new rows start at 10.24, 30.72, 51.2, 71.68, 92.16 s, ... and see only the 10.24 s before them. On the 375 s piano song the per-window mean side/mid ratio ranged from -8.7 to +0.2 dB (the window from 256 s widened at once and leaned 2.4 dB right). The same music tokens rendered in one whole pass (`ace_music_render_mode=whole`, here a rerender of [0, end)) kept it within -5.5 to -1.8 dB (spread 2.09 -> 0.95 dB), with steps at the old window starts no larger than elsewhere (left-right 0.84 against 1.00 dB per second), chord fit 0.871 -> 0.870, no noise finding, DiT 44 s -> 28 s. On a 244 s band song the left-right spread went 0.39 -> 0.16 dB and the retake seam's dip -2.6 -> -1.8 dB; the whole pass was about 3 dB wider overall. Owner listening: the whole pass of the piano song lost the unnatural joins at 1:33 and 4:16; the band song also drifted, its windowed original turning muffled toward the end (per-window share above 6 kHz 4.9 % at 51 s, 0.5 % from 215 s). `whole` became the txt2aud default, and edits gained `ace_music_render_mode` (default whole): retake and extend forward draw the new frames in one pass with every kept frame locked as context (the windowed path keeps the release's 256-frame lock), rearrange and rerender take the whole song instead of 256 frames on each side, so repeated extensions do not each start from the last 10.24 s only.
  - `ace_music_edit_lyrics` (retake, rearrange, extend forward; `with_lyrics`): the song's whole lyrics, edited, replace its own in the LM chat (re-encoded inside the saved music prefix, as the intro tag does) and in the DiT lyric condition, and stay with the result; refused when the saved chat is not the one the song's caption and lyrics give. Lengthening the band song's 13 s outro (owner request) failed with every control: a 28-bar outro score, the plan grown by 30 s (extend forward), the outro tag rewritten, and a guitar-solo section added before it. The LM ended 13-18 s after the last sung line each time (retake 240.0-244.9 s, extend stopped as soon as its stop mask lifted at 248.2 s); the masked frames past its ending are silence. The ending after a final cadence is the LM's own; the score's remaining bars are not enforced.
  - The band song's darker end is in its tokens, not its windows: the share above 6 kHz falls at 214 s (second half of the final chorus) by the same ratio in the windowed original (about 2 % to 0.5 %) and in a whole pass of the same tokens (about 5 % to 1.5 %); the whole pass is brighter throughout.
  - Held vowel: only 8-16 % of the retake's music tokens in the 4 s after the cut equal the original's, so the change is the language model's (a short outro was the score's: the model stopped where the score ended, `lm_reason=stop`, not at its budget). The token pull toward the original (`ace_music_reference_strength` 6, same seed and score) kept 92 % of the original's tokens in those 4 s, but 76 % over the whole 17 s retake, pulling the new outro back toward the old one; `ace_music_reference_seconds` limits the pull to the first seconds of new frames (the reference ids beyond them are dropped, so `GuidedRunner` leaves those frames alone). Log-mel distance to the original over the first second: 3.13 dB unguided, 2.84 dB with the token pull, 2.31 dB with the token pull and the DiT guide (w 0.6, span 0.5, 4 s).
  - `ace_music_guide_*` (retake, rearrange, rerender, extend forward; `GuideSpec` in `edit.py`, `render.Guide`): while the flow time is above 1 - span, the velocity of each guided new row becomes `v + w / t * (x0 - g)`, so the clean-sample prediction `x_t - t v` moves w of the way to the guide latents `g` while the state `x_t` is kept (the image guide instead lerps the latents after each step toward its reference noised to the next time); the samplers are untouched. A rerender whose strength is at or below 1 - span never reaches the guided times and is refused; an edit with no guide latents at its first new frame is refused before the language model runs. Guide latents come from the edited song's own frames at the same times, or a passage from a start, of this song or another ACE Music gallery song (the route resolves its file into a private `_ace_music_guide_path`, not stored), for at most `ace_music_guide_seconds`. With the music tokens held equal (same seed and score), guiding the 4 s after the cut toward the original moved the first second's log-mel distance to it 3.13 -> 2.98 dB (w 0.4, span 0.3) and 2.70 dB (w 0.6, span 0.5); latent cosine 0.88 -> 0.89-0.91 -> 0.91-0.93.
