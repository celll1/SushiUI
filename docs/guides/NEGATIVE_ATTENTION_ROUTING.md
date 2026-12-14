# Negative attention routing

`negative_attention_routing` (default `false`) moves the Negative Prompt out of
CFG's unconditional branch and applies it inside the conditional pass. The
unconditional branch then uses the empty prompt. In every cross-attention
where image queries read the text context:

```
z = z_pos - clamp_norm(alpha * (z_neg - z_null), 0.9 * ||z_pos||)     alpha = 0.5 * negative_attention_scale
```

`z_pos`, `z_neg` and `z_null` are the outputs of the same queries against the
positive, negative and empty-prompt contexts. The norm and the clamp are per
image token over all heads, before the output projection.
`negative_attention_scale = 0` drops the Negative Prompt; the unconditional
branch stays on the empty prompt. The routing also applies with CFG off.

Core math: `backend/core/inference/negative_attention.py`.

## Why this form

It replaces the first version (commit `bd0d7925c`), which appended the
negative prompt to the positive one with negative NegPip weights. On Anima that
version produced abstract output for a short positive prompt (`1girl`) with a
long negative. Two mechanisms are involved:

- In one shared sequence, about 45 negative tokens against 2 positive tokens
  receive most of the softmax mass, so the output approaches `-V_neg`.
- Anima's LLMAdapter is bidirectional, so the short positive tokens are rewritten
  by the negative ones before cross-attention.

Encoding the negative separately removes both effects. Subtracting `z_neg`
alone also removes the component shared by every context's attention output.
Probes collapsed at alpha = 0.3. `z_null` cancels that shared component.

The cap is relative to `||z_pos||` because a short positive prompt has a small
output. The 2026-12-14 Anima probe measured the median ratio
`||alpha (z_neg - z_null)|| / ||z_pos||`:

| Prompt | At scale 1 | At scale 2 |
|---|---|---|
| `1girl` | 0.74-0.79 | 1.63-1.77 |
| Mid-length | 0.42-0.46 | 0.83-0.91 |
| Long | 0.25 | 0.51 |

Results by cap:

- **Cap 0.65:** clipped 58% of tokens at `1girl`, CFG 2, scale 1, and the image
  stayed in the CFG-2 manga-panel mode.
- **Cap 0.80:** recovered that case.
- **No cap:** `1girl` collapsed at alpha 1.0.

The cap is 0.9 so that `1girl` at the default scale is not clipped, while
scale 2 is still bounded.

## Support

| Architecture | Hook |
|---|---|
| Anima | Patched `Block.cross_attn.forward` that NAG and NegPip also use (`nag_anima._patched_cross_attn_forward`). The routing step runs after NegPip's V scaling and before NAG. |
| SD1.5 / SDXL | `attn2` NegPip and NAG processors. Routing installs the NegPip processors even when there are no signed weights. |
| Qwen-Image 2.1 | `QwenImage21AttnProcessor` target-image rows, in both the cached decode and the segmented prefill path (see below). |
| MOSS-Image | Packed joint sequence with a routed attention context (`core/models/moss_image/negative_attention.py`; see below). |
| Iris-3B | Packed text stream with routed trunk attention (`core/models/iris_3b/negative_attention.py`; see below). |
| Krea 2 | Packed text stream with routed main-block attention (`core/models/krea2/negative_attention.py`; see below). |
| Ideogram 4 | Packed text stream in the conditional transformer with attention processors swapped for one forward (`core/models/ideogram4/negative_attention.py`; see below). |
| FLUX.2 | Packed text stream with routed dual- and single-stream attention processors (`core/inference/negative_attention_flux2.py`; see below). |
| Lens | Packed `[positive ; negative]` text stream with routed joint attention; the empty prompt has no tokens (`core/models/lens/negative_attention.py`; see below). |
| Z-Image | Packed unified rows with routed main-layer attention and per-caption frame re-rotation (`core/models/zimage_negative_attention.py`; see below). |
| MiniT2I | Packed text stream with routed double-stream blocks; the empty prompt is the learned mask-token text (`core/models/minit2i/negative_attention.py`; see below). |
| SenseNova U1.5 | Cached negative and empty prefixes read by the generation-branch image queries (`core/models/sensenova/negative_attention.py`; see below). |
| Ming-Image 0.1 | Packed unified rows with routed main-layer attention and per-caption frame re-rotation (`core/models/ming_image_01/negative_attention.py`; see below). |

Every other architecture declares the feature unsupported in
`api/arch_capabilities.py`:

- the parameters are pruned, and
- the request gets an `unsupported_param` warning.

## Joint attention: log-sum-exp split (Qwen-Image 2.1)

Qwen-Image 2.1 target queries attend one softmax over `[prefix ; target]`. The
prefix is text plus condition images. Prefix tokens never attend to the target
and modulate from t=0, so their K/V do not change across steps. The target keys
are the same for the positive, negative and empty contexts.

Running three full attentions would compute target×target three times. Instead,
per layer:

- target×target is attended once with its log-sum-exp (`core/attention/lse.py`;
  flash-attn package, the aten memory-efficient kernel, or fp32 math on CPU).
- Each prefix is attended separately.
- The parts are merged exactly:
  `z_c = o_target + sigmoid(l_c - l_target) * (o_c - o_target)`.
- The merge and the subtraction run in one Triton pass
  (`core/inference/negative_attention_triton.py`). The PyTorch fallback is the
  reference used by the tests.

The negative and empty prefixes are extracted with `kv_cache_mode="prefix"`.
This runs the prefix layers only and leaves `QwenImage21KVCache.key_valid` set.

The target's frame-axis rotary position is the length of the text before it, so
it differs between the positive layout and each context's layout. Extraction
therefore shifts the context prefix on the frame axis by
`prefix_target_frame - (its own target frame)`. The target–prefix distances then
equal the context's own forward. Height and width are not shifted, since text
tokens carry the same position on all three axes.

Extraction runs after the LoRA step hook and on the same schedule as the positive
prefix: once at step 0 with the KV cache on, every step without it. Style-transfer
reference keys sit after the target keys and are treated as image keys. With
`cfg_scale > 1`, the CFG empty-prompt encoding is reused as the null context.

Refused with routing on Qwen-Image 2.1: partitioned generation and residual U-Net
topologies.

## Joint attention with evolving text (MOSS-Image)

MOSS text tokens are modulated by the timestep and updated in every joint
block, so the negative and empty texts cannot be cached. Each positive forward
packs `[image ; positive text ; negative text ; empty text]` into one sequence:

- Token-wise work (norms, modulation, projections, FFN) covers the extra text
  once. The image is never duplicated.
- The routed attention context replaces the joint softmax:
  - image queries: `joint_routed_output` over the image keys and the three
    texts;
  - each text's queries: `[image ; own text]`.
- MOSS rotary places the image at `f = text length`. A text of length L
  therefore takes `f` in `[positive length − L, positive length)`, which equals
  its own forward relative to the image. Each text is still refined by the text
  embedder at its own positions.
- The request rides the same `nag_kwargs` path as NAG, so SLG, region-CFG
  positive passes and the trajectory caches see it. The CFG unconditional and
  null passes never do.

Refused with routing on MOSS-Image: NAG, style transfer, attention-method
regional prompts, the outpaint known-image reference, spatial operators and
residual U-Net topologies.

Per-layer attention time, RTX 6000 Ada, bf16, 32 heads × 128, positive /
negative / empty prefixes of 256 / 128 / 64 tokens, random tensors:

| Target tokens | Single attention | Three full attentions | Split + fused merge |
|---|---|---|---|
| 4096 | 1.26 ms | 5.06 ms (4.03×) | 1.57 ms (1.25×) |
| 8192 | 6.58 ms | 20.36 ms (3.09×) | 7.70 ms (1.17×) |

The split matches three full attentions within bf16 rounding (max abs
difference 5e-4 to 1e-3). In the unfused PyTorch merge, the elementwise fp32
work took 3.3 ms at 4096 tokens, which is why the merge runs as a kernel.

## Joint attention with evolving text (Iris-3B)

Iris trunk attention is text-first, `[text ; image]`: dual-stream MM-DiT blocks
followed by single-stream blocks. The text is padded to `text_len`, and the
trunk never masks it.

- A routed positive forward appends the negative and empty texts to the text
  stream: `[positive ; negative ; empty ; image]`. Each text goes through the
  text adapter and the learned position table on its own. The text RoPE
  restarts for each text, so every text keeps its own forward's positions. The
  image RoPE does not depend on the text length.
- Trunk attention (`JointAttention` and `SingleStreamBlock` in `model.blocks`)
  takes the routed path in `attention.install_attention`:
  - image queries: `joint_routed_output`, with grouped K/V heads expanded.
    This dense path bypasses the selected `attention_type` and
    `sparse_attention`;
  - each text's queries: `[own text ; image]`.
- A routed row carries three times the text tokens, so a CFG pair runs as two
  forwards: the empty-prompt row plain, the positive row routed. FBCache and
  Spectrum keep separate banks for the two. A Standard ControlNet branch then
  also runs once per half.
- ControlNet composes. LLLite skips the packed text prefix by its length, and
  the Standard branch runs on the positive text only.

Refused with routing on Iris-3B: NAG, style transfer and residual U-Net
topologies. Training forwards never route.

## Single-stream attention (Krea 2)

Krea 2 runs `[text ; image]` through every main block with shared weights and
per-sample modulation. Every text token sits at the rotary origin, so a text's
rotary phase does not depend on its length or position.

- A routed positive forward runs each text through the text fusion blocks and
  `txt_in` on its own, then packs `[positive ; negative ; empty ; image]`.
- Pad tokens are dropped before packing. They are never keys and never reach the
  output, so the routed forward needs no attention mask.
- Main-block attention: image queries go through `joint_routed_output`; each
  text's queries attend `[own text ; image]`. Style-transfer reference keys,
  appended after the image keys, are treated as image keys.
- Cond and uncond already run as separate forwards. The positive forwards are
  routed, including style guidance's unstyled conditional pass. The CFG
  unconditional pass and the style reference capture are not.
- The image-query path bypasses the selected `attention_type`.

Refused with routing on Krea 2: residual U-Net topologies and block spatial
operators. The loaded topology is checked before text encoding, and again after
LoRA loading. Style transfer composes. Training forwards never route.

## Asymmetric CFG (Ideogram 4)

Ideogram 4's CFG unconditional branch is a separate text-free transformer.
Without routing, the Negative Prompt is used only as the NAG fallback; routing
applies it inside the conditional transformer.

- The conditional transformer is single-stream over `[left padding ; text ;
  image]` and updates text tokens in every block. A block-diagonal segment mask
  isolates the padding from the real tokens.
- A routed conditional forward packs the real tokens of each text, `[positive ;
  negative ; empty ; image]`, with each text's own features, position ids
  (0..n−1) and NegPip V weights. Image positions start at
  `IMAGE_POSITION_OFFSET` whatever the text length.
- The conditional transformer's attention processors are swapped for that
  forward only: image queries take the log-sum-exp split, and each text's
  queries attend `[own text ; image]`. The vendored files are unchanged.
- The unconditional transformer is never routed. FBCache and Spectrum are
  invalidated when a prompt-schedule segment changes.
- The image-query path bypasses the selected `attention_type`.

Refused with routing on Ideogram 4: NAG, style transfer and residual U-Net
topologies. Training forwards never route, and training preview samples still
refuse negative prompts.

## Dual- and single-stream processors (FLUX.2)

FLUX.2 embeds text token-wise, modulates it per batch and never masks it. Its
text RoPE ids `(0, 0, 0, l)` restart for each text, and the image ids do not
depend on the text.

- A routed positive forward passes the diffusers transformer
  `encoder_hidden_states = [positive ; negative ; empty]` and the three texts'
  own `txt_ids`, so every text keeps its own forward's positions. The diffusers
  model is unchanged.
- The dual- and single-stream attention processors (diffusers default or
  conduit) are wrapped for the generation. They call the original processor
  unless a forward is armed. In an armed forward, image queries, including
  Image-Edit reference tokens, take the log-sum-exp split, and each text's
  queries attend `[own text ; image]`.
- Signed NegPip weights scale each text's V.
- A CFG pair runs as two forwards: the empty-prompt row plain, the positive row
  routed. FBCache keeps a bank per branch.
- The image-query path bypasses the selected `attention_type`.

Refused with routing on FLUX.2: NAG, style transfer and residual U-Net
topologies. The inference-only guard checks grad mode, since the single-file
loader leaves the transformer in train mode.

## Empty prompt without tokens (Lens)

Lens's joint attention is `[image ; text]` and updates text in every block. Its
text RoPE starts at an offset set by the image shape alone. Its CFG empty
prompt is a fully masked text, so the image queries of the empty-prompt forward
attend the image keys alone.

- A routed positive forward appends the negative text, `[image ; positive ;
  negative]`. The negative goes through `_embed_text`, the text modulation and
  MLP of each block, and text RoPE restarted from the offset, so it keeps its own
  forward's positions. The positive keeps its padding mask.
- The empty prompt carries no tokens: its attention output is the image-key
  part alone, which `joint_routed_output` takes as a context without keys.
- Each text's queries attend `[image ; own text]` with the plain forward's
  additive mask, through the selected backend.
- Lens always runs two CFG rows, even at `cfg_scale` 1. With routing, the
  empty-prompt row runs plain and the positive row routed, as two forwards,
  each with its own FBCache.
- Signed NegPip weights scale V: the positive row's, then the negative's own.

Refused with routing on Lens: NAG, style transfer and residual U-Net
topologies.

## Caption-dependent image frame (Z-Image)

Z-Image refines the image (noise refiner) and the caption (context refiner) on
their own, then runs unified `[image ; caption]` rows through the main layers.
Caption tokens, including their padding to a multiple of 32, take frames 1..L.
Real image tokens take frame L+1 and image padding tokens frame 0, so the image
frame depends on the caption length.

- A routed row packs `[image ; positive ; negative ; empty]`. Each caption is
  padded and refined on its own. In the packed row the image sits at frame P+1,
  where P is the positive length.
- For each pair between caption j and the real image tokens, the key read
  across is re-rotated on the frame axis by ±(P − L_j) from its pre-RoPE value,
  so every caption–image distance equals that caption's own forward. Pairs with
  image padding tokens keep frame 0, so the image queries take the log-sum-exp
  split twice (real and padding image keys).
- The image queries are shared, so image-to-image distances follow the
  positive row for all three contexts. With image padding, the real-to-padding
  distances of the negative and empty contexts differ from their own forwards.
- Each text's queries attend `[own text ; real image ; image padding]` through
  the selected backend.
- A CFG pair runs as two forwards: the empty-prompt row plain, the positive row
  routed. FBCache keeps a second bank for the routed row.
- The image-query path bypasses the selected `attention_type`.

Refused with routing on Z-Image: NAG, style transfer, SLA attention and
residual U-Net topologies. A topology introduced by a LoRA is refused after the
LoRA is loaded.

## Mask-token empty prompt (MiniT2I)

MiniT2I's double-stream blocks attend `[text ; image]` without a mask and have
no modulation. Its CFG empty prompt is an all-zero text mask with every row
replaced by the learned mask token, the same null as training's unconditional
dropout.

- A routed positive forward packs `[positive ; negative ; empty ; image]`. Each
  text goes through `_embed_text` and the text preamble on its own, and the
  text RoPE restarts per text; image positions depend on the grid alone.
- The empty context is built from the positive's shape with an all-zero mask,
  so it is the same representation as the CFG unconditional row.
- Image queries take the log-sum-exp split; each text's queries attend `[own
  text ; image]`. A head dimension that is not a multiple of 8 is zero-padded,
  and the image queries are scaled by `sqrt(padded / original)` to keep the
  original softmax scale.
- A CFG pair runs as two forwards with an FBCache bank per branch. Signed
  NegPip weights scale V per text in place of the NegPip wrapper.
- The image-query path bypasses the selected `attention_type`.

Refused with routing on MiniT2I: NAG, style transfer, residual U-Net topologies
and patched joint blocks.

## Cached prefix with a prefix-dependent image frame (SenseNova U1.5)

SenseNova's generation-branch image queries attend one softmax over `[text
prefix ; image]`. The prefix K/V come from an understanding-branch pass that
never sees the image and are cached per generation. The RoPE splits head_dim
into a frame axis (first half) and height/width quarters. Text tokens take
frames 0..L−1 at height and width 0; the image takes the frame after its
prefix, so its frame depends on the prefix length.

- The negative and empty contexts are built the way CFG would build the
  negative today. Text-only, or with an unconditional branch: the
  unconditional template (empty system message, no reference images). With
  reference images and no unconditional branch: the image-conditioning
  template (reference images plus the text). An existing unconditional or
  image-conditioning prefix is reused as the empty context.
- Each context's cached post-RoPE keys are rotated on the frame axis by
  `P − L_c`, so each context keeps its own distance to the image.
- Image queries take the log-sum-exp split. Style-transfer reference keys
  follow the image keys and count as image keys. Only the conditional pass is
  routed; style capture, image-CFG and unconditional passes stay plain. With
  routing on, the negative prompt applies at any `cfg_scale`, including the
  single-branch 8-step operating point.
- The routed contexts hold their own K/V on the GPU for the generation: about
  4 KiB per token per layer (bf16, 8 KV heads × 128). With reference images,
  each 1-megapixel reference adds about 1024 tokens to both contexts, about
  336 MiB across 42 layers.
- The image-query path bypasses the selected `attention_type`.

Refused with routing on SenseNova U1.5: residual U-Net topologies (from the
checkpoint or a LoRA) and a scaled RoPE.

## Zero-conditioning CFG (Ming-Image 0.1)

Ming's CFG unconditional branch is zero conditioning in both caption streams,
so without routing it takes no negative prompt; the UI enables the Negative
Prompt field for Ming only while routing is on. Like Z-Image, Ming refines the
image and the caption (`[queries ; direct]`, padded to 32) on their own, then
runs unified `[image ; caption]` rows. Caption tokens take frames 1..L, real
image tokens frame L+1+f and image padding frame 0.

- The negative and the empty prompt `""` are encoded with the positive
  prompt's chat template and reference images, so the subtraction does not
  remove what the three contexts share. CFG keeps zero conditioning.
- A routed row packs `[image ; positive ; negative ; empty]`, each caption
  padded, embedded and context-refined on its own.
- Wherever a context of padded length L meets real image tokens, the key read
  across is re-rotated on the frame axis by ±(P − L) from its pre-RoPE value.
  Learned-padding (Layer) image padding reads each context at its own distance;
  zero-masked (Design) padding keys stay masked.
- Image queries take the log-sum-exp split and honor the full-KV query chunk;
  each caption's queries attend `[own caption ; image]` through the selected
  backend.
- The batched `[positive ; zero]` CFG forward runs as two forwards: zero plain,
  positive routed.
- Routing adds one MLLM conditioning pass per prompt for the empty context.
- The image-query path bypasses the selected `attention_type`.

Refused with routing on Ming-Image 0.1: style transfer, partitioned generation
and residual U-Net topologies (including one introduced by a LoRA).

## Encoding

**Anima** (`pipeline_backends/anima.py`):

- Each prompt-schedule segment encodes the negative text on its own.
- That encoding forces the empty-prompt branch even with CFG off.
- The empty-prompt embeds are both the CFG unconditional context and the
  routing's null context.

**SD1.5 / SDXL** (`pipeline.py::_sd_encode_schedule`):

- The routed negative and `""` are encoded on their own, with their own chunking
  and no zero-padding to the CFG pair.
- They are carried in `SDConditioning.routed` / `.null`.
- The vision-encoder suffix is not appended to either.

**Qwen-Image 2.1** (`vendor/pipeline.py`):

- The negative text and `""` are encoded with the same condition images as the
  positive prompt.
- With `cfg_scale > 1`, true CFG runs with the empty prompt.

**Iris-3B** (`core/models/iris_3b/conditioning.py`):

- The negative text and `""` are encoded with the positive prompt's template.
- With CFG on, the CFG empty-prompt encoding is also the null context.
- Text-adapter LoRA refreshes re-encode both.

**Krea 2** (`pipeline_backends/krea2.py::_krea2_encode`):

- The negative text and `""` are encoded with the positive prompt's template.
- With CFG on, the CFG empty-prompt encoding is also the null context. CFG off,
  including distilled models, encodes `""` on its own.

**Ideogram 4** (`pipeline_backends/ideogram4.py::_ideogram4_routed_contexts`):

- The negative text and `""` are encoded with the positive prompt's template.
  There is no CFG text encoding to reuse, so `""` is always encoded on its own.
- Both are encoded at a 1×1 image grid, since the text features do not depend
  on the grid, and are cached under their own key.
- Prompt schedules encode each segment's negative; a segment with a blank
  negative runs plain.

**Z-Image** (`pipeline_backends/zimage.py`):

- Each prompt-schedule segment encodes its negative with the positive prompt's
  template, and the prompt cache key includes it.
- With CFG on, the CFG empty-prompt encoding is also the null context. CFG off
  encodes `""` on its own.
- List prompts are refused with routing.

**MiniT2I** (`pipeline_backends/minit2i.py::_minit2i_encode_schedule`):

- Each prompt-schedule segment encodes its negative with the positive prompt's
  template; a segment with a blank negative uses the empty context, which
  subtracts nothing.
- The empty context needs no encoding: it is the mask-token null.

**FLUX.2** (`pipeline_backends/flux2.py::_flux2_encode_schedule`):

- Each prompt-schedule segment encodes its negative and `""` with the positive
  prompt's template; a segment with a blank negative runs plain.
- With CFG on, the CFG empty-prompt encoding is also the null context. CFG off,
  including distilled models, encodes `""` on its own.

**SD and Anima:**

- Signed NegPip weights inside the negative prompt scale `V` of the negative
  context.
- A NAG negative still falls back to the Negative Prompt text.

## Execution

**Anima:**

- `AnimaNegativeAttentionWrapper` is the outermost conditional-pass driver
  (NAG → NegPip → routing).
- It runs the LLMAdapter on the negative and empty contexts once per segment.
  Each block projects their K/V on its first call of the segment and reuses
  them for later steps and partition tiles.
- Partitioned generation arms the NegPip and routing wrappers around the
  executor (`partition_generation._ArmedPartitionDriver`). NAG stays refused.
- Batched CFG (`anima_cfg_batch`) falls back because a branch-specific wrapper
  is present.

**SD:**

- A batched call `[uncond, cond]` routes the second half.
- A batch-1 call routes only when its context is the positive context: CFG off,
  and style transfer's split passes.
- The NAG processor routes the conditional row before NAG guidance.
- Routing does not force CFG on.
- Regional prompting is disabled while routing is active, as with NAG and NegPip,
  because those processors replace `attn2`.

Tests: `backend/tests/negative_attention_routing_test.py`.

## API verification (2026-12-14)

Run through `POST /generate/txt2img` on an RTX 6000 Ada, 28 steps. Each row
compares the standard CFG negative against routing at scale 1 and 2. On SDXL,
the `euler` sampler and a fixed `ancestral_seed` keep the noise matched.

**Anima** (run185 step 579464, 832×1248, `adaptive_dual`, shift 3):

| Case | Standard CFG negative | Routing |
|---|---|---|
| `1girl`, CFG 2 / 5 | Monochrome manga panels | One colored figure; less facial detail at scale 2 |
| Hat, black-dress exclusion | Hat and dark dress present | Removed |
| Time per image | 11.7–12.1 s | 12.0–12.5 s |
| 1344×2048 stagewise partition | 28.9 s | 30.0 s, no seam |

**SDXL** (Illustrious-XL v2.0, 832×1216):

| Case | Standard CFG negative | Routing |
|---|---|---|
| Hat, black-dress exclusion | Hat and dark dress present | Removed |
| `1girl` with only quality tags as the negative | Higher saturation and line contrast | Close to an empty-negative CFG image |
| Time per image | 7.2–7.7 s | 7.7–7.9 s |

On SDXL, scale 0 is pixel-identical to an empty-negative CFG image.

**Qwen-Image 2.1** (original weights, 1024×1024, 28 steps, KV cache on; negative
"black dress, dark clothes"):

| Configuration | Dress | Time per image |
|---|---|---|
| CFG 1, no negative | Black | 27.9 s |
| CFG 1, routing at scale 1 | Blue | 27.3 s |
| CFG 1, routing at scale 2 | Pink | 27.3 s |
| CFG 4, true-CFG negative | Light blue | 49.7 s |
| CFG 4 with routing | Light blue | 49.4 s |

A prompt that names a "wide red hat" keeps the hat under both true CFG and
routing.

**MOSS-Image** (SFT int8 ConvRot, 1024×1024, 28 steps, CFG 3). Exclusions tested:
"hat, headwear" on a witch, and "black dress, dark clothes" on a maid.

| Configuration | Hat / black dress | Time per image |
|---|---|---|
| True-CFG negative | Both kept | 24.8–25.5 s |
| Routing at scale 1 | Both kept | 26.2–26.5 s |
| Routing at scale 2 | Hat removed; dress white and light blue | 26.2–26.7 s |
| Routing at scale 4 | Removed; the maid drifts to a mascot style and watermark text appears | 26.4–26.5 s |
| Routing at scale 8 | The witch is gone | 26.8 s |

At CFG 1, MOSS output degrades with or without a negative prompt.

**Iris-3B** (original weights, 1024×1024, 40 steps, `dpmpp_2m`, CFG 3). Cases: a
witch with "hat, headwear" as the negative, and a maid with "black dress, dark
clothes".

| Configuration | Witch | Maid | Time per image |
|---|---|---|---|
| Empty negative | Hat | White dress, black hair | 29.5–29.6 s |
| True-CFG negative | Hat | Brown hair, warmer palette | 29.9–31.9 s |
| Routing at scale 1 | Hat | Brown hair, warmer palette | 32.4–32.9 s |
| Routing at scale 2 | Smaller hat | Pink hair and dress | 29.3–30.4 s |
| Routing at scale 4 | Hat removed | – | 29.1 s |
| Routing at scale 8 | Two figures; the composition drifts | – | 29.6 s |
| CFG 1, routing at scale 2 | Hat | Pink dress; cluttered composition | 19.4–19.5 s |

The maid shows no black dress with an empty negative, so that case shows only
the direction: routing moves the image the way the true-CFG negative does.
Scale 0 reproduces the empty-negative image.

**Ming-Image 0.1** (Design, int8 ConvRot, 1024×1024, 12 steps, CFG 1; measured after
the tokenizer fix 83877fdec). Ming takes no negative prompt without routing.

| Configuration | Witch | Maid | Time per image |
|---|---|---|---|
| No negative | Hat | Black dress, black stockings | 21.2–22.8 s |
| Routing at scale 1 | Hat | Black dress | 24.5–24.9 s |
| Routing at scale 2 | Hat removed | Black dress, white socks | 23.8–24.3 s |
| Routing at scale 4 | Hat removed | Blue and white dress; the image turns into comic panels with text | 24.1–24.7 s |

The time includes the two extra MLLM conditioning passes.
