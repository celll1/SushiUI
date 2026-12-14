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

Every other architecture declares the feature unsupported in
`api/arch_capabilities.py`:

- the parameters are pruned, and
- the request gets an `unsupported_param` warning.

The joint-attention DiTs (FLUX.2, Z-Image, Lens, Ideogram4, MiniT2I, Krea2,
MOSS, Iris) update text tokens inside every block. There, the negative and empty
contexts would have to run as extra text batch groups through every block, as
NAG does. That is not implemented.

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

**Both architectures:**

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
