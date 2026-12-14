"""High-level inference operations for Anima:
  - text encoding (Qwen3 + T5 tokenization for LLM Adapter)
  - txt2img / img2img / inpaint sampling loops (Rectified Flow Euler)
  - VAE encode / decode helpers

These are intentionally kept self-contained so pipeline.py can call them
without having to learn Anima internals.
"""

from .vae_alignment import noise_kwargs
from typing import Optional, Tuple, Dict, Any, Callable, List

import math
from .generation_optimization import optimized_sampler, cfg_pair, predict_pair
from core.inference.reference_style import owned_style_banks
from .sampling_precision import sampling_autocast
from .reference_guide import apply_guides
from .control_lllite import controlled_sampler
from core.inference.control_scope import control_step
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from .anima_scheduler import AnimaFlowMatchScheduler
from api.param_defaults import GENERATION_DEFAULTS
from core.inference.cancellation import raise_if_cancelled
from core.inference.callback_utils import callback_requests
from core.inference.generation_timing import time_phase
from core.inference.prompt_embedding_cache import move_conditioning
from core.inference.schedule_utils import snapshot_schedule_scalars
from core.inference.spectrum_forecaster import build_output_forecaster


def _to_device(model, device):
    if model is None:
        return None
    return model.to(device) if model.device != torch.device(device) else model


def _unwrap_transformer(driver):
    """Return the raw Anima transformer (whose forward_mini_train_dit runs) from a
    possibly-nested NAG/NegPip wrapper. The wrappers hold ``.transformer`` and delegate
    forward to it, so ``_fbcache`` / ``_fbcache_step`` must be set on this real object."""
    real = driver
    while hasattr(real, "transformer") and not hasattr(real, "blocks"):
        real = real.transformer
    return real


def _anima_patch_tokens(transformer, latent_h: int, latent_w: int) -> int:
    native = _unwrap_transformer(transformer)
    patch = max(1, int(getattr(native, "patch_spatial", 2) or 2))
    return max(1, latent_h // patch) * max(1, latent_w // patch)


def _record_anima_schedule(spectrum_params, scheduler: AnimaFlowMatchScheduler) -> None:
    if spectrum_params is None:
        return
    spectrum_params["anima_effective_shift"] = round(float(scheduler.effective_shift), 4)
    spectrum_params["anima_effective_schedule_type"] = scheduler.effective_schedule_type


def img2img_start_step(steps, strength):
    return int(steps * (1.0 - strength))


def _apply_prompt_conditioning(conditioning, nag_wrapper, cond_wrapper, uncond_wrapper,
                               negative_attention_wrapper=None):
    cond, uncond, nag, (positive, negative, nag_weights), routed = conditioning
    if nag_wrapper is not None:
        nag_wrapper.neg_embeds = nag
        nag_wrapper.neg_weights = nag_weights
    if cond_wrapper is not None:
        cond_wrapper.token_weights = positive
    if uncond_wrapper is not None:
        uncond_wrapper.token_weights = negative
    if negative_attention_wrapper is not None:
        negative_attention_wrapper.set_conditioning(routed, uncond)
    return cond, uncond


def _build_anima_fbcache(spectrum_params, spectrum, do_cfg):
    """Build FBCache instance(s) for the Anima denoise loop, or (None, None).

    Anima runs CFG as TWO SEPARATE transformer passes per step (v_cond, v_uncond),
    each with its own denoising trajectory, so a hit on one must not reuse the other's
    residual -> two independent FirstBlockCache instances (uncond is None when do_cfg is off).

    FBCache is mutually exclusive with:
      (a) Spectrum -- both target the same trajectory redundancy; combining compounds error.
      (b) Block Swap -- a cache hit skips blocks[1:], desyncing the block-swap rotation
          (the offloader expects every block to run each step).
    It runs only when BOTH are off. Returns (fbcache_cond, fbcache_uncond)."""
    from core.inference.fbcache import build_fbcache, fbcache_active
    if spectrum_params is None or not fbcache_active(spectrum_params):
        return None, None
    block_swap_on = bool(spectrum_params.get("enable_block_swap", False)) and \
        int(spectrum_params.get("blocks_to_swap", 0)) > 0
    if spectrum is not None:
        print("[FBCache] Anima disabled: Spectrum is enabled (same redundancy target)")
        return None, None
    if block_swap_on:
        print("[FBCache] Anima disabled: Block Swap is enabled (block skip desyncs rotation)")
        return None, None
    fbcache_cond = build_fbcache(spectrum_params, label="Anima (cond)")
    fbcache_uncond = build_fbcache(spectrum_params, label="Anima (uncond)") if do_cfg else None
    return fbcache_cond, fbcache_uncond


def _cleanup_anima_fbcache(real_transformer, fbcache_cond, fbcache_uncond):
    """Detach FBCache state from the transformer so it never leaks into a later forward
    (VAE-adjacent or a subsequent generation reusing this transformer instance)."""
    if fbcache_cond is not None:
        print(f"[FBCache] Anima cond summary: {fbcache_cond.n_hits} hit(s), {fbcache_cond.n_miss} miss(es)")
    if fbcache_uncond is not None:
        print(f"[FBCache] Anima uncond summary: {fbcache_uncond.n_hits} hit(s), {fbcache_uncond.n_miss} miss(es)")
    if hasattr(real_transformer, "_fbcache"):
        real_transformer._fbcache = None
    if hasattr(real_transformer, "_fbcache_step"):
        real_transformer._fbcache_step = None


# --------- Tokenization & encoding ---------

def _tokenize_single(tokenizer, prompt: str,
                     max_length: Optional[int],
                     min_length: int) -> Dict[str, torch.Tensor]:
    if max_length is not None:
        return tokenizer(
            [prompt], return_tensors="pt", truncation=True,
            padding="max_length", max_length=max_length,
        )
    enc = tokenizer([prompt], return_tensors="pt", truncation=False, padding=False)
    input_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    cur_len = input_ids.shape[1]
    if cur_len < min_length:
        pad_len = min_length - cur_len
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        pad_ids = torch.full((input_ids.shape[0], pad_len), pad_id, dtype=input_ids.dtype)
        pad_mask = torch.zeros((attn_mask.shape[0], pad_len), dtype=attn_mask.dtype)
        if getattr(tokenizer, "padding_side", "right") == "left":
            input_ids = torch.cat([pad_ids, input_ids], dim=1)
            attn_mask = torch.cat([pad_mask, attn_mask], dim=1)
        else:
            input_ids = torch.cat([input_ids, pad_ids], dim=1)
            attn_mask = torch.cat([attn_mask, pad_mask], dim=1)
    return {"input_ids": input_ids, "attention_mask": attn_mask}


def tokenize_for_anima(qwen3_tokenizer, t5_tokenizer, prompt: str,
                       qwen3_max_length: Optional[int] = 512,
                       t5_max_length: Optional[int] = 512,
                       *,
                       qwen3_min_length: int = 512,
                       t5_min_length: int = 512) -> Dict[str, torch.Tensor]:
    """Produce Qwen3 + T5 token tensors for a single prompt.

    Pass ``*_max_length=None`` to keep prompts longer than 512 tokens without
    truncation while still padding shorter prompts up to ``*_min_length``
    (matching ComfyUI's Anima encoder).
    """
    qwen3_enc = _tokenize_single(qwen3_tokenizer, prompt, qwen3_max_length, qwen3_min_length)
    t5_enc = _tokenize_single(t5_tokenizer, prompt, t5_max_length, t5_min_length)
    return {
        "qwen3_input_ids": qwen3_enc["input_ids"],
        "qwen3_attn_mask": qwen3_enc["attention_mask"],
        "t5_input_ids": t5_enc["input_ids"],
        "t5_attn_mask": t5_enc["attention_mask"],
    }


def _apply_emphasis_weights(
    prompt_embeds_row: torch.Tensor,
    qwen3_input_ids_row: torch.Tensor,
    clean_prompt: str,
    token_weights: List[float],
    qwen3_tokenizer,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Apply per-token emphasis weights to one row of `prompt_embeds`.

    Detects the leading offset (BOS / system tokens) by matching the first
    content-token id, multiplies the corresponding hidden-state slice by
    the weight vector, and returns the modified row. Helper shared by
    `encode_prompt` (single-prompt) and `encode_prompts_batched` (batched)
    so the offset-detection logic only lives in one place.

    Shapes:
        prompt_embeds_row:    [L, hidden]
        qwen3_input_ids_row:  [L]
    """
    seq_len = prompt_embeds_row.shape[0]
    full_w = torch.ones(seq_len, device=prompt_embeds_row.device, dtype=dtype)

    content_ids = qwen3_tokenizer.encode(clean_prompt, add_special_tokens=False)
    offset = 0
    if content_ids:
        first_content = content_ids[0]
        for pos, tok in enumerate(qwen3_input_ids_row.tolist()):
            if tok == first_content:
                offset = pos
                break

    n = min(len(token_weights), seq_len - offset)
    if n > 0:
        w_t = torch.tensor(token_weights[:n], device=prompt_embeds_row.device, dtype=dtype)
        full_w[offset:offset + n] = w_t

    return prompt_embeds_row * full_w.unsqueeze(-1)


def _build_emphasis(prompt: str, qwen3_tokenizer, max_length: Optional[int]):
    """Strip A1111-style emphasis syntax from `prompt` and return
    (clean_prompt, per_qwen3_token_weights).

    The token-weight list aligns with the tokens produced by Qwen3 when fed
    the *clean* prompt with `add_special_tokens=False`. The caller embeds
    these into the full padded input by skipping any leading special tokens
    and stopping at the attention-mask boundary.

    Returns (clean_prompt, weights) — weights is a flat python list.
    If no emphasis syntax is present, returns the original prompt and an
    empty list (caller should skip weighting).
    """
    from core.prompts.prompt_parser import parse_prompt_attention

    if not prompt or ("(" not in prompt and "[" not in prompt and "\\" not in prompt):
        return prompt or "", []

    parsed = parse_prompt_attention(prompt)
    # Skip BREAK markers (Anima doesn't support hard chunk breaks meaningfully).
    parsed = [(t, w) for (t, w) in parsed if t != "BREAK"]
    has_emphasis = any(abs(w - 1.0) > 1e-4 for (_t, w) in parsed)
    if not has_emphasis:
        # Reconstruct clean text (parser may have stripped escapes)
        return "".join(t for (t, _w) in parsed), []

    clean_parts = []
    weights = []
    for text, weight in parsed:
        if not text:
            continue
        try:
            ids = qwen3_tokenizer.encode(text, add_special_tokens=False)
        except Exception:
            ids = []
        clean_parts.append(text)
        weights.extend([float(weight)] * len(ids))

    clean_text = "".join(clean_parts)
    # Truncate weight list to the same cap as the encoder input
    if max_length is not None and len(weights) > max_length:
        weights = weights[:max_length]
    return clean_text, weights


@torch.no_grad()
@time_phase("text_encode")
def encode_prompt(text_encoder, qwen3_tokenizer, t5_tokenizer, prompt: str,
                  device: str = "cuda",
                  dtype: torch.dtype = torch.bfloat16,
                  qwen3_max_length: Optional[int] = 512,
                  t5_max_length: Optional[int] = 512,
                  skip_emphasis: bool = False) -> Dict[str, torch.Tensor]:
    """Run the Qwen3 text encoder and prepare the inputs the Anima DiT expects.

    Supports A1111-style emphasis syntax (`(word:1.5)`, `((word))`, `[word]`):
    per-token weights are applied multiplicatively to the Qwen3 hidden states.

    ``skip_emphasis`` (NegPip): when True the emphasis SYNTAX is still stripped
    (so the encoder sees the clean text) but the per-token weights are NOT applied
    to the Qwen3 hidden states. This yields CLEAN embeddings and lets the signed
    V scaling in cross-attention carry ALL the emphasis (including negative
    weights). The DiT still receives the T5 tokens of the clean prompt, which is
    exactly the sequence the NegPip weight vector is aligned to.

    Returns a dict with:
      - prompt_embeds:  Qwen3 hidden states [1, L_qwen, 1024], zero-masked
      - source_mask:    Qwen3 attention mask [1, L_qwen]
      - t5_input_ids:   T5 token ids [1, L_t5]
      - t5_attn_mask:   T5 attention mask [1, L_t5]
    """
    clean_prompt, token_weights = _build_emphasis(prompt or "", qwen3_tokenizer, qwen3_max_length)
    if skip_emphasis:
        token_weights = []

    toks = tokenize_for_anima(qwen3_tokenizer, t5_tokenizer, clean_prompt,
                              qwen3_max_length, t5_max_length)
    qwen3_input_ids = toks["qwen3_input_ids"].to(device)
    qwen3_attn_mask = toks["qwen3_attn_mask"].to(device)
    t5_input_ids = toks["t5_input_ids"].to(device)
    t5_attn_mask = toks["t5_attn_mask"].to(device)

    outputs = text_encoder(input_ids=qwen3_input_ids, attention_mask=qwen3_attn_mask)
    prompt_embeds = outputs.last_hidden_state
    prompt_embeds = prompt_embeds.to(dtype)
    prompt_embeds[~qwen3_attn_mask.bool()] = 0

    # Apply emphasis weights, if any. See `_apply_emphasis_weights` for the
    # offset-detection logic (shared with the batched encoder).
    if token_weights:
        try:
            new_row = _apply_emphasis_weights(
                prompt_embeds[0], qwen3_input_ids[0], clean_prompt,
                token_weights, qwen3_tokenizer, dtype,
            )
            prompt_embeds = new_row.unsqueeze(0)
        except Exception as e:
            print(f"[Anima] emphasis application failed (ignored): {e}")

    return {
        "prompt_embeds": prompt_embeds,
        "source_mask": qwen3_attn_mask,
        "t5_input_ids": t5_input_ids,
        "t5_attn_mask": t5_attn_mask,
    }


@torch.no_grad()
def encode_prompts_batched(text_encoder, qwen3_tokenizer, t5_tokenizer,
                           prompts: List[str],
                           device: str = "cuda",
                           dtype: torch.dtype = torch.bfloat16,
                           qwen3_max_length: int = 512,
                           t5_max_length: int = 512) -> List[Dict[str, torch.Tensor]]:
    """Batched variant of `encode_prompt` — tokenises all prompts together
    and runs ONE Qwen3 forward over the whole batch.

    Returns a list (len == len(prompts)) of the same per-prompt dicts that
    `encode_prompt` produces, so callers can drop it in transparently.

    Used by the CPU prefetch worker (Phase F) to amortise per-call overhead
    when the text encoder runs on CPU.
    """
    if not prompts:
        return []

    # Strip emphasis up-front; we apply per-sample weights after the forward.
    cleaned = []
    weights_per_sample: List[List[float]] = []
    for p in prompts:
        c, w = _build_emphasis(p or "", qwen3_tokenizer, qwen3_max_length)
        cleaned.append(c)
        weights_per_sample.append(w)

    # Dynamic padding (longest-in-batch). The benchmark showed padding to a
    # fixed 512 wastes 25x work on typical 20-token captions — Qwen3 forward
    # on [B, 20] is 10-31x faster than on [B, 512]. The DiT consumer reads
    # source_mask, so padding length is functionally irrelevant.
    qwen3_enc = qwen3_tokenizer(
        cleaned, return_tensors="pt", truncation=True,
        padding="longest", max_length=qwen3_max_length,
    )
    t5_enc = t5_tokenizer(
        cleaned, return_tensors="pt", truncation=True,
        padding="longest", max_length=t5_max_length,
    )
    qwen3_input_ids = qwen3_enc["input_ids"].to(device)
    qwen3_attn_mask = qwen3_enc["attention_mask"].to(device)
    t5_input_ids = t5_enc["input_ids"].to(device)
    t5_attn_mask = t5_enc["attention_mask"].to(device)

    # Single forward over the whole batch — this is where the speedup lives.
    outputs = text_encoder(input_ids=qwen3_input_ids, attention_mask=qwen3_attn_mask)
    prompt_embeds = outputs.last_hidden_state.to(dtype)
    prompt_embeds[~qwen3_attn_mask.bool()] = 0

    # Apply per-sample emphasis weights (slow path; rare in practice).
    if any(weights_per_sample):
        for i, weights in enumerate(weights_per_sample):
            if not weights:
                continue
            try:
                prompt_embeds[i] = _apply_emphasis_weights(
                    prompt_embeds[i], qwen3_input_ids[i], cleaned[i],
                    weights, qwen3_tokenizer, dtype,
                )
            except Exception as e:
                print(f"[Anima] emphasis application failed for sample {i} (ignored): {e}")

    out: List[Dict[str, torch.Tensor]] = []
    for i in range(len(prompts)):
        out.append({
            "prompt_embeds": prompt_embeds[i],
            "source_mask": qwen3_attn_mask[i],
            "t5_input_ids": t5_input_ids[i],
            "t5_attn_mask": t5_attn_mask[i],
        })
    return out


# --------- VAE helpers ---------

@torch.no_grad()
def vae_encode_image(vae, image: Image.Image, device: str, dtype: torch.dtype, generator=None) -> torch.Tensor:
    """Encode normalized image latents with one frame in the declared codec space."""
    arr = np.array(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=dtype)
    from core.models.components.latent_adapter import NormalizedImageVAE
    if isinstance(vae,NormalizedImageVAE):
        return vae.encode(t).latent_dist.sample(**({} if generator is None else {"generator": generator})).unsqueeze(2)
    t = t.unsqueeze(2)  # [1, 3, 1, H, W]
    posterior = vae.encode(t).latent_dist
    latents = posterior.sample(**({} if generator is None else {"generator": generator}))

    from core.models.components.vae_registry import normalize
    return normalize(latents, vae)


@torch.no_grad()
def prepare_style_reference(
    vae, style_image: Image.Image, height: int, width: int, device: str,
    dtype: torch.dtype, seed: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """VAE-encode the style reference image to the SAME normalized-latent shape
    as the target generation (B=1, C=16, T=1, H/8, W/8), and draw the ONE fixed
    reference noise tensor used for every step's re-noising (drawing fresh
    noise per step would make the reference K/V flicker step to step). Uses a
    seed offset from the main generation seed so the reference noise is
    decorrelated from the target's own init noise but still reproducible
    (mirrors Krea2's ``prepare_style_reference``)."""
    if style_image.size != (width, height):
        style_image = style_image.resize((width, height), Image.LANCZOS)
    ref_x0 = vae_encode_image(vae, style_image, device, dtype)
    ref_seed = None if seed is None or seed < 0 else (int(seed) + 991) % (2**32)
    generator = torch.Generator(device=device).manual_seed(ref_seed) if ref_seed is not None else None
    eps_ref = torch.randn(ref_x0.shape, generator=generator, device=device, dtype=ref_x0.dtype)
    return ref_x0, eps_ref


@torch.no_grad()
@time_phase("vae_decode")
def vae_decode_latents(vae, latents: torch.Tensor, color_flatten_strength: int = 0) -> List[Image.Image]:
    """Decode normalized image latents through the native or swapped codec."""
    if latents.dim() == 4:
        latents = latents.unsqueeze(2)

    from core.models.components.latent_adapter import NormalizedImageVAE
    if isinstance(vae,NormalizedImageVAE):
        if latents.shape[2]!=1:
            raise ValueError("Anima image codec decode requires one frame")
        latents=latents.squeeze(2)

    latents = latents.to(vae.dtype)

    from core.models.components.vae_registry import denormalize
    raw_latents = denormalize(latents, vae)

    out = vae.decode(raw_latents)
    sample = out.sample if hasattr(out, "sample") else out
    if sample.dim() == 5 and sample.shape[2] == 1:
        sample = sample.squeeze(2)
    sample = (sample.float().clamp(-1, 1) + 1) / 2.0
    if color_flatten_strength and color_flatten_strength > 0:
        from core.inference.color_flatten import flatten_chroma
        sample = flatten_chroma(sample, color_flatten_strength)
    sample = (sample * 255.0).round().clamp(0, 255).to(torch.uint8)
    images = []
    for i in range(sample.shape[0]):
        arr = sample[i].permute(1, 2, 0).cpu().numpy()
        images.append(Image.fromarray(arr))
    return images


# --------- Sampling ---------

def _anima_boundary_relax(config, mask_latents, init_latents, scheduler, num_inference_steps):
    """SD/SDXL inpaint boundary relaxation on the Anima latent grid: the saliency-gated keep-side
    seam band follows the generated side early (graded keep mask) and is pinned again by ``end``."""
    if not config or float(config.get("strength", 0.0)) <= 0.0:
        return None
    from core.inference.custom_sampling import _add_generation_warning, _bdr_precompute
    index = lambda fraction: min(max(int(round(min(max(float(fraction), 0.0), 1.0) * num_inference_steps)), 0),
                                 num_inference_steps - 1)
    sigmas = scheduler.sigmas
    state = _bdr_precompute(mask_latents[:, :, 0], init_latents[:, :, 0], scheduler, num_inference_steps,
        width=config["width"], full_until=config["full_until"], end=config["end"],
        sigma_endpoints=(float(sigmas[index(config["full_until"])]), float(sigmas[index(config["end"])])))
    if state is None:
        _add_generation_warning("Boundary relaxation found no salient structure crossing the mask edge; "
                                "the edge is pinned as without it.", code="boundary_relax_no_crossing")
        return None
    _add_generation_warning(
        f"Boundary relaxation active: the keep-side seam band ({config['width']:g} latent cells) follows the "
        f"generated side until ~{config['end']:.0%} progress; no extra model evaluations.",
        code="boundary_relax_active")
    return {"b": state["b"].unsqueeze(2).to(mask_latents), "strength": float(config["strength"]),
            "sigma_F": state["sigma_F"], "sigma_E": state["sigma_E"]}


def soft_edge_map(mask_image, width, latent_h, latent_w, device):
    """1 inside the mask, falling linearly to 0 over ``width`` px outside it, area-averaged per latent cell."""
    from scipy import ndimage
    inside = np.asarray(mask_image.convert("L")) > 127
    value = np.clip(1.0 - ndimage.distance_transform_edt(~inside) / float(width), 0.0, 1.0).astype(np.float32)
    cells = np.asarray(Image.fromarray(value, mode="F").resize((latent_w, latent_h), Image.BOX), dtype=np.float32)
    return torch.from_numpy(np.clip(cells, 0.0, 1.0)).to(device)[None, None, None]


def _anima_seam_structure(config, mask_latents, init_latents):
    """SD/SDXL seam structure continuity: extrapolate structures crossing the mask edge into a
    generate-side collar and pull the model's x0 toward them early (keep cells untouched)."""
    if not config or float(config.get("strength", 0.0)) <= 0.0:
        return None
    from core.inference.custom_sampling import _add_generation_warning, _ssc_precompute
    state = _ssc_precompute(mask_latents[:, :, 0], init_latents[:, :, 0], depth=config["depth"],
                            saliency=config["saliency"], max_area=config["max_area"])
    if state is None:
        _add_generation_warning("Seam structure continuity found no salient structure crossing the mask edge; "
                                "lower seam_structure_saliency to include weaker structures.",
                                code="seam_structure_no_crossing")
        return None
    _add_generation_warning("Seam structure continuity active: x0 structure continuation near the mask edge; "
                            "no extra model evaluations.", code="seam_structure_active")
    if state.get("warn"):
        _add_generation_warning("Seam structure continuity: the saliency gate exceeded seam_structure_max_area "
                                "and was capped to the highest-confidence boundary structures.",
                                code="seam_structure_area_capped")
    return dict(state, strength=float(config["strength"]), end=float(config["end"]))


def _anima_apply_seam_structure(state, latents, velocity, sigma, progress):
    """Full strength until min(0.45, end) of the whole schedule, smoothstep to 0 by ``end``."""
    from core.inference.custom_sampling import _ssc_apply
    plateau = min(0.45, state["end"])
    if progress <= plateau:
        omega = 1.0
    elif progress >= state["end"]:
        return velocity
    else:
        z = 1.0 - (progress - plateau) / max(state["end"] - plateau, 1e-6)
        omega = z * z * (3.0 - 2.0 * z)
    if sigma <= 0.0:
        return velocity
    clean = latents.float() - sigma * velocity.float()
    held = _ssc_apply(clean[:, :, 0], state, state["strength"], omega).unsqueeze(2)
    return ((latents.float() - held) / sigma).to(velocity.dtype)


def _prepare_padding_mask(batch: int, height: int, width: int,
                          device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Padding mask in [B, 1, H, W] (0 = valid).

    Matches sd-scripts anima_train_utils.sample(); the DiT internally resizes
    this to the latent resolution and concatenates as an extra input channel.
    """
    return torch.zeros(batch, 1, height, width, device=device, dtype=dtype)


def _finish_initial_cfg(v, conditional, unconditional, scale, sigma, dt, settings, metrics, mask=None):
    from core.inference.initial_cfg import limit_initial_cfg
    settings = settings or {}
    if not settings.get("cfg_initial_update_enabled", False):
        return v, metrics
    v, extra = limit_initial_cfg(v, conditional, unconditional, scale, sigma, dt,
                                 settings, mask, collect_metrics=metrics is not None)
    if extra is not None:
        metrics.update(extra)
    if settings.get("dynamic_threshold_percentile", 0) > 0:
        from core.inference.custom_sampling import dynamic_thresholding
        v = dynamic_thresholding(v, percentile=settings["dynamic_threshold_percentile"],
                                 clamp_value=settings["dynamic_threshold_mimic_scale"])
    return v, metrics


def _apply_advanced_cfg(
    v_cond: torch.Tensor,
    v_uncond: Optional[torch.Tensor],
    guidance_scale: float,
    sigma_now: float,
    sigma_max: float,
    advanced_cfg: Optional[Dict[str, Any]],
    collect_metrics: bool = True,
):
    """Apply CFG + optional advanced features (schedule / SNR-rescale /
    dynamic-threshold) and return (v_after, cfg_now, cfg_metrics).

    Generic across SDXL / Z-Image / FLUX.2 / Anima: the underlying helpers
    in core.inference.custom_sampling operate on raw tensors regardless of
    whether the model predicts epsilon or velocity.

    `advanced_cfg` keys (all optional, sensible defaults):
        cfg_schedule_type, cfg_schedule_min, cfg_schedule_max,
        cfg_schedule_power, cfg_rescale_snr_alpha,
        dynamic_threshold_percentile, dynamic_threshold_mimic_scale,
        developer_mode
    """
    from core.inference.custom_sampling import (
        calculate_dynamic_cfg, dynamic_thresholding, calculate_cfg_metrics,
    )

    # CFG differences and Euler increments must not round at the DiT's dtype.
    v_cond = v_cond.float()
    v_uncond = v_uncond.float() if v_uncond is not None else None

    cfg = advanced_cfg or {}
    schedule_type = cfg.get("cfg_schedule_type", "constant") or "constant"
    schedule_min = float(cfg.get("cfg_schedule_min", 1.0))
    schedule_max = cfg.get("cfg_schedule_max")  # may be None
    schedule_power = float(cfg.get("cfg_schedule_power", 2.0) or 2.0)
    snr_alpha = float(cfg.get("cfg_rescale_snr_alpha", 0.0) or 0.0)
    dyn_percentile = float(cfg.get("dynamic_threshold_percentile", 0.0) or 0.0)
    dyn_mimic = float(cfg.get("dynamic_threshold_mimic_scale", 1.0) or 1.0)
    developer_mode = bool(cfg.get("developer_mode", False))

    if v_uncond is None:
        return v_cond, guidance_scale, None

    current_snr = None
    if snr_alpha > 0.0 or (developer_mode and collect_metrics):
        uncond_norm = torch.norm(v_uncond).item()
        if uncond_norm > 1e-8:
            current_snr = (torch.norm(v_cond - v_uncond).item() ** 2) / (uncond_norm ** 2)

    cfg_now = calculate_dynamic_cfg(
        sigma=sigma_now, sigma_max=sigma_max, cfg_base=guidance_scale,
        cfg_schedule_type=schedule_type,
        cfg_schedule_min=schedule_min,
        cfg_schedule_max=schedule_max,
        cfg_schedule_power=schedule_power,
        snr=current_snr,
        cfg_rescale_snr_alpha=snr_alpha,
    )

    v = v_uncond + cfg_now * (v_cond - v_uncond)

    if dyn_percentile > 0.0 and not cfg.get("cfg_initial_update_enabled", False):
        v = dynamic_thresholding(v, percentile=dyn_percentile, clamp_value=dyn_mimic)

    cfg_metrics = calculate_cfg_metrics(v_uncond, v_cond, cfg_now, developer_mode) \
        if developer_mode and collect_metrics else None
    return v, cfg_now, cfg_metrics


def _has_unarmable_wrapper(nag_transformer, nag_wrapper) -> bool:
    """True when a guidance wrapper partition generation cannot arm per tile (e.g. NAG) is active."""
    if nag_wrapper is not None:
        return True
    if nag_transformer is None:
        return False
    from .partition_generation import armed_wrappers
    _, base = armed_wrappers(nag_transformer)
    # Wrappers delegate attribute lookups (``blocks``), so test for the wrapped child itself.
    return "transformer" in getattr(base, "_modules", {})


def _anima_style_capture(
    real_transformer, style_cfg, style_ref_x0: torch.Tensor, style_eps_ref: torch.Tensor,
    sigma_now_f: float, progress: float, cond_embeds: Dict[str, torch.Tensor],
    padding_mask: torch.Tensor, timestep_batch: torch.Tensor, dtype: torch.dtype,
):
    """Re-noise the (fixed) style reference latent to the CURRENT sigma using
    Anima's own noising convention (``x_t = (1-sigma)*x0 + sigma*eps``,
    identical to ``AnimaFlowMatchScheduler.scale_noise``), run a capture
    forward on the RAW transformer (bypassing any NAG/NegPip wrapper --
    self-attention runs before cross-attention within each block, so a
    wrapper's cross-attention changes cannot affect the captured
    self-attention Q/K/V) using the TARGET's own positive prompt embeds, and
    return the populated capture ``StyleContext``."""
    from core.inference.reference_style import StyleContext
    from core.inference.partition_conditioning import resize_reference

    ref_t = (1.0 - sigma_now_f) * style_ref_x0 + sigma_now_f * style_eps_ref
    capture_ctx = StyleContext(mode="capture", config=style_cfg, progress=progress)
    # Disarm FBCache for the capture forward: the cond FBCache (_fbcache /
    # _fbcache_step) is still set from the enclosing step, and a capture forward
    # would otherwise store the STYLE reference's first-block residual into it,
    # causing the subsequent real cond pass to compare against (or reuse) the
    # style ref's residual -> silent output corruption when FBCache/TeaCache and
    # style transfer are both enabled. Save/clear/restore around the extra forward.
    saved_fbcache = getattr(real_transformer, "_fbcache", None)
    real_transformer._fbcache = None
    real_transformer._style_ctx = capture_ctx
    try:
        real_transformer(
            **noise_kwargs(real_transformer, style_eps_ref),
            x=ref_t.to(dtype),
            timesteps=timestep_batch,
            context=cond_embeds["prompt_embeds"],
            padding_mask=None if padding_mask is None else resize_reference(padding_mask, style_ref_x0.shape[-2:]),
            target_input_ids=cond_embeds["t5_input_ids"],
            target_attention_mask=cond_embeds["t5_attn_mask"],
            source_attention_mask=cond_embeds["source_mask"],
        )
    finally:
        real_transformer._fbcache = saved_fbcache
    return capture_ctx


def _anima_style_capture_multi(
    real_transformer, style_refs, sp_i: int, num_steps_for_gating: int,
    sigma_now_f: float, cond_embeds: Dict[str, torch.Tensor],
    padding_mask: torch.Tensor, timestep_batch: torch.Tensor, dtype: torch.dtype,
):
    """Multi-reference (N>1) capture: run one ``_anima_style_capture`` forward
    PER reference (each with ITS OWN ``StyleTransferConfig`` -- block_range,
    strengths, freq curve, step gating -- all independent), skipping refs that
    are not step-active at this step (mirrors the single-ref
    ``elif style_active: real_transformer._style_ctx = None`` gate, applied
    per-ref instead of globally). Returns a list of ``(store_i, config_i)``
    tuples (only for the refs that WERE captured this step) ready to hand to
    ``StyleContext(mode="inject", refs=..., combine_mode=...)``."""
    active_refs = []
    for cfg_i, x0_i, eps_i in style_refs:
        if not cfg_i.is_step_active(sp_i, num_steps_for_gating):
            continue
        progress_i = cfg_i.step_progress(sp_i, num_steps_for_gating)
        capture_ctx_i = _anima_style_capture(
            real_transformer, cfg_i, x0_i, eps_i, sigma_now_f, progress_i,
            cond_embeds, padding_mask, timestep_batch, dtype,
        )
        active_refs.append((capture_ctx_i.store, cfg_i))
    return active_refs


@torch.no_grad()
@time_phase("denoise")
@optimized_sampler
@sampling_autocast
@controlled_sampler
@owned_style_banks
def sample_txt2img(
    transformer,
    scheduler: AnimaFlowMatchScheduler,
    cond_embeds: Dict[str, torch.Tensor],
    uncond_embeds: Optional[Dict[str, torch.Tensor]],
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    generator: torch.Generator,
    device: str,
    dtype: torch.dtype,
    step_callback: Optional[Callable] = None,
    advanced_cfg: Optional[Dict[str, Any]] = None,
    spectrum_params=None,
    nag_transformer=None,
    negpip_uncond_transformer=None,
    conditioning_schedule=None,
    nag_wrapper=None,
    negpip_cond_wrapper=None,
    negative_attention_wrapper=None,
    style_cfg=None,
    style_ref_x0: Optional[torch.Tensor] = None,
    style_eps_ref: Optional[torch.Tensor] = None,
    style_refs: Optional[List[Tuple[Any, torch.Tensor, torch.Tensor]]] = None,
    style_combine_mode: str = "stack",
    timestep_shift: float = GENERATION_DEFAULTS["timestep_shift"],
    schedule_type: str = GENERATION_DEFAULTS["schedule_type"],
    reference_guides=None,
    control_conditions=None,
) -> torch.Tensor:
    """Run the Rectified-Flow Euler denoising loop and return latents
    of shape [1, 16, 1, H/8, W/8].

    Training-free reference-style transfer (``style_cfg`` is a
    ``core.inference.reference_style.StyleTransferConfig``, non-None only when
    a style reference is attached): per active step, does a REF capture
    forward (the RAW transformer run on the style reference re-noised to this
    step's sigma, using the TARGET's own positive prompt embeds) to stash
    post-RoPE image-token Q/K/V per block, then the conditional forward reads/
    injects them. The unconditional forward is always run with no style
    context (untouched). ``style_eps_ref`` is drawn ONCE per generation by the
    caller (not per step) -- re-noising with fresh noise each step would make
    the reference K/V flicker step to step.

    ``style_refs`` (optional, multi-reference): a list of ``(StyleTransferConfig,
    ref_x0, ref_eps)`` triples, one per reference image, each keeping its OWN
    config (block_range, strengths, freq curve, step gating). Only consulted
    when it has 2+ entries -- ``len(style_refs) <= 1`` is intentionally NOT
    specially handled here (callers route that case through the ``style_cfg``/
    ``style_ref_x0``/``style_eps_ref`` single-ref path instead so the exact
    pre-multi-ref code executes byte-identically). ``style_combine_mode``
    selects how the N refs combine: ``"stack"`` injects every ref's own scaled
    K/V (style from one ref + structure from another simultaneously) or
    ``"common_concept"`` averages the N refs' K/V into one consensus before a
    single injection (keeps only what the refs share in common).

    ``nag_transformer`` (optional): when supplied, the CONDITIONAL forward pass
    is routed through it (an ``AnimaNAGWrapper`` and/or ``AnimaNegPipWrapper``)
    so NAG / NegPip apply to the positive image tokens only; the unconditional
    pass always uses the raw ``transformer``. When None (default) both passes use
    ``transformer`` and the path is unchanged.

    ``negpip_uncond_transformer`` (optional): when supplied, the UNCONDITIONAL
    forward pass is routed through it (an ``AnimaNegPipWrapper`` carrying the
    negative prompt's signed per-token weights) so NegPip scales the negative
    context V too. None (default) => uncond uses the raw ``transformer``.
    """
    from .partition_generation import bounded_style_inputs
    style_cfg, style_ref_x0, style_eps_ref, style_refs = bounded_style_inputs(
        _unwrap_transformer(transformer), spectrum_params, style_cfg, style_ref_x0, style_eps_ref, style_refs)
    from .local_refiner import validate_inference
    validate_inference(_unwrap_transformer(transformer), spectrum_params,
        wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
        reference=style_cfg is not None or bool(style_refs))
    cond_transformer = nag_transformer if nag_transformer is not None else transformer
    uncond_transformer = negpip_uncond_transformer if negpip_uncond_transformer is not None else transformer
    from .partition_generation import generation_model, report_partition
    partition_options = dict(cancelled=raise_if_cancelled,
        wrapped=_has_unarmable_wrapper(nag_transformer, nag_wrapper),
        reference=style_cfg is not None or bool(style_refs))
    cond_transformer = generation_model(cond_transformer, spectrum_params, **partition_options)
    uncond_transformer = generation_model(uncond_transformer, spectrum_params, **partition_options)
    from core.inference.custom_sampling import cfg_schedule_peak
    cfg_peak = cfg_schedule_peak(
        guidance_scale if guidance_scale is not None else 1.0, (advanced_cfg or {}).get("cfg_schedule_type", "constant"),
        (advanced_cfg or {}).get("cfg_schedule_min", 1.0),
        (advanced_cfg or {}).get("cfg_schedule_max"),
    )
    from core.inference.initial_cfg import guidance_active, needs_cfg_branch, validate_initial_cfg
    validate_initial_cfg({**(spectrum_params or {}), **(advanced_cfg or {})})
    do_cfg = guidance_scale is not None and needs_cfg_branch(guidance_scale, advanced_cfg or {}) and uncond_embeds is not None
    from .vae_alignment import latent_geometry,generation_token_stride
    native_model=_unwrap_transformer(transformer)
    scale,latent_channels=latent_geometry(native_model)
    stride=generation_token_stride(native_model)
    if height<stride or width<stride or height%stride or width%stride:
        raise ValueError("Anima sampling dimensions must match the target codec token grid")
    latent_h = height // scale
    latent_w = width // scale

    scheduler.set_timesteps(
        num_inference_steps, device=torch.device(device),
        shift=timestep_shift, schedule_type=schedule_type,
        tokens=_anima_patch_tokens(transformer, latent_h, latent_w),
    )
    _record_anima_schedule(spectrum_params, scheduler)
    sigma_scalars = snapshot_schedule_scalars(scheduler.sigmas)
    sigma_max_f = sigma_scalars[0]

    # Noise uses external codec channels; the bridge expands only inside the DiT.
    latents = torch.randn(
        (1, latent_channels, 1, latent_h, latent_w), generator=generator,
        device=device, dtype=torch.float32,
    )
    from core.inference.initial_noise import perturb
    latents = perturb(latents)

    padding_mask = _prepare_padding_mask(1, latent_h, latent_w, torch.device(device), dtype)

    spectrum = build_output_forecaster(spectrum_params, num_inference_steps, "Anima")
    # FBCache: two instances (cond/uncond) for the 2-pass CFG. None when inactive/guarded.
    fbcache_cond, fbcache_uncond = _build_anima_fbcache(spectrum_params, spectrum, do_cfg)
    real_transformer = _unwrap_transformer(transformer)
    alignment_kwargs = noise_kwargs(real_transformer, latents.detach().clone())
    if hasattr(real_transformer, "_fbcache"):
        real_transformer._fbcache = None
    packed_cfg = cfg_pair(real_transformer, spectrum_params, cond_embeds, uncond_embeds,
        do_cfg=do_cfg, wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
        reference=style_cfg is not None or bool(style_refs), alignment=alignment_kwargs)
    style_active = style_cfg is not None and style_ref_x0 is not None and style_eps_ref is not None
    conditioning = conditioning_schedule.cursor() if conditioning_schedule is not None else None
    sp_i = -1
    for i in range(num_inference_steps):
        sp_i += 1
        control_step(sp_i, num_inference_steps)
        raise_if_cancelled()
        if conditioning is not None and conditioning.advance(sp_i, spectrum, fbcache_cond, fbcache_uncond):
            cond_embeds, uncond_embeds = _apply_prompt_conditioning(
                move_conditioning(conditioning.current, device), nag_wrapper,
                negpip_cond_wrapper, negpip_uncond_transformer, negative_attention_wrapper,
            )
            packed_cfg = cfg_pair(real_transformer, spectrum_params, cond_embeds, uncond_embeds,
                do_cfg=do_cfg, wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
                reference=style_cfg is not None or bool(style_refs), alignment=alignment_kwargs)
        collect_cfg_metrics = callback_requests(
            step_callback, "wants_cfg_metrics", i, num_inference_steps
        )
        timestep = scheduler.get_timestep(i, device=torch.device(device), dtype=torch.float32)
        timestep_batch = timestep.expand(latents.shape[0])

        # Conditional pass
        # Spectrum: forecast the model output (v) on skip steps
        spectrum_skip = spectrum is not None and not spectrum.is_anchor(sp_i)
        if spectrum_skip:
            v = spectrum.forecast(sp_i)
            cfg_metrics = None
        else:
            sigma_now_f = sigma_scalars[i]
            step_cfg = do_cfg and guidance_active(sigma_now_f, advanced_cfg or {})

            # FBCache: select the cond instance + current step for the conditional pass
            # (mirrors how _block_offloader is attached; None -> forward unchanged).
            if fbcache_cond is not None:
                real_transformer._fbcache = fbcache_cond
                real_transformer._fbcache_step = i

            # Training-free reference-style transfer: capture the style
            # reference's self-attention K/V at this step's sigma, then let
            # the conditional pass read/inject them.
            if style_refs is not None and len(style_refs) > 1:
                # Multi-reference (N>1): each ref's own capture + StyleContext
                # holding the full ``refs`` list. len(style_refs) <= 1 is
                # NEVER routed here by the caller (see docstring) so this
                # branch does not affect single-ref behavior at all.
                active_style_refs = _anima_style_capture_multi(
                    real_transformer, style_refs, sp_i, num_inference_steps,
                    sigma_now_f, cond_embeds, padding_mask, timestep_batch, dtype,
                )
                if active_style_refs:
                    from core.inference.reference_style import StyleContext
                    overall_progress = active_style_refs[0][1].step_progress(sp_i, num_inference_steps)
                    real_transformer._style_ctx = StyleContext(
                        mode="inject", config=active_style_refs[0][1], refs=active_style_refs,
                        combine_mode=style_combine_mode, progress=overall_progress,
                    )
                else:
                    real_transformer._style_ctx = None
            elif style_active and style_cfg.is_step_active(sp_i, num_inference_steps):
                progress = style_cfg.step_progress(sp_i, num_inference_steps)
                capture_ctx = _anima_style_capture(
                    real_transformer, style_cfg, style_ref_x0, style_eps_ref,
                    sigma_now_f, progress, cond_embeds, padding_mask, timestep_batch, dtype,
                )
                from core.inference.reference_style import StyleContext
                real_transformer._style_ctx = StyleContext(
                    mode="inject", config=style_cfg, store=capture_ctx.store, progress=progress,
                )
            elif style_active:
                real_transformer._style_ctx = None

            paired = predict_pair(cond_transformer, packed_cfg, latents.to(dtype),
                timestep_batch, padding_mask, spectrum_params) if packed_cfg is not None and step_cfg else None
            if paired is not None:
                v_cond, v_uncond = paired
            else:
                v_cond = cond_transformer(
                    **alignment_kwargs,
                    x=latents.to(dtype),
                    timesteps=timestep_batch,
                    context=cond_embeds["prompt_embeds"],
                    padding_mask=padding_mask,
                    target_input_ids=cond_embeds["t5_input_ids"],
                    target_attention_mask=cond_embeds["t5_attn_mask"],
                    source_attention_mask=cond_embeds["source_mask"],
                )

                if style_active or (style_refs is not None and len(style_refs) > 1):
                    # Unconditional pass is always run with no style context.
                    real_transformer._style_ctx = None

                if step_cfg:
                    # FBCache: switch to the uncond instance for the unconditional pass.
                    if fbcache_uncond is not None:
                        real_transformer._fbcache = fbcache_uncond
                        real_transformer._fbcache_step = i
                    v_uncond = uncond_transformer(
                        **alignment_kwargs,
                        x=latents.to(dtype),
                        timesteps=timestep_batch,
                        context=uncond_embeds["prompt_embeds"],
                        padding_mask=padding_mask,
                        target_input_ids=uncond_embeds["t5_input_ids"],
                        target_attention_mask=uncond_embeds["t5_attn_mask"],
                        source_attention_mask=uncond_embeds["source_mask"],
                    )
                else:
                    v_uncond = None

            cfg_conditional = v_cond
            v, _cfg_now, cfg_metrics = _apply_advanced_cfg(
                v_cond, v_uncond, guidance_scale, sigma_now_f, sigma_max_f, advanced_cfg,
                collect_cfg_metrics,
            )

            # Preserve lambda * (styled - unstyled) independently of prompt CFG.
            if (
                style_active
                and v_uncond is not None
                and style_cfg.style_guidance_scale is not None
                and style_cfg.style_guidance_scale > 0
                and style_cfg.is_step_active(sp_i, num_inference_steps)
            ):
                cond_s = v_cond
                # Style context is already disarmed above (uncond pass always runs
                # without it); re-clearing here is defensive/explicit.
                real_transformer._style_ctx = None
                if fbcache_cond is not None:
                    # This is an extra one-off forward outside the normal per-step
                    # cond/uncond trajectory -- force a real compute (no cache
                    # read/write) so it can't desync the FBCache cond/uncond
                    # instances built for the 2-pass loop.
                    real_transformer._fbcache = None
                cond_ns = cond_transformer(
                    **alignment_kwargs,
                    x=latents.to(dtype),
                    timesteps=timestep_batch,
                    context=cond_embeds["prompt_embeds"],
                    padding_mask=padding_mask,
                    target_input_ids=cond_embeds["t5_input_ids"],
                    target_attention_mask=cond_embeds["t5_attn_mask"],
                    source_attention_mask=cond_embeds["source_mask"],
                )
                lam = style_cfg.style_guidance_scale
                if _cfg_now > 1e-6:
                    cfg_conditional = cond_ns
                    cond_rewritten = cond_ns + (lam / _cfg_now) * (cond_s - cond_ns)
                    forced_advanced_cfg = dict(advanced_cfg or {})
                    forced_advanced_cfg["cfg_schedule_type"] = "constant"
                    v, _, cfg_metrics = _apply_advanced_cfg(
                        cond_rewritten, v_uncond, _cfg_now, sigma_now_f, sigma_max_f, forced_advanced_cfg,
                        collect_cfg_metrics,
                    )

            v, cfg_metrics = _finish_initial_cfg(
                v, cfg_conditional, v_uncond, _cfg_now, sigma_now_f,
                sigma_scalars[i + 1] - sigma_scalars[i], advanced_cfg, cfg_metrics)

            if spectrum is not None:
                spectrum.record(sp_i, v)

        pred_x0 = None
        if callback_requests(
            step_callback, "wants_predicted_x0", i, num_inference_steps
        ):
            sigma_now = scheduler.sigmas[i].to(latents.dtype).to(latents.device)
            pred_x0 = latents - sigma_now * v

        latents = scheduler.step(v, i, latents)
        latents, pred_x0 = apply_guides(latents, reference_guides, scheduler, i, pred_x0,
            alignment_kwargs, velocity=v, cancelled=raise_if_cancelled)

        if step_callback is not None:
            try:
                # 0-indexed step. 4th/5th args are cfg_metrics / pred_original_sample,
                # which the progress_callback factory uses when preview_predicted_x0=True.
                report_partition(step_callback, spectrum_params)
                step_callback(i, num_inference_steps, latents, cfg_metrics, pred_x0)
            except Exception as e:
                print(f"[Anima] step_callback raised: {e}")

    if hasattr(real_transformer, "_style_ctx"):
        real_transformer._style_ctx = None
    _cleanup_anima_fbcache(real_transformer, fbcache_cond, fbcache_uncond)
    return latents


@torch.no_grad()
@time_phase("denoise")
@optimized_sampler
@sampling_autocast
@controlled_sampler
@owned_style_banks
def sample_img2img(
    transformer,
    scheduler: AnimaFlowMatchScheduler,
    init_latents: torch.Tensor,
    cond_embeds: Dict[str, torch.Tensor],
    uncond_embeds: Optional[Dict[str, torch.Tensor]],
    num_inference_steps: int,
    denoising_strength: float,
    guidance_scale: float,
    generator: torch.Generator,
    device: str,
    dtype: torch.dtype,
    step_callback: Optional[Callable] = None,
    advanced_cfg: Optional[Dict[str, Any]] = None,
    spectrum_params=None,
    nag_transformer=None,
    negpip_uncond_transformer=None,
    conditioning_schedule=None,
    nag_wrapper=None,
    negpip_cond_wrapper=None,
    negative_attention_wrapper=None,
    style_cfg=None,
    style_ref_x0: Optional[torch.Tensor] = None,
    style_eps_ref: Optional[torch.Tensor] = None,
    style_refs: Optional[List[Tuple[Any, torch.Tensor, torch.Tensor]]] = None,
    style_combine_mode: str = "stack",
    timestep_shift: float = GENERATION_DEFAULTS["timestep_shift"],
    schedule_type: str = GENERATION_DEFAULTS["schedule_type"],
    reference_guides=None,
    control_conditions=None,
) -> torch.Tensor:
    """img2img: start from `init_latents` partially noised. Returns final latents.

    ``nag_transformer`` (optional): routes the CONDITIONAL pass through an
    ``AnimaNAGWrapper`` / ``AnimaNegPipWrapper`` (NAG / NegPip on positive image
    tokens). None => unchanged path.
    ``negpip_uncond_transformer`` (optional): routes the UNCONDITIONAL pass
    through an ``AnimaNegPipWrapper`` (negative prompt's signed V weights).

    ``style_cfg``/``style_ref_x0``/``style_eps_ref`` (optional): training-free
    reference-style transfer -- see ``sample_txt2img``'s docstring. Step
    indexing uses the RELATIVE index within this (possibly trimmed by
    ``denoising_strength``) trajectory, matching ``spectrum``'s ``sp_i``.

    ``style_refs``/``style_combine_mode`` (optional, multi-reference): see
    ``sample_txt2img``'s docstring; only consulted when ``style_refs`` has 2+
    entries.
    """
    from .partition_generation import bounded_style_inputs
    style_cfg, style_ref_x0, style_eps_ref, style_refs = bounded_style_inputs(
        _unwrap_transformer(transformer), spectrum_params, style_cfg, style_ref_x0, style_eps_ref, style_refs)
    from .local_refiner import validate_inference
    validate_inference(_unwrap_transformer(transformer), spectrum_params,
        wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
        reference=style_cfg is not None or bool(style_refs))
    cond_transformer = nag_transformer if nag_transformer is not None else transformer
    uncond_transformer = negpip_uncond_transformer if negpip_uncond_transformer is not None else transformer
    from .partition_generation import generation_model, report_partition
    partition_options = dict(cancelled=raise_if_cancelled,
        wrapped=_has_unarmable_wrapper(nag_transformer, nag_wrapper),
        reference=style_cfg is not None or bool(style_refs))
    cond_transformer = generation_model(cond_transformer, spectrum_params, **partition_options)
    uncond_transformer = generation_model(uncond_transformer, spectrum_params, **partition_options)
    from core.inference.custom_sampling import cfg_schedule_peak
    cfg_peak = cfg_schedule_peak(
        guidance_scale if guidance_scale is not None else 1.0, (advanced_cfg or {}).get("cfg_schedule_type", "constant"),
        (advanced_cfg or {}).get("cfg_schedule_min", 1.0),
        (advanced_cfg or {}).get("cfg_schedule_max"),
    )
    from core.inference.initial_cfg import guidance_active, needs_cfg_branch, validate_initial_cfg
    validate_initial_cfg({**(spectrum_params or {}), **(advanced_cfg or {})})
    do_cfg = guidance_scale is not None and needs_cfg_branch(guidance_scale, advanced_cfg or {}) and uncond_embeds is not None
    if init_latents.dim() == 4:
        init_latents = init_latents.unsqueeze(2)  # [1, 16, 1, H, W]

    latent_h = init_latents.shape[-2]
    latent_w = init_latents.shape[-1]
    scheduler.set_timesteps(
        num_inference_steps, device=torch.device(device),
        shift=timestep_shift, schedule_type=schedule_type,
        tokens=_anima_patch_tokens(transformer, latent_h, latent_w),
    )
    _record_anima_schedule(spectrum_params, scheduler)
    sigma_scalars = snapshot_schedule_scalars(scheduler.sigmas)
    sigma_max_f = sigma_scalars[0]

    # Pick starting step from denoising_strength
    start_step = img2img_start_step(num_inference_steps, denoising_strength)
    start_step = max(0, min(start_step, num_inference_steps - 1))

    noise = torch.randn(init_latents.shape, generator=generator, device=device, dtype=torch.float32)
    latents = scheduler.scale_noise(init_latents.to(device, torch.float32), start_step, noise)

    padding_mask = _prepare_padding_mask(1, latent_h, latent_w, torch.device(device), dtype)

    spectrum = build_output_forecaster(spectrum_params, num_inference_steps - start_step, "Anima")
    # FBCache: two instances (cond/uncond) for the 2-pass CFG. None when inactive/guarded.
    fbcache_cond, fbcache_uncond = _build_anima_fbcache(spectrum_params, spectrum, do_cfg)
    real_transformer = _unwrap_transformer(transformer)
    alignment_kwargs = noise_kwargs(real_transformer, noise)
    if hasattr(real_transformer, "_fbcache"):
        real_transformer._fbcache = None
    packed_cfg = cfg_pair(real_transformer, spectrum_params, cond_embeds, uncond_embeds,
        do_cfg=do_cfg, wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
        reference=style_cfg is not None or bool(style_refs), alignment=alignment_kwargs)
    style_active = style_cfg is not None and style_ref_x0 is not None and style_eps_ref is not None
    total_style_steps = num_inference_steps - start_step
    conditioning = conditioning_schedule.cursor() if conditioning_schedule is not None else None
    sp_i = -1
    for i in range(start_step, num_inference_steps):
        sp_i += 1
        control_step(sp_i, total_style_steps)
        raise_if_cancelled()
        if conditioning is not None and conditioning.advance(sp_i, spectrum, fbcache_cond, fbcache_uncond):
            cond_embeds, uncond_embeds = _apply_prompt_conditioning(
                move_conditioning(conditioning.current, device), nag_wrapper,
                negpip_cond_wrapper, negpip_uncond_transformer, negative_attention_wrapper,
            )
            packed_cfg = cfg_pair(real_transformer, spectrum_params, cond_embeds, uncond_embeds,
                do_cfg=do_cfg, wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
                reference=style_cfg is not None or bool(style_refs), alignment=alignment_kwargs)
        collect_cfg_metrics = callback_requests(
            step_callback, "wants_cfg_metrics", i - start_step, total_style_steps
        )
        timestep = scheduler.get_timestep(i, device=torch.device(device), dtype=torch.float32)
        timestep_batch = timestep.expand(latents.shape[0])

        # Spectrum: forecast the model output (v) on skip steps
        spectrum_skip = spectrum is not None and not spectrum.is_anchor(sp_i)
        if spectrum_skip:
            v = spectrum.forecast(sp_i)
            cfg_metrics = None
        else:
            sigma_now_f = sigma_scalars[i]
            step_cfg = do_cfg and guidance_active(sigma_now_f, advanced_cfg or {})

            if fbcache_cond is not None:
                real_transformer._fbcache = fbcache_cond
                real_transformer._fbcache_step = i

            # Training-free reference-style transfer (see sample_txt2img).
            if style_refs is not None and len(style_refs) > 1:
                active_style_refs = _anima_style_capture_multi(
                    real_transformer, style_refs, sp_i, total_style_steps,
                    sigma_now_f, cond_embeds, padding_mask, timestep_batch, dtype,
                )
                if active_style_refs:
                    from core.inference.reference_style import StyleContext
                    overall_progress = active_style_refs[0][1].step_progress(sp_i, total_style_steps)
                    real_transformer._style_ctx = StyleContext(
                        mode="inject", config=active_style_refs[0][1], refs=active_style_refs,
                        combine_mode=style_combine_mode, progress=overall_progress,
                    )
                else:
                    real_transformer._style_ctx = None
            elif style_active and style_cfg.is_step_active(sp_i, total_style_steps):
                progress = style_cfg.step_progress(sp_i, total_style_steps)
                capture_ctx = _anima_style_capture(
                    real_transformer, style_cfg, style_ref_x0, style_eps_ref,
                    sigma_now_f, progress, cond_embeds, padding_mask, timestep_batch, dtype,
                )
                from core.inference.reference_style import StyleContext
                real_transformer._style_ctx = StyleContext(
                    mode="inject", config=style_cfg, store=capture_ctx.store, progress=progress,
                )
            elif style_active:
                real_transformer._style_ctx = None

            paired = predict_pair(cond_transformer, packed_cfg, latents.to(dtype),
                timestep_batch, padding_mask, spectrum_params) if packed_cfg is not None and step_cfg else None
            if paired is not None:
                v_cond, v_uncond = paired
            else:
                v_cond = cond_transformer(
                    **alignment_kwargs,
                    x=latents.to(dtype), timesteps=timestep_batch, context=cond_embeds["prompt_embeds"],
                    padding_mask=padding_mask,
                    target_input_ids=cond_embeds["t5_input_ids"],
                    target_attention_mask=cond_embeds["t5_attn_mask"],
                    source_attention_mask=cond_embeds["source_mask"],
                )

                if style_active or (style_refs is not None and len(style_refs) > 1):
                    real_transformer._style_ctx = None

                if step_cfg:
                    if fbcache_uncond is not None:
                        real_transformer._fbcache = fbcache_uncond
                        real_transformer._fbcache_step = i
                    v_uncond = uncond_transformer(
                        **alignment_kwargs,
                        x=latents.to(dtype), timesteps=timestep_batch, context=uncond_embeds["prompt_embeds"],
                        padding_mask=padding_mask,
                        target_input_ids=uncond_embeds["t5_input_ids"],
                        target_attention_mask=uncond_embeds["t5_attn_mask"],
                        source_attention_mask=uncond_embeds["source_mask"],
                    )
                else:
                    v_uncond = None

            cfg_conditional = v_cond
            v, _cfg_now, cfg_metrics = _apply_advanced_cfg(
                v_cond, v_uncond, guidance_scale, sigma_now_f, sigma_max_f, advanced_cfg,
                collect_cfg_metrics,
            )

            # --- CFG-decoupled style guidance (Anima) --- see sample_txt2img's
            # matching block for the full derivation/rationale; identical mechanism,
            # only the step-gating denominator differs (total_style_steps, matching
            # this loop's own is_step_active call above).
            if (
                style_active
                and v_uncond is not None
                and style_cfg.style_guidance_scale is not None
                and style_cfg.style_guidance_scale > 0
                and style_cfg.is_step_active(sp_i, total_style_steps)
            ):
                cond_s = v_cond
                real_transformer._style_ctx = None
                if fbcache_cond is not None:
                    real_transformer._fbcache = None
                cond_ns = cond_transformer(
                    **alignment_kwargs,
                    x=latents.to(dtype), timesteps=timestep_batch, context=cond_embeds["prompt_embeds"],
                    padding_mask=padding_mask,
                    target_input_ids=cond_embeds["t5_input_ids"],
                    target_attention_mask=cond_embeds["t5_attn_mask"],
                    source_attention_mask=cond_embeds["source_mask"],
                )
                lam = style_cfg.style_guidance_scale
                if _cfg_now > 1e-6:
                    cfg_conditional = cond_ns
                    cond_rewritten = cond_ns + (lam / _cfg_now) * (cond_s - cond_ns)
                    forced_advanced_cfg = dict(advanced_cfg or {})
                    forced_advanced_cfg["cfg_schedule_type"] = "constant"
                    v, _, cfg_metrics = _apply_advanced_cfg(
                        cond_rewritten, v_uncond, _cfg_now, sigma_now_f, sigma_max_f, forced_advanced_cfg,
                        collect_cfg_metrics,
                    )

            v, cfg_metrics = _finish_initial_cfg(
                v, cfg_conditional, v_uncond, _cfg_now, sigma_now_f,
                sigma_scalars[i + 1] - sigma_scalars[i], advanced_cfg, cfg_metrics)

            if spectrum is not None:
                spectrum.record(sp_i, v)

        callback_step = i - start_step
        callback_total = num_inference_steps - start_step
        pred_x0 = None
        if callback_requests(
            step_callback, "wants_predicted_x0", callback_step, callback_total
        ):
            sigma_now = scheduler.sigmas[i].to(latents.dtype).to(latents.device)
            pred_x0 = latents - sigma_now * v

        latents = scheduler.step(v, i, latents)
        latents, pred_x0 = apply_guides(latents, reference_guides, scheduler, i, pred_x0,
            alignment_kwargs, velocity=v, start_step=start_step, cancelled=raise_if_cancelled)

        if step_callback is not None:
            try:
                report_partition(step_callback, spectrum_params)
                step_callback(callback_step, callback_total, latents, cfg_metrics, pred_x0)
            except Exception as e:
                print(f"[Anima] step_callback raised: {e}")

    if hasattr(real_transformer, "_style_ctx"):
        real_transformer._style_ctx = None
    _cleanup_anima_fbcache(real_transformer, fbcache_cond, fbcache_uncond)

    return latents


@torch.no_grad()
@time_phase("denoise")
@optimized_sampler
@sampling_autocast
@controlled_sampler
@owned_style_banks
def sample_inpaint(
    transformer,
    scheduler: AnimaFlowMatchScheduler,
    init_latents: torch.Tensor,
    mask_latents: torch.Tensor,
    cond_embeds: Dict[str, torch.Tensor],
    uncond_embeds: Optional[Dict[str, torch.Tensor]],
    num_inference_steps: int,
    denoising_strength: float,
    guidance_scale: float,
    generator: torch.Generator,
    device: str,
    dtype: torch.dtype,
    step_callback: Optional[Callable] = None,
    advanced_cfg: Optional[Dict[str, Any]] = None,
    spectrum_params=None,
    nag_transformer=None,
    negpip_uncond_transformer=None,
    conditioning_schedule=None,
    nag_wrapper=None,
    negpip_cond_wrapper=None,
    negative_attention_wrapper=None,
    style_cfg=None,
    style_ref_x0: Optional[torch.Tensor] = None,
    style_eps_ref: Optional[torch.Tensor] = None,
    style_refs: Optional[List[Tuple[Any, torch.Tensor, torch.Tensor]]] = None,
    style_combine_mode: str = "stack",
    timestep_shift: float = GENERATION_DEFAULTS["timestep_shift"],
    schedule_type: str = GENERATION_DEFAULTS["schedule_type"],
    reference_guides=None,
    control_conditions=None,
    boundary_relax: Optional[Dict[str, Any]] = None,
    seam_structure: Optional[Dict[str, Any]] = None,
    soft_edge: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Latent-space inpainting via per-step blending.

    Each step we re-blend the masked region with a freshly-noised reference latent
    so the unmasked region stays close to the original.

    ``nag_transformer`` (optional): routes the CONDITIONAL pass through an
    ``AnimaNAGWrapper`` / ``AnimaNegPipWrapper`` (NAG / NegPip on positive image
    tokens). None => unchanged path.
    ``negpip_uncond_transformer`` (optional): routes the UNCONDITIONAL pass
    through an ``AnimaNegPipWrapper`` (negative prompt's signed V weights).

    ``style_cfg``/``style_ref_x0``/``style_eps_ref`` (optional): training-free
    reference-style transfer -- see ``sample_txt2img``'s docstring.

    ``style_refs``/``style_combine_mode`` (optional, multi-reference): see
    ``sample_txt2img``'s docstring; only consulted when ``style_refs`` has 2+
    entries.
    """
    from .partition_generation import bounded_style_inputs
    style_cfg, style_ref_x0, style_eps_ref, style_refs = bounded_style_inputs(
        _unwrap_transformer(transformer), spectrum_params, style_cfg, style_ref_x0, style_eps_ref, style_refs)
    from .local_refiner import validate_inference
    validate_inference(_unwrap_transformer(transformer), spectrum_params,
        wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
        reference=style_cfg is not None or bool(style_refs))
    cond_transformer = nag_transformer if nag_transformer is not None else transformer
    uncond_transformer = negpip_uncond_transformer if negpip_uncond_transformer is not None else transformer
    from .partition_generation import generation_model, report_partition
    partition_options = dict(cancelled=raise_if_cancelled,
        wrapped=_has_unarmable_wrapper(nag_transformer, nag_wrapper),
        reference=style_cfg is not None or bool(style_refs))
    cond_transformer = generation_model(cond_transformer, spectrum_params, **partition_options)
    uncond_transformer = generation_model(uncond_transformer, spectrum_params, **partition_options)
    from core.inference.custom_sampling import cfg_schedule_peak
    cfg_peak = cfg_schedule_peak(
        guidance_scale if guidance_scale is not None else 1.0, (advanced_cfg or {}).get("cfg_schedule_type", "constant"),
        (advanced_cfg or {}).get("cfg_schedule_min", 1.0),
        (advanced_cfg or {}).get("cfg_schedule_max"),
    )
    from core.inference.initial_cfg import guidance_active, needs_cfg_branch, validate_initial_cfg
    validate_initial_cfg({**(spectrum_params or {}), **(advanced_cfg or {})})
    do_cfg = guidance_scale is not None and needs_cfg_branch(guidance_scale, advanced_cfg or {}) and uncond_embeds is not None
    if init_latents.dim() == 4:
        init_latents = init_latents.unsqueeze(2)
    if mask_latents.dim() == 3:
        mask_latents = mask_latents.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    elif mask_latents.dim() == 4:
        mask_latents = mask_latents.unsqueeze(2)
    # Expand mask to match latent channels for broadcasting
    mask_latents = mask_latents.to(device, torch.float32)

    latent_h = init_latents.shape[-2]
    latent_w = init_latents.shape[-1]
    scheduler.set_timesteps(
        num_inference_steps, device=torch.device(device),
        shift=timestep_shift, schedule_type=schedule_type,
        tokens=_anima_patch_tokens(transformer, latent_h, latent_w),
    )
    _record_anima_schedule(spectrum_params, scheduler)
    sigma_scalars = snapshot_schedule_scalars(scheduler.sigmas)
    sigma_max_f = sigma_scalars[0]

    start_step = img2img_start_step(num_inference_steps, denoising_strength)
    start_step = max(0, min(start_step, num_inference_steps - 1))

    noise = torch.randn(init_latents.shape, generator=generator, device=device, dtype=torch.float32)
    init_latents = init_latents.to(device, torch.float32)
    latents = scheduler.scale_noise(init_latents, start_step, noise)
    relax = _anima_boundary_relax(boundary_relax, mask_latents, init_latents, scheduler, num_inference_steps)
    continuity = _anima_seam_structure(seam_structure, mask_latents, init_latents)

    padding_mask = _prepare_padding_mask(1, latent_h, latent_w, torch.device(device), dtype)

    spectrum = build_output_forecaster(spectrum_params, num_inference_steps - start_step, "Anima")
    # FBCache: two instances (cond/uncond) for the 2-pass CFG. None when inactive/guarded.
    fbcache_cond, fbcache_uncond = _build_anima_fbcache(spectrum_params, spectrum, do_cfg)
    real_transformer = _unwrap_transformer(transformer)
    alignment_kwargs = noise_kwargs(real_transformer, noise)
    if hasattr(real_transformer, "_fbcache"):
        real_transformer._fbcache = None
    packed_cfg = cfg_pair(real_transformer, spectrum_params, cond_embeds, uncond_embeds,
        do_cfg=do_cfg, wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
        reference=style_cfg is not None or bool(style_refs), alignment=alignment_kwargs)
    style_active = style_cfg is not None and style_ref_x0 is not None and style_eps_ref is not None
    total_style_steps = num_inference_steps - start_step
    conditioning = conditioning_schedule.cursor() if conditioning_schedule is not None else None
    sp_i = -1
    for i in range(start_step, num_inference_steps):
        sp_i += 1
        control_step(sp_i, total_style_steps)
        raise_if_cancelled()
        if conditioning is not None and conditioning.advance(sp_i, spectrum, fbcache_cond, fbcache_uncond):
            cond_embeds, uncond_embeds = _apply_prompt_conditioning(
                move_conditioning(conditioning.current, device), nag_wrapper,
                negpip_cond_wrapper, negpip_uncond_transformer, negative_attention_wrapper,
            )
            packed_cfg = cfg_pair(real_transformer, spectrum_params, cond_embeds, uncond_embeds,
                do_cfg=do_cfg, wrapped=nag_transformer is not None or negpip_uncond_transformer is not None,
                reference=style_cfg is not None or bool(style_refs), alignment=alignment_kwargs)
        collect_cfg_metrics = callback_requests(
            step_callback, "wants_cfg_metrics", i - start_step, total_style_steps
        )
        timestep = scheduler.get_timestep(i, device=torch.device(device), dtype=torch.float32)
        timestep_batch = timestep.expand(latents.shape[0])

        # Spectrum: forecast the model output (v) on skip steps
        spectrum_skip = spectrum is not None and not spectrum.is_anchor(sp_i)
        if spectrum_skip:
            v = spectrum.forecast(sp_i)
            cfg_metrics = None
        else:
            sigma_now_f = sigma_scalars[i]
            step_cfg = do_cfg and guidance_active(sigma_now_f, advanced_cfg or {})

            if fbcache_cond is not None:
                real_transformer._fbcache = fbcache_cond
                real_transformer._fbcache_step = i

            # Training-free reference-style transfer (see sample_txt2img).
            if style_refs is not None and len(style_refs) > 1:
                active_style_refs = _anima_style_capture_multi(
                    real_transformer, style_refs, sp_i, total_style_steps,
                    sigma_now_f, cond_embeds, padding_mask, timestep_batch, dtype,
                )
                if active_style_refs:
                    from core.inference.reference_style import StyleContext
                    overall_progress = active_style_refs[0][1].step_progress(sp_i, total_style_steps)
                    real_transformer._style_ctx = StyleContext(
                        mode="inject", config=active_style_refs[0][1], refs=active_style_refs,
                        combine_mode=style_combine_mode, progress=overall_progress,
                    )
                else:
                    real_transformer._style_ctx = None
            elif style_active and style_cfg.is_step_active(sp_i, total_style_steps):
                progress = style_cfg.step_progress(sp_i, total_style_steps)
                capture_ctx = _anima_style_capture(
                    real_transformer, style_cfg, style_ref_x0, style_eps_ref,
                    sigma_now_f, progress, cond_embeds, padding_mask, timestep_batch, dtype,
                )
                from core.inference.reference_style import StyleContext
                real_transformer._style_ctx = StyleContext(
                    mode="inject", config=style_cfg, store=capture_ctx.store, progress=progress,
                )
            elif style_active:
                real_transformer._style_ctx = None

            paired = predict_pair(cond_transformer, packed_cfg, latents.to(dtype),
                timestep_batch, padding_mask, spectrum_params) if packed_cfg is not None and step_cfg else None
            if paired is not None:
                v_cond, v_uncond = paired
            else:
                v_cond = cond_transformer(
                    **alignment_kwargs,
                    x=latents.to(dtype), timesteps=timestep_batch, context=cond_embeds["prompt_embeds"],
                    padding_mask=padding_mask,
                    target_input_ids=cond_embeds["t5_input_ids"],
                    target_attention_mask=cond_embeds["t5_attn_mask"],
                    source_attention_mask=cond_embeds["source_mask"],
                )

                if style_active or (style_refs is not None and len(style_refs) > 1):
                    real_transformer._style_ctx = None

                if step_cfg:
                    if fbcache_uncond is not None:
                        real_transformer._fbcache = fbcache_uncond
                        real_transformer._fbcache_step = i
                    v_uncond = uncond_transformer(
                        **alignment_kwargs,
                        x=latents.to(dtype), timesteps=timestep_batch, context=uncond_embeds["prompt_embeds"],
                        padding_mask=padding_mask,
                        target_input_ids=uncond_embeds["t5_input_ids"],
                        target_attention_mask=uncond_embeds["t5_attn_mask"],
                        source_attention_mask=uncond_embeds["source_mask"],
                    )
                else:
                    v_uncond = None

            cfg_conditional = v_cond
            v, _cfg_now, cfg_metrics = _apply_advanced_cfg(
                v_cond, v_uncond, guidance_scale, sigma_now_f, sigma_max_f, advanced_cfg,
                collect_cfg_metrics,
            )

            # --- CFG-decoupled style guidance (Anima) --- see sample_txt2img's
            # matching block for the full derivation/rationale; identical mechanism,
            # only the step-gating denominator differs (total_style_steps, matching
            # this loop's own is_step_active call above).
            if (
                style_active
                and v_uncond is not None
                and style_cfg.style_guidance_scale is not None
                and style_cfg.style_guidance_scale > 0
                and style_cfg.is_step_active(sp_i, total_style_steps)
            ):
                cond_s = v_cond
                real_transformer._style_ctx = None
                if fbcache_cond is not None:
                    real_transformer._fbcache = None
                cond_ns = cond_transformer(
                    **alignment_kwargs,
                    x=latents.to(dtype), timesteps=timestep_batch, context=cond_embeds["prompt_embeds"],
                    padding_mask=padding_mask,
                    target_input_ids=cond_embeds["t5_input_ids"],
                    target_attention_mask=cond_embeds["t5_attn_mask"],
                    source_attention_mask=cond_embeds["source_mask"],
                )
                lam = style_cfg.style_guidance_scale
                if _cfg_now > 1e-6:
                    cfg_conditional = cond_ns
                    cond_rewritten = cond_ns + (lam / _cfg_now) * (cond_s - cond_ns)
                    forced_advanced_cfg = dict(advanced_cfg or {})
                    forced_advanced_cfg["cfg_schedule_type"] = "constant"
                    v, _, cfg_metrics = _apply_advanced_cfg(
                        cond_rewritten, v_uncond, _cfg_now, sigma_now_f, sigma_max_f, forced_advanced_cfg,
                        collect_cfg_metrics,
                    )

            v, cfg_metrics = _finish_initial_cfg(
                v, cfg_conditional, v_uncond, _cfg_now, sigma_now_f,
                sigma_scalars[i + 1] - sigma_scalars[i], advanced_cfg, cfg_metrics, mask_latents)

            if spectrum is not None:
                spectrum.record(sp_i, v)

        callback_step = i - start_step
        callback_total = num_inference_steps - start_step
        pred_x0 = None
        if callback_requests(
            step_callback, "wants_predicted_x0", callback_step, callback_total
        ):
            sigma_now = scheduler.sigmas[i].to(latents.dtype).to(latents.device)
            pred_x0 = latents - sigma_now * v

        if continuity is not None:
            v = _anima_apply_seam_structure(continuity, latents, v, sigma_scalars[i], i / num_inference_steps)
        latents = scheduler.step(v, i, latents)
        latents, pred_x0 = apply_guides(latents, reference_guides, scheduler, i, pred_x0,
            alignment_kwargs, velocity=v, start_step=start_step, cancelled=raise_if_cancelled)
        if reference_guides and "alignment_noise" in alignment_kwargs:
            alignment_kwargs["alignment_noise"] = mask_latents*alignment_kwargs["alignment_noise"] + (1-mask_latents)*noise

        # Re-blend unmasked region with a noised version of the original
        blend_mask = mask_latents
        if relax is not None:
            from core.inference.custom_sampling import _bdr_omega
            omega = _bdr_omega(sigma_scalars[i], relax["sigma_F"], relax["sigma_E"])
            if omega > 0.0:
                blend_mask = mask_latents + (1 - mask_latents) * (min(relax["strength"] * omega, 1.0) * relax["b"])
        if soft_edge is not None:
            # A band cell joins the repainted region once the noise is below its value times the release ceiling.
            ceiling = min(sigma_scalars[start_step], soft_edge["max_sigma"])
            released = (soft_edge["map"] > 0) & (soft_edge["map"] * ceiling >= sigma_scalars[i + 1])
            blend_mask = torch.maximum(blend_mask, released.to(blend_mask))
        if i + 1 < num_inference_steps:
            sigma_next = scheduler.sigmas[i + 1].to(latents.dtype).to(latents.device)
            reference_noisy = (1 - sigma_next) * init_latents + sigma_next * noise
            latents = blend_mask * latents + (1 - blend_mask) * reference_noisy
        else:
            latents = blend_mask * latents + (1 - blend_mask) * init_latents

        # For inpaint preview, also blend pred_x0 with the known regions so the
        # preview reflects the inpainted area against the original image.
        preview_pred_x0 = None
        if pred_x0 is not None:
            preview_pred_x0 = mask_latents * pred_x0 + (1 - mask_latents) * init_latents

        if step_callback is not None:
            try:
                report_partition(step_callback, spectrum_params)
                step_callback(callback_step, callback_total, latents, cfg_metrics, preview_pred_x0)
            except Exception as e:
                print(f"[Anima] step_callback raised: {e}")

    if hasattr(real_transformer, "_style_ctx"):
        real_transformer._style_ctx = None
    _cleanup_anima_fbcache(real_transformer, fbcache_cond, fbcache_uncond)
    return latents


def make_mask_latents(mask_image: Image.Image, latent_h: int, latent_w: int,
                      device: str, dtype: torch.dtype) -> torch.Tensor:
    """Convert a PIL mask image to a [1, 1, 1, latent_h, latent_w] tensor in [0, 1].

    White (255) = paint, Black (0) = preserve.
    """
    mask = mask_image.convert("L").resize((latent_w, latent_h), Image.NEAREST)
    arr = np.array(mask, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device, dtype)
    return t  # [1, 1, 1, H, W]
