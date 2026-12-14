"""Standalone generation ops for MiniT2I (pixel-space, no VAE).

Flow matching with x0 prediction: t in [0,1] (t=1 data, t=0 noise),
x_t = image*t + noise*(1-t), noise = randn*noise_scale (2.0). The model predicts
x0; the Euler velocity is v=(x0-x)/clamp(1-t,0.05); x += v*dt. CFG supports a
negative prompt (uncond = neg-prompt branch) or mask-zeroed pure-uncond fallback.
Arbitrary resolution (multiples of 16) is supported by the generalized MMJiT.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from typing import List, Optional

import numpy as np
import torch
from core.inference.prompt_embedding_cache import move_conditioning
from core.inference.schedule_utils import snapshot_schedule_scalars
from core.inference.generation_timing import time_phase
from core.inference.spectrum_forecaster import build_output_forecaster
from core.models.components.image_noise_context import noise_scope
from PIL import Image

NOISE_SCALE = 2.0
GRID_ALIGN = 16  # patch_size


def align_to_grid(value: int, align: int = GRID_ALIGN) -> int:
    if value <= 0:
        return align
    return max(align, round(value / align) * align)


def normalize_resolution(width: int, height: int, *, align: int = GRID_ALIGN) -> tuple[int, int]:
    return align_to_grid(width, align), align_to_grid(height, align)


@torch.no_grad()
@time_phase("text_encode")
def encode_prompt(text_encoder, tokenizer, prompt, prompt_length: int, device):
    """FLAN-T5 encode -> (last_hidden_state [B,L,1024], attention_mask [B,L])."""
    if isinstance(prompt, str):
        prompt = [prompt]
    toks = tokenizer(
        prompt, return_tensors="pt", padding="max_length", truncation=True, max_length=prompt_length,
    )
    input_ids = toks.input_ids.to(device)
    attn = toks.attention_mask.to(device)
    out = text_encoder(input_ids=input_ids, attention_mask=attn).last_hidden_state
    return out, attn


def image_to_tensor(image: Image.Image, height: int, width: int, device, dtype) -> torch.Tensor:
    """PIL -> normalized [-1,1] RGB tensor [1,3,H,W]."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((width, height), Image.LANCZOS)
    arr = np.asarray(image).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)


def tensor_to_image(x: torch.Tensor, color_flatten_strength: int = 0) -> Image.Image:
    """[-1,1] RGB tensor [1,3,H,W] -> PIL. Optional post-decode chroma smoothing."""
    x = x.clamp(-1, 1)
    if color_flatten_strength and color_flatten_strength > 0:
        from core.inference.color_flatten import flatten_chroma
        x = flatten_chroma((x + 1.0) / 2.0, color_flatten_strength) * 2.0 - 1.0
    arr = (x[0] * 127.5 + 128.0).clamp(0, 255).permute(1, 2, 0).to(device="cpu", dtype=torch.uint8).numpy()
    return Image.fromarray(arr)


def prepare_noise(height, width, device, dtype, seed: Optional[int] = None,
                  channels: int = 3, noise_scale: float = NOISE_SCALE) -> torch.Tensor:
    """Random start tensor [1, channels, height, width] * noise_scale.

    Pixel space: channels=3, noise_scale=2 (default), height/width = image dims.
    Latent space: channels=VAE latent channels, noise_scale=1, height/width = latent
    dims (image // vae_scale_factor).
    """
    gen = None
    if seed is not None and seed >= 0:
        gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(1, channels, height, width, generator=gen, device=device, dtype=dtype) * noise_scale


@torch.no_grad()
def vae_encode_image(vae, image: Image.Image, height: int, width: int, device, dtype) -> torch.Tensor:
    """PIL -> normalized VAE latent [1, C, H/8, W/8] (for latent-space MiniT2I)."""
    from core.models.components.vae_registry import normalize
    px = image_to_tensor(image, height, width, device, dtype)  # [1,3,H,W] in [-1,1]
    sample = vae.encode(px).latent_dist.sample()
    # Spec-free: the method is observed off the VAE, so a swapped one that
    # normalises per channel or through a BatchNorm is handled too (design §8.4).
    return normalize(sample, vae)


@torch.no_grad()
@time_phase("vae_decode")
def vae_decode_latent(vae, latent: torch.Tensor, color_flatten_strength: int = 0) -> Image.Image:
    """Normalized VAE latent [1, C, h, w] -> PIL image."""
    from core.models.components.vae_registry import denormalize
    sample = denormalize(latent.to(vae.dtype), vae)
    img = vae.decode(sample).sample  # [1,3,H,W] in ~[-1,1]
    return tensor_to_image(img.float(), color_flatten_strength=color_flatten_strength)


@torch.no_grad()
def prepare_style_reference(vae, style_image: Image.Image, height: int, width: int, device, dtype,
                            is_latent: bool, channels: int, noise_scale: float, seed: Optional[int] = None):
    """Build the (fixed) reference x0 + reference noise pair for training-free style
    transfer, encoded the SAME way MiniT2I consumes images: pixel-space checkpoints
    (default, ``is_latent=False``) get the raw normalized-[-1,1] RGB pixel tensor
    (``image_to_tensor``); the optional latent-VAE variant (``is_latent=True``) gets a
    normalized VAE latent (``vae_encode_image``). Both are returned at the SAME spatial
    resolution as the target (``height``/``width`` already resolved to pixel or latent
    dims by the caller). The reference noise is drawn ONCE per generation (not per step)
    with a seed offset decorrelated from -- but reproducible alongside -- the main
    generation seed (mirrors Krea2/Z-Image's ``prepare_style_reference``); re-drawing
    fresh noise every step would make the reference K/V flicker step to step."""
    if is_latent:
        ref_x0 = vae_encode_image(vae, style_image, height, width, device, dtype)
    else:
        ref_x0 = image_to_tensor(style_image, height, width, device, dtype)
    ref_seed = None if seed is None or seed < 0 else (int(seed) + 991) % (2**32)
    eps_ref = prepare_noise(ref_x0.shape[-2], ref_x0.shape[-1], device, dtype, ref_seed,
                            channels=channels, noise_scale=noise_scale)
    return ref_x0, eps_ref


@torch.no_grad()
def _predict_x0_style_step(net, x, t, text, mask, neg_text, neg_mask, cfg_scale, cfg_interval,
                           style_cfg, style_ref_x0, style_eps_ref, step_idx, num_steps, t_val, call_target=None):
    """One style-active x0-prediction step: bypasses ``_predict_x0_cfg``'s BATCHED
    ``[cond, uncond]`` forward for this step entirely -- capture forward (style
    reference re-noised to the CURRENT ``t``, using the SAME ``x_t = image*t +
    noise*(1-t)`` convention this module's own img2img/inpaint noising uses) stashes
    post-RoPE image-token Q/K/V per joint block; the COND forward then reads/injects
    them; the UNCOND forward (when CFG is active) is ALWAYS run with the style
    context disarmed (untouched) -- mirrors Krea2/FLUX.2/Z-Image's two-pass wiring.
    ``net`` must be the RAW MMJiT (NOT a NAG/NegPip wrapper): style transfer is
    mutually exclusive with NAG/NegPip for the generation (see
    ``pipeline_backends/minit2i.py``'s style gating), so bypassing the wrapper here is
    intentional, not a shortcut. The final CFG blend (``uncond + (cond-uncond)*cfg_scale``)
    is the SAME x0-prediction convention as ``_predict_x0_cfg`` -- re-noising the
    (fixed) reference to the step's noise level only changes what the model SEES as
    input, it does not change what the model predicts (x0) or how the blend combines
    cond/uncond x0 estimates.

    CFG-decoupled style guidance (``style_cfg.style_guidance_scale``, lambda):
    disabled by default (None/<=0) -- this is the untouched byte-identical path
    above. When enabled (>0) AND CFG is active this step (``use_cfg``, i.e. an
    ``uncond`` is actually computed below), one EXTRA cond forward is run with
    style disarmed (identical ``x``/``t``/``text``/``mask`` conditioning, just no
    style injection) to get ``cond_ns``; ``cond`` is then rewritten to
    ``cond_ns + (lambda/cfg_scale)*(cond_s - cond_ns)`` so the UNCHANGED shared
    CFG blend below reproduces the style-guidance target in x0-space:
      uncond + cfg_scale*(cond_ns-uncond) + lambda*(cond_s-cond_ns)
    -- prompt guidance stays at cfg_scale, style strength is lambda, decoupled
    from cfg (same derivation as the SDXL/Anima prototypes, just applied to the
    x0 quantity this loop's CFG blend actually operates on, not epsilon/velocity).
    """
    from core.inference.reference_style import StyleContext
    from core.inference.style_minit2i import set_minit2i_style_context

    use_cfg = (cfg_scale != 1.0) and (cfg_interval[0] <= t_val <= cfg_interval[1])
    predict = net if call_target is None else call_target
    progress = style_cfg.step_progress(step_idx, num_steps)

    ref_input = (style_ref_x0 * t_val + style_eps_ref * (1.0 - t_val)).to(x.dtype)

    try:
        capture_ctx = StyleContext(mode="capture", config=style_cfg, progress=progress)
        set_minit2i_style_context(net, capture_ctx)
        with noise_scope(style_eps_ref):
            predict(ref_input, t, text, mask)

        inject_ctx = StyleContext(mode="inject", config=style_cfg, store=capture_ctx.store, progress=progress)
        set_minit2i_style_context(net, inject_ctx)
        cond = predict(x, t, text, mask)
    finally:
        set_minit2i_style_context(net, None)

    if not use_cfg:
        return cond

    if neg_text is not None:
        u_text, u_mask = neg_text, neg_mask
    else:
        u_text, u_mask = text, torch.zeros_like(mask)
    uncond = predict(x, t, u_text, u_mask)

    # --- CFG-decoupled style guidance (MiniT2I) --- see docstring above. Style
    # context is already disarmed (the `finally` above set it to None on every
    # double block), so this extra forward is a plain no-style cond pass.
    lam = style_cfg.style_guidance_scale
    if lam is not None and lam > 0 and cfg_scale > 1e-6:
        cond_s = cond
        cond_ns = predict(x, t, text, mask)
        cond = cond_ns + (lam / cfg_scale) * (cond_s - cond_ns)

    return uncond + (cond - uncond) * cfg_scale


@torch.no_grad()
def _predict_x0_style_step_multi(net, x, t, text, mask, neg_text, neg_mask, cfg_scale, cfg_interval,
                                 style_refs, style_combine_mode, step_idx, num_steps, t_val, call_target=None):
    """Multi-reference (N>1) variant of ``_predict_x0_style_step``: one capture
    forward PER reference (each with its OWN ``StyleTransferConfig`` -- block_range,
    strengths, freq curve, step gating -- skipped if not step-active THIS step,
    mirroring the single-ref ``is_step_active`` gate applied per-ref instead of
    globally), then a SINGLE ``StyleContext(mode="inject", refs=...)`` for the
    conditional forward. When no ref is active this step, ``cond`` falls back to a
    plain (style-disarmed) forward -- mathematically identical to what
    ``_predict_x0_cfg`` would compute for this step, just as two separate
    forwards instead of one batched pass (a performance detail only, matching the
    same tradeoff the single-ref ``_predict_x0_style_step`` already makes). The
    UNCOND forward (when CFG is active) is ALWAYS run with the style context
    disarmed (untouched), same as ``_predict_x0_style_step``.

    ``_euler_run`` routes ``len(style_refs) <= 1`` through the untouched
    single-ref ``_predict_x0_style_step`` path instead, so this function is only
    ever reached for 2+ refs."""
    from core.inference.reference_style import StyleContext
    from core.inference.style_minit2i import set_minit2i_style_context

    use_cfg = (cfg_scale != 1.0) and (cfg_interval[0] <= t_val <= cfg_interval[1])
    predict = net if call_target is None else call_target

    try:
        active_refs = []
        for cfg_i, x0_i, eps_i in style_refs:
            if not cfg_i.is_step_active(step_idx, num_steps):
                continue
            progress_i = cfg_i.step_progress(step_idx, num_steps)
            ref_input_i = (x0_i * t_val + eps_i * (1.0 - t_val)).to(x.dtype)
            capture_ctx_i = StyleContext(mode="capture", config=cfg_i, progress=progress_i)
            set_minit2i_style_context(net, capture_ctx_i)
            with noise_scope(eps_i):
                predict(ref_input_i, t, text, mask)
            active_refs.append((capture_ctx_i.store, cfg_i))

        if active_refs:
            overall_progress = active_refs[0][1].step_progress(step_idx, num_steps)
            inject_ctx = StyleContext(
                mode="inject", config=active_refs[0][1], refs=active_refs,
                combine_mode=style_combine_mode, progress=overall_progress,
            )
            set_minit2i_style_context(net, inject_ctx)
        else:
            set_minit2i_style_context(net, None)
        cond = predict(x, t, text, mask)
    finally:
        set_minit2i_style_context(net, None)

    if not use_cfg:
        return cond

    if neg_text is not None:
        u_text, u_mask = neg_text, neg_mask
    else:
        u_text, u_mask = text, torch.zeros_like(mask)
    uncond = predict(x, t, u_text, u_mask)
    return uncond + (cond - uncond) * cfg_scale


@torch.no_grad()
def _unwrap_minit2i_net(transformer):
    """Return the raw MMJiT net (whose forward reads _fbcache) from the call target.

    The call target is either the raw MiniT2IMMJiTModel (``.model.net`` == MMJiT) or a
    NAG/NegPip wrapper (``.net`` == the same MMJiT). This is the same object block swap's
    _block_offloader is attached to, so _fbcache / _fbcache_step must live here too."""
    net = getattr(transformer, "net", None)
    if net is not None and hasattr(net, "double_blocks"):
        return net
    model = getattr(transformer, "model", None)
    if model is not None:
        net = getattr(model, "net", None)
        if net is not None and hasattr(net, "double_blocks"):
            return net
    return None


def _build_minit2i_fbcache(net, spectrum, spectrum_params, style_active: bool = False):
    """Build a FirstBlockCache for the MiniT2I denoise loop, or None.

    MiniT2I runs ONE BATCHED transformer forward per step (cond+uncond concatenated in
    _predict_x0_cfg; NAG expands the batch inside a single forward too), so a SINGLE
    FirstBlockCache instance is correct. Negative attention routing runs the CFG pair as two
    forwards and keeps one instance per branch. Mutually exclusive with:
      (a) Spectrum -- both target the same trajectory redundancy; combining compounds error.
      (b) Block Swap -- a cache hit skips double_blocks[1:], desyncing the swap rotation
          (the offloader expects every block to run each step).
      (c) Style transfer -- a cache hit ALSO skips double_blocks[1:], which would desync
          the per-block style capture/inject store across steps (mirrors Z-Image/FLUX.2).
    Runs only when ALL are off. Ensures no stale cache leaks in either way."""
    from core.inference.fbcache import build_fbcache, fbcache_active
    if net is not None and hasattr(net, "_fbcache"):
        net._fbcache = None
    if spectrum_params is None or not fbcache_active(spectrum_params):
        return None
    if net is None:
        print("[FBCache] MiniT2I disabled: could not locate MMJiT net on call target")
        return None
    block_swap_on = bool(spectrum_params.get("enable_block_swap", False)) and \
        int(spectrum_params.get("blocks_to_swap", 0)) > 0
    if spectrum is not None:
        print("[FBCache] MiniT2I disabled: Spectrum is enabled (same redundancy target)")
        return None
    if style_active:
        print("[FBCache] MiniT2I disabled: Style transfer is enabled (block skip desyncs the per-block style store)")
        return None
    if block_swap_on or getattr(net, "_block_offloader", None) is not None:
        print("[FBCache] MiniT2I disabled: Block Swap is enabled (block skip desyncs rotation)")
        return None
    return build_fbcache(spectrum_params, label="MiniT2I")


def _cleanup_minit2i_fbcache(net, fbcache):
    """Detach FBCache state so it never leaks into a later forward / generation."""
    if fbcache is not None:
        print(f"[FBCache] MiniT2I summary: {fbcache.n_hits} hit(s), {fbcache.n_miss} miss(es)")
    if net is not None:
        if hasattr(net, "_fbcache"):
            net._fbcache = None
        if hasattr(net, "_fbcache_step"):
            net._fbcache_step = None


def _routed_forward(transformer, net, routed, banks, positive, x, t, text, mask):
    """One CFG branch as its own forward; only the positive one is routed."""
    if banks is not None:
        net._fbcache = banks[positive]
    with routed.armed(net) if positive else nullcontext():
        return transformer(x, t, text, mask)


def _predict_x0_cfg(transformer, x, t, text, mask, neg_text, neg_mask, cfg_scale, cfg_interval, t_val,
                    negative_attention=None, net=None, fbcache_banks=None):
    """CFG x0 prediction. neg_* may be None -> mask-zeroed pure uncond.

    ``negative_attention`` (a ``negative_attention.RoutedText``) routes the positive branch;
    the unconditional branch is then the mask-zeroed empty prompt.
    """
    use_cfg = (cfg_scale != 1.0) and (cfg_interval[0] <= t_val <= cfg_interval[1])
    if negative_attention is not None:
        # Routed rows carry extra text tokens, so the CFG pair runs as two forwards.
        branch = partial(_routed_forward, transformer, net, negative_attention, fbcache_banks)
        cond = branch(True, x, t, text, mask)
        if not use_cfg:
            return cond
        uncond = branch(False, x, t, text, torch.zeros_like(mask))
        return uncond + (cond - uncond) * cfg_scale
    if not use_cfg:
        return transformer(x, t, text, mask)

    if neg_text is not None:
        u_text, u_mask = neg_text, neg_mask
    else:
        u_text, u_mask = text, torch.zeros_like(mask)
    # Batched cond+uncond pass.
    xx = torch.cat([x, x], dim=0)
    tt = torch.cat([t, t], dim=0)
    yy = torch.cat([text, u_text], dim=0)
    mm = torch.cat([mask, u_mask], dim=0)
    out = transformer(xx, tt, yy, mm)
    cond, uncond = out[:1], out[1:]
    return uncond + (cond - uncond) * cfg_scale


def edit_start_step(timesteps, strength):
    t_start = max(0.0, min(1.0, 1.0 - float(strength)))
    index = int((timesteps <= t_start).sum().item()) - 1
    return max(0, min(index, len(timesteps) - 2))


@torch.no_grad()
def _euler_run(transformer, x, ts, text, mask, neg_text, neg_mask, cfg_scale, cfg_interval,
               start_idx=0, progress_callback=None, mask_latent=None, init_image=None, fixed_noise=None,
               clamp_output=True, spectrum_params=None,
               style_cfg=None, style_ref_x0=None, style_eps_ref=None,
               style_refs=None, style_combine_mode="stack", alignment_noise=None,
               conditioning_schedule=None, nag_wrapper=None, negpip_wrapper=None,
               negative_attention=None):
    """Shared Euler loop from ts[start_idx] -> 1.

    ``negative_attention`` (``core.models.minit2i.negative_attention.RoutedText``) routes the
    Negative Prompt through attention: it holds the segment's negative and NegPip rows,
    ``neg_text`` must be None, and schedule segments update it in place.

    Returns the final tensor. clamp_output=True clamps to [-1,1] (pixel RGB);
    latent-space callers pass clamp_output=False (latents are not bounded to [-1,1]).
    If mask_latent/init_image/fixed_noise are given (inpaint), the kept region is
    pinned to the noised init each step.

    Training-free reference-style transfer (``style_cfg`` is a
    ``core.inference.reference_style.StyleTransferConfig``, non-None only when a style
    reference is attached, built by ``pipeline_backends/minit2i.py``'s
    ``_minit2i_style_config``): the style-patched double blocks (see
    ``core.inference.style_minit2i``) are installed ONCE for the whole loop (not
    per-step -- installing/restoring per step would be wasteful and the patch is a
    no-op via ``_style_ctx=None`` when a step isn't style-active), and at each
    ``style_cfg.is_step_active`` step the BATCHED ``_predict_x0_cfg`` fast path is
    bypassed in favor of ``_predict_x0_style_step``'s separate capture/cond/uncond
    forwards. FBCache is disabled for the whole loop whenever style is active (see
    ``_build_minit2i_fbcache``). Uninstalled in a ``finally`` so a raised exception
    mid-loop never leaves the style patch (or a stale ``_style_ctx``) installed on the
    net for a later, non-style generation.

    ``style_refs`` (optional, multi-reference): a list of ``(StyleTransferConfig,
    ref_x0, ref_eps)`` triples, one per reference image, each keeping its OWN
    config (block_range, strengths, freq curve, step gating). Only consulted
    when it has 2+ entries -- ``len(style_refs) <= 1`` is intentionally NOT
    specially handled here (callers route that case through the ``style_cfg``/
    ``style_ref_x0``/``style_eps_ref`` single-ref path instead so the exact
    pre-multi-ref code executes byte-identically). ``style_combine_mode``
    selects how the N refs combine ("stack" or "common_concept", see
    ``core.inference.reference_style.inject_kv_multi``).
    """
    from core.inference.cancellation import raise_if_cancelled
    n = len(ts) - 1
    total = n - start_idx
    timestep_scalars = snapshot_schedule_scalars(ts)
    spectrum = build_output_forecaster(spectrum_params or {}, total, "MiniT2I")
    style_active = style_cfg is not None and style_ref_x0 is not None and style_eps_ref is not None
    style_multi_active = style_refs is not None and len(style_refs) > 1
    style_any_active = style_active or style_multi_active
    # FBCache: one instance (batched CFG), one per branch when routing. None when inactive/guarded (Spectrum/Block Swap/Style).
    _fb_net = _unwrap_minit2i_net(transformer)
    if negative_attention is not None:
        from core.models.minit2i.negative_attention import validate
        validate(_fb_net, nag=nag_wrapper is not None, style=style_any_active,
                 negpip_wrapper=negpip_wrapper is not None)
        if neg_text is not None:
            raise ValueError("MiniT2I negative attention routing uses the empty prompt as CFG's unconditional branch")
    fbcache = _build_minit2i_fbcache(_fb_net, spectrum, spectrum_params, style_active=style_any_active)
    if fbcache is not None and _fb_net is not None:
        _fb_net._fbcache = fbcache
    # Routed and plain forwards never share a first-block cache.
    fbcache_banks = None
    if negative_attention is not None and fbcache is not None:
        from core.inference.fbcache import build_fbcache
        fbcache_banks = {True: fbcache, False: build_fbcache(spectrum_params, label="MiniT2I")}
    uncond_fbcache = None if fbcache_banks is None else fbcache_banks[False]

    _style_saved = None
    if style_any_active:
        if _fb_net is None:
            print("[Style] MiniT2I disabled: could not locate MMJiT net on call target")
            style_active = False
            style_multi_active = False
        else:
            from core.inference.style_minit2i import install_minit2i_style_blocks
            _style_saved = install_minit2i_style_blocks(_fb_net)

    conditioning = conditioning_schedule.cursor() if conditioning_schedule is not None else None
    _noise_context = noise_scope(alignment_noise)
    _noise_context.__enter__()
    try:
        for j, i in enumerate(range(start_idx, n)):
            raise_if_cancelled()
            if conditioning is not None and conditioning.advance(j, spectrum, fbcache, uncond_fbcache):
                (text, mask, neg_text, neg_mask, nag_text, nag_mask), weights = move_conditioning(
                    conditioning.current, x.device,
                )
                if negative_attention is not None:
                    negative_attention.update(neg_text, neg_mask, weights)
                    neg_text = neg_mask = None
                if nag_wrapper is not None:
                    nag_wrapper.nag_neg_text, nag_wrapper.nag_neg_mask = nag_text, nag_mask
                if negpip_wrapper is not None:
                    (negpip_wrapper.pos_weights, negpip_wrapper.neg_weights,
                     negpip_wrapper.nag_neg_weights) = weights or (None, None, None)
            t0 = ts[i]
            t1 = ts[i + 1]
            t = t0.expand(1).to(x.dtype)
            t_val = timestep_scalars[i]
            from core.inference.custom_sampling import calculate_dynamic_cfg
            cfg_params = spectrum_params or {}
            cfg_now = calculate_dynamic_cfg(
                sigma=1.0 - j / max(total - 1, 1),
                sigma_max=1.0,
                cfg_base=float(cfg_scale),
                cfg_schedule_type=str(cfg_params.get("cfg_schedule_type", "constant")),
                cfg_schedule_min=float(cfg_params.get("cfg_schedule_min", 1.0) or 1.0),
                cfg_schedule_max=cfg_params.get("cfg_schedule_max"),
                cfg_schedule_power=float(cfg_params.get("cfg_schedule_power", 2.0) or 2.0),
                denoise_progress=j / max(total - 1, 1),
            )
            spectrum_skip = spectrum is not None and not spectrum.is_anchor(j)
            if spectrum_skip:
                pred_x0 = spectrum.forecast(j)
            elif style_multi_active:
                # Multi-reference (N>1): each ref's own capture + StyleContext
                # holding the full ``refs`` list. len(style_refs) <= 1 is NEVER
                # routed here by the caller (see docstring) so this branch does
                # not affect single-ref behavior at all.
                pred_x0 = _predict_x0_style_step_multi(
                    _fb_net, x, t, text, mask, neg_text, neg_mask, cfg_now, cfg_interval,
                    style_refs, style_combine_mode, j, total, t_val,
                    call_target=transformer,
                )
                if spectrum is not None:
                    spectrum.record(j, pred_x0)
            elif style_active and style_cfg.is_step_active(j, total):
                pred_x0 = _predict_x0_style_step(
                    _fb_net, x, t, text, mask, neg_text, neg_mask, cfg_now, cfg_interval,
                    style_cfg, style_ref_x0, style_eps_ref, j, total, t_val,
                    call_target=transformer,
                )
                if spectrum is not None:
                    spectrum.record(j, pred_x0)
            else:
                # FBCache: hand the net the current step index (mirrors _block_offloader attach).
                if fbcache is not None and _fb_net is not None:
                    _fb_net._fbcache_step = j
                pred_x0 = _predict_x0_cfg(
                    transformer, x, t, text, mask, neg_text, neg_mask,
                    cfg_now, cfg_interval, t_val,
                    negative_attention=negative_attention, net=_fb_net, fbcache_banks=fbcache_banks,
                )
                if spectrum is not None:
                    spectrum.record(j, pred_x0)
            v = (pred_x0 - x) / (1.0 - t0).clamp_min(0.05)
            x = x + v * (t1 - t0)
            if mask_latent is not None:
                known = init_image * t1 + fixed_noise * (1.0 - t1)
                x = mask_latent * x + (1.0 - mask_latent) * known
            if progress_callback is not None:
                progress_callback(j, total, x.detach(), None, pred_x0.detach())
    finally:
        _noise_context.__exit__(None, None, None)
        if _style_saved is not None:
            from core.inference.style_minit2i import restore_minit2i_style_blocks
            restore_minit2i_style_blocks(_fb_net, _style_saved)
        _cleanup_minit2i_fbcache(_fb_net, fbcache)
        if uncond_fbcache is not None:
            _cleanup_minit2i_fbcache(_fb_net, uncond_fbcache)
    return x.clamp(-1, 1) if clamp_output else x


@torch.no_grad()
@time_phase("denoise")
def denoise_loop(transformer, text, mask, height, width, num_inference_steps, cfg_scale,
                 cfg_interval, device, dtype, seed=None, neg_text=None, neg_mask=None,
                 progress_callback=None, channels: int = 3, noise_scale: float = NOISE_SCALE,
                 clamp_output: bool = True, spectrum_params=None,
                 style_cfg=None, style_ref_x0=None, style_eps_ref=None,
                 style_refs=None, style_combine_mode="stack",
                 conditioning_schedule=None, nag_wrapper=None, negpip_wrapper=None, negative_attention=None):
    """txt2img: start from pure noise, integrate t:0->1.

    Pixel: channels=3, noise_scale=2, height/width = image dims, clamp_output=True.
    Latent: channels=C, noise_scale=1, height/width = latent dims, clamp_output=False.
    """
    x = prepare_noise(height, width, device, dtype, seed, channels=channels, noise_scale=noise_scale)
    from core.inference.initial_noise import perturb
    x = perturb(x, scale=noise_scale)
    ts = torch.linspace(0.0, 1.0, num_inference_steps + 1, device=device, dtype=dtype)
    return _euler_run(transformer, x, ts, text, mask, neg_text, neg_mask, cfg_scale, cfg_interval,
                      progress_callback=progress_callback, clamp_output=clamp_output, spectrum_params=spectrum_params,
                      alignment_noise=x,
                      style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                      style_refs=style_refs, style_combine_mode=style_combine_mode,
                      conditioning_schedule=conditioning_schedule,
                      nag_wrapper=nag_wrapper, negpip_wrapper=negpip_wrapper,
                      negative_attention=negative_attention)


@torch.no_grad()
@time_phase("denoise")
def denoise_loop_img2img(transformer, init_image, denoising_strength, text, mask, num_inference_steps,
                         cfg_scale, cfg_interval, device, dtype, seed=None, neg_text=None, neg_mask=None,
                         progress_callback=None, noise_scale: float = NOISE_SCALE, clamp_output: bool = True, spectrum_params=None,
                         style_cfg=None, style_ref_x0=None, style_eps_ref=None,
                         style_refs=None, style_combine_mode="stack",
                         conditioning_schedule=None, nag_wrapper=None, negpip_wrapper=None, negative_attention=None):
    """img2img (SDEdit): start at t_start = 1 - strength with the noised init.

    init_image is the working tensor: pixel RGB [1,3,H,W] or (latent) a normalized
    VAE latent [1,C,h,w]. channels/noise scale follow init_image / noise_scale.
    """
    ts = torch.linspace(0.0, 1.0, num_inference_steps + 1, device=device, dtype=dtype)
    start_idx = edit_start_step(ts, denoising_strength)
    noise = prepare_noise(init_image.shape[-2], init_image.shape[-1], device, dtype, seed,
                          channels=init_image.shape[1], noise_scale=noise_scale)
    ti = ts[start_idx]
    x = init_image.to(dtype) * ti + noise * (1.0 - ti)
    return _euler_run(transformer, x, ts, text, mask, neg_text, neg_mask, cfg_scale, cfg_interval,
                      start_idx=start_idx, progress_callback=progress_callback, clamp_output=clamp_output, spectrum_params=spectrum_params,
                      alignment_noise=noise,
                      style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                      style_refs=style_refs, style_combine_mode=style_combine_mode,
                      conditioning_schedule=conditioning_schedule,
                      nag_wrapper=nag_wrapper, negpip_wrapper=negpip_wrapper,
                      negative_attention=negative_attention)


def prepare_mask(mask_image: Image.Image, height, width, device, dtype) -> torch.Tensor:
    """PIL mask (white=inpaint) -> [1,1,H,W] in {0,1}-ish, broadcast over channels."""
    m = mask_image.convert("L").resize((width, height), Image.NEAREST)
    arr = np.asarray(m).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, None].to(device=device, dtype=dtype)


@torch.no_grad()
@time_phase("denoise")
def denoise_loop_inpaint(transformer, init_image, mask_latent, denoising_strength, text, mask,
                         num_inference_steps, cfg_scale, cfg_interval, device, dtype, seed=None,
                         neg_text=None, neg_mask=None, progress_callback=None,
                         noise_scale: float = NOISE_SCALE, clamp_output: bool = True, spectrum_params=None,
                         style_cfg=None, style_ref_x0=None, style_eps_ref=None,
                         style_refs=None, style_combine_mode="stack",
                         conditioning_schedule=None, nag_wrapper=None, negpip_wrapper=None, negative_attention=None):
    """inpaint (repaint): keep non-masked pixels pinned to the noised init each step.

    init_image is the working tensor (pixel RGB or normalized VAE latent); mask_latent
    must be at the same spatial resolution (1 = regenerate, 0 = keep).
    """
    ts = torch.linspace(0.0, 1.0, num_inference_steps + 1, device=device, dtype=dtype)
    start_idx = edit_start_step(ts, denoising_strength)
    fixed_noise = prepare_noise(init_image.shape[-2], init_image.shape[-1], device, dtype, seed,
                                channels=init_image.shape[1], noise_scale=noise_scale)
    ti = ts[start_idx]
    init_image = init_image.to(dtype)
    x = init_image * ti + fixed_noise * (1.0 - ti)
    return _euler_run(transformer, x, ts, text, mask, neg_text, neg_mask, cfg_scale, cfg_interval,
                      start_idx=start_idx, progress_callback=progress_callback,
                      mask_latent=mask_latent, init_image=init_image, fixed_noise=fixed_noise,
                      alignment_noise=fixed_noise,
                      clamp_output=clamp_output, spectrum_params=spectrum_params,
                      style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                      style_refs=style_refs, style_combine_mode=style_combine_mode,
                      conditioning_schedule=conditioning_schedule,
                      nag_wrapper=nag_wrapper, negpip_wrapper=negpip_wrapper,
                      negative_attention=negative_attention)
