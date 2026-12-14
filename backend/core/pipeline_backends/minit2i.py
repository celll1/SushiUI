from typing import Dict, Any, Optional, List, Callable
from PIL import Image
import torch
import json
import os
import sys
import gc
import random
from pathlib import Path
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionXLPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
    StableDiffusionControlNetPipeline,
    StableDiffusionXLControlNetPipeline,
    ControlNetModel
)
from config.settings import settings
from extensions.base_extension import BaseExtension
from core.model_loader import ModelLoader, ModelSource
from core.inference.prompt_embedding_cache import encode_conditioning_schedule, move_conditioning
from core.prompts.prompt_schedule import PromptTexts, build_prompt_schedule
from core.inference.schedulers import get_scheduler
from core.inference.custom_sampling import custom_sampling_loop, custom_img2img_sampling_loop, custom_inpaint_sampling_loop

class MiniT2IMixin:
    """MiniT2IMixin: minit2i backend methods extracted verbatim from pipeline.py."""

    def _minit2i_move(self, component_name: str, target_device: str):
        comp = self.minit2i_components.get(component_name)
        if comp is None or not hasattr(comp, "to"):
            return comp
        try:
            comp.to(target_device)
        except Exception as e:
            print(f"[MiniT2I] Warning: could not move {component_name} to {target_device}: {e}")
        return comp

    def _minit2i_common_params(self, params: Dict[str, Any], default_w: int, default_h: int):
        from core.models.minit2i.minit2i_pipeline_ops import normalize_resolution
        seed = params.get("seed", -1)
        if seed == -1:
            seed = random.randint(0, 2**32 - 1)
        req_w = int(params.get("width", default_w))
        req_h = int(params.get("height", default_h))
        from core.models.minit2i.vae_alignment import latent_geometry, generation_token_stride
        from core.models.components.latent_adapter import topology_alignment
        import math
        transformer = self.minit2i_components["transformer"]
        alignment = generation_token_stride(transformer) * math.lcm(*topology_alignment(
            getattr(transformer, "_residual_unet_spec", None)))
        width, height = normalize_resolution(req_w, req_h, align=alignment)
        if (width, height) != (req_w, req_h):
            print(f"[MiniT2I] Resolution aligned: {req_w}x{req_h} -> {width}x{height}")
        cfg = self.minit2i_components["transformer"].mmjit_config
        scheduler = self.minit2i_components["scheduler"]
        vae_type = self.minit2i_components.get("vae_type", "none")
        vsf, external_channels = latent_geometry(transformer)
        return {
            "seed": seed,
            "prompt": params.get("prompt", ""),
            "negative_prompt": params.get("negative_prompt", "") or "",
            "num_inference_steps": int(params.get("steps", scheduler.config.num_inference_steps)),
            "cfg_scale": float(params.get("cfg_scale", 6.0)),
            "cfg_interval": tuple(cfg.cfg_interval),
            "prompt_length": int(cfg.prompt_length),
            "width": width,
            "height": height,
            # Latent-space fields (vae_type != "none"): work in [1, C, H/vsf, W/vsf].
            "vae_type": vae_type,
            "is_latent": vae_type != "none",
            "channels": external_channels,
            "noise_scale": float(getattr(cfg, "noise_scale", 2.0)),
            "vae_scale_factor": vsf,
            "latent_h": height // vsf,
            "latent_w": width // vsf,
        }

    def _minit2i_kh_setup(self, params: Dict[str, Any]):
        """Compute keep-models-hot eligibility for this generation (see core/keep_hot.py).

        MiniT2I applies LoRA in place to BOTH the transformer and (when TE-LoRA
        keys are present) the text encoder -- see _load_lora_minit2i /
        _apply_te_lora_minit2i -- so both are gated off whenever any LoRA is
        requested (the reference's "no LoRA" hazard, extended here to the TE for
        the same in-place-mutation reason: a resident TE would carry a stale
        LoRA-wrapped state into the next generation). The transformer is
        additionally gated off under block-swap streaming. The VAE is absent for
        pixel-space checkpoints (``vae_type == "none"``), so it is omitted from
        the planned resident set in that case.

        Returns (model_key, keep_te, keep_transformer, keep_vae, is_block_swapped).
        """
        from core.keep_hot import (
            invalidate_if_model_changed, should_keep_resident, compute_model_key,
            additional_residency_nbytes, keep_hot_requested,
        )
        requested = keep_hot_requested(params)
        model_key = compute_model_key(self, params)
        has_loras = bool(params.get("loras") or [])
        has_vae = self.minit2i_components.get("vae") is not None

        enable_block_swap = bool(params.get("enable_block_swap", False))
        transformer = self.minit2i_components.get("transformer")
        num_blocks = len(transformer.model.net.double_blocks) if transformer is not None else 0
        blocks_to_swap = int(params.get("blocks_to_swap", 0))
        blocks_to_swap = max(0, min(blocks_to_swap, max(num_blocks - 1, 0)))
        is_block_swapped = enable_block_swap and blocks_to_swap > 0

        # If a resident set exists from a previous generation but is no longer valid
        # for THIS request's model_key, force a full offload before staging anything.
        invalidate_if_model_changed(
            self, params,
            offload_fn=lambda: (
                self._minit2i_move("text_encoder", "cpu"),
                self._minit2i_move("transformer", "cpu"),
                self._minit2i_move("vae", "cpu"),
            ),
        )

        components = {}
        if requested:
            if not has_loras:
                components["text_encoder"] = self.minit2i_components.get("text_encoder")
                if not is_block_swapped:
                    components["transformer"] = self.minit2i_components.get("transformer")
            if has_vae:
                components["vae"] = self.minit2i_components.get("vae")
        guard_ok = should_keep_resident(
            self, "combined", params,
            is_block_swapped=False, is_cpu_inference=False,
            component_bytes=additional_residency_nbytes(self, model_key, components),
        ) if requested else False

        keep_te = requested and guard_ok and not has_loras
        keep_transformer = requested and guard_ok and not is_block_swapped and not has_loras
        keep_vae = requested and guard_ok and has_vae
        return model_key, keep_te, keep_transformer, keep_vae, is_block_swapped

    def _minit2i_decode(self, x, cfg, model_key: Optional[str] = None, keep_vae: bool = False):
        """Pixel: tensor_to_image. Latent: move VAE to GPU (unless already kept
        resident), decode, then either leave it resident (keep-models-hot) or
        move it back to CPU (default)."""
        from core.models.minit2i.minit2i_pipeline_ops import tensor_to_image, vae_decode_latent
        from core.keep_hot import is_resident, mark_resident, discard_resident
        _cf = getattr(self, "_color_flatten_strength", 0)
        if not cfg["is_latent"]:
            # Pixel-space checkpoint: no VAE exists, so a requested tiling toggle
            # is a real runtime no-op, not the arch-level "unsupported" case.
            if getattr(self, "_vae_tiling", False):
                try:
                    from api.generation_status import add_warning
                    add_warning(
                        "vae_tiling requested but the loaded MiniT2I checkpoint is pixel-space "
                        "(no VAE); the toggle has nothing to apply to",
                        code="minit2i_vae_tiling_no_vae",
                    )
                except Exception:
                    pass
            return tensor_to_image(x, color_flatten_strength=_cf)
        if model_key is None or not is_resident(self, "vae", model_key):
            vae = self._minit2i_move("vae", self.device)
        else:
            vae = self.minit2i_components["vae"]
        self._apply_vae_tiling(vae, getattr(self, "_vae_tiling", False))
        try:
            return vae_decode_latent(vae, x, color_flatten_strength=_cf)
        finally:
            if keep_vae and model_key is not None:
                mark_resident(self, "vae", model_key)
            else:
                self._minit2i_move("vae", "cpu")
                if model_key is not None:
                    discard_resident(self, "vae")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    @torch.no_grad()
    def _minit2i_encode_schedule(self, params, cfg, steps, device, dtype, model_key, keep_te):
        from core.inference.cancellation import raise_if_cancelled
        from core.inference.negative_attention import routed_negative_prompt, routing_enabled
        from core.inference.negpip_minit2i import build_signed_weight_vector_t5

        negative = cfg["negative_prompt"] or ""
        if routing_enabled(params):
            # The negative slot then carries the routed text; CFG's unconditional branch is the empty prompt.
            negative = routed_negative_prompt(params) or ""
        schedule = build_prompt_schedule(steps, cfg["prompt"], negative, self._minit2i_nag_prompt(params))
        has_nag_text = any(texts.nag_negative.strip() for texts in schedule.values)
        tokenizer = self.minit2i_components["tokenizer"]

        def encode(texts):
            raise_if_cancelled()
            embeddings = self._minit2i_encode(
                texts.positive, texts.negative, cfg["prompt_length"], device, dtype,
                nag_negative_prompt=texts.nag_negative if has_nag_text else None,
                model_key=model_key, keep_te=keep_te, encode_empty_nag=has_nag_text,
            )
            weights = None
            if texts.has_negative_weight:
                weights = tuple(
                    build_signed_weight_vector_t5(text, tokenizer, embed.shape[1], device, dtype)
                    if embed is not None else None
                    for text, embed in zip(texts, embeddings[::2])
                )
            return embeddings, weights

        return encode_conditioning_schedule(schedule, encode)

    @staticmethod
    def _minit2i_nag_prompt(params):
        """The NAG negative prompt when NAG is requested, else ""."""
        from core.inference.nag_dit import nag_active
        nag = params.get("nag_negative_prompt") or ""
        return nag if nag_active(bool(params.get("nag_enable")), float(params.get("nag_scale", 1.0)), nag or None) else ""

    def _minit2i_routing_preflight(self, params):
        """Refuse negative attention routing where it cannot run exactly."""
        from core.inference.negative_attention import routed_negative_prompt
        if routed_negative_prompt(params) is None:
            return
        styles = [params.get("style_transfer"), *(params.get("style_transfers") or [])]
        transformer = self.minit2i_components["transformer"]
        conflicts = [name for name, active in (
            ("NAG", bool(self._minit2i_nag_prompt(params).strip())),
            ("style transfer", any(style and style.get("image") for style in styles)),
            ("residual U-Net topology", params.get("dit_rewiring_actual") is not None
             or getattr(transformer, "_residual_unet_spec", None) is not None),
        ) if active]
        if conflicts:
            from api.error_handlers import ValidationError
            raise ValidationError("MiniT2I negative attention routing cannot be combined with " + ", ".join(conflicts))

    def _minit2i_negative_attention(self, params, conditioning, device):
        """First-segment ``RoutedText`` when the Negative Prompt is routed, else None."""
        from core.inference.negative_attention import routed_negative_prompt, routing_alpha
        if routed_negative_prompt(params) is None:
            return None
        from core.models.minit2i.negative_attention import RoutedText
        (_, _, negative, negative_mask, _, _), weights = move_conditioning(conditioning.values[0], device)
        return RoutedText(routing_alpha(params), negative, negative_mask, weights)

    def _minit2i_encode(self, prompt, negative_prompt, prompt_length, device, dtype,
                        nag_negative_prompt=None, model_key: Optional[str] = None,
                        keep_te: bool = False, *, encode_empty_nag=False):
        """Return cached or freshly encoded positive, negative and NAG conditioning."""
        from core.models.minit2i.minit2i_pipeline_ops import encode_prompt
        from core.inference.negpip_minit2i import build_signed_weight_vector_t5, clean_prompt
        from core.keep_hot import is_resident, mark_resident, discard_resident
        use_negpip = PromptTexts(prompt, negative_prompt or "", nag_negative_prompt or "").has_negative_weight
        te = self.minit2i_components["text_encoder"]
        tok = self.minit2i_components["tokenizer"]
        from core.inference.prompt_embedding_cache import (
            conditioning_cache_key, generation_prompt_cache,
        )
        cache_key = conditioning_cache_key(
            "minit2i", model_key, tok, device, dtype,
            prompt, negative_prompt, nag_negative_prompt, int(prompt_length), use_negpip, encode_empty_nag,
        )
        cached, cache_hit = generation_prompt_cache.get(te, cache_key, device)
        if cache_hit:
            if not keep_te:
                self._minit2i_move("text_encoder", "cpu")
                if model_key is not None:
                    discard_resident(self, "text_encoder")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return cached

        if model_key is None or not is_resident(self, "text_encoder", model_key):
            self._minit2i_move("text_encoder", device)
        def encode(text):
            syntax = any(char in text for char in "()[]\\")
            enc, mask = encode_prompt(te, tok, clean_prompt(text) if syntax else text, prompt_length, device)
            enc = enc.to(dtype)
            if syntax and not use_negpip:
                weights = build_signed_weight_vector_t5(text, tok, enc.shape[1], enc.device, dtype)
                enc = enc * weights[None, :, None]
            return enc, mask

        text, mask = encode(prompt)
        neg_text = neg_mask = None
        if negative_prompt and negative_prompt.strip():
            neg_text, neg_mask = encode(negative_prompt)
        nag_text = nag_mask = None
        if nag_negative_prompt is not None and (encode_empty_nag or nag_negative_prompt.strip()):
            nag_text, nag_mask = encode(nag_negative_prompt)
        result = (text, mask, neg_text, neg_mask, nag_text, nag_mask)
        generation_prompt_cache.put(te, cache_key, result)
        if keep_te and model_key is not None:
            mark_resident(self, "text_encoder", model_key)
        else:
            self._minit2i_move("text_encoder", "cpu")
            if model_key is not None:
                discard_resident(self, "text_encoder")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return result

    def _minit2i_style_triple(self, style_dict: Dict[str, Any], cfg: Dict[str, Any], device, dtype,
                              model_key: Optional[str] = None, ref_index: int = 0,
                              keep_vae: bool = False):
        """Build a single ``(StyleTransferConfig, ref_x0, eps_ref)`` triple from one
        style_transfer dict.

        No ``axes_dims`` is set here (unlike Krea2/Z-Image): MiniT2I uses interleaved
        (rotate_half) RoPE, not the ``repeat_interleave_real=True`` layout
        ``frequency_scale_vector`` assumes, so ``core.inference.style_minit2i`` bypasses
        the frequency-scale machinery entirely (all-ones vector) rather than calling
        ``get_freq_scale_vector`` -- see that module's docstring. This is unaffected by
        multi-reference support: ``StyleContext.collect_block_refs`` falls back to the
        SAME all-ones vector whenever a config's ``axes_dims`` is unset (it never is,
        for any ref, here).

        The reference is encoded the SAME way this generation consumes images: pixel-
        space checkpoints (``cfg["is_latent"] is False``, the MiniT2I default) get the
        raw normalized pixel tensor; the optional latent-VAE variant gets a VAE-encoded
        normalized latent, exactly like the target's own init_image path in img2img/
        inpaint. Resized to this generation's own PIXEL (height, width) -- vae_encode_image
        downsamples by 8 internally, so pixel dims are passed for BOTH the pixel and the
        latent-VAE path (never the already-divided latent_h/latent_w).

        ``ref_index`` decorrelates the fixed re-noising noise tensor across multiple
        simultaneous references (each ref would otherwise draw the EXACT same noise from
        ``prepare_style_reference``'s internal ``seed+991`` offset applied to the SAME
        ``cfg["seed"]``, since that offset does not depend on which reference is being
        prepared). ``ref_index=0`` (the default, used by the single-ref path) reproduces
        the pre-multi-ref ``cfg["seed"]`` exactly.
        """
        from core.inference.reference_style import style_config_from_dict
        from core.models.minit2i.minit2i_pipeline_ops import prepare_style_reference
        from core.keep_hot import is_resident, discard_resident

        style_cfg = style_config_from_dict(style_dict)
        ref_seed = cfg["seed"] if ref_index == 0 else cfg["seed"] + ref_index

        is_latent = cfg["is_latent"]
        if is_latent:
            # PIXEL dims: vae_encode_image resizes the PIL image to (width,height) pixels
            # then downsamples by 8, yielding the [latent_h, latent_w] latent that matches
            # the target's working latent (same as the target's own init-image encode).
            height, width = cfg["height"], cfg["width"]
            # VAE encode needs the VAE on-device; mirrors the img2img/inpaint init-image
            # encode path (brief on-GPU use, offloaded again right after -- the VAE is
            # not part of this generation's keep-models-hot residency decision here).
            if model_key is not None and is_resident(self, "vae", model_key):
                vae = self.minit2i_components["vae"]
            else:
                vae = self._minit2i_move("vae", device)
            ref_x0, eps_ref = prepare_style_reference(
                vae, style_dict["image"], height, width, device, dtype,
                is_latent=True, channels=cfg["channels"], noise_scale=cfg["noise_scale"], seed=ref_seed,
            )
            if not keep_vae:
                self._minit2i_move("vae", "cpu")
                if model_key is not None:
                    discard_resident(self, "vae")
        else:
            height, width = cfg["height"], cfg["width"]
            ref_x0, eps_ref = prepare_style_reference(
                None, style_dict["image"], height, width, device, dtype,
                is_latent=False, channels=cfg["channels"], noise_scale=cfg["noise_scale"], seed=ref_seed,
            )
        return style_cfg, ref_x0, eps_ref

    def _minit2i_style_config(self, params: Dict[str, Any], cfg: Dict[str, Any], device, dtype,
                              model_key: Optional[str] = None, keep_vae: bool = False):
        """Build a ``(StyleTransferConfig, ref_x0, eps_ref)`` triple from
        ``params["style_transfer"]`` (assembled by
        ``generation_utils.process_controlnet_configs``), or ``(None, None, None)``
        when no style reference is attached (byte-identical default path -- the
        caller never installs the style block patch in that case). Single-reference
        path, BYTE-IDENTICAL to the pre-multi-ref implementation (delegates to
        ``_minit2i_style_triple`` with ``ref_index=0``, which reproduces the original
        ``cfg["seed"]`` re-noising offset exactly)."""
        style_dict = params.get("style_transfer")
        if not style_dict or not style_dict.get("image"):
            return None, None, None

        return self._minit2i_style_triple(
            style_dict, cfg, device, dtype, model_key=model_key, ref_index=0,
            keep_vae=keep_vae)

    def _minit2i_style_configs(self, params: Dict[str, Any], cfg: Dict[str, Any], device, dtype,
                               model_key: Optional[str] = None, keep_vae: bool = False):
        """Build the full style-transfer configuration for MiniT2I generation,
        covering both the single-reference path (legacy ``(style_cfg, style_ref_x0,
        style_eps_ref)`` triple, exactly as ``_minit2i_style_config`` would return)
        and the multi-reference path (``style_refs``, a list of per-ref triples,
        populated ONLY when ``params["style_transfers"]`` has more than one entry).
        A single-entry ``style_transfers`` list is intentionally routed through the
        single-ref triple instead (``style_refs`` stays ``None``), so the
        pre-multi-ref code path executes byte-identically end to end.

        Returns ``(style_cfg, style_ref_x0, style_eps_ref, style_refs,
        style_combine_mode)``.
        """
        style_list = params.get("style_transfers")
        if style_list and len(style_list) > 1:
            combine_mode = str(params.get("style_combine_mode", "stack") or "stack")
            refs = []
            for idx, style_dict in enumerate(style_list):
                if not style_dict or not style_dict.get("image"):
                    continue
                refs.append(self._minit2i_style_triple(
                    style_dict, cfg, device, dtype, model_key=model_key, ref_index=idx,
                    keep_vae=keep_vae))
            if len(refs) > 1:
                return None, None, None, refs, combine_mode
            if len(refs) == 1:
                style_cfg_single, x0, eps = refs[0]
                return style_cfg_single, x0, eps, None, combine_mode
            return None, None, None, None, combine_mode

        style_cfg, style_ref_x0, style_eps_ref = self._minit2i_style_config(
            params, cfg, device, dtype, model_key=model_key, keep_vae=keep_vae)
        return style_cfg, style_ref_x0, style_eps_ref, None, "stack"

    def _minit2i_nag_wrap(self, params, transformer, nag_text, nag_mask):
        """Install the MiniT2I NAG wrapper when NAG is active; returns (call_target,
        wrapper_or_None). The call target is what the euler loop uses as ``transformer``:
        the NAG wrapper if active, else the transformer itself (byte-identical path)."""
        from core.inference.nag_dit import nag_active
        nag_enable = bool(params.get("nag_enable", False))
        nag_scale = float(params.get("nag_scale", 1.0))
        if not nag_active(nag_enable, nag_scale, nag_text):
            return transformer, None
        from core.inference.nag_minit2i import MiniT2INAGWrapper
        wrapper = MiniT2INAGWrapper(
            transformer, nag_text, nag_mask,
            nag_scale=nag_scale,
            nag_tau=float(params.get("nag_tau", 2.5)),
            nag_alpha=float(params.get("nag_alpha", 0.25)),
        )
        print(f"[MiniT2I] NAG active: scale={nag_scale} tau={params.get('nag_tau', 2.5)} "
              f"alpha={params.get('nag_alpha', 0.25)}")
        return wrapper, wrapper

    def _minit2i_prompt_drivers(self, params, transformer, conditioning, style_active, routed=False):
        if style_active:
            return transformer, None, None
        embeddings, initial = move_conditioning(conditioning.values[0], self.device)
        call_target, nag_wrapper = self._minit2i_nag_wrap(params, transformer, *embeddings[4:])
        # Routing applies the NegPip rows inside its own attention.
        if routed or not any(weights is not None for _, weights in conditioning.values):
            return call_target, nag_wrapper, None
        from core.inference.negpip_minit2i import MiniT2INegPipWrapper
        pos, neg, nag = initial or (None, None, None)
        wrapper = MiniT2INegPipWrapper(transformer, pos, neg_weights=neg, nag_neg_weights=nag,
                                       nag_wrapper=nag_wrapper)
        return wrapper, nag_wrapper, wrapper

    def _minit2i_setup_block_swap(self, transformer, blocks_to_swap: int,
                                  use_pinned_memory: bool, device: str,
                                  h2d_only: bool = False, ring_size: int = 2):
        """Attach a block-swap offloader that streams only the heavy MMJiT
        ``double_blocks`` CPU<->GPU per forward.

        MiniT2I's swappable list lives at ``transformer.model.net.double_blocks``.
        The offloader's built-in aux-move only knows Z-Image module names, so ALL
        other modules (``txt_preamble_blocks``, embedders, final layer, top-level
        params/buffers) are moved to GPU here first; the offloader then pushes the
        swappable ``double_blocks`` back to CPU in prepare_block_devices_before_forward.
        The offloader is stored on the MMJiT net (whose forward drives swapping) and
        mirrored on the top-level transformer for teardown.
        """
        from core.memory_management import create_block_offloader_for_model

        net = transformer.model.net  # MMJiT instance carrying double_blocks

        # Auxiliary modules (everything except the swappable double_blocks) stay on GPU.
        for name, child in net.named_children():
            if name != "double_blocks":
                child.to(device)
        for p in net.parameters(recurse=False):
            if p.device.type != "cuda":
                p.data = p.data.to(device)
        for b in net.buffers(recurse=False):
            if b.device.type != "cuda":
                b.data = b.data.to(device)
        # Outer wrapper (MiniT2IMMJiTModel / DiffusionModel) non-recursive params/buffers.
        for holder in (transformer, transformer.model):
            for p in holder.parameters(recurse=False):
                if p.device.type != "cuda":
                    p.data = p.data.to(device)
            for b in holder.buffers(recurse=False):
                if b.device.type != "cuda":
                    b.data = b.data.to(device)

        offloader = create_block_offloader_for_model(
            transformer=net,
            blocks_to_swap=blocks_to_swap,
            device=torch.device(device),
            target_dtype=torch.bfloat16,
            use_pinned_memory=use_pinned_memory,
            h2d_only=h2d_only,
            ring_size=ring_size,
            block_list=net.double_blocks,
        )
        net._block_offloader = offloader
        transformer._block_offloader = offloader
        offloader.prepare_block_devices_before_forward()
        return offloader

    def _minit2i_apply_attention_backend(self, transformer, params: Dict[str, Any]):
        """Select the attention backend (native / flash / sage) for inference.

        Reads the inference key ``attention_type`` (``normal``|``sage``|``flash``;
        ``normal``/None -> ``native``), normalizes it to the canonical vocabulary,
        and stamps it on BOTH the transformer wrapper (``transformer._attn_backend``)
        and the underlying MMJiT net (``transformer.model.net._attn_backend``). The
        MMJiT forward reads the net-level attr each step and propagates it to every
        attention-bearing block, so the vendored and NAG/NegPip block forwards route
        their ``mem_efficient_sdpa`` call through the unified conduit. The default
        ``native`` keeps the prior SDPA path byte-identical.

        Guards handled downstream by the conduit: l16 head_dim 52 (padded to 56) is
        excluded from sage's allowed set -> auto-downgrade to native; flash accepts
        the padded 56. b16 head_dim 64 is accepted by both flash and sage.
        """
        from core.attention import normalize_backend
        attn_backend = normalize_backend(params.get("attention_type"))
        transformer._attn_backend = attn_backend
        net = getattr(getattr(transformer, "model", None), "net", None)
        if net is not None:
            net._attn_backend = attn_backend
        print(f"[MiniT2I] Attention backend: {attn_backend} "
              f"(from attention_type={params.get('attention_type')!r})")

    def _minit2i_stage_transformer(self, device: str, params: Optional[Dict[str, Any]] = None,
                                   model_key: Optional[str] = None):
        """Place the MiniT2I transformer on GPU for the denoise loop.

        With block swap enabled, only the heavy ``double_blocks`` are streamed
        (the rest stays resident); otherwise the whole transformer moves to GPU
        (default path, unchanged) -- unless it is already kept GPU-resident from
        a previous successful generation (keep-models-hot), in which case the
        ->GPU move is skipped entirely."""
        from core.keep_hot import is_resident

        params = params or {}
        transformer = self.minit2i_components["transformer"]
        self._minit2i_apply_attention_backend(transformer, params)
        enable_block_swap = bool(params.get("enable_block_swap", False))
        num_blocks = len(transformer.model.net.double_blocks)
        blocks_to_swap = int(params.get("blocks_to_swap", 0))
        blocks_to_swap = max(0, min(blocks_to_swap, num_blocks - 1))
        use_pinned_memory = bool(params.get("use_pinned_memory", False))
        h2d_only = bool(params.get("block_swap_h2d_only", False))
        ring_size = int(params.get("block_swap_ring_size", 2))

        self._minit2i_offloader = None
        if enable_block_swap and blocks_to_swap > 0:
            print(f"[MiniT2I] Block swap enabled: {blocks_to_swap}/{num_blocks} double_blocks "
                  f"(pinned_memory={use_pinned_memory}, h2d_only={h2d_only}, ring_size={ring_size})")
            self._minit2i_offloader = self._minit2i_setup_block_swap(
                transformer, blocks_to_swap, use_pinned_memory, device,
                h2d_only=h2d_only, ring_size=ring_size)
        else:
            if model_key is None or not is_resident(self, "transformer", model_key):
                self._minit2i_move("transformer", device)
        return transformer

    def _minit2i_unstage_transformer(self, keep_transformer: bool = False,
                                     model_key: Optional[str] = None):
        """Tear down any block-swap offloader, then either leave the transformer
        GPU-resident (keep-models-hot: mark_resident) or return it to CPU
        (default, or when keep_transformer is False)."""
        from core.keep_hot import mark_resident, discard_resident

        off = getattr(self, "_minit2i_offloader", None)
        transformer = (self.minit2i_components or {}).get("transformer")
        if transformer is not None:
            net = getattr(getattr(transformer, "model", None), "net", None)
            for holder in (transformer, net):
                if holder is not None and hasattr(holder, "_block_offloader"):
                    try:
                        delattr(holder, "_block_offloader")
                    except Exception:
                        pass
        if off is not None:
            cleanup = getattr(off, "cleanup", None)
            if callable(cleanup):
                try:
                    cleanup()
                except Exception:
                    pass
        self._minit2i_offloader = None
        if keep_transformer and model_key is not None:
            mark_resident(self, "transformer", model_key)
        else:
            self._minit2i_move("transformer", "cpu")
            if model_key is not None:
                discard_resident(self, "transformer")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- LoRA lifetime -------------------------------------------------------
    #
    # Owned by ``core.adapters.AdapterSession``, in TWO passes rather than one:
    # the text-encoder half must be installed before ``_minit2i_encode``, which
    # produces the embeddings once, and the transformer half must wait until it
    # is staged. So each pass is its own atomic ``session.load`` over its own
    # component, both passes take the SAME parsed files -- read once, one branch
    # name each -- and the per-file "this file binds nothing" verdict is taken
    # once, in ``prepare_file``, across both halves and before either pass runs.

    @staticmethod
    def _minit2i_lora_warn(message: str, code: str) -> None:
        """Record a user-visible generation warning (best effort).

        The session cannot do this itself: ``core.adapters`` may not import
        ``api`` (``adapter_layering_test``), so the backend passes this in as the
        warning callback.
        """
        try:
            from api.generation_status import add_warning
            add_warning(message, code=code)
        except Exception:
            pass

    @staticmethod
    def _minit2i_resolve_lora_path(raw_path):
        from core.extensions.lora_manager import lora_manager

        return lora_manager._resolve_lora_path(raw_path)

    @staticmethod
    def _minit2i_missing_lora(name, _raw_path):
        """MiniT2I's own wording for an unresolvable path; the session logs,
        warns and raises it."""
        from core.adapters import AdapterFileMissing

        return AdapterFileMissing(
            f"MiniT2I LoRA '{name}' not found in any configured LoRA directory")

    @staticmethod
    def _minit2i_declared_pairs(tensors, components) -> int:
        """Factor groups THIS PASS could have applied.

        ``lora_partial`` compares applied against declared; a pass that can only
        reach one component must not be told the other component's groups were
        declared to it, or every mixed file would warn.
        """
        from core.models.minit2i.minit2i_lora import (
            TE_NAMESPACE, declared_group_stems,
        )

        want_te = "text_encoder" in components
        return sum(1 for key in declared_group_stems(tensors)
                   if key.startswith(TE_NAMESPACE) is want_te)

    @property
    def _minit2i_lora_session(self):
        """The per-backend session, created on first use.

        The mixin has no ``__init__`` of its own, so this cannot be a constructor
        assignment.
        """
        session = getattr(self, "_minit2i_lora_session_instance", None)
        if session is None:
            from core.adapters import AdapterSession

            session = AdapterSession(
                resolve_path=self._minit2i_resolve_lora_path,
                warn=self._minit2i_lora_warn,
                architecture="minit2i",
                # Bound on the composed PipelineManager, not on this
                # mixin; `getattr` keeps a bare-mixin unit test
                # constructible (adapter_key_normalization_gate).
                base_latent=getattr(self, "base_latent_identity", None),
                label="MiniT2I LoRA",
                count_declared_branches=self._minit2i_declared_pairs,
                missing_file=self._minit2i_missing_lora,
                prepare_file=self._minit2i_prepare_lora_file,
                describe_zero_targets=self._minit2i_zero_target_message,
            )
            self._minit2i_lora_session_instance = session
        return session

    def _minit2i_lora_components(self):
        """The transformer and the text encoder, as separate components.

        TWO components, not one: they are reloaded and staged independently, and
        a per-component weakref is what expresses "this half was replaced, the
        other was not". Their bookkeeping still reads as ONE map pair, because
        the text-encoder component's module paths carry ``TE_NAMESPACE`` -- a
        module path cannot contain "::", so the partition is total.
        """
        from core.adapters import AdapterComponent
        from core.models.minit2i.minit2i_lora import (
            iter_minit2i_lora_slots, iter_minit2i_te_lora_slots,
        )

        components = self.minit2i_components or {}
        return [
            AdapterComponent(name="transformer", module=components.get("transformer"),
                             iter_targets=iter_minit2i_lora_slots,
                             build_branch=self._minit2i_build_lora_branch,
                             block_swap_active=self._minit2i_block_swap_live),
            AdapterComponent(name="text_encoder", module=components.get("text_encoder"),
                             iter_targets=iter_minit2i_te_lora_slots,
                             build_branch=self._minit2i_build_lora_branch),
        ]

    def _minit2i_block_swap_live(self) -> bool:
        """Is an offloader already splitting the double blocks?

        Accurate for the transformer pass: ``_minit2i_stage_transformer`` sets
        ``_minit2i_offloader`` (to None or an offloader) and runs immediately
        before ``_load_lora_minit2i``. The text-encoder pass runs earlier and
        declares no probe -- it is not block-swapped at all.
        """
        offloader = getattr(self, "_minit2i_offloader", None)
        return offloader is not None and bool(getattr(offloader, "blocks_to_swap", 0))

    @property
    def _minit2i_lora_orig(self):
        """Namespaced key -> the pre-LoRA Linear, both components in one view.

        Deliberately read WITHOUT the reload check: the model-reload gate has to
        be able to observe a stale map rather than one that resets itself on
        being looked at. ``AdapterSession.bind`` performs the reset on the load
        and unload paths instead.
        """
        session = self._minit2i_lora_session
        return {**session.state("transformer").originals,
                **session.state("text_encoder").originals}

    @property
    def _minit2i_lora_keys(self):
        session = self._minit2i_lora_session
        return (session.state("transformer").wrapped
                | session.state("text_encoder").wrapped)

    def _minit2i_prepare_lora_file(self, file):
        """One file's grouped tensors, and which of the two halves it binds.

        The cross-component verdict is taken HERE, once, before either pass:
        each pass sees one half and would refuse a file that binds the other.
        """
        from core.adapters import (SHAPE_MISMATCH, AdapterIncompatible,
                                   CompositeAdapterLayer)
        from core.models.minit2i.minit2i_lora import (
            TE_NAMESPACE, alpha_from_metadata, build_lora_branch,
            detect_lora_format, normalise_lora_state_dict,
        )

        grouped = normalise_lora_state_dict(file.tensors)
        # Through each component's OWN enumerator, so this verdict and the
        # session's plan cannot disagree about which modules a file can bind.
        live = {c.name: {path for _p, _s, path in c.iter_targets(c.module)}
                for c in self._minit2i_lora_components() if c.module is not None}
        prepared = {
            "grouped": grouped,
            "alpha": alpha_from_metadata(file.metadata),
            "fmt": detect_lora_format(file.tensors),
            "pairs": len(grouped),
            "te_pairs": sum(1 for k in grouped if k.startswith(TE_NAMESPACE)),
            "te_hits": len(set(grouped) & live.get("text_encoder", set())),
            "unet_hits": len(set(grouped) & live.get("transformer", set())),
        }
        declared_here = 0
        if "transformer" in live:
            declared_here += prepared["pairs"] - prepared["te_pairs"]
        if "text_encoder" in live:
            declared_here += prepared["te_pairs"]
        matched_here = prepared["te_hits"] + prepared["unet_hits"]
        # THE builder, not a second geometry check beside it: whether a group
        # fits is whatever ``build_adapter_branch`` says, for every algebra.
        # ``fork_rng`` because a branch's factors are drawn from the GLOBAL rng
        # and this probe throws its branch away.
        mismatched = 0
        with torch.random.fork_rng(devices=[]):
            for component in self._minit2i_lora_components():
                if component.module is None:
                    continue
                for parent, slot, module_path in component.iter_targets(component.module):
                    group = grouped.get(module_path)
                    if group is None:
                        continue
                    current = parent[slot] if isinstance(slot, int) else getattr(parent, slot)
                    base = (current.original_module
                            if isinstance(current, CompositeAdapterLayer) else current)
                    if build_lora_branch(base, group, module_path,
                                         prepared["alpha"]) is SHAPE_MISMATCH:
                        mismatched += 1
        if mismatched or matched_here < declared_here:
            message = (
                f"LoRA '{file.name}': only {matched_here - mismatched} of "
                f"{declared_here} declared branches matched the loaded MiniT2I "
                f"model ({mismatched} shape mismatch); refusing a partial application."
            )
            self._minit2i_lora_warn(message, code="lora_partial")
            raise AdapterIncompatible(message, code="lora_partial")
        if not prepared["te_hits"] and not prepared["unet_hits"]:
            message = (
                f"LoRA '{file.name}': 0 of {prepared['pairs']} down/up pairs applied to the "
                f"loaded MiniT2I model (format={prepared['fmt']}) -- unrecognized key format "
                f"or a different model. Sample keys in file: {list(file.tensors)[:5]}"
            )
            print(f"[MiniT2I LoRA] ERROR: {message}")
            self._minit2i_lora_warn(message, code="lora_incompatible")
            raise AdapterIncompatible(message)
        return prepared

    def _minit2i_build_lora_branch(self, request):
        """Build the branch for one target, or say this file carries none.

        One builder for both components: ``request.module_path`` is already the
        namespaced key the checkpoint uses, so the transformer and text-encoder
        halves route themselves.
        """
        from core.adapters import SHAPE_MISMATCH, PreparedBranch
        from core.models.minit2i.minit2i_lora import build_lora_branch

        groups = request.prepared
        group = groups["grouped"].get(request.module_path)
        if group is None:
            return None
        branch = build_lora_branch(request.base, group, request.module_path,
                                   default_alpha=groups["alpha"])
        if branch is SHAPE_MISMATCH:
            return branch
        # Strength is folded into the branch's own scale by ``add_branch``, never
        # multiplied onto its delta -- a post-multiply is different arithmetic and
        # loses bit-identity with the single-LoRA numerics this replaces.
        return PreparedBranch(branch, request.file.strength)

    def _minit2i_zero_target_message(self, file, counts):
        """What a file that covered nothing means TO THIS PASS.

        ``None`` for a file this pass can bind no part of: the verdict across
        both halves is ``prepare_file``'s, and taking it here would refuse a file
        that the other pass applies in full. The text is reachable only if a file
        that DOES bind this pass still applied nothing.
        """
        prepared = file.prepared
        hits = (prepared["te_hits"] if "text_encoder" in counts.per_component
                else prepared["unet_hits"])
        if not hits:
            return None
        return (
            f"LoRA '{file.name}': 0 of {prepared['pairs']} down/up pairs applied to the "
            f"loaded MiniT2I model (format={prepared['fmt']}) -- unrecognized key format "
            f"or a different model. Sample keys in file: {list(file.tensors)[:5]}"
        )

    def _minit2i_prepare_loras(self, lora_configs: List[Dict]):
        """Read every requested LoRA and decide which halves it binds, before any
        of it is applied.

        MiniT2I wraps in two places at two different times -- the text encoder
        BEFORE _minit2i_encode, the transformer after it is staged -- so this
        pre-pass owns everything that must happen once and up front: a missing or
        unreadable file refuses here with nothing yet wrapped, and so does a file
        that binds NEITHER component. Both passes then take these same parsed
        files, so a mixed file is read once and keeps one branch name.
        """
        session = self._minit2i_lora_session
        self._unload_lora_minit2i()
        if not lora_configs or not self.minit2i_components:
            return []

        files = session.parse(lora_configs)
        self._minit2i_adapter_topology(files)
        for file in files:
            session.prepare(file)
        return files

    def _minit2i_adapter_topology(self, files):
        from core.adapters import AdapterIncompatible
        from core.rewiring.adapters import resolve_adapter_topology
        from core.models.minit2i.residual_unet import validate_topology_identity
        model = (self.minit2i_components or {}).get("transformer")
        if model is None:
            if files:
                raise RuntimeError("MiniT2I LoRA requested but no transformer is loaded.")
            return None
        try:
            return resolve_adapter_topology(model, files, validate_topology_identity)
        except ValueError as exc:
            raise AdapterIncompatible(str(exc), code="lora_rewiring_incompatible") from exc

    def _minit2i_rewiring_preflight(self, params, cfg):
        from api.error_handlers import ValidationError
        from core.rewiring.spec import digest, preview_plan
        from core.inference.fbcache import fbcache_active
        from core.prompts.prompt_parser import prompt_has_negative_weight
        files = self._minit2i_prepare_loras(params.get("loras") or [])
        topology = self._minit2i_adapter_topology(files)
        if topology is None:
            params.pop("dit_rewiring_actual", None)
            return files
        if params.get("ref_images"):
            raise ValidationError("MiniT2I residual U-Net does not support reference image grids")
        if params.get("style_transfer") or params.get("style_transfers"):
            raise ValidationError("MiniT2I residual U-Net does not support style injection")
        if fbcache_active(params):
            raise ValidationError("MiniT2I residual U-Net does not support FBCache")
        if params.get("nag_enable"):
            raise ValidationError("MiniT2I residual U-Net does not support NAG")
        for key in ("prompt", "negative_prompt", "nag_negative_prompt"):
            value = params.get(key) or ""
            prompts = value if isinstance(value, list) else [value]
            if any(prompt_has_negative_weight(prompt) for prompt in prompts):
                raise ValidationError("MiniT2I residual U-Net does not support NegPip")
        patch = self.minit2i_components["transformer"].mmjit_config.patch_size
        scale = cfg["vae_scale_factor"] if cfg["is_latent"] else 1
        stride = patch * scale
        try:
            if cfg["height"] % stride or cfg["width"] % stride:
                raise ValueError("MiniT2I residual U-Net requires complete native image patches")
            preview_plan(topology, cfg["height"] // stride, cfg["width"] // stride)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        params["dit_rewiring_actual"] = {"spec": topology, "spec_sha256": digest(topology), "kv_cache": False}
        return files

    def _apply_te_lora_minit2i(self, files) -> int:
        """Cover the text encoder for every LoRA that binds it.

        MUST run BEFORE _minit2i_encode: the embeddings are produced there and never
        recomputed, so a TE wrapper installed after it would report a count and change
        nothing. The two components hold separate composites and separate
        bookkeeping, so this pass leaves the transformer alone -- and a file that
        binds only the transformer is carried through it untouched rather than
        refused.
        """
        if not files:
            return 0
        text_encoder = (self.minit2i_components or {}).get("text_encoder")
        for file in files:
            prepared = file.prepared
            if prepared["te_pairs"] and not prepared["te_hits"] and text_encoder is None:
                print(f"[MiniT2I LoRA] WARNING: {file.name} has TE-LoRA keys but no text "
                      f"encoder is loaded; TE-LoRA skipped")

        components = self._minit2i_lora_components()
        result = self._minit2i_lora_session.load(files, components[1:])
        for file, counts in result.files:
            file.prepared["applied_te"] = counts.applied
            if file.prepared["te_hits"]:
                print(f"[MiniT2I LoRA] {file.name}: wrapped(te)={counts.applied} of "
                      f"{file.prepared['te_pairs']} TE pair(s)")
        return result.applied

    def _load_lora_minit2i(self, files) -> int:
        """Cover the transformer, and report the total over BOTH halves.

        Takes _minit2i_prepare_loras' output, whose text-encoder half
        _apply_te_lora_minit2i has already applied. Each target is covered ONCE by a
        ``CompositeAdapterLayer`` and each selected LoRA adds a NAMED branch, so two
        MiniT2I LoRAs over the same module SUM instead of being refused.
        """
        if not files:
            return 0
        components = self._minit2i_lora_components()
        if components[0].module is None:
            raise RuntimeError("MiniT2I LoRA requested but no transformer is loaded.")

        from copy import deepcopy
        import weakref
        from core.models.minit2i.residual_unet import restore_topology
        model = components[0].module
        base = deepcopy(getattr(model, "_residual_unet_spec", None))
        required = self._minit2i_adapter_topology(files)
        result = self._minit2i_lora_session.load(files, components[:1])
        if required is not None:
            restore_topology(model, required)
            self._minit2i_topology_restore = (weakref.ref(model), base)
        total = 0
        for i, (file, counts) in enumerate(result.files):
            prepared = file.prepared
            applied_te = prepared.get("applied_te", 0)
            print(f"[MiniT2I LoRA] {i+1}/{len(result.files)}: {file.name} "
                  f"fmt={prepared['fmt']} matched={prepared['pairs']} "
                  f"wrapped(transformer)={counts.applied} wrapped(te)={applied_te} "
                  f"strength={file.strength}")
            total += counts.applied + applied_te
        return total

    def _unload_lora_minit2i(self) -> int:
        """Restore both components, each through its own bookkeeping.

        A component whose model was reloaded has had its state reset by
        ``AdapterSession.bind``, and the new model carries no composites, so it
        restores nothing while the other component's wrappers survive. A
        component that is not loaded at all is the same case, which is why an
        unload with only the text encoder present still restores it.
        """
        try:
            return self._minit2i_lora_session.unload(self._minit2i_lora_components())
        finally:
            saved = self.__dict__.pop("_minit2i_topology_restore", None)
            if saved is not None and saved[0]() is not None:
                from core.models.minit2i.residual_unet import restore_topology
                restore_topology(saved[0](), saved[1])

    def _minit2i_cleanup(self, model_key: Optional[str] = None,
                        keep_te: bool = False, keep_transformer: bool = False,
                        keep_vae: bool = False, gen_succeeded: bool = False):
        """End-of-generation teardown. On failure (or when called with no
        keep-hot context, e.g. old call sites), force a full offload and clear
        any tentative residency -- including any transformer/TE mark_resident
        made optimistically by an inner stage before the failure occurred (see
        _minit2i_unstage_transformer / _minit2i_encode). On success, components
        already left resident by their own stage are trusted as-is;
        discard_resident on the rest just keeps the tracked set in sync
        (idempotent no-op otherwise)."""
        from core.keep_hot import clear_resident, discard_resident
        try:
            self._unload_lora_minit2i()
        except Exception:
            pass
        # Strip any leftover block-swap offloader (e.g. if staging raised mid-way).
        transformer = (self.minit2i_components or {}).get("transformer")
        if transformer is not None:
            net = getattr(getattr(transformer, "model", None), "net", None)
            for holder in (transformer, net):
                if holder is not None and hasattr(holder, "_block_offloader"):
                    try:
                        delattr(holder, "_block_offloader")
                    except Exception:
                        pass
        self._minit2i_offloader = None
        if not gen_succeeded:
            clear_resident(self)
            for _c in ("text_encoder", "transformer", "vae"):
                try:
                    self._minit2i_move(_c, "cpu")
                except Exception:
                    pass
        else:
            if not keep_te:
                discard_resident(self, "text_encoder")
            if not keep_transformer:
                discard_resident(self, "transformer")
            if not keep_vae:
                discard_resident(self, "vae")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _generate_txt2img_minit2i(self, params, progress_callback=None, step_callback=None) -> tuple:
        if not self.minit2i_components:
            raise RuntimeError("MiniT2I components not loaded.")
        from core.models.minit2i.minit2i_pipeline_ops import denoise_loop, tensor_to_image
        print("[MiniT2I] Starting txt2img generation")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._minit2i_common_params(params, 512, 512)
        prepared_loras = self._minit2i_rewiring_preflight(params, cfg)
        self._minit2i_routing_preflight(params)
        _kh_model_key, _kh_keep_te, _kh_keep_transformer, _kh_keep_vae, _kh_is_block_swapped = \
            self._minit2i_kh_setup(params)
        _kh_gen_succeeded = False
        try:
            # The text-encoder half goes on BEFORE the encode below, which produces the
            # embeddings once: a TE wrapper installed after it would change nothing.
            self._apply_te_lora_minit2i(prepared_loras)
            steps = cfg["num_inference_steps"]
            conditioning = self._minit2i_encode_schedule(
                params, cfg, steps, device, dtype, _kh_model_key, _kh_keep_te,
            )
            (text, mask, neg_text, neg_mask, _, _), _ = move_conditioning(conditioning.values[0], device)
            negative_attention = self._minit2i_negative_attention(params, conditioning, device)
            if negative_attention is not None:
                neg_text = neg_mask = None
            transformer = self._minit2i_stage_transformer(device, params, model_key=_kh_model_key)
            applied_lora = self._load_lora_minit2i(prepared_loras)
            style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                self._minit2i_style_configs(
                    params, cfg, device, dtype, model_key=_kh_model_key,
                    keep_vae=_kh_keep_vae)
            style_active = style_cfg is not None or style_refs is not None
            # Style transfer is mutually exclusive with NAG/NegPip: both ALSO monkey-patch
            # DoubleStreamDiTBlock.forward (core.inference.style_minit2i), so installing
            # both would have one wrapper silently clobber the other's patch. Skip the
            # NAG/NegPip wrap entirely for a style-active generation.
            call_target, nag_wrapper, negpip_wrapper = self._minit2i_prompt_drivers(
                params, transformer, conditioning, style_active, routed=negative_attention is not None,
            )
            try:
                if cfg["is_latent"]:
                    # work in latent space: [1, C, H/vsf, W/vsf]
                    x = denoise_loop(
                        call_target, text, mask, cfg["latent_h"], cfg["latent_w"],
                        cfg["num_inference_steps"], cfg["cfg_scale"], cfg["cfg_interval"],
                        device, dtype, seed=cfg["seed"], neg_text=neg_text, neg_mask=neg_mask,
                        progress_callback=progress_callback,
                        channels=cfg["channels"], noise_scale=cfg["noise_scale"], clamp_output=False,
                        spectrum_params=params,
                        conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                        nag_wrapper=nag_wrapper, negpip_wrapper=negpip_wrapper, negative_attention=negative_attention,
                        style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                        style_refs=style_refs, style_combine_mode=style_combine_mode,
                    )
                else:
                    x = denoise_loop(
                        call_target, text, mask, cfg["height"], cfg["width"],
                        cfg["num_inference_steps"], cfg["cfg_scale"], cfg["cfg_interval"],
                        device, dtype, seed=cfg["seed"], neg_text=neg_text, neg_mask=neg_mask,
                        progress_callback=progress_callback,
                        spectrum_params=params,
                        conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                        nag_wrapper=nag_wrapper, negpip_wrapper=negpip_wrapper, negative_attention=negative_attention,
                        style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                        style_refs=style_refs, style_combine_mode=style_combine_mode,
                    )
            finally:
                if negpip_wrapper is not None:
                    negpip_wrapper.restore()
                if nag_wrapper is not None:
                    nag_wrapper.restore()
                if applied_lora:
                    self._unload_lora_minit2i()
                self._minit2i_unstage_transformer(keep_transformer=_kh_keep_transformer, model_key=_kh_model_key)
            image = self._minit2i_decode(x, cfg, model_key=_kh_model_key, keep_vae=_kh_keep_vae)
            _kh_gen_succeeded = True
            print("[MiniT2I] txt2img completed")
            return image, cfg["seed"], 0
        except Exception as e:
            print(f"[MiniT2I] Generation error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            self._minit2i_cleanup(_kh_model_key, _kh_keep_te, _kh_keep_transformer,
                                  _kh_keep_vae, _kh_gen_succeeded)

    def _generate_img2img_minit2i(self, params, init_image, progress_callback=None, step_callback=None) -> tuple:
        if not self.minit2i_components:
            raise RuntimeError("MiniT2I components not loaded.")
        from core.models.minit2i.minit2i_pipeline_ops import (
            denoise_loop_img2img, image_to_tensor, vae_encode_image,
        )
        print("[MiniT2I] Starting img2img generation")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._minit2i_common_params(params, init_image.width, init_image.height)
        prepared_loras = self._minit2i_rewiring_preflight(params, cfg)
        self._minit2i_routing_preflight(params)
        denoising_strength = float(params.get("denoising_strength", 0.7))
        _kh_model_key, _kh_keep_te, _kh_keep_transformer, _kh_keep_vae, _kh_is_block_swapped = \
            self._minit2i_kh_setup(params)
        _kh_gen_succeeded = False
        try:
            # The text-encoder half goes on BEFORE the encode below, which produces the
            # embeddings once: a TE wrapper installed after it would change nothing.
            self._apply_te_lora_minit2i(prepared_loras)
            steps = cfg["num_inference_steps"]
            from core.models.minit2i.minit2i_pipeline_ops import edit_start_step
            steps -= edit_start_step(torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype),
                                     denoising_strength)
            conditioning = self._minit2i_encode_schedule(
                params, cfg, steps, device, dtype, _kh_model_key, _kh_keep_te,
            )
            (text, mask, neg_text, neg_mask, _, _), _ = move_conditioning(conditioning.values[0], device)
            negative_attention = self._minit2i_negative_attention(params, conditioning, device)
            if negative_attention is not None:
                neg_text = neg_mask = None
            if cfg["is_latent"]:
                from core.keep_hot import is_resident, discard_resident
                if not is_resident(self, "vae", _kh_model_key):
                    vae = self._minit2i_move("vae", device)
                else:
                    vae = self.minit2i_components["vae"]
                init_t = vae_encode_image(vae, init_image, cfg["height"], cfg["width"], device, dtype)
                if not _kh_keep_vae:
                    self._minit2i_move("vae", "cpu")
                    discard_resident(self, "vae")
            else:
                init_t = image_to_tensor(init_image, cfg["height"], cfg["width"], device, dtype)
            transformer = self._minit2i_stage_transformer(device, params, model_key=_kh_model_key)
            applied_lora = self._load_lora_minit2i(prepared_loras)
            style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                self._minit2i_style_configs(
                    params, cfg, device, dtype, model_key=_kh_model_key,
                    keep_vae=_kh_keep_vae)
            style_active = style_cfg is not None or style_refs is not None
            call_target, nag_wrapper, negpip_wrapper = self._minit2i_prompt_drivers(
                params, transformer, conditioning, style_active, routed=negative_attention is not None,
            )
            try:
                x = denoise_loop_img2img(
                    call_target, init_t, denoising_strength, text, mask,
                    cfg["num_inference_steps"], cfg["cfg_scale"], cfg["cfg_interval"],
                    device, dtype, seed=cfg["seed"], neg_text=neg_text, neg_mask=neg_mask,
                    progress_callback=progress_callback,
                    noise_scale=cfg["noise_scale"], clamp_output=not cfg["is_latent"],
                    spectrum_params=params,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    nag_wrapper=nag_wrapper, negpip_wrapper=negpip_wrapper, negative_attention=negative_attention,
                    style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                )
            finally:
                if negpip_wrapper is not None:
                    negpip_wrapper.restore()
                if nag_wrapper is not None:
                    nag_wrapper.restore()
                if applied_lora:
                    self._unload_lora_minit2i()
                self._minit2i_unstage_transformer(keep_transformer=_kh_keep_transformer, model_key=_kh_model_key)
            image = self._minit2i_decode(x, cfg, model_key=_kh_model_key, keep_vae=_kh_keep_vae)
            _kh_gen_succeeded = True
            print("[MiniT2I] img2img completed")
            return image, cfg["seed"], 0
        except Exception as e:
            print(f"[MiniT2I] img2img error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            self._minit2i_cleanup(_kh_model_key, _kh_keep_te, _kh_keep_transformer,
                                  _kh_keep_vae, _kh_gen_succeeded)

    def _generate_inpaint_minit2i(self, params, init_image, mask_image, progress_callback=None, step_callback=None) -> tuple:
        if not self.minit2i_components:
            raise RuntimeError("MiniT2I components not loaded.")
        from core.models.minit2i.minit2i_pipeline_ops import (
            denoise_loop_inpaint, image_to_tensor, vae_encode_image, prepare_mask,
        )
        print("[MiniT2I] Starting inpaint generation (repaint)")
        device = self.device
        dtype = torch.bfloat16
        cfg = self._minit2i_common_params(params, init_image.width, init_image.height)
        prepared_loras = self._minit2i_rewiring_preflight(params, cfg)
        self._minit2i_routing_preflight(params)
        denoising_strength = float(params.get("denoising_strength", 0.8))
        _kh_model_key, _kh_keep_te, _kh_keep_transformer, _kh_keep_vae, _kh_is_block_swapped = \
            self._minit2i_kh_setup(params)
        _kh_gen_succeeded = False
        try:
            # The text-encoder half goes on BEFORE the encode below, which produces the
            # embeddings once: a TE wrapper installed after it would change nothing.
            self._apply_te_lora_minit2i(prepared_loras)
            steps = cfg["num_inference_steps"]
            from core.models.minit2i.minit2i_pipeline_ops import edit_start_step
            steps -= edit_start_step(torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype),
                                     denoising_strength)
            conditioning = self._minit2i_encode_schedule(
                params, cfg, steps, device, dtype, _kh_model_key, _kh_keep_te,
            )
            (text, mask, neg_text, neg_mask, _, _), _ = move_conditioning(conditioning.values[0], device)
            negative_attention = self._minit2i_negative_attention(params, conditioning, device)
            if negative_attention is not None:
                neg_text = neg_mask = None
            if cfg["is_latent"]:
                from core.keep_hot import is_resident, discard_resident
                if not is_resident(self, "vae", _kh_model_key):
                    vae = self._minit2i_move("vae", device)
                else:
                    vae = self.minit2i_components["vae"]
                init_t = vae_encode_image(vae, init_image, cfg["height"], cfg["width"], device, dtype)
                if not _kh_keep_vae:
                    self._minit2i_move("vae", "cpu")
                    discard_resident(self, "vae")
                # mask at latent resolution (1=regenerate, 0=keep)
                mask_latent = prepare_mask(mask_image, cfg["latent_h"], cfg["latent_w"], device, dtype)
            else:
                init_t = image_to_tensor(init_image, cfg["height"], cfg["width"], device, dtype)
                mask_latent = prepare_mask(mask_image, cfg["height"], cfg["width"], device, dtype)
            transformer = self._minit2i_stage_transformer(device, params, model_key=_kh_model_key)
            applied_lora = self._load_lora_minit2i(prepared_loras)
            style_cfg, style_ref_x0, style_eps_ref, style_refs, style_combine_mode = \
                self._minit2i_style_configs(
                    params, cfg, device, dtype, model_key=_kh_model_key,
                    keep_vae=_kh_keep_vae)
            style_active = style_cfg is not None or style_refs is not None
            call_target, nag_wrapper, negpip_wrapper = self._minit2i_prompt_drivers(
                params, transformer, conditioning, style_active, routed=negative_attention is not None,
            )
            try:
                x = denoise_loop_inpaint(
                    call_target, init_t, mask_latent, denoising_strength, text, mask,
                    cfg["num_inference_steps"], cfg["cfg_scale"], cfg["cfg_interval"],
                    device, dtype, seed=cfg["seed"], neg_text=neg_text, neg_mask=neg_mask,
                    progress_callback=progress_callback,
                    noise_scale=cfg["noise_scale"], clamp_output=not cfg["is_latent"],
                    spectrum_params=params,
                    conditioning_schedule=conditioning if len(conditioning.values) > 1 else None,
                    nag_wrapper=nag_wrapper, negpip_wrapper=negpip_wrapper, negative_attention=negative_attention,
                    style_cfg=style_cfg, style_ref_x0=style_ref_x0, style_eps_ref=style_eps_ref,
                    style_refs=style_refs, style_combine_mode=style_combine_mode,
                )
            finally:
                if negpip_wrapper is not None:
                    negpip_wrapper.restore()
                if nag_wrapper is not None:
                    nag_wrapper.restore()
                if applied_lora:
                    self._unload_lora_minit2i()
                self._minit2i_unstage_transformer(keep_transformer=_kh_keep_transformer, model_key=_kh_model_key)
            image = self._minit2i_decode(x, cfg, model_key=_kh_model_key, keep_vae=_kh_keep_vae)
            _kh_gen_succeeded = True
            print("[MiniT2I] inpaint completed")
            return image, cfg["seed"], 0
        except Exception as e:
            print(f"[MiniT2I] inpaint error: {e}")
            import traceback; traceback.print_exc()
            raise
        finally:
            self._minit2i_cleanup(_kh_model_key, _kh_keep_te, _kh_keep_transformer,
                                  _kh_keep_vae, _kh_gen_succeeded)
