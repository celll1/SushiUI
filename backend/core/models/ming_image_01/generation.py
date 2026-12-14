"""Native Ming generation orchestration shared by API and trainer samples."""

from contextlib import nullcontext

import torch

from .conditioning import MingConditioning
from .prompting import prepare_inputs, encode_inputs
from .sampling import MingSampler, MingGenerationCancelled


class MingGenerator:
    def __init__(self, components):
        self.components = components
        self.sampler = MingSampler(components)

    def run(self, *, prompts, references, task, width, height, resolution,
            steps, cfg, seed, requested_layers, negative_prompt="", output_type="pil",
            cancelled=None, step_callback=None, phase_context=None, reference_guides=None, partition_plan=None, style_transfers=None, style_combine_mode=None, preview_callback=None, color_flatten_strength=None, partition_reference_tokens=None,
            routed_negative_prompt=None, routing_alpha=None):
        """Residency contexts belong to the caller; every exit releases their resources.

        ``routed_negative_prompt`` and ``""`` (the routing's empty context) are encoded like a
        positive prompt with the same references; CFG keeps its zero conditioning."""
        def check_cancel():
            if cancelled is not None and cancelled():
                raise MingGenerationCancelled("Ming generation cancelled")

        check_cancel()
        if negative_prompt:
            raise ValueError("Ming native guidance uses zero conditioning; negative prompts are unsupported")
        from .reference_guide import normalize_guides, prepare_guides
        guides = normalize_guides(reference_guides)
        from .style_generation import normalize_styles, prepare_styles
        styles = normalize_styles(style_transfers)
        if routed_negative_prompt is not None:
            from .negative_attention import check_request
            check_request(styles=styles, partition_plan=partition_plan, transformer=self.components.transformer,
                          alpha=routing_alpha)
        prepared = prepare_inputs(self.components.processor, prompts, references=references,
                                  width=width, height=height, resolution=resolution)
        reference_pixels = prepared.generation_references()
        # The routing's empty context is "" with the negative's template and references; CFG stays on zero.
        routed_prepared = [] if routed_negative_prompt is None else [prepare_inputs(
            self.components.processor, [text] * len(prompts), references=references,
            width=width, height=height, resolution=resolution, vae_references=False)
            for text in (routed_negative_prompt, "")]
        for images in references:
            self.sampler.profile.validate_task(task, has_reference_image=bool(images), num_layers=requested_layers)
        context = phase_context if phase_context is not None else lambda _phase: nullcontext()
        check_cancel()
        with context("conditioner"):
            check_cancel()
            encoded = [encode_inputs(self.components.conditioner, prepared, requires_grad=False)]
            for value in routed_prepared:
                check_cancel()
                encoded.append(encode_inputs(self.components.conditioner, value, requires_grad=False))
            if not all(torch.isfinite(value).all() for item in encoded for value in (item.queries, item.direct)):
                raise ValueError("Ming conditioner produced nonfinite conditioning")
        check_cancel()
        with context("denoising"):
            transformer = self.components.transformer
            if self.components.vae.device != transformer.device:
                raise ValueError("Ming denoising context must place VAE and DiT on the same execution device")
            condition, *routed = (MingConditioning(
                item.queries.to(device=transformer.device, dtype=transformer.dtype),
                item.direct.to(device=transformer.device, dtype=transformer.dtype)) for item in encoded)
            routed_negative, routed_null = routed or (None, None)
            if reference_pixels is not None:
                reference_pixels = reference_pixels.to(device=transformer.device, dtype=self.components.vae.dtype)
            check_cancel()
            prepared_guides = prepare_guides(self.components.vae, guides, width=width, height=height,
                batch=len(prompts), seed=seed, check_cancel=check_cancel)
            style_height, style_width = height, width
            if styles and partition_plan is not None:
                from math import lcm
                from api.param_defaults import GENERATION_DEFAULTS
                from core.inference.partition_conditioning import bounded_reference_shape
                from .residual_unet import spatial_alignment
                budget = (GENERATION_DEFAULTS["ming_image_01_partition"]["max_target_tokens"]
                    if partition_reference_tokens is None else partition_reference_tokens)
                scale = int(getattr(self.components.vae, "spatial_scale_factor", 8))
                ah, aw = spatial_alignment(transformer)
                frames = requested_layers+1 if self.sampler.profile.inference_profile == "layer_decompose" else 1
                h, w = bounded_reference_shape((height//scale, width//scale), budget//len(styles),
                    patch=2, multiple=2*lcm(ah, aw), frames=frames)
                style_height, style_width = h*scale, w*scale
            prepared_styles = prepare_styles(self.components.vae,styles,width=style_width,height=style_height,
                batch=len(prompts),seed=seed,check_cancel=check_cancel)
            return self.sampler.run(task=task, conditioning=condition, width=width, height=height,
                steps=steps, cfg=cfg, seed=seed, requested_layers=requested_layers,
                reference_pixels=reference_pixels, negative_prompt=negative_prompt, output_type=output_type,
                cancelled=cancelled, step_callback=step_callback, reference_guides=prepared_guides,partition_plan=partition_plan,
                styles=prepared_styles,style_combine_mode=style_combine_mode,preview_callback=preview_callback,
                color_flatten_strength=color_flatten_strength,partition_reference_tokens=partition_reference_tokens,
                routed_negative=routed_negative, routed_null=routed_null, routing_alpha=routing_alpha)
