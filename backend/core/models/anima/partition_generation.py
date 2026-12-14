"""Partition the host prediction, then refine the assembled external canvas once."""
import torch

from core.models.components.local_refiner import MODULE_NAME
from core.training.partition import PartitionBox
from core.inference.partition_conditioning import CanvasGeometry, SpatialCondition
from .stagewise_overlap import FineOverlap


def report_partition(callback, options):
    setter = getattr(callback, "set_anima_partition", None)
    if setter is not None:
        setter((options or {}).get("anima_partition_actual"))


def normalize_partition_config(value):
    from api.param_defaults import GENERATION_DEFAULTS
    from core.inference.qwen_image_21_partition import normalize_partition_config as normalize
    try:
        return normalize(value, defaults=GENERATION_DEFAULTS["anima_partition"])
    except ValueError as exc:
        raise ValueError(str(exc).replace("qwen_image_21_partition", "anima_partition").replace("Qwen", "Anima")) from exc


def partition_geometry(model):
    from math import lcm
    from core.models.components.latent_adapter import model_grid_alignment
    from core.rewiring.hybrid_partition import source_grid_codec_radius, resolved_partition_halo, spatial_codec_radius
    from .vae_alignment import generation_token_stride
    topology = getattr(model, '_residual_unet_spec', None) or {}
    parent = topology.get('parent_grid')
    lift = parent['target_stride']/parent['source_stride'] if parent else 2 if getattr(model, 'token_lift_io', None) is not None else 1
    halo = max(source_grid_codec_radius(getattr(model, 'vae_latent_bridge', None), 2))
    if topology.get('method') == 'hybrid_unet_ssdit':
        halo = resolved_partition_halo(halo,
            codec_radius=spatial_codec_radius(getattr(model, 'vae_latent_bridge', None), 2))
    has_global_kv = getattr(model, 'anima_global_kv', None) is not None
    has_stagewise = not has_global_kv and getattr(model, '_anima_stagewise', None) is not None
    return dict(pixel_token_stride=generation_token_stride(model),
        grid_multiple=lcm(*model_grid_alignment(model, model.patch_spatial)),
        minimum_halo_tokens=(halo + 1)//2*2, token_multiplier=lift**2,
        global_adapter=not has_global_kv and not has_stagewise and getattr(model, 'anima_partition_global_adapter', None) is not None,
        execution='global_kv_v1' if has_global_kv else 'stagewise_v1' if has_stagewise else 'local')


def resolve_model_partition_plan(model, value, height, width):
    from core.inference.qwen_image_21_partition import resolve_partition_plan
    settings, geometry = normalize_partition_config(value), partition_geometry(model)
    if settings['mode'] == 'off':
        return None
    multiplier, multiple = geometry['token_multiplier'], geometry['grid_multiple']
    limit = settings['max_target_tokens']
    settings['max_target_tokens'] = max(1, int(limit/multiplier))
    settings['halo_tokens'] = max(settings['halo_tokens'], geometry['minimum_halo_tokens'])
    halo = settings['halo_tokens']
    minimum_side = multiple + 2*((halo + multiple-1)//multiple)*multiple
    minimum = min(height, minimum_side)*min(width, minimum_side)*multiplier
    if settings['mode'] == 'auto' and (limit < multiplier or limit < minimum):
        raise ValueError(f'Anima Auto token ceiling {limit} cannot cover the required halo {halo} '
            f'on the {height}x{width} source patch grid (alignment {multiple}); '
            f'at least {minimum:g} target tokens are required. '
            'The ceiling includes halo inputs; neither halo nor ceiling was changed.')
    try:
        return resolve_partition_plan(settings, height, width, grid_multiple=multiple)
    except ValueError as exc:
        raise ValueError(str(exc).replace('Qwen', 'Anima').replace('qwen_image_21_partition', 'anima_partition')) from exc


class AnimaPartitionExecutor:
    def __init__(self, model, settings, *, options=None, cancelled=None):
        from .anima_pipeline_ops import _unwrap_transformer
        topology = getattr(model, '_residual_unet_spec', None)
        if (model is not _unwrap_transformer(model) or topology is not None and topology.get('method') not in {'residual_delta_unet', 'hybrid_unet_ssdit'}
                or hasattr(model, "_orig_mod") or model.patch_spatial != 2 or model.patch_temporal != 1):
            raise ValueError("Anima partition generation requires the native forward")
        options = {} if options is None else options
        if any(options.get(key) for key in ("spectrum_enable", "fbcache_enable")):
            raise ValueError("Anima partition generation does not support prediction caches")
        self.model, self.settings = model, normalize_partition_config(settings)
        self.options, self.cancelled = options, cancelled
        self._overlap_key = self._overlap = None

    @torch.no_grad()
    def __call__(self, x, timesteps, context=None, *, padding_mask=None, **kwargs):
        from .local_refiner import refine
        from .vae_alignment import generation_token_stride, latent_geometry
        if x.ndim != 5 or x.shape[2] != 1 or x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("Anima partition generation requires a single patch-aligned image")
        h, w = x.shape[-2]//2, x.shape[-1]//2
        lift = 2 if getattr(self.model, 'token_lift_io', None) is not None else 1
        parent = (getattr(self.model, '_residual_unet_spec', None) or {}).get('parent_grid')
        if parent:
            lift = parent['target_stride']/parent['source_stride']
        from core.models.components.latent_adapter import model_grid_alignment
        ah, aw = model_grid_alignment(self.model, self.model.patch_spatial)
        plan = resolve_model_partition_plan(self.model, self.settings, h, w)
        if plan is None:
            self.options.pop("anima_partition_actual", None)
            return self.model(x, timesteps, context, padding_mask=padding_mask, **kwargs)
        if (ah, aw) != (1, 1) and (getattr(self.model, '_residual_unet_spec', None) or {}).get('token_lift'):
            raise ValueError('Anima lifted partition generation requires one parent-aligned U-Net level')
        global_kv_active = getattr(self.model, 'anima_global_kv', None) is not None
        stagewise = not global_kv_active and getattr(self.model,'_anima_stagewise',None) is not None
        overlap = None
        if stagewise and plan.cores != plan.inputs:
            key = (plan, x.device)
            if self._overlap_key != key:
                self._overlap = FineOverlap(plan, self.settings['halo_tokens'], self.model.patch_spatial, x.device)
                self._overlap_key = key
            overlap = self._overlap
        refiner = getattr(self.model, MODULE_NAME, None)
        output = torch.zeros_like(x, dtype=torch.float32) if overlap is not None else torch.empty_like(x)
        hidden = None
        noise = kwargs.pop("alignment_noise", None)
        if any(key.startswith("partition_") or key == "return_refiner_inputs" for key in kwargs):
            raise ValueError("Nested Anima partition generation is unsupported")
        canvas = CanvasGeometry(h, w)
        source = SpatialCondition(x, canvas)
        gkv_state = None
        if global_kv_active:
            from .partition_global_kv import capture_global_pass
            gkv_state = capture_global_pass(
                self.model, x, timesteps, context, padding_mask=padding_mask,
                target_input_ids=kwargs.get("target_input_ids"),
                target_attention_mask=kwargs.get("target_attention_mask"),
                source_attention_mask=kwargs.get("source_attention_mask"),
                fps=kwargs.get("fps"), alignment_noise=noise,
            )
        stages = (self.model(x,timesteps,context,padding_mask=padding_mask,
            stagewise_boxes=overlap if overlap is not None else plan.cores,
            stagewise_cancelled=self.cancelled,**kwargs) if stagewise else None)
        for index,(core, box) in enumerate(zip(plan.cores, plan.inputs, strict=True)):
            if self.cancelled is not None:
                self.cancelled()
            value = stages.predict(index).unsqueeze(2) if stages is not None else self.model(source.crop(box), timesteps, context,
                padding_mask=None if padding_mask is None else SpatialCondition(padding_mask, canvas).crop(box),
                partition_box=PartitionBox(box.top, box.left, box.bottom, box.right),
                partition_full_latents=x, partition_full_noise=noise,
                alignment_noise=None if noise is None else SpatialCondition(noise, canvas).crop(box),
                return_refiner_inputs=refiner is not None,
                global_kv_state=gkv_state, **kwargs)
            if overlap is not None:
                overlap.add_prediction(output, index, value)
                continue
            if refiner is not None:
                value, features = value
                if hidden is None:
                    hidden = features.new_empty(features.shape[0], 1, h, w, features.shape[-1])
                hidden[:, :, core.top:core.bottom, core.left:core.right] = features[:, :,
                    core.top-box.top:core.bottom-box.top, core.left-box.left:core.right-box.left]
            output[..., core.top*2:core.bottom*2, core.left*2:core.right*2] = value[...,
                (core.top-box.top)*2:(core.bottom-box.top)*2, (core.left-box.left)*2:(core.right-box.left)*2]
        if overlap is not None:
            output = output.to(x.dtype)
        tile_shape = (min(c.height for c in plan.cores)*2, min(c.width for c in plan.cores)*2)
        output = refine(self.model, x, output, hidden, timesteps, tile_shape=tile_shape, cancelled=self.cancelled)
        scale, _ = latent_geometry(self.model)
        self.options["anima_partition_actual"] = dict(plan.metadata(), patch_height=h, patch_width=w,
            latent_height=h*2, latent_width=w*2, full_target_tokens=h*w*lift**2,
            largest_input_tokens=max(box.tokens for box in plan.inputs)*lift**2, patch_stride=2,
            token_lift_factor=lift,
            pixel_token_stride=parent['source_stride'] if parent else generation_token_stride(self.model)//lift, codec_scale=scale,
            global_adapter=not global_kv_active and not stagewise and getattr(self.model, "anima_partition_global_adapter", None) is not None,
            execution='global_kv_v1' if global_kv_active else 'stagewise_v1' if stagewise else 'local',
            refiner="assembled_canvas_tiled" if refiner is not None else None)
        if stagewise:
            self.options["anima_partition_actual"].update(
                requested_halo_tokens=self.settings['halo_tokens'],
                effective_halo_tokens=self.settings['halo_tokens'] if overlap is not None else 0)
        return output


def armed_wrappers(model):
    """Split a NegPip / negative-attention wrapper chain into ``(wrappers, base)``."""
    from core.inference.negative_attention_anima import AnimaNegativeAttentionWrapper
    from core.inference.negpip_anima import AnimaNegPipWrapper
    wrappers = []
    while isinstance(model, (AnimaNegPipWrapper, AnimaNegativeAttentionWrapper)):
        wrappers.append(model)
        model = model.transformer
    return wrappers, model


class _ArmedPartitionDriver:
    """Keep cross-attention wrapper state armed across every tile/stage of a partitioned call."""

    def __init__(self, wrappers, executor):
        self._wrappers = wrappers
        self._executor = executor

    def __call__(self, *args, **kwargs):
        from contextlib import ExitStack
        with ExitStack() as stack:
            for wrapper in self._wrappers:
                stack.enter_context(wrapper.armed())
            return self._executor(*args, **kwargs)


def generation_model(model, options, *, cancelled=None, wrapped=False, reference=False):
    settings = normalize_partition_config((options or {}).get("anima_partition"))
    if settings["mode"] == "off":
        if options is not None:
            options.pop("anima_partition_actual", None)
        return model
    if wrapped:
        raise ValueError("Anima partition generation does not support guidance wrappers")
    wrappers, base = armed_wrappers(model)
    executor = AnimaPartitionExecutor(base, settings, options=options, cancelled=cancelled)
    return _ArmedPartitionDriver(wrappers, executor) if wrappers else executor


def bounded_style_shape(model, options, shape, count):
    settings = normalize_partition_config((options or {}).get("anima_partition"))
    if settings["mode"] == "off":
        return shape
    from math import lcm
    from core.models.components.latent_adapter import model_grid_alignment
    from core.inference.partition_conditioning import bounded_reference_shape
    ah, aw = model_grid_alignment(model, model.patch_spatial)
    multiple = 2*lcm(ah, aw)
    topology = getattr(model, "_residual_unet_spec", None) or {}
    parent = topology.get("parent_grid")
    lift = parent["target_stride"]/parent["source_stride"] if parent else 2 if topology.get("token_lift") else 1
    return bounded_reference_shape(shape, settings["max_target_tokens"]//count,
        patch=2/lift, multiple=multiple)


def bounded_style_inputs(model, options, config, clean, noise, references):
    if config is None and not references:
        return config, clean, noise, references
    from core.inference.partition_conditioning import resize_reference
    count = len(references) if references else 1
    def bound(c, n):
        shape = bounded_style_shape(model, options, c.shape[-2:], count)
        return resize_reference(c, shape), resize_reference(n, shape)
    if references:
        references = [(cfg, *bound(c, n)) for cfg, c, n in references]
    elif clean is not None:
        clean, noise = bound(clean, noise)
    return config, clean, noise, references
