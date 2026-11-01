"""Partition the host prediction, then refine the assembled external canvas once."""
import torch

from core.models.components.local_refiner import MODULE_NAME
from core.training.partition import PartitionBox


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


class AnimaPartitionExecutor:
    def __init__(self, model, settings, *, options=None, cancelled=None):
        from .anima_pipeline_ops import _unwrap_transformer
        topology = getattr(model, '_residual_unet_spec', None)
        if (model is not _unwrap_transformer(model) or topology is not None and not (topology.get('token_lift') or topology.get('parent_grid') or topology.get('preserve_output'))
                or hasattr(model, "_orig_mod") or model.patch_spatial != 2 or model.patch_temporal != 1):
            raise ValueError("Anima partition generation requires the native forward")
        options = {} if options is None else options
        if any(options.get(key) for key in ("spectrum_enable", "fbcache_enable")):
            raise ValueError("Anima partition generation does not support prediction caches")
        self.model, self.settings = model, normalize_partition_config(settings)
        self.options, self.cancelled = options, cancelled

    @torch.no_grad()
    def __call__(self, x, timesteps, context=None, *, padding_mask=None, **kwargs):
        from core.inference.qwen_image_21_partition import resolve_partition_plan
        from .local_refiner import refine
        from .vae_alignment import generation_token_stride, latent_geometry
        if x.ndim != 5 or x.shape[2] != 1 or x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("Anima partition generation requires a single patch-aligned image")
        h, w = x.shape[-2]//2, x.shape[-1]//2
        lift = 2 if getattr(self.model, 'token_lift_io', None) is not None else 1
        parent = (getattr(self.model, '_residual_unet_spec', None) or {}).get('parent_grid')
        if parent:
            lift = parent['target_stride']/parent['source_stride']
        if self.settings['mode'] == 'auto' and self.settings['max_target_tokens'] < lift**2:
            raise ValueError('Anima lifted partitions require at least four fine tokens per parent')
        settings = dict(self.settings, max_target_tokens=max(1, int(self.settings['max_target_tokens']/lift**2)))
        from core.rewiring.hybrid_partition import source_grid_codec_radius, resolved_partition_halo, spatial_codec_radius
        halo = max(settings['halo_tokens'], max(source_grid_codec_radius(getattr(self.model, 'vae_latent_bridge', None), 2)))
        topology = getattr(self.model, '_residual_unet_spec', None)
        if (topology or {}).get('method') == 'hybrid_unet_ssdit':
            halo = resolved_partition_halo(topology, 'main', halo,
                codec_radius=spatial_codec_radius(getattr(self.model, 'vae_latent_bridge', None), 2))
        settings['halo_tokens'] = (halo + 1)//2*2
        from core.models.components.latent_adapter import model_grid_alignment
        from math import lcm
        ah, aw = model_grid_alignment(self.model, self.model.patch_spatial)
        plan = resolve_partition_plan(settings, h, w, grid_multiple=lcm(ah,aw))
        if plan is None:
            self.options.pop("anima_partition_actual", None)
            return self.model(x, timesteps, context, padding_mask=padding_mask, **kwargs)
        if (ah, aw) != (1, 1) and (getattr(self.model, '_residual_unet_spec', None) or {}).get('token_lift'):
            raise ValueError('Anima lifted partition generation requires one parent-aligned U-Net level')
        if getattr(self.model, "_style_ctx", None):
            raise ValueError("Anima partition generation does not support reference-style")
        refiner = getattr(self.model, MODULE_NAME, None)
        output, hidden = torch.empty_like(x), None
        noise = kwargs.pop("alignment_noise", None)
        if any(key.startswith("partition_") or key == "return_refiner_inputs" for key in kwargs):
            raise ValueError("Nested Anima partition generation is unsupported")
        for core, box in zip(plan.cores, plan.inputs, strict=True):
            if self.cancelled is not None:
                self.cancelled()
            crop = (..., slice(box.top*2, box.bottom*2), slice(box.left*2, box.right*2))
            value = self.model(x[crop], timesteps, context,
                padding_mask=None if padding_mask is None else padding_mask[crop],
                partition_box=PartitionBox(box.top, box.left, box.bottom, box.right),
                partition_full_latents=x, partition_full_noise=noise,
                alignment_noise=None if noise is None else noise[crop],
                return_refiner_inputs=refiner is not None, **kwargs)
            if refiner is not None:
                value, features = value
                if hidden is None:
                    hidden = features.new_empty(features.shape[0], 1, h, w, features.shape[-1])
                hidden[:, :, core.top:core.bottom, core.left:core.right] = features[:, :,
                    core.top-box.top:core.bottom-box.top, core.left-box.left:core.right-box.left]
            output[..., core.top*2:core.bottom*2, core.left*2:core.right*2] = value[...,
                (core.top-box.top)*2:(core.bottom-box.top)*2, (core.left-box.left)*2:(core.right-box.left)*2]
        tile_shape = (min(c.height for c in plan.cores)*2, min(c.width for c in plan.cores)*2)
        output = refine(self.model, x, output, hidden, timesteps, tile_shape=tile_shape, cancelled=self.cancelled)
        scale, _ = latent_geometry(self.model)
        self.options["anima_partition_actual"] = dict(plan.metadata(), patch_height=h, patch_width=w,
            latent_height=h*2, latent_width=w*2, full_target_tokens=h*w*lift**2,
            largest_input_tokens=max(box.tokens for box in plan.inputs)*lift**2, patch_stride=2,
            token_lift_factor=lift,
            pixel_token_stride=parent['source_stride'] if parent else generation_token_stride(self.model)//lift, codec_scale=scale,
            global_adapter=getattr(self.model, "anima_partition_global_adapter", None) is not None,
            refiner="assembled_canvas_tiled" if refiner is not None else None)
        return output


def generation_model(model, options, *, cancelled=None, wrapped=False, reference=False):
    settings = normalize_partition_config((options or {}).get("anima_partition"))
    if settings["mode"] == "off":
        if options is not None:
            options.pop("anima_partition_actual", None)
        return model
    if wrapped or reference:
        raise ValueError("Anima partition generation does not support guidance wrappers or reference-style")
    return AnimaPartitionExecutor(model, settings, options=options, cancelled=cancelled)
