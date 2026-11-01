"""Region-local SD ControlNet/UNet prediction on one shared sampler canvas."""
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from math import lcm

from api.param_defaults import GENERATION_DEFAULTS
from core.inference.cancellation import raise_if_cancelled
from core.inference.partition_conditioning import CanvasGeometry, SpatialCondition
from core.inference.qwen_image_21_partition import Bounds, resolve_partition_plan


def normalize_partition_config(value):
    from core.inference.qwen_image_21_partition import normalize_partition_config as normalize
    try:
        return normalize(value, defaults=GENERATION_DEFAULTS["sd_partition"])
    except ValueError as exc:
        raise ValueError(str(exc).replace("qwen_image_21_partition", "sd_partition").replace("Qwen", "SD")) from exc


def validate_request(params, architecture):
    if normalize_partition_config(params.get("sd_partition"))["mode"] == "off":
        return
    if architecture not in {"sd15", "sdxl"}:
        raise ValueError("SD partition generation requires SD1.5 or SDXL")
    if any(entry.get("is_lllite") for entry in params.get("controlnet_images") or ()
           if not entry.get("is_reference_guide")):
        raise ValueError("SD partitions require residual ControlNet; LLLite conditioning hooks are unsupported")
    incompatible = [key for key in ("spectrum_enable", "fbcache_enable", "nag_enable", "use_torch_compile") if params.get(key)]
    if incompatible:
        raise ValueError("SD partition generation does not support: "+", ".join(incompatible))


def validate_pipeline_request(manager, params):
    from api.error_handlers import ValidationError
    try:
        validate_request(params, (getattr(manager, "current_model_info", None) or {}).get("type"))
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


@dataclass
class ControlNetConditioning:
    networks: object
    images: list
    scales: list
    geometry: CanvasGeometry
    gate: torch.Tensor | None = None

    def with_gate(self, gate):
        return replace(self, gate=gate)

    def predict(self, box, sample, timestep, kwargs):
        networks = self.networks
        if hasattr(networks, "nets"):
            networks = list(networks.nets)
        elif not isinstance(networks, (list, tuple, torch.nn.ModuleList)):
            networks = [networks]
        if len(networks) != len(self.images) or len(networks) != len(self.scales):
            raise ValueError("Partition ControlNet requires one image and scale per network")
        down, mid = None, None
        for network, image, scale in zip(networks, self.images, self.scales, strict=True):
            raise_if_cancelled()
            if scale == 0:
                continue
            condition = SpatialCondition(image, self.geometry).crop(box)
            if condition.shape[0] == 1 and sample.shape[0] > 1:
                condition = condition.expand(sample.shape[0], -1, -1, -1)
            if condition.shape[0] != sample.shape[0]:
                raise ValueError("Partition ControlNet conditioning batch mismatch")
            extra = {key: kwargs[key] for key in ("encoder_hidden_states", "added_cond_kwargs", "attention_mask") if key in kwargs}
            channels = network.config.in_channels
            if sample.shape[1] < channels:
                raise ValueError("Partition ControlNet channels disagree with the native UNet")
            stride = 2**(len(network.config.conditioning_embedding_out_channels)-1)
            size = tuple(side*stride for side in sample.shape[-2:])
            if condition.shape[-2:] != size:
                condition = F.interpolate(condition, size=size, mode="bilinear", align_corners=False)
            current, center = network(sample[:, :channels], timestep, controlnet_cond=condition,
                conditioning_scale=scale, return_dict=False, **extra)
            if self.gate is not None:
                gate = SpatialCondition(self.gate, self.geometry).crop(box)
                current = [r*F.interpolate(gate.to(r), size=r.shape[-2:], mode="area") for r in current]
                center = center*F.interpolate(gate.to(center), size=center.shape[-2:], mode="area")
            if down is None:
                down, mid = current, center
            else:
                if len(down) != len(current) or any(a.shape != b.shape for a, b in zip(down, current)):
                    raise ValueError("Partition ControlNet residual geometries disagree")
                down = [a+b for a, b in zip(down, current, strict=True)]
                mid = mid+center
        return down, mid


class SDPartitionUNet:
    def __init__(self, model, settings, *, record=None, progress_callback=None, pixel_stride=None, scheduler=None, reference_count=1):
        self.model = model
        self.settings = normalize_partition_config(settings)
        self.record = record
        self.progress_callback = progress_callback
        self.pixel_stride = pixel_stride
        self.scheduler = scheduler
        self.reference_count = reference_count
        self.style_context = None
        from core.models.components.latent_adapter import model_grid_alignment
        ah, aw = model_grid_alignment(model, 1)
        self.alignment = lcm(2**(len(model.config.block_out_channels)-1), ah, aw)

    def set_partition_style_context(self, context):
        self.style_context = context

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __setattr__(self, name, value):
        if name in {"model", "settings", "record", "progress_callback", "pixel_stride", "alignment", "scheduler", "reference_count", "style_context"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self.model, name, value)

    def conditioning(self, networks, images, scales, starts, ends, *, index, total, shape):
        progress = index/total
        active = [scale if scale > 0 and start <= progress <= end else 0.
                  for scale, start, end in zip(scales, starts, ends, strict=True)]
        return ControlNetConditioning(networks, images, active, CanvasGeometry(*shape))

    def _plan(self, height, width):
        settings = dict(self.settings)
        from core.rewiring.hybrid_partition import spatial_codec_radius
        halo = max(settings["halo_tokens"], *spatial_codec_radius(getattr(self.model, "vae_latent_bridge", None), 1))
        settings["halo_tokens"] = (halo+self.alignment)//2*2
        plan = resolve_partition_plan(settings, height, width, grid_multiple=1)
        if plan is None:
            return None
        inputs = []
        a = self.alignment
        for core in plan.cores:
            box = core.expanded(halo, height, width)
            inputs.append(Bounds(box.top//a*a, box.left//a*a,
                min(height, (box.bottom+a-1)//a*a), min(width, (box.right+a-1)//a*a)))
        plan = replace(plan, inputs=tuple(inputs))
        if settings["mode"] == "auto" and any(b.tokens > settings["max_target_tokens"] for b in inputs):
            raise ValueError("SD ControlNet halo/alignment exceeds the partition token ceiling")
        return plan

    @torch.no_grad()
    def __call__(self, sample, timestep, *args, **kwargs):
        from diffusers.models.unets.unet_2d_condition import UNet2DConditionOutput
        if sample.ndim != 4:
            raise ValueError("SD partition generation requires BCHW latents")
        if self.style_context is not None and self.style_context.mode == "capture":
            from core.inference.partition_conditioning import bounded_reference_shape, resize_reference
            shape = bounded_reference_shape(sample.shape[-2:], self.settings["max_target_tokens"]//self.reference_count,
                multiple=self.alignment)
            sample = resize_reference(sample, shape)
            kwargs = dict(kwargs)
            if kwargs.get("_sushi_alignment_noise") is not None:
                kwargs["_sushi_alignment_noise"] = resize_reference(kwargs["_sushi_alignment_noise"], shape)
            return self.model(sample, timestep, *args, **kwargs)
        height, width = sample.shape[-2:]
        plan = self._plan(height, width)
        provider = kwargs.pop("down_block_additional_residuals", None)
        mid = kwargs.pop("mid_block_additional_residual", None)
        geometry = CanvasGeometry(height, width)
        boxes = [(Bounds(0, 0, height, width), Bounds(0, 0, height, width))] if plan is None else zip(plan.cores, plan.inputs)
        result = None
        return_dict = kwargs.get("return_dict", True)
        noise = kwargs.pop("_sushi_alignment_noise", None)
        session = getattr(self.model, "_sushi_sd_noise_session", None)
        if noise is None and session is not None:
            noise = session.exposure(timestep, sample)
        for core, box in boxes:
            raise_if_cancelled()
            tile = SpatialCondition(sample, geometry).crop(box)
            tile_kwargs = dict(kwargs)
            tile_noise = None if noise is None else SpatialCondition(noise, geometry).crop(box)
            if tile_noise is not None:
                tile_kwargs["_sushi_alignment_noise"] = tile_noise
            if isinstance(provider, ControlNetConditioning):
                native = tile
                if getattr(self.model, "vae_latent_bridge", None) is not None:
                    from core.inference.sd_codec_boundary import coefficients
                    from core.models.components.sd_vae_alignment import map_input
                    alpha, sigma, _ = coefficients(self.scheduler, timestep, tile)
                    native = map_input(self.model, tile, alpha=alpha, sigma=sigma, noise=tile_noise)
                down, center = provider.predict(box, native, timestep, tile_kwargs)
            else:
                down = None if provider is None else [SpatialCondition(value, geometry).crop(box) for value in provider]
                center = None if mid is None else SpatialCondition(mid, geometry).crop(box)
            if down is not None:
                tile_kwargs["down_block_additional_residuals"] = down
            if center is not None:
                tile_kwargs["mid_block_additional_residual"] = center
            value = self.model(tile, timestep, *args, **tile_kwargs)
            prediction = value.sample if return_dict else value[0]
            if prediction.shape[-2:] != tile.shape[-2:]:
                raise ValueError("SD partition prediction changed its spatial grid")
            if result is None:
                result = prediction.new_empty((*prediction.shape[:-2], height, width))
            result[..., core.top:core.bottom, core.left:core.right] = prediction[...,
                core.top-box.top:core.bottom-box.top, core.left-box.left:core.right-box.left]
            del down, center, value, prediction, tile_kwargs
        actual = None if plan is None else dict(plan.metadata(), patch_height=height, patch_width=width,
            pixel_token_stride=self.pixel_stride, largest_input_tokens=max(b.tokens for b in plan.inputs))
        if self.record is not None:
            if actual is None:
                self.record.pop("sd_partition_actual", None)
            else:
                self.record["sd_partition_actual"] = actual
        setter = getattr(self.progress_callback, "set_partition", None)
        if setter is not None:
            setter(actual)
        return UNet2DConditionOutput(sample=result) if return_dict else (result,)


def generation_unet(model, settings, *, record=None, progress_callback=None, pixel_stride=None, scheduler=None, reference_count=1):
    config = normalize_partition_config(settings)
    if config["mode"] == "off":
        if record is not None:
            record.pop("sd_partition_actual", None)
        return None
    if hasattr(model, "_orig_mod"):
        raise ValueError("SD partition generation does not support compiled UNet forwards")
    return SDPartitionUNet(model, config, record=record, progress_callback=progress_callback, pixel_stride=pixel_stride,
        scheduler=scheduler, reference_count=reference_count)
