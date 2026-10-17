"""Native packed-flow port for the common target-codec refiner."""
from contextlib import nullcontext
import json

import torch

from core.models.components.local_refiner import (
    CodecGridSpec, PredictionPort, RefinerSpec, StepSpec, MODULE_NAME,
    canonical_digest, create_refiner, read_manifest,
)
from core.models.components.vae_registry import _pack_2x2, _unpack_2x2

PREFIX = MODULE_NAME + "."
PROFILES = {"image_p2_k128_l4": 128, "image_p2_k256_l4": 256}


def make_spec(config, codec, profile, *, width=0, normalization_channels=None, step_embedding_width=None):
    from .codec_artifact import is_native_bundle
    if not is_native_bundle(codec):
        raise ValueError("MOSS local refiner requires a declared native bundled codec")
    channels = codec["config"]["latent_channels"]
    if config["latent_channels"] != channels * 4:
        raise ValueError("MOSS local refiner packed channels disagree with the codec")
    if profile not in (*PROFILES, "image_p2_l4") or type(width) is not int or width < 0:
        raise ValueError("Invalid MOSS local-refiner profile/width")
    width = width or PROFILES.get(profile, 0)
    if not width:
        raise ValueError("Custom MOSS local-refiner profile requires positive width")
    profile = profile if PROFILES.get(profile) == width else "image_p2_l4"
    if profile == "image_p2_l4" or width % 2 or width < channels:
        normalization_channels = normalization_channels or width
        step_embedding_width = step_embedding_width or width
    identity = codec["hash"]
    normalization = json.dumps({k: codec[k] for k in ("norm", "norm_pack", "config")}, sort_keys=True)
    grid = CodecGridSpec(channels, ("height", "width"), identity, identity,
        canonical_digest(codec), normalization, "target_native_image_scale_8")
    return RefinerSpec(grid, PredictionPort("eps_minus_x0",
        StepSpec(("sigma",), "t0_clean_physical_sigma")), profile,
        "last_joint_image_before_final_norm", config["dim"], (2, 2), width, 4, (3, 3),
        normalization_channels=normalization_channels, step_embedding_width=step_embedding_width)


def install_from_metadata(model, metadata, codec, *, state_dict, quant_layers=()):
    manifest = read_manifest(metadata, state_dict)
    if manifest is None:
        return
    if (quant_layers or getattr(model, "vae_latent_bridge", None) is not None
            or getattr(model, "_residual_unet_spec", None) is not None or len(manifest["entries"]) != 1):
        raise ValueError("MOSS local refiner requires native resident floating execution")
    entry = manifest["entries"][0]
    saved = RefinerSpec.from_dict(entry["spec"])
    expected = make_spec(model.config, codec, saved.profile, width=saved.width,
        normalization_channels=saved.normalization_channels, step_embedding_width=saved.step_embedding_width)
    if (entry["prefix"] != PREFIX or entry["stream"] != "image" or entry["owner"] != "unet"
            or saved != expected):
        raise ValueError("MOSS local-refiner codec/clock/feature declaration mismatch")
    mode = metadata.get("sushi.latent_refiner.training_mode")
    if mode is not None and mode not in ("joint", "refiner_only", "base_only"):
        raise ValueError("Invalid saved MOSS local-refiner training mode")
    model.add_module(MODULE_NAME, create_refiner(saved, seed=entry["seed"]))
    model.local_refiner_manifest = manifest
    model.local_refiner_saved_mode = mode


def validate_execution(model, *, skip_layers=None, control=None, nag=None):
    from core.adapters import is_adapter_covered, count_quantized_linears
    from .inference_cache import _ACTIVE as inference_cache
    from .training_depth import _ACTIVE as training_depth
    cache = inference_cache.get()
    if (skip_layers or control is not None or nag is not None
            or getattr(model, "vae_latent_bridge", None) is not None
            or getattr(model, "_residual_unet_spec", None) is not None
            or getattr(model, "_layer_offload_conductor", None) is not None
            or hasattr(model, "_orig_mod") or training_depth.get() is not None
            or cache is not None and cache.model is model
            or count_quantized_linears(model)
            or any(is_adapter_covered(layer) for layer in model.modules())):
        raise ValueError("MOSS local refiner requires native resident floating execution without adapters or reuse")


def base_context(model):
    mode = getattr(model, "local_refiner_training_mode", getattr(model, "local_refiner_saved_mode", None))
    return torch.no_grad() if mode == "refiner_only" else nullcontext()


def refine(model, states, prediction, features, timestep):
    module = getattr(model, MODULE_NAME)
    batch = states.shape[0]
    times = torch.as_tensor(timestep, device=states.device, dtype=torch.float32).reshape(-1)
    if times.numel() == 1:
        times = times.expand(batch)
    if times.shape != (batch,) or not torch.isfinite(times).all() or torch.any((times < 0) | (times > 1000)):
        raise ValueError("MOSS local refiner requires the current timestep in [0,1000] for every image")
    hidden = torch.cat(features)
    raw = module.predict(_unpack_2x2(states), _unpack_2x2(prediction), hidden,
        (times / 1000).reshape(batch, 1), checkpoint_blocks=model.training and model.gradient_checkpointing)
    return _pack_2x2(raw)


def validate_export(model, metadata):
    module = getattr(model, MODULE_NAME, None)
    if module is None:
        return
    from core.models.common.vae_source import read_vae_declaration
    spec = module.spec
    expected = make_spec(model.config, read_vae_declaration(metadata), spec.profile, width=spec.width,
        normalization_channels=spec.normalization_channels, step_embedding_width=spec.step_embedding_width)
    if spec != expected:
        raise ValueError("MOSS local-refiner export codec differs from its prediction contract")
