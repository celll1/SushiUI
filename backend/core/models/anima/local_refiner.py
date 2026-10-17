"""Anima's external-velocity port for the common local refiner."""
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch

from core.models.components.local_refiner import (
    CodecGridSpec, PredictionPort, RefinerSpec, StepSpec, MODULE_NAME,
    canonical_digest, create_refiner, manifest_entry, read_manifest, make_manifest, expected_shapes,
)


PROFILES = {"image_p2_k128_l4": 128, "image_p2_k256_l4": 256}
PREFIX = MODULE_NAME + "."


def supports_outer_grid(topology):
    # Residual U-Nets restore the native outer grid before the refiner tap.
    return topology is None or (
        topology.get('architecture') == 'anima'
        and topology.get('method') in ('residual_delta_unet', 'hybrid_unet_ssdit')
        and not topology.get('parent_grid')
        and len(topology.get('streams', [])) == 1
        and topology['streams'][0].get('name') == 'main')


def resolve_profile(profile, width=0, *, saved=None):
    if type(width) is not int or width < 0:
        raise ValueError("Local refiner width must be a nonnegative integer")
    if profile not in (None, "", "image_p2_l4", *PROFILES):
        raise ValueError("Unsupported local refiner profile")
    resolved = width or (saved.width if saved is not None else PROFILES.get(profile, 0))
    if not resolved:
        raise ValueError("First local-refiner attach requires an explicit profile or positive width")
    selected = profile if PROFILES.get(profile) == resolved else "image_p2_l4"
    return selected, resolved


def make_spec(config, alignment, profile, *, width=0, normalization_channels=None, step_embedding_width=None):
    from core.models.components.latent_adapter import uses_exposure_noise
    profile, width = resolve_profile(profile, width)
    canonical = alignment is not None and alignment.get('grid_transport') is not None
    if (alignment is None or not canonical and (alignment.get("version") != 2
            or alignment.get("passthrough") != "full") or uses_exposure_noise(alignment)):
        raise ValueError("Local refiner requires a supported profile and leak-free v2 full-passthrough alignment")
    if config["patch_spatial"] != 2 or config["patch_temporal"] != 1:
        raise ValueError("Anima local refiner requires single-image spatial patch 2")
    if any(not isinstance(alignment.get(key), str) or not alignment[key]
           for key in ("source_identity", "target_identity")):
        raise ValueError("Local refiner requires explicit source and target codec identities")
    grid = CodecGridSpec(alignment["new_channels"], ("height", "width"),
        alignment["source_identity"], alignment["target_identity"], canonical_digest(alignment),
        json.dumps({k: alignment[k] for k in ("norm", "norm_pack")}, sort_keys=True),
        "target_native_image_scale_"+str(alignment["new_scale"]))
    custom = profile == "image_p2_l4" or width % 2 or width < grid.channels
    if custom:
        normalization_channels = normalization_channels or width
        step_embedding_width = step_embedding_width or width
    return RefinerSpec(grid, PredictionPort("eps_minus_x0", StepSpec(("sigma",), "t0_clean_physical_sigma")),
                       profile, "last_block_before_final_layer", config["model_channels"], (2, 2),
                       width, 4, (3, 3), normalization_channels=normalization_channels,
                       step_embedding_width=step_embedding_width)


def install_from_metadata(model, metadata, config, alignment, *, state_dict=None, topology=None):
    manifest = read_manifest(metadata, state_dict)
    if manifest is None:
        return
    if not supports_outer_grid(topology) or len(manifest["entries"]) != 1:
        raise ValueError("Anima local refiner requires a native single image stream")
    entry = manifest["entries"][0]
    saved = RefinerSpec.from_dict(entry["spec"])
    if (entry["prefix"] != PREFIX or entry["stream"] != "image" or entry["owner"] != "unet"
            or saved != make_spec(config, alignment, saved.profile, width=saved.width,
                                 normalization_channels=saved.normalization_channels,
                                 step_embedding_width=saved.step_embedding_width)):
        raise ValueError("Anima local refiner codec/clock/feature/profile declaration mismatch")
    if getattr(model, MODULE_NAME, None) is None:
        model.add_module(MODULE_NAME, create_refiner(saved, seed=entry["seed"]))
    model.local_refiner_manifest = manifest
    mode = metadata.get("sushi.latent_refiner.training_mode")
    if mode is not None and mode not in ("joint", "refiner_only", "base_only"):
        raise ValueError("Invalid saved local-refiner training mode")
    model.local_refiner_saved_mode = mode


def configure_training(trainer):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    model, config = trainer.transformer, trainer.config
    request = config.get("latent_refiner", defaults["latent_refiner"])
    profile = config.get("latent_refiner_profile", defaults["latent_refiner_profile"])
    width = config.get("latent_refiner_width", defaults["latent_refiner_width"])
    module = getattr(model, MODULE_NAME, None)
    if request in ("off", "detach"):
        if module is not None:
            from core.training.ops.training_method import is_full_finetune
            if not is_full_finetune(trainer):
                raise ValueError('Removing an equipped local refiner requires full_finetune export')
        from core.training.local_refiner import detach
        detach(trainer, model)
        return
    if request == "inherit" and module is None:
        mode = config.get("latent_refiner_training_mode", defaults["latent_refiner_training_mode"])
        if profile or width or mode != defaults["latent_refiner_training_mode"]:
            raise ValueError("A local-refiner profile requires explicit attach or an equipped artifact")
        return
    from core.training.ops.training_method import is_full_finetune
    if not is_full_finetune(trainer):
        raise ValueError("Anima local refiner training requires full_finetune")
    if not getattr(trainer, "train_unet", config.get("train_unet", True)):
        raise ValueError("Anima local refiner requires train_unet=true")
    validate_options(config)
    if request == "attach" and module is None:
        from .residual_unet import native_config
        alignment = getattr(getattr(model, "vae_latent_bridge", None), "declaration", None)
        resolved = make_spec(native_config(model), alignment, profile, width=width)
        seed = (int(getattr(trainer, "seed", config.get("seed", 0)) or 0)
                + int(canonical_digest({"spec": resolved.profile, "parent": str(trainer.model_path)})[:15], 16)) % (2**63)
        module = create_refiner(resolved, seed=seed).to(device=next(model.parameters()).device)
        model.add_module(MODULE_NAME, module)
        model.local_refiner_manifest = make_manifest([manifest_entry(resolved, prefix=PREFIX, seed=seed)])
        trainer.local_refiner_newly_attached = True
    elif module is not None and (profile or width):
        selected, requested_width = resolve_profile(profile, width, saved=module.spec)
        if requested_width != module.spec.width:
            from core.models.components.local_refiner_resize import resize_refiner
            source_manifest = deepcopy(model.local_refiner_manifest)
            entry = source_manifest["entries"][0]
            seed = (entry["seed"] + int(canonical_digest({"width": requested_width,
                    "source": asdict(module.spec)})[:15], 16)) % (2**63)
            policy = config.get("latent_refiner_resize_policy", defaults["latent_refiner_resize_policy"])
            resized = resize_refiner(module, requested_width, seed=seed, profile=selected,
                                     allow_shrink=policy == "truncate")
            source = Path(trainer.model_path)
            state_file = source.with_name(source.name.split(".safetensors", 1)[0]+"_state.json")
            saved_state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
            saved_step = saved_state.get("global_step", 0)
            source_mode = (saved_state.get("local_refiner_state") or {}).get("mode")
            source_mode = source_mode or getattr(model, "local_refiner_saved_mode",
                                                getattr(model, "local_refiner_training_mode", None))
            record = dict(stream=entry["stream"], from_width=module.spec.width, to_width=requested_width,
                policy=policy, seed=seed, step=saved_step, parent=str(source),
                source_spec=canonical_digest(asdict(module.spec)), target_spec=canonical_digest(asdict(resized.spec)))
            trainer.local_refiner_resize = dict(source_manifest=source_manifest, source_spec=module.spec,
                source_shapes=expected_shapes(module.spec), seed=seed, record=record,
                source_mode=source_mode)
            model.add_module(MODULE_NAME, resized)
            model.local_refiner_manifest = make_manifest(
                [manifest_entry(resized.spec, prefix=PREFIX, seed=entry["seed"])],
                resizes=[*source_manifest.get("resizes", []), record])
            print(f"[LocalRefiner] Width {module.spec.width} -> {requested_width} ({policy}); "
                  "preserving mapped weights/EMA and resetting branch optimizer moments only")
            module = resized
    mode = config.get("latent_refiner_training_mode", defaults["latent_refiner_training_mode"])
    if not config.get("_local_refiner_mode_explicit", "latent_refiner_training_mode" in config):
        mode = getattr(model, "local_refiner_saved_mode", None) or mode
    if getattr(trainer, "local_refiner_newly_attached", False) and mode == "base_only":
        raise ValueError("A newly attached zero local refiner must be trained")
    model.local_refiner_training_mode = mode
    source = Path(trainer.model_path)
    state_file = source.with_name(source.name.split(".safetensors", 1)[0]+"_state.json")
    if state_file.is_file():
        from core.training.local_refiner import guard_resume_state
        guard_resume_state(trainer, json.loads(state_file.read_text(encoding="utf-8")))


def validate_options(config):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    width = config.get("latent_refiner_width", defaults["latent_refiner_width"])
    if type(width) is not int or width < 0:
        raise ValueError("Local refiner width must be a nonnegative integer")
    if config.get("latent_refiner_resize_policy", defaults["latent_refiner_resize_policy"]) not in ("preserve", "truncate"):
        raise ValueError("Unknown local refiner resize policy")
    if config.get("training_method", "full_finetune") != "full_finetune":
        raise ValueError("Local refiner requires full_finetune")
    for key in ("repa_enable", "tread_enable", "blockskip_enable", "dit_block_skip_enable", "fbcache_enable",
                "spectrum_enable", "nag_enable", "torch_compile_enable", "use_torch_compile"):
        if config.get(key):
            raise ValueError(f"Local refiner is not supported with {key}")
    if config.get("torch_compile", "off") not in (None, False, "off") or config.get("block_skip_rate", 0) > 0:
        raise ValueError("Local refiner does not support compile or block dropout")
    topology = config.get('dit_rewiring_spec')
    if not supports_outer_grid(topology) or config.get("controlnets") or config.get("loras"):
        raise ValueError("Local refiner requires a native forward without external adapters")
    if config.get("fp8_base_dtype") or config.get("unet_quantization") not in (None, "none"):
        raise ValueError("Local refiner does not support backbone quantization")


def validate_buckets(trainer, bucket_manager):
    model = trainer.transformer
    if getattr(model, MODULE_NAME, None) is None:
        return
    from .partition_training import config_value
    if not config_value(trainer.config, "training_enabled"):
        return
    if config_value(trainer.config, "mode") != "token_threshold":
        raise ValueError("Local refiner requires full-grid fallback for every planned bucket")
    stride = model.vae_latent_bridge.declaration["new_scale"] * 2
    lift = 2 if getattr(model, 'token_lift_io', None) is not None else 1
    threshold = config_value(trainer.config, "full_frame_max_tokens")
    for key in bucket_manager.buckets:
        bucket = key[0] if isinstance(key, tuple) else key
        width, height = bucket.width, bucket.height
        if width % stride or height % stride or (width//stride)*(height//stride)*lift**2 > threshold:
            raise ValueError("Local refiner bucket would enter unsupported partition execution")


def validate_inference(model, options, *, wrapped=False, reference=False):
    if getattr(model, MODULE_NAME, None) is None:
        return
    if wrapped or reference:
        raise ValueError("Anima local refiner does not support guidance wrappers or reference-style")
    from core.adapters import is_adapter_covered
    if hasattr(model, "_orig_mod") or any(is_adapter_covered(m) or type(m).__name__ in ("Int8Linear", "Fp8Linear")
                                          for m in model.modules()):
        raise ValueError("Anima local refiner does not support external adapters, compile or quantization")
    validate_options(dict(options or {}, training_method="full_finetune"))


def prepare_training(model):
    module = getattr(model, MODULE_NAME, None)
    if module is None:
        return
    mode = model.local_refiner_training_mode
    if mode == "refiner_only":
        model.requires_grad_(False).eval()
        module.requires_grad_(True).train()
    elif mode == "base_only":
        module.requires_grad_(False)
    elif mode != "joint":
        raise ValueError("Unknown local refiner training mode")


def refine(model, x_t, prediction, hidden, timesteps, *, tile_shape=None, cancelled=None):
    module = getattr(model, MODULE_NAME, None)
    if module is None:
        return prediction
    if x_t.ndim != 5 or x_t.shape[2] != 1 or hidden.ndim != 5 or hidden.shape[1] != 1:
        raise ValueError("Anima local refiner requires a single image frame")
    batch = x_t.shape[0]
    if timesteps.shape not in ((batch,), (batch, 1)):
        raise ValueError("Anima local refiner requires the current sigma for every batch item")
    return module.predict(x_t.squeeze(2), prediction.squeeze(2), hidden.squeeze(1), timesteps.reshape(batch, 1),
        tile_shape=tile_shape, cancelled=cancelled,
        checkpoint_blocks=any(getattr(b, "gradient_checkpoint_mode", "none") != "none" for b in model.blocks)).unsqueeze(2)
