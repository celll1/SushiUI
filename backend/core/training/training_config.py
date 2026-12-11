"""
Training configuration generator for ai-toolkit.

Generates YAML configuration files based on training parameters.
"""

from typing import Dict, Any, Optional, List
from functools import lru_cache
from pathlib import Path
import ast
import yaml

from core.training.dataset_params import extract_dataset_params
from core.training.checkpoint_upload import settings as upload_settings
from api.param_defaults import (TRAINING_DEFAULTS, resolve_training_sample_defaults,
                                resolve_training_guidance_loss_defaults,
                                resolve_anima_full_fusion_defaults,
                                validate_reconstruction_loss_weight)


# Legacy kwarg names that are renamed in the new dict-based API.
# Old name → new name (matches Pydantic field name).
_LEGACY_KEY_MAP = {
    "timestep_sampling_config": "timestep_sampling",
}


def _normalize_params(p: Dict[str, Any]) -> Dict[str, Any]:
    """Apply legacy key renames so old kwargs work with the new dict API."""
    p = dict(p)  # Don't mutate caller's dict
    for old_key, new_key in _LEGACY_KEY_MAP.items():
        if old_key in p:
            p.setdefault(new_key, p.pop(old_key))
    return p


def _prepare_params(
    p: Optional[Dict[str, Any]], legacy_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge legacy keyword arguments without mutating the caller's mapping."""
    if p is None:
        p = legacy_kwargs
    elif legacy_kwargs:
        p = {**p, **legacy_kwargs}
    return _normalize_params(p)


def _training_duration(p: Dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    """Return the one configured duration axis."""
    total_steps = p.get("total_steps")
    epochs = p.get("epochs")
    if total_steps is None and epochs is None:
        raise ValueError("Either total_steps or epochs must be provided")
    if total_steps is not None and epochs is not None:
        raise ValueError("Cannot specify both total_steps and epochs")
    return total_steps, epochs


_NO_DATASET_RESOLUTION = object()


def _build_datasets(
    dataset_path: str,
    dataset_configs: Optional[List[Dict[str, Any]]],
    *,
    resolution: Any = _NO_DATASET_RESOLUTION,
) -> List[Dict[str, Any]]:
    """Build the common process dataset list, optionally including resolution."""
    sources = dataset_configs or [{"path": dataset_path}]
    datasets = []
    for source in sources:
        dataset = {
            "folder_path": source.get("path", ""),
            "caption_ext": "txt",
            **({"dataset_id": source["dataset_id"]}
               if source.get("dataset_id") else {}),
            **({"resolution": resolution}
               if resolution is not _NO_DATASET_RESOLUTION else {}),
        }
        dataset.update(extract_dataset_params(source))
        datasets.append(dataset)
    return datasets


def _detect_arch(base_model_path: str) -> str:
    """The architecture a config is being generated for, or ``"unknown"``.

    Two channels, the pair ``_apply_sensenova_training_contract`` uses: the
    detector, then the path name if it raises.
    """
    try:
        from core.model_loader import ModelLoader
        return ModelLoader.detect_model_type(base_model_path)
    except Exception:
        lowered = (base_model_path or "").lower()
        if "sensenova" in lowered or "sense-nova" in lowered:
            return "sensenova"
        return "unknown"


def _sample_defaults_arch(base_model_path: str, arch: str) -> str:
    if arch != "ming_image_01":
        return arch
    from core.models.ming_image_01.artifact import inspect_artifact
    try:
        profile = inspect_artifact(base_model_path, require_weights=False).profile
    except (OSError, ValueError):
        return arch
    return "ming_image_01_layer" if profile == "layer_decompose" else arch


# The gated sample-section keys, in the order the section carried them before
# this became a gate, split around the ungated ones so a regenerated config for
# a supporting architecture is unchanged down to key order. Which of them an
# architecture actually reads lives in ONE place,
# api.arch_capabilities.TRAINING_SAMPLE_KEY_PARAM, not here.
_GATED_SAMPLE_KEYS_LEADING = (
    "sampler", "schedule_type",
    "cfg_schedule_type", "cfg_schedule_min", "cfg_schedule_max",
    'cfg_initial_update_enabled', 'cfg_initial_update_max_rms', 'cfg_initial_update_sigma_min',
    'cfg_guidance_interval_enabled', 'cfg_guidance_interval_sigma_max',
    "cfg_schedule_power", "cfg_rescale_snr_alpha",
    "dynamic_threshold_percentile", "dynamic_threshold_mimic_scale",
    "nag_enable", "nag_scale", "nag_tau", "nag_alpha", "nag_sigma_end",
    "nag_negative_prompt",
)
_GATED_SAMPLE_KEYS_TRAILING = (
    "anima_timestep_shift",
    "sensenova_timestep_shift", "sensenova_img_cfg_scale", "sensenova_cfg_norm",
)


def _build_sample_section(
    p: Dict[str, Any], sample_prompts: Optional[list], arch: str,
) -> Dict[str, Any]:
    """The `process.sample` section, carrying only what ``arch`` can honor.

    A control this architecture's sample path never reads is not written at
    all, rather than written and ignored. The stored value was reaching the
    saved PNG's metadata, where an inert `sampler`/`schedule_type` is not a
    harmless leftover but a false statement about how the image was produced.
    Dropping the key changes no behaviour: train_runner's
    ``_resolve_training_sample_config`` reads every one of them with a
    TRAINING_DEFAULTS fallback, and the default is exactly as unread.
    """
    from api.arch_capabilities import (
        TRAINING_SAMPLE_KEY_PARAM, training_sample_key_supported,
    )

    section: Dict[str, Any] = {}

    def _emit(keys):
        for key in keys:
            if training_sample_key_supported(arch, key):
                param = TRAINING_SAMPLE_KEY_PARAM[key]
                section[key] = p.get(param, TRAINING_DEFAULTS[param])

    _emit(_GATED_SAMPLE_KEYS_LEADING)
    section.update({
        "sample_every": p.get("sample_every", TRAINING_DEFAULTS["sample_every"]),
        "width": p.get("sample_width", TRAINING_DEFAULTS["sample_width"]),
        "height": p.get("sample_height", TRAINING_DEFAULTS["sample_height"]),
        "prompts": sample_prompts or [dict(prompt) for prompt in TRAINING_DEFAULTS["sample_prompts"]],
        "neg": "",
        "seed": p.get("sample_seed", TRAINING_DEFAULTS["sample_seed"]),
        "guidance_scale": p.get("sample_cfg_scale", TRAINING_DEFAULTS["sample_cfg_scale"]),
        "sample_steps": p.get("sample_steps", TRAINING_DEFAULTS["sample_steps"]),
        "image_format": p.get("sample_image_format", TRAINING_DEFAULTS["sample_image_format"]),
    })
    _emit(_GATED_SAMPLE_KEYS_TRAILING)
    return section


def _max_optimizer_saves_to_keep(p: Dict[str, Any]) -> int:
    """Optimizer-sidecar retention. Uniform across training methods (unlike
    max_step_saves_to_keep). SSoT: api/param_defaults.TRAINING_DEFAULTS."""
    from api.param_defaults import TRAINING_DEFAULTS as _TD

    value = p.get("max_optimizer_saves_to_keep")
    return _TD["max_optimizer_saves_to_keep"] if value is None else int(value)


def _build_train_section(
    p: Dict[str, Any],
    *,
    total_steps: Optional[int],
    epochs: Optional[int],
    train_unet: bool,
    train_text_encoder: bool,
    train_image_encoder: bool = False,
    learning_rate: Optional[float] = None,
    component_lr_always_emit: bool = False,
    bucketing_always_emit: bool = False,
    include_block_swap: bool = True,
    include_vision_encoder: bool = True,
    include_param_tracking: bool = True,
    include_reference_images: bool = True,
    include_priority_training: bool = True,
    include_concept_order: Optional[bool] = None,
    include_image_encoder_lr: bool = True,
    include_te_split_lrs: bool = True,
    arch: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the 'train' section dict shared across all generate_*_config functions.

    p: dict of training parameters (TrainingRunCreateRequest model_dump or kwargs).
    learning_rate: explicit learning rate (defaults to p["learning_rate"]).
    arch: the detected architecture, for the keys whose default is per-arch
        (cfg_uncond_drop_rate). None resolves as "no architecture-specific
        default", which is what a direct caller with no base model gets.
    component_lr_always_emit: if True, emit unet_lr/text_encoder_lr always with fallback to lr.
    bucketing_always_emit: if True, emit base_resolutions/bucket_strategy/multi_resolution_mode always.

    The flags `include_*` allow each training method to opt in/out of optional sections.
    """
    from api.param_defaults import TRAINING_DEFAULTS as _TD

    from core.models.moss_image.initialization_scope import validate
    validate(p,arch=arch)
    if p.get('moss_adapter_initialization_path',_TD['moss_adapter_initialization_path']):
        if arch!='moss_image' or p.get('training_method','lora') not in ('lora','relora'):
            raise ValueError('MOSS adapter initialization requires MOSS LoRA or ReLoRA')
    refiner_mode=p.get('latent_refiner_training_mode',_TD['latent_refiner_training_mode'])
    refiner_mode_explicit='latent_refiner_training_mode' in (p['_explicit_fields'] if p.get('_explicit_fields') is not None else p.keys())
    if arch=='moss_image':
        from core.models.moss_image.training_options import preflight_training
        checked=dict(p,train_unet=train_unet,train_text_encoder=train_text_encoder,_local_refiner_mode_explicit=refiner_mode_explicit)
        preflight_training(checked,method=p.get('training_method','lora'))
        refiner_mode=checked.get('latent_refiner_training_mode',refiner_mode)
    lr = learning_rate if learning_rate is not None else p.get("learning_rate", 1e-4)
    train: Dict[str, Any] = {
        "moss_image_max_sequence_length": p.get("moss_image_max_sequence_length",_TD["moss_image_max_sequence_length"]),
        "moss_adapter_initialization_path": p.get("moss_adapter_initialization_path",_TD["moss_adapter_initialization_path"]),
        "moss_optimizer_warmstart_path": p.get("moss_optimizer_warmstart_path",_TD["moss_optimizer_warmstart_path"]),
        # Consumed at spawn time; the trainer sees its GPU as cuda:0.
        "gpu_index": p.get("gpu_index"),
        "batch_size": p.get("batch_size", 1),
        **({"steps": total_steps} if total_steps else {"epochs": epochs}),
        "gradient_accumulation_steps": p.get("gradient_accumulation_steps", 1),
        "seed": p.get("seed", _TD["seed"]),
        "max_grad_norm": p.get("max_grad_norm", 1.0),
        "fused_grad_clip_factor": p.get("fused_grad_clip_factor",
                                        _TD["fused_grad_clip_factor"]),
        "per_parameter_grad_probe": p.get("per_parameter_grad_probe",
                                          _TD["per_parameter_grad_probe"]),
        "fused_grad_clip_warmup_steps": p.get("fused_grad_clip_warmup_steps",
                                              _TD["fused_grad_clip_warmup_steps"]),
        "grad_spike_log_factor": p.get("grad_spike_log_factor",
                                       _TD["grad_spike_log_factor"]),
        "train_unet": train_unet,
        "train_text_encoder": train_text_encoder,
        "train_image_encoder": train_image_encoder,
        # Unified training framework
        "noise_process": p.get("noise_process", "auto"),
        "prediction_target": p.get("prediction_target", "auto"),
        "strict_validation": p.get("strict_validation", False),
        "sdxl_micro_conditioning": p.get("sdxl_micro_conditioning", _TD["sdxl_micro_conditioning"]),
        "vae_swap_source": p.get("vae_swap_source", _TD["vae_swap_source"]),
        "vae_swap_token_policy": p.get("vae_swap_token_policy", _TD["vae_swap_token_policy"]),
        "vae_swap_channel_policy": p.get("vae_swap_channel_policy", _TD["vae_swap_channel_policy"]),
        "vae_swap_new_channel_init": p.get("vae_swap_new_channel_init",
                                           _TD["vae_swap_new_channel_init"]),
        "vae_swap_calibration_samples": p.get("vae_swap_calibration_samples", _TD["vae_swap_calibration_samples"]),
        "vae_swap_calibration_resolution": p.get("vae_swap_calibration_resolution", _TD["vae_swap_calibration_resolution"]),
        "vae_swap_io_lr_factor": p.get("vae_swap_io_lr_factor", _TD["vae_swap_io_lr_factor"]),
        "vae_swap_bridge_lr_factor": p.get("vae_swap_bridge_lr_factor", _TD["vae_swap_bridge_lr_factor"]),
        "sensenova_gen_patch": p.get("sensenova_gen_patch",
                                     _TD["sensenova_gen_patch"]),
        "latent_refiner": p.get("latent_refiner", _TD["latent_refiner"]),
        "latent_refiner_profile": p.get("latent_refiner_profile", _TD["latent_refiner_profile"]),
        "latent_refiner_width": p.get("latent_refiner_width", _TD["latent_refiner_width"]),
        "latent_refiner_resize_policy": p.get("latent_refiner_resize_policy", _TD["latent_refiner_resize_policy"]),
        "latent_refiner_training_mode": refiner_mode,
        "_local_refiner_mode_explicit": refiner_mode_explicit,
        "latent_refiner_lr_factor": p.get("latent_refiner_lr_factor", _TD["latent_refiner_lr_factor"]),
        "sensenova_latent_refiner": p.get(
            "sensenova_latent_refiner", _TD["sensenova_latent_refiner"]),
        "sensenova_refiner_width": p.get(
            "sensenova_refiner_width", _TD["sensenova_refiner_width"]),
        "sensenova_refiner_depth": p.get(
            "sensenova_refiner_depth", _TD["sensenova_refiner_depth"]),
        "sensenova_refiner_training_mode": p.get(
            "sensenova_refiner_training_mode",
            _TD["sensenova_refiner_training_mode"]),
        "sensenova_refiner_lr_factor": p.get(
            "sensenova_refiner_lr_factor", _TD["sensenova_refiner_lr_factor"]),
        "sensenova_refiner_detach_mode": p.get(
            "sensenova_refiner_detach_mode", _TD["sensenova_refiner_detach_mode"]),
        "sensenova_refiner_detach_steps": p.get(
            "sensenova_refiner_detach_steps", _TD["sensenova_refiner_detach_steps"]),
        "sensenova_noise_scale_gain": p.get("sensenova_noise_scale_gain",
                                            _TD["sensenova_noise_scale_gain"]),
        "sensenova_noise_scale_auto": p.get("sensenova_noise_scale_auto",
                                            _TD["sensenova_noise_scale_auto"]),
        "sensenova_train_scopes": p.get("sensenova_train_scopes",
                                         _TD["sensenova_train_scopes"]),
        "sdxl_vae_type": p.get("sdxl_vae_type", "none"),
        "sdxl_te_type": p.get("sdxl_te_type", "none"),
        "sdxl_te_hidden_layer": p.get("sdxl_te_hidden_layer", -2),
        "sdxl_te_max_len": p.get("sdxl_te_max_len", 256),
        "sdxl_te_train_encoder": p.get("sdxl_te_train_encoder", False),
        # Optimizer
        "optimizer": p.get("optimizer", "adamw8bit"),
        "lr": lr,
        "lr_scheduler": p.get("lr_scheduler", "constant"),
    }

    # Conditional optimizer fields
    if p.get("lr_warmup_steps", 0) > 0:
        train["lr_warmup_steps"] = p["lr_warmup_steps"]
        # FIX (2026-07): the trainer only ever reads `optimizer_warmup_steps`
        # (base_trainer.py __init__ / train_runner.py `train_config.get(
        # 'optimizer_warmup_steps', 0)`), never `lr_warmup_steps`. Without this,
        # the UI's warmup value was a silent no-op. Write both keys — keep
        # `lr_warmup_steps` for back-compat with anything that reads it.
        train["optimizer_warmup_steps"] = p["lr_warmup_steps"]
    if (train["lr_scheduler"] == "plateau_cosine_floor"
            or "plateau_cosine_floor" in (p.get("lr_group_schedules") or {}).values()):
        train["lr_decay_start_ratio"] = p.get(
            "lr_decay_start_ratio", TRAINING_DEFAULTS["lr_decay_start_ratio"])
    # Absence means a legacy floor; new runs must write an explicit value.
    train["lr_floor_ratio"] = p.get("lr_floor_ratio",
                                    TRAINING_DEFAULTS["lr_floor_ratio"])
    train["lr_decay_start_step"] = p.get("lr_decay_start_step",
                                         TRAINING_DEFAULTS["lr_decay_start_step"])
    train["lr_decay_steps"] = p.get("lr_decay_steps",
                                    TRAINING_DEFAULTS["lr_decay_steps"])
    train["lr_decay_shape"] = p.get("lr_decay_shape",
                                    TRAINING_DEFAULTS["lr_decay_shape"])
    train["lr_cycle_steps"] = p.get("lr_cycle_steps",
                                    TRAINING_DEFAULTS["lr_cycle_steps"])
    train["lr_cycle_peak_decay"] = p.get("lr_cycle_peak_decay",
                                         TRAINING_DEFAULTS["lr_cycle_peak_decay"])
    train["lr_layer_decay"] = p.get("lr_layer_decay",
                                    TRAINING_DEFAULTS["lr_layer_decay"])
    # The one LR key written conditionally besides lr_decay_start_ratio: null is
    # both the default AND "no per-component schedules", so an absent key and a
    # written null mean the same thing (§12.1).
    if p.get("lr_group_schedules"):
        train["lr_group_schedules"] = dict(p["lr_group_schedules"])
    # Emitted unconditionally: unlike lr_decay_start_ratio it is not tied to a
    # scheduler type, and the trainer reads it on EVERY resume.
    train["rewarmup_on_optimizer_reset"] = bool(
        p.get("rewarmup_on_optimizer_reset",
              TRAINING_DEFAULTS["rewarmup_on_optimizer_reset"]))
    if p.get("use_ema"):
        train["use_ema"] = p["use_ema"]
        train["ema_decay"] = p.get("ema_decay", 0.9999)
        train["ema_update_every"] = p.get("ema_update_every", 1)
        train["ema_device"] = p.get("ema_device", "cpu")
    # No optimizer_is_paged here: paging is part of the optimizer name
    # (paged_adamw / paged_adamw8bit / paged_lion8bit). The key an older run's
    # YAML may still carry is simply not read by anything.
    if p.get("optimizer_cautious"):
        train["optimizer_cautious"] = p["optimizer_cautious"]
    if p.get("optimizer_beta1") is not None:
        train["optimizer_beta1"] = p["optimizer_beta1"]
    if p.get("optimizer_beta2") is not None:
        train["optimizer_beta2"] = p["optimizer_beta2"]
    if p.get("optimizer_epsilon") is not None:
        train["optimizer_epsilon"] = p["optimizer_epsilon"]
    if p.get("multiscale_coarse_scale") is not None:
        train["multiscale_coarse_scale"] = p["multiscale_coarse_scale"]
    if p.get("multiscale_optimizer_epsilon") is not None:
        train["multiscale_optimizer_epsilon"] = p["multiscale_optimizer_epsilon"]
    if p.get("optimizer_weight_decay") is not None:
        train["optimizer_weight_decay"] = p["optimizer_weight_decay"]
    if p.get("optimizer_schedule_free"):
        train["optimizer_schedule_free"] = p["optimizer_schedule_free"]
        if p.get("optimizer_schedule_free_r", 0.0) != 0.0:
            train["optimizer_schedule_free_r"] = p["optimizer_schedule_free_r"]
        if p.get("optimizer_schedule_free_weight_lr_power", 2.0) != 2.0:
            train["optimizer_schedule_free_weight_lr_power"] = p["optimizer_schedule_free_weight_lr_power"]
        if p.get("optimizer_use_radam"):
            train["optimizer_use_radam"] = p["optimizer_use_radam"]
    if p.get("optimizer_stochastic_rounding") is not None:
        # Tri-state: write True or False explicitly (both are user choices);
        # omit the key only when unspecified, so the loader can tell "the
        # user asked for this off" from "the user never touched this".
        train["optimizer_stochastic_rounding"] = p["optimizer_stochastic_rounding"]
    if p.get("optimizer_state_host_resident"):
        # Ring-buffer optimizers only; omitted when off so every other run's YAML
        # is unchanged. SenseNova full fine-tuning refuses those two names
        # without it (ops/sensenova_ops.assert_ringbuffer_host_state).
        train["optimizer_state_host_resident"] = True

    # Component learning rates
    if arch == "ming_image_01" or p.get("ming_conditioner_groups") is not None or p.get("ming_conditioner_lrs") is not None:
        from core.models.ming_image_01.training_options import validate_groups, validate_rates
        train["ming_conditioner_groups"] = validate_groups(p.get("ming_conditioner_groups", _TD["ming_conditioner_groups"]))
        train["ming_conditioner_lrs"] = validate_rates(p.get("ming_conditioner_lrs", _TD["ming_conditioner_lrs"]))
        layers = p.get("ming_image_01_sample_layers", _TD["ming_image_01_sample_layers"])
        if type(layers) is not int or layers < 1:
            raise ValueError("Ming training preview layer count must be an integer >= 1")
        train["ming_image_01_sample_layers"] = layers
    train["train_adapter"] = p.get("train_adapter", _TD["train_adapter"])
    train["adapter_lr"] = p.get("adapter_lr", _TD["adapter_lr"])
    if p.get("full_finetune_dequantize_int8_base", _TD["full_finetune_dequantize_int8_base"]):
        train["full_finetune_dequantize_int8_base"] = True
    if p.get("training_export_format", _TD["training_export_format"]) != "none":
        train["training_export_format"] = p["training_export_format"]
    if component_lr_always_emit:
        # LoRA-style: always emit with fallback to learning_rate
        train["unet_lr"] = p.get("unet_lr") if p.get("unet_lr") is not None else lr
        train["text_encoder_lr"] = p.get("text_encoder_lr") if p.get("text_encoder_lr") is not None else lr
        if include_te_split_lrs:
            te_lr = p.get("text_encoder_lr") if p.get("text_encoder_lr") is not None else lr
            train["text_encoder_1_lr"] = p.get("text_encoder_1_lr") if p.get("text_encoder_1_lr") is not None else te_lr
            train["text_encoder_2_lr"] = p.get("text_encoder_2_lr") if p.get("text_encoder_2_lr") is not None else te_lr
        if include_image_encoder_lr:
            train["image_encoder_lr"] = p.get("image_encoder_lr") if p.get("image_encoder_lr") is not None else lr
    else:
        # Full FT / ControlNet style: only emit if not None
        if p.get("unet_lr") is not None:
            train["unet_lr"] = p["unet_lr"]
        if p.get("text_encoder_lr") is not None:
            train["text_encoder_lr"] = p["text_encoder_lr"]
        if include_te_split_lrs:
            if p.get("text_encoder_1_lr") is not None:
                train["text_encoder_1_lr"] = p["text_encoder_1_lr"]
            if p.get("text_encoder_2_lr") is not None:
                train["text_encoder_2_lr"] = p["text_encoder_2_lr"]
        if include_image_encoder_lr and p.get("image_encoder_lr") is not None:
            train["image_encoder_lr"] = p["image_encoder_lr"]

    # Mixed precision and dtype
    train["mixed_precision"] = p.get("mixed_precision", True)

    # Bucketing
    if bucketing_always_emit:
        train["enable_bucketing"] = p.get("enable_bucketing", TRAINING_DEFAULTS["enable_bucketing"])
        train["base_resolutions"] = p.get("base_resolutions") or TRAINING_DEFAULTS["base_resolutions"]
        train["bucket_strategy"] = p.get("bucket_strategy", TRAINING_DEFAULTS["bucket_strategy"])
        train["multi_resolution_mode"] = p.get("multi_resolution_mode", TRAINING_DEFAULTS["multi_resolution_mode"])
    else:
        # base_resolutions is meaningful even without bucketing: the no-bucketing
        # path fits oversized items into the base-resolution area (bounds VAE-encode
        # and training memory). Emit it always so the trainer does not silently fall
        # back to its [1024] default when bucketing is off.
        train["base_resolutions"] = p.get("base_resolutions") or TRAINING_DEFAULTS["base_resolutions"]
        if p.get("enable_bucketing"):
            train["enable_bucketing"] = True
            train["bucket_strategy"] = p.get("bucket_strategy", TRAINING_DEFAULTS["bucket_strategy"])
            train["multi_resolution_mode"] = p.get("multi_resolution_mode", TRAINING_DEFAULTS["multi_resolution_mode"])

    # Epoch-dynamic crop augmentation (SDXL and MOSS). Emit the switch always; emit details
    # only when enabled (the trainer falls back to TRAINING_DEFAULTS for absent keys).
    train["crop_augment_enable"] = p.get("crop_augment_enable", TRAINING_DEFAULTS["crop_augment_enable"])
    if train["crop_augment_enable"]:
        train["crop_full_image_prob"] = p.get("crop_full_image_prob", TRAINING_DEFAULTS["crop_full_image_prob"])
        train["crop_max_bucket_prob"] = p.get("crop_max_bucket_prob", TRAINING_DEFAULTS["crop_max_bucket_prob"])
        train["crop_min_area_ratio"] = p.get("crop_min_area_ratio", TRAINING_DEFAULTS["crop_min_area_ratio"])
        train["crop_min_short_side_px"] = p.get("crop_min_short_side_px", TRAINING_DEFAULTS["crop_min_short_side_px"])
        train["crop_aspect_mode"] = p.get("crop_aspect_mode", TRAINING_DEFAULTS["crop_aspect_mode"])
        train["crop_position_mode"] = p.get("crop_position_mode", TRAINING_DEFAULTS["crop_position_mode"])
        train["crop_smaller_bucket_mode"] = p.get("crop_smaller_bucket_mode", TRAINING_DEFAULTS["crop_smaller_bucket_mode"])
        train["crop_smaller_scale_range"] = p.get("crop_smaller_scale_range") or list(TRAINING_DEFAULTS["crop_smaller_scale_range"])
        train["full_crop_position_mode"] = p.get("full_crop_position_mode", TRAINING_DEFAULTS["full_crop_position_mode"])
        train["crop_microcond_mode"] = p.get("crop_microcond_mode", TRAINING_DEFAULTS["crop_microcond_mode"])
        train["crop_plan_seed"] = p.get("crop_plan_seed", TRAINING_DEFAULTS["crop_plan_seed"])

    # Common training fields
    # Attention backend (string selector). Back-compat: an old preset that only
    # set the boolean use_flash_attention still resolves to "flash". The string
    # key is authoritative when present.
    train["attention_backend"] = p.get("attention_backend") or (
        "flash" if p.get("use_flash_attention") else "native"
    )
    train["use_flash_attention"] = p.get("use_flash_attention", _TD["use_flash_attention"])
    # Attention implementation registry ("conduit" | "diffusers"). Persisted into
    # the run config so resumes reproduce the same registry. Fresh runs default to
    # "conduit"; base_trainer applies the resume backward-compat (missing key on a
    # resume -> "diffusers"). Orthogonal to attention_backend.
    train["attention_impl"] = p.get("attention_impl", TRAINING_DEFAULTS["attention_impl"])
    train["tq_backward_mode"] = p.get("tq_backward_mode", _TD["tq_backward_mode"])
    train["min_snr_gamma"] = p.get("min_snr_gamma", 5.0)
    train["reconstruction_loss_weight"] = validate_reconstruction_loss_weight(
        p.get("reconstruction_loss_weight"))

    # Block Swap (training VRAM optimization) - LoRA/Full FT only
    if include_block_swap:
        train["blocks_to_swap"] = p.get("blocks_to_swap", 0)
        train["use_pinned_memory"] = p.get("use_pinned_memory", _TD["use_pinned_memory"])
        train["sensenova_mot_phase_eviction"] = p.get(
            "sensenova_mot_phase_eviction", _TD["sensenova_mot_phase_eviction"]
        )
        train["sensenova_four_phase_eviction"] = p.get(
            "sensenova_four_phase_eviction", _TD["sensenova_four_phase_eviction"]
        )
        train["sensenova_four_phase_shared_prefix"] = p.get(
            "sensenova_four_phase_shared_prefix",
            _TD["sensenova_four_phase_shared_prefix"],
        )
        train["sensenova_four_phase_grad_reduction"] = p.get(
            "sensenova_four_phase_grad_reduction",
            _TD["sensenova_four_phase_grad_reduction"],
        )
        train["sensenova_sample_kv_cache_streaming"] = p.get(
            "sensenova_sample_kv_cache_streaming",
            _TD["sensenova_sample_kv_cache_streaming"],
        )
        train["sensenova_train_fm_modules"] = p.get(
            "sensenova_train_fm_modules",
            _TD["sensenova_train_fm_modules"],
        )
        train["sensenova_train_generation_norms"] = p.get(
            "sensenova_train_generation_norms",
            _TD["sensenova_train_generation_norms"],
        )
        train["sensenova_mot_pageable_staging"] = p.get(
            "sensenova_mot_pageable_staging",
            _TD["sensenova_mot_pageable_staging"],
        )
        train["sensenova_mot_overlap_transfer"] = p.get(
            "sensenova_mot_overlap_transfer",
            _TD["sensenova_mot_overlap_transfer"],
        )
        train["block_swap_h2d_only"] = p.get("block_swap_h2d_only", False)
        train["block_swap_ring_size"] = p.get("block_swap_ring_size", 2)
        train["num_optimizer_groups"] = p.get("num_optimizer_groups", 0)
        # Per-bucket activation offload dispatcher
        for key in (
            "activation_dispatch_enable",
            "activation_dispatch_allow_batch_reduction",
            "activation_dispatch_margin_gb",
            "activation_dispatch_seed_coef",
            "activation_dispatch_residual_frac",
            "activation_dispatch_threshold_mb",
            "activation_offload_transfer_mode",
            "activation_offload_pinned_budget_mb",
        ):
            train[key] = p.get(key, _TD[key])

    from core.rewiring.training import validate_training_rewiring
    mode, topology = validate_training_rewiring(p, arch)
    if p.get("anima_partition_position_enabled", _TD["anima_partition_position_enabled"]) and arch != "anima":
        raise ValueError("Anima partition position conditioning requires the Anima architecture")
    if arch != 'anima' and (p.get('dit_partition_mode') == 'tile_budget'
                           or p.get('anima_partition_full_frame_mix_probability')
                           or p.get('anima_partition_execution',_TD['anima_partition_execution']) != 'local'
                           or p.get('anima_stagewise_position_scale',_TD['anima_stagewise_position_scale'])
                           or p.get('anima_global_kv_rank', _TD['anima_global_kv_rank']) != _TD['anima_global_kv_rank']
                           or p.get('anima_global_kv_max_tokens', _TD['anima_global_kv_max_tokens']) != _TD['anima_global_kv_max_tokens']
                           or p.get('anima_global_kv_lr_factor', _TD['anima_global_kv_lr_factor']) != _TD['anima_global_kv_lr_factor']
                           or p.get('anima_global_kv_lr_decay_steps', _TD['anima_global_kv_lr_decay_steps']) != _TD['anima_global_kv_lr_decay_steps']
                           or p.get('anima_global_kv_hold_steps', _TD['anima_global_kv_hold_steps']) != _TD['anima_global_kv_hold_steps']):
        raise ValueError('Anima partition execution options require Anima')
    if arch == "anima":
        from core.models.anima.partition_training import validate_training_options
        validate_training_options(p, method=p.get("training_method"))
    train["dit_rewiring_mode"] = mode
    train["dit_structure_transition"] = p.get("dit_structure_transition", _TD["dit_structure_transition"])
    train["dit_rewiring_spec"] = topology

    train["dit_gradient_checkpointing_policy"] = p.get(
        "dit_gradient_checkpointing_policy", _TD["dit_gradient_checkpointing_policy"])
    if train['dit_gradient_checkpointing_policy'] != 'prefix':
        from core.training.arch import ARCH_REGISTRY
        if not getattr(ARCH_REGISTRY.get(arch), 'supports_grid_checkpointing', False):
            raise ValueError(f'Token-grid checkpoint selection is unsupported for {arch}')
    train["dit_gradient_checkpointing_blocks"] = p.get(
        "dit_gradient_checkpointing_blocks", _TD["dit_gradient_checkpointing_blocks"])
    canonical_partition_checkpoint = p.get(
        "dit_partition_gradient_checkpointing_blocks")
    legacy_partition_checkpoint = p.get(
        "qwen_partition_gradient_checkpointing_blocks")
    if (canonical_partition_checkpoint is not None
            and legacy_partition_checkpoint is not None
            and int(canonical_partition_checkpoint) != int(legacy_partition_checkpoint)):
        raise ValueError(
            "dit_partition_gradient_checkpointing_blocks conflicts with "
            "qwen_partition_gradient_checkpointing_blocks"
        )
    train["dit_partition_gradient_checkpointing_blocks"] = (
        canonical_partition_checkpoint
        if canonical_partition_checkpoint is not None
        else legacy_partition_checkpoint
    )

    partition_aliases = {
        "dit_partition_training_enabled": "qwen_partition_training_enabled",
        "dit_partition_mode": "qwen_partition_mode",
        "dit_partition_fixed_count": "qwen_partition_fixed_count",
        "dit_partition_halo_tokens": "qwen_partition_halo_tokens",
        "dit_partition_split_ratio_min": "qwen_partition_split_ratio_min",
        "dit_partition_split_ratio_max": "qwen_partition_split_ratio_max",
        "dit_partition_seed": "qwen_partition_seed",
        "dit_partition_profile": "qwen_partition_profile",
        "dit_partition_global_adapter_enabled": "qwen_partition_global_adapter_enabled",
        "dit_partition_global_rank": "qwen_partition_global_rank",
        "dit_partition_global_tokens": "qwen_partition_global_tokens",
    }
    for canonical, legacy in partition_aliases.items():
        if canonical in p:
            train[canonical] = p[canonical]
        else:
            train[canonical] = p.get(legacy, _TD[canonical])
    train["dit_partition_full_frame_max_tokens"] = p.get(
        "dit_partition_full_frame_max_tokens", _TD["dit_partition_full_frame_max_tokens"])
    # Literal loop keeps the AST-derived editable-config vocabulary aligned
    # with the alias map above.
    for key in (
        "dit_partition_training_enabled", "dit_partition_mode",
        "dit_partition_fixed_count", "dit_partition_halo_tokens",
        "dit_partition_full_frame_max_tokens",
        "dit_partition_split_ratio_min", "dit_partition_split_ratio_max",
        "dit_partition_seed", "dit_partition_profile",
        "dit_partition_global_adapter_enabled", "dit_partition_global_rank",
        "dit_partition_global_tokens",
    ):
        train[key] = train[key]

    for key in (
        "iris_reference_max_tokens",
        "qwen_full_kv_query_chunk_tokens", "qwen_convrot_training_forward",
        "qwen_convrot_backward_cache_blocks",
        "qwen_convrot_backward_prefetch_depth", "qwen_cfg_null_sigma_schedule",
    ):
        train[key] = p.get(key, _TD[key])

    # Only canonical keys are written; a legacy qwen_ alias fills a missing one.
    for key in (
        "guidance_loss_weight", "guidance_loss_mix_mode", "guidance_loss_scale",
        "guidance_loss_extrapolation_max_rms", "guidance_loss_schedule",
        "guidance_loss_weight_schedule", "guidance_loss_high_noise_weight",
        "guidance_loss_ramp_start", "guidance_loss_ramp_end",
    ):
        for source in (key, "qwen_" + key):
            if p.get(source) is not None:
                train[key] = p[source]
                break
        else:
            train[key] = _TD[key]

    # Text/Latent encoding
    train["text_encoding_mode"] = p.get("text_encoding_mode", "swap_onthefly")
    train["text_encoding_swap_interval"] = p.get("text_encoding_swap_interval", 256)
    # cpu_prefetch mode: how many batches ahead the CPU worker may pre-encode
    train["text_encoding_prefetch_depth"] = p.get("text_encoding_prefetch_depth", 4)

    from core.training.anima_experiment_config import KEYS as anima_experiment_keys
    for key in anima_experiment_keys:
        train[key] = p.get(key, _TD[key])
    train["anima_fuse_pointwise"] = p.get("anima_fuse_pointwise", _TD["anima_fuse_pointwise"])
    train["anima_fusion_mode"] = p.get("anima_fusion_mode", _TD["anima_fusion_mode"])
    train["anima_partition_position_enabled"] = p.get(
        "anima_partition_position_enabled", _TD["anima_partition_position_enabled"])
    for key in ('anima_partition_execution','anima_stagewise_position_scale',
                'anima_global_kv_rank', 'anima_global_kv_max_tokens',
                'anima_global_kv_lr_factor', 'anima_global_kv_lr_decay_steps', 'anima_global_kv_hold_steps'):
        train[key] = p.get(key,_TD[key])
    if train['dit_partition_mode'] == 'tile_budget':
        for key in ('anima_partition_tile_budgets', 'anima_partition_max_regions'):
            train[key] = p.get(key, _TD[key])
    if arch == 'anima':
        for key in ('anima_partition_full_frame_mix_probability', 'anima_partition_full_frame_mix_max_tokens'):
            train[key] = p.get(key, _TD[key])
    train["anima_lora_scope"] = p.get("anima_lora_scope", "attention,mlp,llm_adapter")
    train["train_llm_adapter"] = p.get("train_llm_adapter", True)
    train["anima_attn_mlp_lr_factor"] = p.get("anima_attn_mlp_lr_factor", 1.0)
    train["anima_mod_lr_factor"] = p.get("anima_mod_lr_factor", 1.0)
    train["anima_llm_adapter_lr_factor"] = p.get("anima_llm_adapter_lr_factor", 1.0)
    # Codec-owning adapters resolve null via the per-architecture defaults.
    train["bundle_vae"] = p.get("bundle_vae", _TD["bundle_vae"])
    # SenseNova full-fine-tune save format. Written unconditionally (it is not a
    # block-swap option and full FT does not go through that branch); every other
    # architecture reads it and ignores it.
    train["sensenova_full_finetune_save_format"] = p.get(
        "sensenova_full_finetune_save_format",
        _TD["sensenova_full_finetune_save_format"],
    )
    for key in (
        "chimera_training_stage", "chimera_flow_version",
        "chimera_v2_parameterization",
        "chimera_v2_latent_mean", "chimera_v2_latent_centered_second_moment",
        "chimera_v2_calibration",
        "chimera_bridge_align_steps",
        "chimera_allow_unaligned_scratch",
        "chimera_conditioning_cache", "chimera_prefix_prefetch",
        "chimera_prefix_prefetch_device", "chimera_prefix_prefetch_depth",
        "chimera_bridge_lr",
        "chimera_context_dropout", "chimera_clip_hidden_weight",
        "chimera_clip_pooled_weight",
    ):
        train[key] = p.get(key, _TD[key])
    train["gradient_checkpointing"] = p.get("gradient_checkpointing", _TD["gradient_checkpointing"])
    train["cpu_offload_checkpointing"] = p.get("cpu_offload_checkpointing", _TD["cpu_offload_checkpointing"])
    train["async_cpu_offload_checkpointing"] = p.get("async_cpu_offload_checkpointing", _TD["async_cpu_offload_checkpointing"])
    train["fp8_base_dtype"] = p.get("fp8_base_dtype", _TD["fp8_base_dtype"])
    # MiniMax-H3 joint video+audio objective weight. Read unconditionally; every
    # other architecture ignores it. SSoT: api/param_defaults.TRAINING_DEFAULTS.
    train["audio_loss_weight"] = p.get("audio_loss_weight", _TD["audio_loss_weight"])
    # torch.compile (opt-in DiT training acceleration). Persisted so resumes
    # reproduce the same compile mode. Non-DiT / LoRA / block-swap runs read it
    # but the trainer no-ops with a warning.
    train["torch_compile"] = p.get("torch_compile", TRAINING_DEFAULTS["torch_compile"])
    train["torch_compile_dynamic"] = p.get("torch_compile_dynamic", TRAINING_DEFAULTS["torch_compile_dynamic"])
    for key in ('tread_enable','tread_drop_ratio','tread_start_block','tread_end_block'):
        train[key] = p.get(key, TRAINING_DEFAULTS[key])
    # Native Anima/Iris training consumes patch-trunk stochastic depth.
    for key in ('block_skip_rate','block_skip_protect_start','block_skip_protect_end'):
        train[key] = p.get(key, TRAINING_DEFAULTS[key])
    train["blockskip_enable"] = p.get("blockskip_enable", TRAINING_DEFAULTS["blockskip_enable"])
    train["blockskip_front"] = p.get("blockskip_front", TRAINING_DEFAULTS["blockskip_front"])
    train["blockskip_back"] = p.get("blockskip_back", TRAINING_DEFAULTS["blockskip_back"])
    # Resolution curriculum (low-res warmup -> target) — training-only, arch-agnostic.
    # Read unconditionally; inert unless res_curriculum_enable and warmup_steps>0.
    # SSoT: TRAINING_DEFAULTS.
    train["res_curriculum_enable"] = p.get("res_curriculum_enable", TRAINING_DEFAULTS["res_curriculum_enable"])
    train["res_curriculum_warmup_steps"] = p.get("res_curriculum_warmup_steps", TRAINING_DEFAULTS["res_curriculum_warmup_steps"])
    train["res_curriculum_warmup_scale"] = p.get("res_curriculum_warmup_scale", TRAINING_DEFAULTS["res_curriculum_warmup_scale"])

    # ---- Lens (bf16-native dual-stream DiT) — other archs ignore. ----
    # These were reachable from param_defaults, routes, openapi and the training
    # panel but were never written into the YAML, so lora_trainer's
    # `self.config.get("lens_lora_scope")` and lens_adapter's
    # `trainer.config.get("lens_*_lr_factor")` always saw their fallbacks and the
    # user's choice was dropped. SSoT: api/param_defaults.TRAINING_DEFAULTS.
    train["lens_lora_scope"] = p.get("lens_lora_scope", "img_attn,txt_attn,img_mlp,txt_mlp")
    train["lens_img_lr_factor"] = p.get("lens_img_lr_factor", 1.0)
    train["lens_txt_lr_factor"] = p.get("lens_txt_lr_factor", 1.0)

    train["ideogram4_lora_scope"] = p.get("ideogram4_lora_scope", TRAINING_DEFAULTS["ideogram4_lora_scope"])
    train["ideogram4_train_uncond"] = p.get("ideogram4_train_uncond", TRAINING_DEFAULTS["ideogram4_train_uncond"])
    train["ideogram4_uncond_loss_weight"] = p.get("ideogram4_uncond_loss_weight", TRAINING_DEFAULTS["ideogram4_uncond_loss_weight"])
    train["ideogram4_lr_factor"] = p.get("ideogram4_lr_factor", TRAINING_DEFAULTS["ideogram4_lr_factor"])

    # ---- Aligned CFG unconditional training — arch-agnostic key. ----
    # Run the resolver for its VALIDATION and its refusals (a hand-authored YAML
    # or a direct caller never passes through the route), then write the SUPPLIED
    # value, null included -- not the resolved rate.
    #
    # Materialising the resolved default here would destroy the distinction the
    # parameter exists for at the first save: 0.1 written into a MiniT2I config
    # comes back through GET /params as a value the edit form then re-sends as
    # an explicit 0.1, and an explicit rate is refused on an architecture with no
    # cfg_null_stage. The resolved rate is a pure function of this value and the
    # architecture, both of which the config already carries.
    #
    # The literal subscript is load-bearing: train_section_key_vocabulary()
    # reads these keys off this function's AST.
    from api.cfg_null_resolver import resolve_cfg_uncond_drop_rate
    resolve_cfg_uncond_drop_rate(p, arch=arch)
    train["cfg_uncond_drop_rate"] = p.get("cfg_uncond_drop_rate")
    train["cfg_uncond_drop_per_mnt"] = bool(p.get(
        "cfg_uncond_drop_per_mnt", _TD["cfg_uncond_drop_per_mnt"]))

    train["minit2i_lora_scope"] = p.get("minit2i_lora_scope", "attn,mlp,txt_embed")
    train["minit2i_te_lora_scope"] = p.get("minit2i_te_lora_scope", "attn,ff")
    # Deprecated spelling, written through EXACTLY as supplied -- null included,
    # for the same reason as cfg_uncond_drop_rate above and one more.
    #
    # Materialising the 0.1 default here wrote a value the caller never sent into
    # every config. Once MiniT2I declares a cfg_null_stage, that config carries
    # BOTH keys with real values, and the resolver's "supply either, not both"
    # rule then fires -- at training time on the YAML, and on any GET /params ->
    # PUT client -- naming a key absent from the request. The generator must not
    # manufacture the conflict it is then refused for.
    #
    # Behaviour is unchanged: null means "nothing supplied", which resolves
    # MiniT2I's 0.1 from CFG_UNCOND_DROP_DEFAULTS_BY_ARCH at the one place that
    # numeric fallback lives.
    _legacy_drop = p.get("minit2i_label_drop_rate")
    train["minit2i_label_drop_rate"] = (
        None if _legacy_drop is None else float(_legacy_drop))
    train["minit2i_lr_factor"] = p.get("minit2i_lr_factor", 1.0)
    train["minit2i_flan_t5_path"] = p.get("minit2i_flan_t5_path", "")
    train["minit2i_scratch_init_from"] = p.get("minit2i_scratch_init_from", "")
    train["minit2i_inherit_final_layer"] = p.get("minit2i_inherit_final_layer", False)

    train["krea2_lora_scope"] = p.get("krea2_lora_scope", "attn,mlp")
    train["krea2_lr_factor"] = p.get("krea2_lr_factor", 1.0)
    train["krea2_discrete_flow_shift"] = p.get("krea2_discrete_flow_shift", 2.5)

    train["yue2_training_objective"] = p.get(
        "yue2_training_objective", TRAINING_DEFAULTS["yue2_training_objective"])
    train["yue2_lora_scope"] = p.get(
        "yue2_lora_scope", TRAINING_DEFAULTS["yue2_lora_scope"])
    train["yue2_abc_mode"] = p.get(
        "yue2_abc_mode", TRAINING_DEFAULTS["yue2_abc_mode"])
    train["yue2_allow_truncated_targets"] = bool(p.get(
        "yue2_allow_truncated_targets",
        TRAINING_DEFAULTS["yue2_allow_truncated_targets"]))

    train["acestep_lora_scope"] = p.get("acestep_lora_scope", "attention")

    train["repa_enable"] = p.get("repa_enable", TRAINING_DEFAULTS["repa_enable"])
    train["repa_encoder_source"] = p.get("repa_encoder_source", TRAINING_DEFAULTS["repa_encoder_source"])
    train["repa_tagger_model_dir"] = p.get("repa_tagger_model_dir", TRAINING_DEFAULTS["repa_tagger_model_dir"])
    train["repa_siglip2_repo"] = p.get("repa_siglip2_repo", TRAINING_DEFAULTS["repa_siglip2_repo"])
    train["repa_align_depth"] = p.get("repa_align_depth", TRAINING_DEFAULTS["repa_align_depth"])
    train["repa_weight"] = p.get("repa_weight", TRAINING_DEFAULTS["repa_weight"])
    train["repa_proj_lr_factor"] = p.get("repa_proj_lr_factor", TRAINING_DEFAULTS["repa_proj_lr_factor"])
    train["repa_encoder_resolution"] = p.get("repa_encoder_resolution", TRAINING_DEFAULTS["repa_encoder_resolution"])
    train["repa_target_source"] = p.get("repa_target_source", TRAINING_DEFAULTS["repa_target_source"])
    train["repa_latent_stem_path"] = p.get("repa_latent_stem_path", TRAINING_DEFAULTS["repa_latent_stem_path"])
    train["repa_profile_steps"] = p.get("repa_profile_steps", TRAINING_DEFAULTS["repa_profile_steps"])

    train["danbooru_aug_enable"] = p.get("danbooru_aug_enable", False)
    train["danbooru_aug_queries"] = p.get("danbooru_aug_queries", "")
    train["danbooru_aug_weight_static"] = p.get("danbooru_aug_weight_static", 1.0)
    train["danbooru_aug_deficiency_enable"] = p.get("danbooru_aug_deficiency_enable", True)
    train["danbooru_aug_deficiency_min_count"] = p.get("danbooru_aug_deficiency_min_count", 20)
    train["danbooru_aug_deficiency_top_k"] = p.get("danbooru_aug_deficiency_top_k", 200)
    train["danbooru_aug_deficiency_manual"] = p.get("danbooru_aug_deficiency_manual", "")
    train["danbooru_aug_weight_deficiency"] = p.get("danbooru_aug_weight_deficiency", 1.0)
    train["danbooru_aug_injection_interval"] = p.get("danbooru_aug_injection_interval", 4)
    train["danbooru_aug_injection_ratio"] = p.get("danbooru_aug_injection_ratio", 1.0)
    train["danbooru_aug_min_score"] = p.get("danbooru_aug_min_score", 0)
    train["danbooru_aug_max_posts_per_query"] = p.get("danbooru_aug_max_posts_per_query", 200)
    train["danbooru_aug_api_interval"] = p.get("danbooru_aug_api_interval", 1.4)
    train["danbooru_aug_dl_speed_kbps"] = p.get("danbooru_aug_dl_speed_kbps", 500)
    train["danbooru_cache_dir"] = p.get("danbooru_cache_dir", TRAINING_DEFAULTS["danbooru_cache_dir"])
    train["danbooru_speed_check_enable"] = p.get("danbooru_speed_check_enable", True)
    train["danbooru_speed_degraded_kbps"] = p.get("danbooru_speed_degraded_kbps", 250)
    train["danbooru_speed_min_slow_streak"] = p.get("danbooru_speed_min_slow_streak", 8)
    train["danbooru_speed_min_slow_seconds"] = p.get("danbooru_speed_min_slow_seconds", 90)
    train["danbooru_speed_cooldown_seconds"] = p.get("danbooru_speed_cooldown_seconds", 3600)
    train["danbooru_aug_buffer_size"] = p.get("danbooru_aug_buffer_size", None)
    train["danbooru_aug_include_rating_tag"] = p.get("danbooru_aug_include_rating_tag", False)
    train["danbooru_aug_max_caption_tags"] = p.get("danbooru_aug_max_caption_tags", 0)
    train["danbooru_quality_tag_enable"] = p.get("danbooru_quality_tag_enable", False)
    train["danbooru_quality_tag_thresholds"] = p.get("danbooru_quality_tag_thresholds", "")
    train["danbooru_quality_tag_attach_negative"] = p.get("danbooru_quality_tag_attach_negative", False)
    train["danbooru_aug_shuffle_tags"] = p.get("danbooru_aug_shuffle_tags", False)
    train["danbooru_aug_shuffle_keep_first_n"] = p.get("danbooru_aug_shuffle_keep_first_n", 0)
    train["danbooru_aug_tag_dropout_rate"] = p.get("danbooru_aug_tag_dropout_rate", 0.0)
    train["danbooru_aug_tag_dropout_keep_first_n"] = p.get("danbooru_aug_tag_dropout_keep_first_n", 0)
    train["danbooru_aug_caption_dropout_rate"] = p.get("danbooru_aug_caption_dropout_rate", 0.0)
    train["danbooru_aug_keep_tokens"] = p.get("danbooru_aug_keep_tokens", 0)

    # Reference images / Vision encoder
    if include_reference_images:
        # FLUX.2/SenseNova use the explicit switch. For SD1.5/SDXL, selecting a
        # SigLIP2 VE is itself the opt-in; mirror that into the common flag so
        # persisted configs describe the conditioning they actually perform.
        train["use_reference_images"] = bool(
            p.get("use_reference_images", TRAINING_DEFAULTS["use_reference_images"]) or p.get("vision_encoder_path")
        )
    if include_vision_encoder:
        if p.get("vision_encoder_path"):
            train["vision_encoder_path"] = p["vision_encoder_path"]
        train["train_vision_encoder"] = p.get("train_vision_encoder", _TD["train_vision_encoder"])
        if p.get("vision_encoder_lr") is not None:
            train["vision_encoder_lr"] = p["vision_encoder_lr"]
        train["gradient_routing_ve"] = p.get("gradient_routing_ve", _TD["gradient_routing_ve"])

    # Param tracking
    if include_param_tracking:
        train["param_tracking"] = p.get("param_tracking", _TD["param_tracking"])
        train["param_tracking_interval"] = p.get("param_tracking_interval", _TD["param_tracking_interval"])

    # Batch ordering
    if include_priority_training and p.get("priority_training"):
        train["priority_training"] = p["priority_training"]
    concept_order_allowed=include_priority_training if include_concept_order is None else include_concept_order
    if concept_order_allowed and p.get("concept_batch_order") is not None:
        train["concept_batch_order"] = p["concept_batch_order"]
    if concept_order_allowed and p.get("concept_supplement") is not None:
        train["concept_supplement"] = p["concept_supplement"]
    if p.get("implied_tag_dropout") is not None:
        train["implied_tag_dropout"] = p["implied_tag_dropout"]

    train["latent_encoding_mode"] = p.get("latent_encoding_mode", "swap_onthefly")
    train["latent_encoding_swap_interval"] = p.get("latent_encoding_swap_interval", TRAINING_DEFAULTS["latent_encoding_swap_interval"])

    train["debug_latents"] = p.get("debug_latents", TRAINING_DEFAULTS["debug_latents"])
    train["debug_latents_every"] = p.get("debug_latents_every", TRAINING_DEFAULTS["debug_latents_every"])
    train["debug_latents_keep_recent_steps"] = p.get(
        "debug_latents_keep_recent_steps", TRAINING_DEFAULTS["debug_latents_keep_recent_steps"])
    train["qwen_debug_latent_view"] = p.get(
        "qwen_debug_latent_view", TRAINING_DEFAULTS["qwen_debug_latent_view"])
    train["convergence_diagnostics_enable"] = bool(
        p.get("convergence_diagnostics_enable", TRAINING_DEFAULTS["convergence_diagnostics_enable"]))
    train["convergence_diagnostics_interval"] = int(
        p.get("convergence_diagnostics_interval", TRAINING_DEFAULTS["convergence_diagnostics_interval"]))
    train["crop_decode_loss_enable"] = bool(
        p.get("crop_decode_loss_enable", TRAINING_DEFAULTS["crop_decode_loss_enable"]))
    train["crop_decode_loss_weight"] = float(
        p.get("crop_decode_loss_weight", TRAINING_DEFAULTS["crop_decode_loss_weight"]))
    train["crop_decode_loss_margin_cells"] = int(
        p.get("crop_decode_loss_margin_cells", TRAINING_DEFAULTS["crop_decode_loss_margin_cells"]))
    train["crop_decode_loss_out_cells"] = int(
        p.get("crop_decode_loss_out_cells", TRAINING_DEFAULTS["crop_decode_loss_out_cells"]))
    train["crop_decode_loss_metric"] = str(
        p.get("crop_decode_loss_metric", TRAINING_DEFAULTS["crop_decode_loss_metric"]))
    train["crop_decode_loss_snr_range"] = str(
        p.get("crop_decode_loss_snr_range", TRAINING_DEFAULTS["crop_decode_loss_snr_range"]))

    # Multi Noise-Timestep
    train["multi_noise_timesteps"] = p.get(
        "multi_noise_timesteps", TRAINING_DEFAULTS["multi_noise_timesteps"])
    train["multi_noise_mode"] = p.get(
        "multi_noise_mode", TRAINING_DEFAULTS["multi_noise_mode"])
    train["stratified_timesteps"] = bool(
        p.get("stratified_timesteps", TRAINING_DEFAULTS["stratified_timesteps"]))
    train["grad_timestep_cosine_probe"] = bool(
        p.get("grad_timestep_cosine_probe",
              TRAINING_DEFAULTS["grad_timestep_cosine_probe"]))
    train["grad_timestep_cosine_sketch_dim"] = int(
        p.get("grad_timestep_cosine_sketch_dim",
              TRAINING_DEFAULTS["grad_timestep_cosine_sketch_dim"]))
    train["trajectory_blend_alpha"] = p.get(
        "trajectory_blend_alpha", TRAINING_DEFAULTS["trajectory_blend_alpha"])
    if p.get("timestep_sampling"):
        train["timestep_sampling"] = p["timestep_sampling"]

    # Resume
    train["resume_from_checkpoint"] = p.get("resume_from_checkpoint")
    train["resume_dataset_change_policy"] = p.get(
        "resume_dataset_change_policy", TRAINING_DEFAULTS["resume_dataset_change_policy"])

    # The API start handler reads this persisted pre-flight setting.
    train["rescan_before_training"] = p.get("rescan_before_training", TRAINING_DEFAULTS["rescan_before_training"])

    # Regularization
    if p.get("regularization_type"):
        train["regularization_type"] = p["regularization_type"]
    train["snr_regularization_weight"] = p.get("snr_regularization_weight", TRAINING_DEFAULTS["snr_regularization_weight"])
    train["snr_timestep_adaptive"] = p.get("snr_timestep_adaptive", TRAINING_DEFAULTS["snr_timestep_adaptive"])
    train["snr_penalty_mode"] = p.get("snr_penalty_mode", TRAINING_DEFAULTS["snr_penalty_mode"])
    train["energy_regularization_weight"] = p.get("energy_regularization_weight", TRAINING_DEFAULTS["energy_regularization_weight"])
    train["energy_timestep_adaptive"] = p.get("energy_timestep_adaptive", TRAINING_DEFAULTS["energy_timestep_adaptive"])
    train["energy_penalty_mode"] = p.get("energy_penalty_mode", TRAINING_DEFAULTS["energy_penalty_mode"])
    train["energy_normalize_by_pixels"] = p.get("energy_normalize_by_pixels", TRAINING_DEFAULTS["energy_normalize_by_pixels"])

    return train


def _train_dict_literal_keys(node: "ast.Dict", out: set) -> None:
    for key, value in zip(node.keys, node.values):
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            out.add(key.value)
        elif key is None:
            # `**({...} if cond else {...})` -- the merged keys are the train
            # section's own, so recurse into the unpacked expression.
            for sub in ast.walk(value):
                if isinstance(sub, ast.Dict):
                    _train_dict_literal_keys(sub, out)


@lru_cache(maxsize=1)
def train_section_key_vocabulary() -> frozenset:
    """Every ``train`` key the generators can emit, read off their own AST.

    Derived rather than listed so a generator key cannot drift out of sync with
    this set. A key outside it cannot be produced by any request, which is what
    ``preserve_unmodelled_train_keys`` uses to tell a config-channel-only key
    apart from one the panel deliberately turned off.
    """
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    keys: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_build_train_section":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "train" for t in sub.targets
                ):
                    if isinstance(sub.value, ast.Dict):
                        _train_dict_literal_keys(sub.value, keys)
                elif isinstance(sub, ast.AnnAssign) and isinstance(
                    sub.target, ast.Name
                ) and sub.target.id == "train" and isinstance(sub.value, ast.Dict):
                    _train_dict_literal_keys(sub.value, keys)
                elif (
                    isinstance(sub, ast.Subscript)
                    and isinstance(sub.ctx, ast.Store)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "train"
                    and isinstance(sub.slice, ast.Constant)
                    and isinstance(sub.slice.value, str)
                ):
                    keys.add(sub.slice.value)
                elif (
                    isinstance(sub, ast.For)
                    and isinstance(sub.target, ast.Name)
                    and isinstance(sub.iter, (ast.Tuple, ast.List))
                    and any(
                        isinstance(candidate, ast.Subscript)
                        and isinstance(candidate.ctx, ast.Store)
                        and isinstance(candidate.value, ast.Name)
                        and candidate.value.id == "train"
                        and isinstance(candidate.slice, ast.Name)
                        and candidate.slice.id == sub.target.id
                        for statement in sub.body
                        for candidate in ast.walk(statement)
                    )
                ):
                    keys.update(
                        item.value
                        for item in sub.iter.elts
                        if isinstance(item, ast.Constant) and isinstance(item.value, str)
                    )
        elif isinstance(node, ast.Dict):
            # generate_vae_config builds its train section as a literal.
            for key, value in zip(node.keys, node.values):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "train"
                    and isinstance(value, ast.Dict)
                ):
                    _train_dict_literal_keys(value, keys)
    if not keys:
        raise RuntimeError(
            "train_section_key_vocabulary() derived no keys; the generator's "
            "shape changed and preserve_unmodelled_train_keys would preserve "
            "everything"
        )
    return frozenset(keys)


def _process_train_section(config: Any) -> Optional[Dict[str, Any]]:
    try:
        process = config["config"]["process"][0]
    except (TypeError, KeyError, IndexError):
        return None
    train = process.get("train") if isinstance(process, dict) else None
    return train if isinstance(train, dict) else None


def preserve_unmodelled_train_keys(
    old_yaml: Optional[str], new_yaml: str
) -> "tuple[str, List[str]]":
    """Carry train keys the request model cannot express across a regeneration.

    ``PUT /training/runs/{id}`` rebuilds the YAML from the request model, which
    drops any key that model has no field for -- run 121 lost its
    ``optimizer_update_census`` that way. Keys outside
    ``train_section_key_vocabulary()`` are copied from the old config; keys
    inside it belong to the panel, so an absent one means "turned off" and is
    left absent.

    Returns the (possibly rewritten) YAML and the sorted preserved key names.
    """
    if not old_yaml:
        return new_yaml, []
    try:
        old_config = yaml.safe_load(old_yaml)
        new_config = yaml.safe_load(new_yaml)
    except yaml.YAMLError:
        return new_yaml, []

    old_train = _process_train_section(old_config)
    new_train = _process_train_section(new_config)
    if not old_train or new_train is None:
        return new_yaml, []

    vocabulary = train_section_key_vocabulary()
    carried = {
        k: v
        for k, v in old_train.items()
        if k not in new_train and k not in vocabulary
    }
    if not carried:
        return new_yaml, []

    new_train.update(carried)
    return (
        yaml.dump(new_config, default_flow_style=False, sort_keys=False,
                  allow_unicode=True),
        sorted(carried),
    )


def stamp_timestep_morph_source(
    old_yaml: Optional[str], new_yaml: str, arch_default: Optional[Dict[str, Any]] = None
) -> "tuple[str, Optional[Dict[str, Any]]]":
    """Fill ``timestep_sampling.morph.from`` from the config being replaced.

    ``PUT /training/runs/{id}`` is where the previous distribution is still
    readable: the trainer only sees the config it is handed. A morph with an
    explicit ``from`` is left alone, and so is one on a run with no previous
    config (a fresh run has nothing to morph from). This is a FALLBACK source
    only -- a morph record paired with the resumed checkpoint outranks it.

    Returns the (possibly rewritten) YAML and the stamped source, if any.
    """
    try:
        new_config = yaml.safe_load(new_yaml)
    except yaml.YAMLError:
        return new_yaml, None
    new_train = _process_train_section(new_config)
    if not new_train:
        return new_yaml, None
    sampling = new_train.get("timestep_sampling")
    if not isinstance(sampling, dict):
        return new_yaml, None
    morph = sampling.get("morph")
    if not isinstance(morph, dict) or not morph.get("enabled"):
        return new_yaml, None
    if morph.get("from") is not None:
        return new_yaml, None

    previous = None
    if old_yaml:
        try:
            old_train = _process_train_section(yaml.safe_load(old_yaml)) or {}
        except yaml.YAMLError:
            old_train = {}
        candidate = old_train.get("timestep_sampling")
        if isinstance(candidate, dict):
            previous = candidate
    if previous is None:
        previous = arch_default
    if previous is None:
        return new_yaml, None

    from .timestep_sampler import canonicalize_timestep_config

    try:
        source = canonicalize_timestep_config(previous)
        target = canonicalize_timestep_config(
            {k: v for k, v in sampling.items() if k != "morph"})
    except ValueError:
        return new_yaml, None
    if source == target:
        return new_yaml, None

    morph["from"] = source
    return (
        yaml.dump(new_config, default_flow_style=False, sort_keys=False,
                  allow_unicode=True),
        source,
    )


class TrainingConfigGenerator:
    """Generate ai-toolkit YAML config from training parameters."""

    @staticmethod
    def generate_lora_config(
        p: Optional[Dict[str, Any]] = None,
        *,
        run_name: str,
        base_model_path: str,
        output_dir: str,
        dataset_path: str = "",  # Deprecated - kept for backward compatibility
        dataset_configs: Optional[List[Dict[str, Any]]] = None,
        sample_prompts: Optional[list] = None,
        caption_processing: Optional[Dict[str, Any]] = None,
        **legacy_kwargs: Any,
    ) -> str:
        """Generate LoRA training configuration YAML.

        Args:
            p: Training parameters dict (typically from TrainingRunCreateRequest.model_dump()).
               If None, kwargs are used (backward compatibility).
            run_name: Training run identifier
            base_model_path: Path to base model
            output_dir: Output directory for checkpoints
            dataset_path: Deprecated, use dataset_configs
            dataset_configs: List of dataset configurations
            sample_prompts: List of sample prompts
            caption_processing: Caption processing config (from database)
            **legacy_kwargs: Backward compatibility for old kwargs-style calls

        Returns:
            YAML configuration string
        """
        p = _prepare_params(p, legacy_kwargs)
        arch = _detect_arch(base_model_path)
        from core.training.anima_experiment_config import validate as validate_anima_experiments
        validate_anima_experiments(p, arch=arch, full=False)
        if arch=='moss_image':p=dict(p,base_model_path=base_model_path)
        p = resolve_training_sample_defaults(
            p, p.get("_explicit_fields"), _sample_defaults_arch(base_model_path, arch)
        )
        p = resolve_training_guidance_loss_defaults(
            p, p.get("_explicit_fields"), arch
        )

        total_steps, epochs = _training_duration(p)
        datasets_array = _build_datasets(
            dataset_path,
            dataset_configs,
            resolution=p.get("base_resolutions") or [512, 768, 1024],
        )

        config = {
            "job": run_name,
            "config": {
                "name": run_name,
                "process": [
                    {
                        "type": "sd_trainer",
                        "training_folder": output_dir,
                        "device": "cuda:0",
                        "network": {
                            "type": "lora",
                            "adapter_algorithm": p.get("adapter_algorithm") or "lora",
                            "weight_decompose": bool(p.get("weight_decompose", False)),
                            "linear": p.get("lora_rank") or 16,
                            "linear_alpha": p.get("lora_alpha") or 16,
                            "lora_dtype": p.get("lora_dtype") or "fp32",
                            "adapter_config": p.get("adapter_config") or {},
                        },
                        "dtype": {
                            "weight": p.get("weight_dtype", "fp16"),
                            "training": p.get("training_dtype", "fp16"),
                            "vae": p.get("vae_dtype", "fp16"),
                            "save": p.get("output_dtype", "fp32"),
                        },
                        "save": {
                            **upload_settings(p),
                            "save_every": p.get("save_every", 100),
                            "save_every_unit": p.get("save_every_unit", "steps"),
                            "max_step_saves_to_keep": p.get("max_step_saves_to_keep") if p.get("max_step_saves_to_keep") is not None else 10,
                            "max_optimizer_saves_to_keep": _max_optimizer_saves_to_keep(p),
                        },
                        "datasets": datasets_array,
                        "train": _build_train_section(
                            p,
                            total_steps=total_steps,
                            epochs=epochs,
                            train_unet=p.get("train_unet", True),
                            train_text_encoder=p.get("train_text_encoder", False),
                            train_image_encoder=p.get("train_image_encoder", False),
                            component_lr_always_emit=True,
                            bucketing_always_emit=True,
                            arch=arch,
                        ),
                        "model": {
                            "name_or_path": base_model_path,
                        },
                        "sample": _build_sample_section(p, sample_prompts, arch),
                        "prompt_chunking_mode": p.get("prompt_chunking_mode", "a1111"),
                        "max_prompt_chunks": p.get("max_prompt_chunks", 0),
                    }
                ],
            },
        }

        return yaml.dump(config, default_flow_style=False, sort_keys=False, allow_unicode=True)

    @staticmethod
    def generate_relora_config(
        p: Optional[Dict[str, Any]] = None,
        *,
        run_name: str,
        base_model_path: str,
        output_dir: str,
        dataset_path: str = "",
        dataset_configs: Optional[List[Dict[str, Any]]] = None,
        sample_prompts: Optional[list] = None,
        caption_processing: Optional[Dict[str, Any]] = None,
        **legacy_kwargs: Any,
    ) -> str:
        """Generate ReLoRA training configuration YAML.

        Generates LoRA config, then replaces network type with 'relora' and adds
        ReLoRA-specific settings (merge_every, restart_warmup_steps, etc.).
        """
        p = _prepare_params(p, legacy_kwargs)
        p['training_method']='relora'

        from core.training.relora_utils import validate_pruning_ratio
        pruning_ratio = validate_pruning_ratio(p.get("optimizer_pruning_ratio", TRAINING_DEFAULTS["optimizer_pruning_ratio"]))

        # Generate base LoRA config YAML using the same params dict
        lora_yaml = TrainingConfigGenerator.generate_lora_config(
            p,
            run_name=run_name,
            base_model_path=base_model_path,
            output_dir=output_dir,
            dataset_path=dataset_path,
            dataset_configs=dataset_configs,
            sample_prompts=sample_prompts,
            caption_processing=caption_processing,
        )

        config = yaml.safe_load(lora_yaml)
        process = config["config"]["process"][0]
        process["network"]["type"] = "relora"
        process["network"]["relora"] = {
            "merge_every": p.get("relora_merge_every", TRAINING_DEFAULTS["relora_merge_every"]),
            "merge_unit": p.get("relora_merge_unit", TRAINING_DEFAULTS["relora_merge_unit"]),
            "restart_warmup_steps": p.get("restart_warmup_steps", TRAINING_DEFAULTS["restart_warmup_steps"]),
            "optimizer_reset_strategy": p.get("optimizer_reset_strategy", TRAINING_DEFAULTS["optimizer_reset_strategy"]),
            "optimizer_pruning_ratio": pruning_ratio,
        }

        return yaml.dump(config, default_flow_style=False, sort_keys=False, allow_unicode=True)

    @staticmethod
    def generate_full_finetune_config(
        p: Optional[Dict[str, Any]] = None,
        *,
        run_name: str,
        base_model_path: str,
        output_dir: str,
        dataset_path: str = "",
        dataset_configs: Optional[List[Dict[str, Any]]] = None,
        sample_prompts: Optional[list] = None,
        caption_processing: Optional[Dict[str, Any]] = None,
        **legacy_kwargs: Any,
    ) -> str:
        """Generate full fine-tuning configuration YAML.

        See generate_lora_config for argument descriptions. Differences:
        - learning_rate default 1e-6 (vs 1e-4 for LoRA)
        - train_text_encoder default from
          param_defaults.resolve_full_finetune_train_text_encoder (True, except
          where the flag names half the denoiser)
        - max_step_saves_to_keep default 3
        - noise_process default "add_noise", strict_validation default True
        - Component LRs only emitted if not None (vs always-emit for LoRA)
        - Bucketing only emitted if enable_bucketing
        """
        p = _prepare_params(p, legacy_kwargs)
        p['training_method']='full_finetune'
        arch = _detect_arch(base_model_path)
        p = resolve_anima_full_fusion_defaults(p, p.get('_explicit_fields'), arch)
        from core.training.anima_experiment_config import validate as validate_anima_experiments
        validate_anima_experiments(p, arch=arch, full=True)
        if arch=='moss_image':p=dict(p,base_model_path=base_model_path)
        p = resolve_training_sample_defaults(
            p, p.get("_explicit_fields"), _sample_defaults_arch(base_model_path, arch)
        )
        p = resolve_training_guidance_loss_defaults(
            p, p.get("_explicit_fields"), arch
        )

        total_steps, epochs = _training_duration(p)
        datasets_array = _build_datasets(dataset_path, dataset_configs)

        # Full FT defaults differ from LoRA defaults
        from api.param_defaults import resolve_full_finetune_train_text_encoder

        full_ft_defaults = {
            "learning_rate": 1e-6,
            "train_text_encoder": resolve_full_finetune_train_text_encoder(
                None, arch
            ),
            "noise_process": TRAINING_DEFAULTS["noise_process"] if arch in {"ming_image_01","moss_image","iris_3b"} else "add_noise",
            "strict_validation": True,
        }
        for k, v in full_ft_defaults.items():
            p.setdefault(k, v)

        config = {
            "job": run_name,
            "config": {
                "name": run_name,
                "process": [
                    {
                        "type": "sd_trainer",
                        "training_folder": output_dir,
                        "device": "cuda:0",
                        "network": {
                            "type": "full_finetune",
                        },
                        "dtype": {
                            "weight": p.get("weight_dtype", "fp16"),
                            "training": p.get("training_dtype", "fp16"),
                            "vae": p.get("vae_dtype", "fp16"),
                            "save": p.get("output_dtype", "fp32"),
                        },
                        "save": {
                            **upload_settings(p),
                            "save_every": p.get("save_every", 100),
                            "save_every_unit": p.get("save_every_unit", "steps"),
                            "max_step_saves_to_keep": p.get("max_step_saves_to_keep") if p.get("max_step_saves_to_keep") is not None else 3,
                            "max_optimizer_saves_to_keep": _max_optimizer_saves_to_keep(p),
                        },
                        "datasets": datasets_array,
                        "train": _build_train_section(
                            p,
                            total_steps=total_steps,
                            epochs=epochs,
                            train_unet=p.get("train_unet", True),
                            train_text_encoder=p["train_text_encoder"],
                            train_image_encoder=p.get("train_image_encoder", False),
                            component_lr_always_emit=False,
                            bucketing_always_emit=False,
                            arch=arch,
                        ),
                        "model": {
                            "name_or_path": base_model_path,
                        },
                        "sample": _build_sample_section(p, sample_prompts, arch),
                        "prompt_chunking_mode": p.get("prompt_chunking_mode", "a1111"),
                        "max_prompt_chunks": p.get("max_prompt_chunks", 0),
                    }
                ],
            },
        }

        return yaml.dump(config, default_flow_style=False, sort_keys=False, allow_unicode=True)

    @staticmethod
    def generate_controlnet_config(
        p: Optional[Dict[str, Any]] = None,
        *,
        run_name: str,
        base_model_path: str,
        output_dir: str,
        dataset_path: str = "",
        dataset_configs: Optional[List[Dict[str, Any]]] = None,
        sample_prompts: Optional[list] = None,
        caption_processing: Optional[Dict[str, Any]] = None,
        **legacy_kwargs: Any,
    ) -> str:
        """Generate ControlNet training configuration YAML.

        Control uses unet_lr with a frozen denoiser. MOSS can also train
        Qwen adapters with text_encoder_lr and supports native block swap.

        ControlNet-specific params (in p):
        - controlnet_type: "standard" or "lllite"
        - controlnet_pretrained_path: Path to existing ControlNet checkpoint
        - controlnet_init_from_unet: Init from base UNet weights
        - lllite_conditioning_channels, lllite_rank
        - condition_preprocessors, condition_cache_mode
        """
        p = _prepare_params(p, legacy_kwargs)
        arch = _detect_arch(base_model_path)
        from core.training.anima_experiment_config import validate as validate_anima_experiments
        validate_anima_experiments(p, arch=arch, full=False)
        if arch=='moss_image':p=dict(p,base_model_path=base_model_path,training_method='controlnet')
        p = resolve_training_sample_defaults(
            p, p.get("_explicit_fields"), _sample_defaults_arch(base_model_path, arch)
        )
        p = resolve_training_guidance_loss_defaults(
            p, p.get("_explicit_fields"), arch
        )

        total_steps, epochs = _training_duration(p)
        datasets_array = _build_datasets(dataset_path, dataset_configs)

        # ControlNet-specific network config
        controlnet_network_config = {
            "type": p.get("controlnet_type", "standard"),
            "init_from_unet": p.get("controlnet_init_from_unet", True),
        }
        if p.get("controlnet_pretrained_path"):
            controlnet_network_config["pretrained_path"] = p["controlnet_pretrained_path"]
        if p.get("controlnet_type") == "lllite" or arch == "iris_3b":
            controlnet_network_config["lllite_conditioning_channels"] = p.get("lllite_conditioning_channels", TRAINING_DEFAULTS["lllite_conditioning_channels"])
        if p.get("controlnet_type") == "lllite":
            controlnet_network_config["lllite_rank"] = p.get("lllite_rank", TRAINING_DEFAULTS["lllite_rank"])
        if p.get("condition_preprocessors"):
            controlnet_network_config["condition_preprocessors"] = p["condition_preprocessors"]
            controlnet_network_config["condition_cache_mode"] = p.get("condition_cache_mode", "on_the_fly")
        # Outpaint-native conditioning (PART B)
        controlnet_network_config["conditioning_mode"] = p.get("conditioning_mode", "preprocessor")
        controlnet_network_config["outpaint_crop_min_area"] = p.get("outpaint_crop_min_area", 0.15)
        controlnet_network_config["outpaint_crop_max_area"] = p.get("outpaint_crop_max_area", 0.8)
        controlnet_network_config["outpaint_edge_anchor_prob"] = p.get("outpaint_edge_anchor_prob", 0.34)
        controlnet_network_config["outpaint_corner_anchor_prob"] = p.get("outpaint_corner_anchor_prob", 0.33)
        controlnet_network_config["outpaint_mask_channel"] = p.get("outpaint_mask_channel", True)
        controlnet_network_config["outpaint_known_loss_weight"] = p.get("outpaint_known_loss_weight", 0.3)
        controlnet_network_config["outpaint_seam_loss_boost"] = p.get("outpaint_seam_loss_boost", 0.0)
        controlnet_network_config["outpaint_seam_ring_width"] = p.get("outpaint_seam_ring_width", 1)
        controlnet_network_config["outpaint_seam_grad_lambda"] = p.get("outpaint_seam_grad_lambda", 0.0)
        controlnet_network_config["outpaint_loss_normalize"] = p.get("outpaint_loss_normalize", False)
        # A 0/0 feather range preserves razor-sharp conditioning masks.
        controlnet_network_config["outpaint_edge_feather_min_px"] = p.get("outpaint_edge_feather_min_px", 0.0)
        controlnet_network_config["outpaint_edge_feather_max_px"] = p.get("outpaint_edge_feather_max_px", 0.0)

        config = {
            "job": run_name,
            "config": {
                "name": run_name,
                "process": [
                    {
                        "type": "sd_trainer",
                        "training_folder": output_dir,
                        "device": "cuda:0",
                        "network": {
                            "type": "controlnet",
                            "controlnet": controlnet_network_config,
                        },
                        "dtype": {
                            "weight": p.get("weight_dtype", "fp16"),
                            "training": p.get("training_dtype", "fp16"),
                            "vae": p.get("vae_dtype", "fp16"),
                            "save": p.get("output_dtype", "fp32"),
                        },
                        "save": {
                            **upload_settings(p),
                            "save_every": p.get("save_every", 500),
                            "save_every_unit": p.get("save_every_unit", "steps"),
                            "max_step_saves_to_keep": p.get("max_step_saves_to_keep") if p.get("max_step_saves_to_keep") is not None else 5,
                            "max_optimizer_saves_to_keep": _max_optimizer_saves_to_keep(p),
                        },
                        "datasets": datasets_array,
                        "train": _build_train_section(
                            p,
                            total_steps=total_steps,
                            epochs=epochs,
                            train_unet=False,
                            train_text_encoder=arch in {'moss_image','iris_3b'} and p.get('train_text_encoder',TRAINING_DEFAULTS['train_text_encoder']),
                            train_image_encoder=arch=='moss_image' and p.get('train_image_encoder',TRAINING_DEFAULTS['train_image_encoder']),
                            component_lr_always_emit=False,
                            bucketing_always_emit=arch=="iris_3b",
                            include_block_swap=arch in {"moss_image","iris_3b"},
                            include_vision_encoder=arch in {"moss_image","iris_3b"},
                            include_param_tracking=arch in {"moss_image","iris_3b"},
                            include_reference_images=arch in {"moss_image","iris_3b"},
                            include_priority_training=arch in {"moss_image","iris_3b"},
                            include_concept_order=arch in {"moss_image","iris_3b"},
                            include_image_encoder_lr=arch=="moss_image",
                            include_te_split_lrs=arch=="iris_3b",
                            arch=arch,
                        ),
                        "model": {
                            "name_or_path": base_model_path,
                        },
                        "sample": _build_sample_section(p, sample_prompts, arch),
                        "prompt_chunking_mode": p.get("prompt_chunking_mode", "a1111"),
                        "max_prompt_chunks": p.get("max_prompt_chunks", 0),
                    }
                ],
            },
        }

        from core.models.moss_image.control_conditioning import selected_config
        if arch=='moss_image' and selected_config(p):
            network=config['config']['process'][0]['network']
            from core.models.moss_image.control_text import NETWORK_FIELDS
            for param,key in NETWORK_FIELDS:
                network[key]=TRAINING_DEFAULTS[param] if p.get(param) is None else p[param]
        return yaml.dump(config, default_flow_style=False, sort_keys=False, allow_unicode=True)

    @staticmethod
    def generate_vae_config(
        p: Optional[Dict[str, Any]] = None,
        *,
        run_name: str,
        base_model_path: str,
        output_dir: str,
        dataset_path: str = "",
        dataset_configs: Optional[List[Dict[str, Any]]] = None,
        sample_prompts: Optional[list] = None,
        caption_processing: Optional[Dict[str, Any]] = None,
        **legacy_kwargs: Any,
    ) -> str:
        """Generate a decoder-only VAE fine-tune configuration YAML.

        Shape (consumed by train_runner's ``network.type == "vae_decoder"``
        branch and ``core/training/vae/vae_config.resolve_vae_training_config``):

        - ``network.type: vae_decoder`` is the discriminator.
        - the generic run-shape knobs go into ``process.train`` / ``process.save``
          so the existing routes, resume plumbing and checkpoint-keep field keep
          owning them unchanged;
        - every VAE-specific knob goes into a dedicated ``process.vae`` section,
          written explicitly from ``VAE_TRAINING_DEFAULTS`` so the YAML is
          self-describing and hand-editable.

        There is no ``sample`` section: a VAE fine-tune has no denoiser to sample
        from — its qualitative signal is the held-out validation PSNR/blockiness
        chart, which the trainer emits into ``TrainingMetrics.extra_metrics``.

        ``sample_prompts`` / ``caption_processing`` are accepted and ignored so
        this signature stays interchangeable with the other generators at the
        route's dispatch site.

        Precedence per key: ``p["vae_config"][key]`` > ``p[key]`` **only when the
        caller explicitly set that flat field** > ``VAE_TRAINING_DEFAULTS[key]``.

        The middle tier is gated on ``p["_explicit_fields"]`` (the route passes
        ``request.model_fields_set``) because ``request.model_dump()``
        materialises EVERY Pydantic default as a non-None value. Without the
        gate, tier 2 is not "what the caller sent" but "the diffusion trainer's
        defaults, unconditionally", which silently overrode five VAE defaults
        (learning_rate 1e-5 -> 1e-4, max_grad_norm 0.1 -> 1.0, optimizer adamw ->
        adamw8bit, save_every 500 -> 100, ema_decay 0.999 -> 0.9999 — the last of
        which is not even a run-shape key and so mis-reported itself in the YAML,
        the sidecar and /params). A caller with no ``_explicit_fields`` key at
        all (direct/legacy kwargs, tests) keeps the permissive behaviour.
        """
        # Lazy + function-local: backend/api/__init__.py imports the whole API
        # surface, so a module-level api.* import from core/training/ would be a
        # cycle. Same pattern as core/training/adapters/*.py.
        from api.param_defaults import VAE_TRAINING_DEFAULTS
        from api.error_handlers import ValidationError

        p = _prepare_params(p, legacy_kwargs)

        # The caller may pass the VAE options either flat (p["resolution"]) or
        # nested under p["vae_config"]; nested wins.
        nested = p.get("vae_config") or {}
        if not isinstance(nested, dict):
            raise ValidationError(
                "vae_config must be a mapping",
                detail=f"got {type(nested).__name__}",
            )
        unknown = sorted(set(nested) - set(VAE_TRAINING_DEFAULTS))
        if unknown:
            raise ValidationError(
                f"Unknown vae_config key(s): {unknown}",
                detail=f"Valid keys: {sorted(VAE_TRAINING_DEFAULTS)}",
            )

        explicit = p.get("_explicit_fields")
        explicit_set = set(explicit) if explicit is not None else None

        def value_of(key: str) -> Any:
            if key in nested and nested[key] is not None:
                return nested[key]
            if p.get(key) is not None and (explicit_set is None or key in explicit_set):
                return p[key]
            return VAE_TRAINING_DEFAULTS[key]

        # Keys that live in the shared train/save sections rather than
        # process.vae. Every one of these is ALSO a TrainingRunCreateRequest
        # field, which is what makes them survive the
        # create -> GET /params -> PUT regenerate cycle: the extractor rebuilds
        # them from the request schema.
        #
        # `seed` and `num_workers` deliberately do NOT belong here even though
        # they are run-shape-ish: they are not request fields, so a train-section
        # placement made them unreadable by _extract_request_params_from_yaml and
        # they were silently reset to their defaults on every edit-form save.
        # They live in process.vae, which /params carries through verbatim.
        run_shape_keys = {
            "batch_size", "total_steps", "gradient_accumulation_steps",
            "learning_rate", "optimizer", "optimizer_weight_decay",
            "max_grad_norm", "lr_scheduler", "lr_warmup_steps",
            "save_every", "max_step_saves_to_keep",
        }
        vae_section = {k: value_of(k) for k in VAE_TRAINING_DEFAULTS
                       if k not in run_shape_keys}

        datasets_array = _build_datasets(dataset_path, dataset_configs)

        config = {
            "job": run_name,
            "config": {
                "name": run_name,
                "process": [
                    {
                        "type": "sd_trainer",
                        "training_folder": output_dir,
                        "device": "cuda:0",
                        "network": {"type": "vae_decoder"},
                        "model": {"name_or_path": base_model_path},
                        "datasets": datasets_array,
                        "save": {
                            **upload_settings(p),
                            "save_every": value_of("save_every"),
                            "save_every_unit": "steps",
                            "max_step_saves_to_keep": value_of("max_step_saves_to_keep"),
                        },
                        "train": {
                            # Spawn-time key; see _build_train_section.
                            "gpu_index": p.get("gpu_index"),
                            "batch_size": value_of("batch_size"),
                            "steps": value_of("total_steps"),
                            "gradient_accumulation_steps": value_of("gradient_accumulation_steps"),
                            "lr": value_of("learning_rate"),
                            "optimizer": value_of("optimizer"),
                            "optimizer_weight_decay": value_of("optimizer_weight_decay"),
                            "max_grad_norm": value_of("max_grad_norm"),
                            "lr_scheduler": value_of("lr_scheduler"),
                            "lr_warmup_steps": value_of("lr_warmup_steps"),
                            # seed / num_workers are emitted inside process.vae
                            # (see run_shape_keys) so they survive the /params
                            # readback.
                            "resume_from_checkpoint": p.get("resume_from_checkpoint"),
                        },
                        "vae": vae_section,
                    }
                ],
            },
        }

        from core.training.vae.vae_config import resolve_vae_training_config, VaeConfigError
        try:
            resolve_vae_training_config(config["config"]["process"][0], base_model_path=base_model_path)
        except VaeConfigError as error:
            raise ValidationError(str(error)) from error

        return yaml.dump(config, default_flow_style=False, sort_keys=False,
                         allow_unicode=True)

    @staticmethod
    def save_config(config_yaml: str, output_path: str) -> None:
        """
        Save YAML configuration to file.

        Args:
            config_yaml: YAML configuration string
            output_path: Path to save the config file
        """
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path_obj, "w", encoding="utf-8") as f:
            f.write(config_yaml)
