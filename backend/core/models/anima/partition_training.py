"""Deterministic native Anima image partition plans."""
from dataclasses import replace
from contextlib import nullcontext
import math

import torch

from api.param_defaults import TRAINING_DEFAULTS
from core.training.partition.core import PartitionBox, PartitionRegion, _draw_u01, validate_partition_regions
from core.training.partition.tile_budget import select_tile_plan, tile_candidates
from .partition import AnimaPartitionAdapter


def config_value(config, name):
    canonical, legacy = "dit_partition_" + name, "qwen_partition_" + name
    a, b = config.get(canonical), config.get(legacy)
    if a is not None and b is not None and a != b:
        raise ValueError(f"{canonical} conflicts with {legacy}")
    return a if a is not None else b if b is not None else TRAINING_DEFAULTS[canonical]


def validate_training_options(config, *, method=None):
    from .stagewise_config import validate_request
    validate_request(config,method=method)
    from .partition_global_kv import validate_request as validate_global_kv_request
    validate_global_kv_request(config, method=method)
    probability, ceiling = full_frame_mix_options(config)
    if probability:
        if config.get('anima_partition_execution') not in ('stagewise', 'global_kv') or config_value(config, 'mode') not in ('token_threshold', 'tile_budget'):
            raise ValueError('Anima full-frame mixing requires stagewise or global_kv token threshold or tile budget partition training')
        if not config.get('activation_dispatch_enable', TRAINING_DEFAULTS['activation_dispatch_enable']):
            raise ValueError('Anima full-frame mixing requires activation dispatch')
        if ceiling is None or ceiling <= config_value(config, 'full_frame_max_tokens'):
            raise ValueError('Anima full-frame mixing requires a token ceiling above the normal full-frame threshold')
    if config_value(config, "mode") == "tile_budget":
        if config.get("anima_partition_execution") not in ("stagewise", "global_kv"):
            raise ValueError("Anima tile_budget requires stagewise or global_kv execution")
        _tile_budgets(config)
        if (not config.get("enable_bucketing", TRAINING_DEFAULTS["enable_bucketing"])
                or config.get("bucket_strategy", TRAINING_DEFAULTS["bucket_strategy"]) != "resize"
                or config.get("multi_resolution_mode", TRAINING_DEFAULTS["multi_resolution_mode"]) != "max"
                or any(config.get(key, TRAINING_DEFAULTS[key]) for key in (
                    "crop_augment_enable", "res_curriculum_enable", "danbooru_aug_enable"))):
            raise ValueError("Anima tile_budget requires static resize bucketing in max mode, without crop augmentation, resolution curriculum or online augmentation")
        if config.get("vae_swap_source") or config.get("crop_decode_loss_enable"):
            raise ValueError("Anima tile_budget requires native codec IO and zero-halo loss")
    if config.get("anima_partition_position_enabled", TRAINING_DEFAULTS["anima_partition_position_enabled"]):
        if not config.get("dit_partition_global_adapter_enabled", TRAINING_DEFAULTS["dit_partition_global_adapter_enabled"]):
            raise ValueError("Anima partition position conditioning requires global summaries")
    if config.get("blocks_to_swap", TRAINING_DEFAULTS["blocks_to_swap"]):
        if not config.get("gradient_checkpointing", TRAINING_DEFAULTS["gradient_checkpointing"]):
            raise ValueError("Anima Block Swap requires gradient checkpointing")
        if config.get("use_ema", TRAINING_DEFAULTS["use_ema"]):
            raise ValueError("Anima Block Swap fused backward does not support EMA")
        if config_value(config, "training_enabled"):
            raise ValueError("Anima partition training requires conventional backward; disable Block Swap")
    if config.get("dit_partition_global_adapter_enabled", TRAINING_DEFAULTS["dit_partition_global_adapter_enabled"]):
        if method is not None and method != "full_finetune":
            raise ValueError("Anima trainable global summaries currently require full_finetune")
        if not config_value(config, "training_enabled") or not config.get("train_unet", TRAINING_DEFAULTS["train_unet"]):
            raise ValueError("Anima global summaries require partition training and train_unet")
    if not config_value(config, "training_enabled"):
        return
    for name in ("repa_enable", "tread_enable", "blockskip_enable"):
        if config.get(name, TRAINING_DEFAULTS[name]):
            raise ValueError(f"Anima partition training does not support {name}")
    if float(config.get("block_skip_rate", TRAINING_DEFAULTS["block_skip_rate"])) > 0:
        raise ValueError("Anima partition training does not support block_skip_rate")


def full_frame_mix_options(config):
    probability = config.get('anima_partition_full_frame_mix_probability',
                             TRAINING_DEFAULTS['anima_partition_full_frame_mix_probability'])
    ceiling = config.get('anima_partition_full_frame_mix_max_tokens',
                         TRAINING_DEFAULTS['anima_partition_full_frame_mix_max_tokens'])
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError('Anima full-frame mix probability must be between 0 and 1')
    if ceiling is not None and (type(ceiling) is not int or ceiling < 1):
        raise ValueError('Anima full-frame mix token ceiling must be a positive integer')
    return probability, ceiling


def _full_frame_mix_key(trainer, clean):
    probability = trainer.config.get('anima_partition_full_frame_mix_probability',
                                     TRAINING_DEFAULTS['anima_partition_full_frame_mix_probability'])
    if not probability:
        return None
    height, width = clean.shape[-2] // 2, clean.shape[-1] // 2
    if not config_value(trainer.config, 'full_frame_max_tokens') < height * width <= trainer.config['anima_partition_full_frame_mix_max_tokens']:
        return None
    return (height, width, int(getattr(trainer, '_current_epoch', 0)),
            int(getattr(trainer, '_current_batch_position', 0)))


def _sample_full_frame_mix(trainer, key):
    return (_draw_u01(config_value(trainer.config, 'seed'), *key, 'anima_full_frame_mix')
            < trainer.config['anima_partition_full_frame_mix_probability'])


def mixed_full_frame_selected(trainer, clean):
    key = _full_frame_mix_key(trainer, clean)
    return (key is not None and getattr(trainer, '_anima_full_frame_mix_split_batch', None) != key
            and _sample_full_frame_mix(trainer, key))


def mixed_full_frame_checkpoint_scope(trainer, clean):
    if not mixed_full_frame_selected(trainer, clean):
        return nullcontext()
    from .checkpointing import partition_scope
    model = getattr(trainer.transformer, 'module', trainer.transformer)
    return partition_scope(model, trainer.config)


def admit_full_frame_mix(trainer, clean, *, fits):
    """Return whether the caller should replace the candidate full-frame workload."""
    key = _full_frame_mix_key(trainer, clean)
    if key is None:
        return False
    selected = _sample_full_frame_mix(trainer, key)
    blocked = getattr(trainer, '_anima_full_frame_mix_split_batch', None) == key
    fallback = selected and not blocked and not fits
    if fallback:
        trainer._anima_full_frame_mix_split_batch = key
    trainer.log_extra_metric('anima_full_frame_mix', float(selected and not blocked and fits))
    trainer.log_extra_metric('anima_full_frame_mix_admission_split', float(selected and (blocked or fallback)))
    return fallback


def _tile_budgets(config):
    limits = config.get("anima_partition_tile_budgets")
    cap = config.get("anima_partition_max_regions", TRAINING_DEFAULTS["anima_partition_max_regions"])
    if type(cap) is not int or not 2 <= cap <= 16:
        raise ValueError("Anima tile_budget region limit must be an integer from 2 to 16")
    if not isinstance(limits, list) or not limits:
        raise ValueError("Anima tile_budget requires a nonempty anima_partition_tile_budgets list")
    budgets = {}
    for entry in limits:
        if not isinstance(entry, dict) or set(entry) != {"max_tokens", "weight"}:
            raise ValueError("Anima tile budgets require max_tokens and weight")
        budget, weight = entry["max_tokens"], entry["weight"]
        if type(budget) is not int or budget < 1 or budget in budgets:
            raise ValueError("Anima tile budgets must be distinct positive integers")
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Anima tile budget weights must be positive and finite")
        budgets[budget] = weight
    return budgets, cap


def _budget_options(config, height, width):
    if min(height, width) < 2 or height % 2 or width % 2:
        raise ValueError(f"Adaptive Anima grid {width}x{height} must align to 2x2 tokens")
    limit = config_value(config, "full_frame_max_tokens")
    if type(limit) is not int or limit < 1:
        raise ValueError("Anima partition token threshold must be a positive integer")
    if height * width <= limit:
        return ()
    budgets, cap = _tile_budgets(config)
    low = config_value(config, "split_ratio_min")
    high = config_value(config, "split_ratio_max")
    if not 0.0 < low <= 0.5 <= high < 1.0:
        raise ValueError("Invalid Anima tile_budget split ratio range")
    options = []
    for budget, weight in budgets.items():
        plans = tile_candidates(height, width, budget, cap, low, high)
        if plans:
            options.append((weight, plans))
    if not options:
        raise ValueError(f"Anima tile_budget cannot fit {width}x{height} patch tokens "
                         f"with budgets {list(budgets)} and at most {cap} regions")
    return tuple(options)


def preflight_tile_buckets(trainer, manager):
    """Check every occupied static bucket before batch planning and optimization."""
    if config_value(trainer.config, "mode") != "tile_budget":
        return
    if manager is None or manager.strategy != "resize" or manager.multi_resolution_mode != "max":
        raise ValueError("Anima tile_budget requires static resize bucketing in max mode")
    from .vae_alignment import generation_token_stride
    model = getattr(trainer.transformer, "module", trainer.transformer)
    if getattr(model, "_anima_stagewise", None) is None and getattr(model, "anima_global_kv", None) is None:
        raise ValueError("Anima tile_budget requires a stagewise or global_kv model")
    stride = generation_token_stride(model)
    buckets = {key[0] if isinstance(key, tuple) else key
               for key, items in manager.buckets.items() if items}
    from core.training.exposure_resolution import installed
    if installed() is not None:
        buckets |= installed().all_buckets()
    catalog = {}
    for bucket in sorted(buckets, key=lambda value: (value.height, value.width)):
        if bucket.height % stride or bucket.width % stride:
            raise ValueError(f"Anima tile_budget bucket {bucket.width}x{bucket.height} must align to {stride} pixels")
        height, width = bucket.height // stride, bucket.width // stride
        options = _budget_options(trainer.config, height, width)
        catalog[height, width] = options
        detail = [dict(budget=plans[0].reason.split(":", 1)[1], weight=weight, regions=len(plans[0].regions),
                       variants=len(plans), max_input=max(plan.largest_input_tokens for plan in plans))
                  for weight, plans in options]
        print(f"{trainer.log_prefix} [AnimaTileBudget] {bucket.width}x{bucket.height}: {detail or 'full frame'}")
    trainer._anima_tile_budget_catalog = catalog
    trainer._anima_tile_budget_batch = None


def _adaptive_plan(trainer, clean):
    shape = (clean.shape[-2] // 2, clean.shape[-1] // 2)
    epoch = int(getattr(trainer, "_current_epoch", 0))
    batch_position = int(getattr(trainer, "_current_batch_position", 0))
    key = (shape, epoch, batch_position)
    cached = getattr(trainer, "_anima_tile_budget_batch", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    catalog = getattr(trainer, "_anima_tile_budget_catalog", None)
    if catalog is not None and shape not in catalog:
        raise ValueError(f"Anima tile_budget received a grid outside preflight: {shape}")
    options = _budget_options(trainer.config, *shape) if catalog is None else catalog[shape]
    plan = select_tile_plan(options, config_value(trainer.config, "seed"), epoch, batch_position) if options else None
    trainer._anima_tile_budget_batch = (key, plan)
    return plan


def region_count(trainer, clean):
    if clean.ndim != 4 or any(side % 2 for side in clean.shape[-2:]):
        raise ValueError("Anima partitions require BCHW latents with even spatial sides")
    if not config_value(trainer.config, "training_enabled"):
        return 1
    if mixed_full_frame_selected(trainer, clean):
        return 1
    mode = config_value(trainer.config, "mode")
    if mode == "tile_budget":
        plan = _adaptive_plan(trainer, clean)
        return len(plan.regions) if plan is not None else 1
    if mode == "fixed":
        count = config_value(trainer.config, "fixed_count")
        if type(count) is not int or count not in (2, 4):
            raise ValueError("Anima partition count must be 2 or 4")
        return count
    if mode != "token_threshold":
        raise ValueError("Anima partition mode must be fixed or token_threshold")
    limit = config_value(trainer.config, "full_frame_max_tokens")
    if type(limit) is not int or limit < 1:
        raise ValueError("Anima partition token threshold must be a positive integer")
    tokens = (clean.shape[-2] // 2) * (clean.shape[-1] // 2)
    model = getattr(trainer, 'transformer', None)
    model = getattr(model, 'module', model)
    if getattr(model, 'token_lift_io', None) is not None:
        tokens *= 4
    elif (getattr(model, '_residual_unet_spec', None) or {}).get('parent_grid'):
        grid = model._residual_unet_spec['parent_grid']
        tokens = tokens*grid['target_stride']**2//grid['source_stride']**2
    return 1 if tokens <= limit else 4 if tokens >= 4 * limit else 2


def training_plan(trainer, clean):
    count = region_count(trainer, clean)
    if count == 1:
        raise ValueError("Anima full-frame execution has no partition plan")
    if config_value(trainer.config, "mode") == "tile_budget":
        return _adaptive_plan(trainer, clean)
    value = lambda name: config_value(trainer.config, name)
    model = getattr(trainer.transformer, "module", trainer.transformer)
    global_kv_enabled = getattr(model, 'anima_global_kv', None) is not None
    stagewise_enabled = not global_kv_enabled and getattr(model, '_anima_stagewise', None) is not None
    topology = getattr(model, "_residual_unet_spec", None)
    halo = value("halo_tokens")
    if stagewise_enabled and halo:
        raise ValueError('Stagewise Anima currently requires zero fine-stage halo')
    from core.rewiring.hybrid_partition import source_grid_codec_radius
    halo = max(halo, max(source_grid_codec_radius(getattr(model, 'vae_latent_bridge', None), getattr(model, 'patch_spatial', 2))))
    from core.training.ops.crop_decode_loss import crop_decode_loss_active
    if crop_decode_loss_active(trainer):
        margin = getattr(trainer, "crop_decode_loss_margin_cells",
                         trainer.config.get("crop_decode_loss_margin_cells", TRAINING_DEFAULTS["crop_decode_loss_margin_cells"]))
        halo = max(halo, 2 * math.ceil(max(0, margin) / 4))
    if (topology or {}).get("method") == "hybrid_unet_ssdit":
        from core.rewiring.hybrid_partition import resolved_partition_halo, spatial_codec_radius
        codec_radius = spatial_codec_radius(getattr(model, "vae_latent_bridge", None), model.patch_spatial)
        halo = resolved_partition_halo(halo, codec_radius=codec_radius)
    plan = AnimaPartitionAdapter().build_fixed_plan(
        clean.shape[-2] // 2, clean.shape[-1] // 2, count=count,
        halo=halo, seed=value("seed"),
        epoch=int(getattr(trainer, "_current_epoch", 0)),
        occurrence=int(getattr(trainer, "_current_batch_position", 0)),
        split_ratio_min=value("split_ratio_min"), split_ratio_max=value("split_ratio_max"))
    from core.models.components.latent_adapter import model_grid_alignment
    ah, aw = model_grid_alignment(model, getattr(model, 'patch_spatial', 2))
    if plan.full_height % ah or plan.full_width % aw:
        raise ValueError("Anima partition canvas must match cumulative U-Net alignment")
    regions = tuple(PartitionRegion(region.core, PartitionBox(
        region.input.top // ah * ah, region.input.left // aw * aw,
        min(plan.full_height, (region.input.bottom + ah - 1) // ah * ah),
        min(plan.full_width, (region.input.right + aw - 1) // aw * aw)))
        for region in plan.regions)
    validate_partition_regions(plan.full_height, plan.full_width, regions)
    return replace(plan, regions=regions)


def activation_workload(trainer, clean):
    import hashlib
    import json
    from core.training.activation_workload import ActivationWorkload
    model = getattr(trainer.transformer, 'module', trainer.transformer)
    count = region_count(trainer, clean)
    paired = bool(trainer.config.get('anima_cfg_penalty_enabled', TRAINING_DEFAULTS['anima_cfg_penalty_enabled']))
    experiment = getattr(trainer, '_anima_experiments', None)
    selected = ((experiment.peek_draw('pair', len(clean)) < experiment.config['anima_cfg_pair_probability']).tolist()
                if paired and experiment is not None else [paired] * len(clean))
    sample_rows = tuple(1 + int(value) for value in selected)
    pairs = sum(sample_rows) - len(clean)
    height, width = clean.shape[-2:]
    # Small full-frame buckets still allocate the complete trainable gradient set.
    cold_extra_bytes = (sum(p.numel() * p.element_size() for p in model.parameters()
                            if p.requires_grad and p.grad is None) if count == 1 else 0)
    signature = dict(architecture='anima', topology=getattr(model, '_residual_unet_spec', None),
        block_operators=getattr(model, '_block_operators', None),
        width=getattr(model, 'model_channels', None), dtype=str(clean.dtype),
        training_dtype=str(getattr(trainer, 'training_dtype', None)),
        attention=trainer.config.get('attention_type'),
        checkpoint=[getattr(block, 'gradient_checkpoint_mode', 'none') for block in model.blocks],
        checkpoint_count=trainer.config.get('dit_partition_gradient_checkpointing_blocks' if count > 1 or mixed_full_frame_selected(trainer, clean)
                                             else 'dit_gradient_checkpointing_blocks'),
        checkpoint_policy=trainer.config.get('dit_gradient_checkpointing_policy'),
        conditioning=getattr(trainer, '_anima_activation_conditioning_shape', None),
        regions=count)
    if trainer.config.get('anima_fuse_pointwise', TRAINING_DEFAULTS['anima_fuse_pointwise']):
        signature['pointwise_fusion'] = dict(version=2, mode=trainer.config.get(
            'anima_fusion_mode', TRAINING_DEFAULTS['anima_fusion_mode']))
    if paired:
        signature['cfg_pairs'] = pairs
    frozen = False
    if getattr(model, 'anima_global_kv', None) is not None:
        signature['global_kv'] = model.anima_global_kv.metadata()
        from .partition_global_kv import hold_active
        if count > 1 and hold_active(trainer):
            # A held backbone allocates no weight gradients; calibrate it as its own workload.
            frozen = signature['global_kv_hold'] = True
    elif getattr(model, '_anima_stagewise', None) is not None:
        retained_bytes = max(
            torch.empty((), dtype=trainer.training_dtype).element_size(),
            max((p.element_size() for p in model.parameters() if p.is_floating_point()), default=0))
        signature['stagewise'] = dict(model._anima_stagewise, admission_version=2,
            model_rows=int(clean.shape[0]) + pairs, retained_item_bytes=retained_bytes)
    if count > 1:
        plan = training_plan(trainer, clean)
        from core.training.partition import group_partition_inputs, can_share_partition_inputs
        groups = group_partition_inputs(plan.regions, share=can_share_partition_inputs(model, trainer.config))
        # Later forwards retain parameter gradients after the first input group.
        signature['input_groups'] = len(groups)
        signature['input_shapes'] = [[group.input.height, group.input.width] for group in groups]
        if len(groups) > 1:
            trainable = model.anima_global_kv.parameters() if frozen else model.parameters()
            cold_extra_bytes = sum(p.numel() * p.element_size() for p in trainable
                                   if p.requires_grad and p.grad is None)
        largest = max(plan.regions, key=lambda item: item.input.tokens).input
        signature['full_canvas'] = [height, width]
        gkv = getattr(model, 'anima_global_kv', None)
        if gkv is not None:
            height, width = 2*largest.height, 2*largest.width
            item_bytes = torch.empty((), dtype=trainer.training_dtype).element_size()
            rows = int(clean.shape[0]) + pairs
            g_tokens = min(int(clean.shape[-2] // 2) * int(clean.shape[-1] // 2), int(gkv.max_tokens))
            cold_extra_bytes += (rows * g_tokens * (len(gkv.anchor_blocks) + 3 * len(gkv.kv_blocks))
                                 * model.model_channels * item_bytes) // 2
        elif getattr(model,'_anima_stagewise',None) is not None:
            # Cold admission must reserve retained full-grid cuts, not just the largest tile.
            tokens=height*width//4
            cold_extra_bytes += 3 * (int(clean.shape[0]) + pairs) * tokens * model.model_channels * retained_bytes
        else:
            height, width = 2*largest.height, 2*largest.width
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    return ActivationWorkload(int(height), int(width), 1, int(clean.shape[0]) + pairs,
        'anima/'+('regions/' if count > 1 else 'full/')+digest, sequential=count > 1,
        cold_extra_bytes=cold_extra_bytes, use_cross_bucket_fit=False, reserve_allocator_slack=True,
        sample_rows=sample_rows)


def _backward_regions(trainer, *, clean, prompt_embeds, anima_aux, sigma, noise,
                     plan, backward_scale, debug_save_path=None, debug_captions=None,
                     debug_reference_image_paths=None, cfg_drop_mask=None):
    """Accumulate exact core-weighted velocity loss without retaining tile graphs."""
    if not math.isfinite(backward_scale) or backward_scale < 0:
        raise ValueError("Anima partition backward scale must be finite and nonnegative")
    validate_training_options(trainer.config)
    experiment = getattr(trainer, '_anima_experiments', None)
    if experiment is not None:
        experiment.ensure_started(trainer)
    paired = experiment is not None and experiment.config['anima_cfg_penalty_enabled']
    if paired and (getattr(trainer, 'use_fused_backward', False)
                   or getattr(trainer, 'fused_optimizer_groups', None) is not None):
        raise ValueError('Anima CFG partition pairs require delayed ordinary optimizer updates')
    clean = clean.to(device=trainer.device, dtype=trainer.training_dtype, non_blocking=True)
    noise, sigma = noise.to(clean), sigma.to(clean)
    if noise.shape != clean.shape or sigma.shape != (clean.shape[0],):
        raise ValueError("Anima partition noise/sigma geometry disagrees with targets")
    if (plan.full_height * 2, plan.full_width * 2) != clean.shape[-2:]:
        raise ValueError("Anima partition plan disagrees with target canvas")
    validate_partition_regions(plan.full_height, plan.full_width, plan.regions)
    weight = float(trainer.reconstruction_loss_weight)
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Anima reconstruction loss weight must be within [0, 1]")
    prompt_embeds = prompt_embeds.to(clean, non_blocking=True)
    aux = {name: anima_aux[name].to(device=clean.device, non_blocking=True)
           for name in ("source_mask", "t5_input_ids", "t5_attn_mask")}
    sigma_view = sigma[:, None, None, None]
    target = noise - clean
    if experiment is not None:
        from core.training.anima_experiments import jitter_inputs
        mode, strength = experiment.config['anima_input_jitter_mode'], experiment.config['anima_input_jitter_strength']
        draws = experiment.draw('jitter', len(clean)) if mode != 'off' and strength > 0 else None
        noisy, sigma, sigma_view = jitter_inputs(clean, noise, sigma, mode=mode, strength=strength, draws=draws)
    else:
        noisy = (1 - sigma_view) * clean + sigma_view * noise
    model = getattr(trainer.transformer, "module", trainer.transformer)
    global_kv_enabled = getattr(model, 'anima_global_kv', None) is not None
    stagewise_enabled = not global_kv_enabled and getattr(model, '_anima_stagewise', None) is not None
    from .vae_alignment import noise_kwargs
    from core.models.components.target_channel_io import predicts_clean,velocity_from_clean
    clean_head = predicts_clean(model)
    prediction_kwargs = {'return_clean_prediction':True} if clean_head else {}
    if clean_head:
        target = clean
    from core.training.anima_experiments import terminal_mean
    shared_terminal = terminal_mean(trainer)
    terminal_residual = None
    if shared_terminal is not None:
        raw_target = target
        target = shared_terminal.shift(target, sigma)
        terminal_residual = torch.zeros_like(clean, dtype=torch.float32)
    from core.training.anima_experiments import null_prior, null_branch_loss
    held_null = null_prior(trainer)
    hold = null_canvas = null_rows = None
    if held_null is not None:
        hold = held_null.terms(sigma, sigma_view, target.shape)
        null_canvas = torch.zeros_like(clean, dtype=torch.float32)
        null_rows = torch.zeros(len(clean), dtype=torch.bool, device=clean.device)
        if cfg_drop_mask is not None:
            null_rows |= cfg_drop_mask.to(device=clean.device, dtype=torch.bool)
    region_hold = lambda box: None if hold is None else (hold[0], None if hold[1] is None else crop(hold[1], box))
    pairing = cap = survey_pairing = None
    stagewise = None
    gkv_state = gkv_survey_state = None
    full_inputs = survey_inputs = None
    survey_noisy = survey_noise = survey_sigma = None
    penalty_weight = 0.
    from core.training.partition import group_partition_inputs, can_share_partition_inputs
    shared_input = len(group_partition_inputs(plan.regions, share=can_share_partition_inputs(model, trainer.config))) == 1
    if paired:
        from core.training.anima_experiments import prepare_pairs, paired_forward, paired_flow_losses, paired_loss, PartitionPenalty
        pairing = prepare_pairs(trainer, prompt_embeds, aux, cfg_drop_mask, sigma)
        cap = None if shared_input else PartitionPenalty(trainer, pairing, len(clean))
        penalty_weight = experiment.config['anima_cfg_penalty_weight']
        if not stagewise_enabled:
            full_inputs = (pairing.expand(noisy.unsqueeze(2)), pairing.expand(noise.unsqueeze(2)))
        if penalty_weight > 0 and len(pairing.indices) and not shared_input and not stagewise_enabled:
            with torch.no_grad():
                survey_pairing = pairing.selected_rows(len(clean))
                survey_noisy, survey_noise, survey_sigma = noisy[pairing.indices], noise[pairing.indices], sigma[pairing.indices]
                survey_inputs = (survey_pairing.expand(survey_noisy.unsqueeze(2)),
                                 survey_pairing.expand(survey_noise.unsqueeze(2)))

    def forward_pairs(group, *, survey=False):
        if stagewise is not None:
            return stagewise.prediction(group, survey=survey)
        canvas, exposure, labels, conditions, expanded = ((survey_noisy, survey_noise, survey_sigma, survey_pairing, survey_inputs)
            if survey else (noisy, noise, sigma, pairing, full_inputs))
        local = crop(canvas, group.input)
        return paired_forward(trainer, local.unsqueeze(2), labels, prompt_embeds, aux,
            crop(exposure, group.input), local.new_zeros(local.shape[0], 1, *local.shape[-2:]),
            cfg_drop_mask, pairing=conditions, partition_box=group.input,
            full_noisy=canvas.unsqueeze(2), full_noise=exposure.unsqueeze(2), full_inputs=expanded,
            global_kv_state=gkv_survey_state if survey else gkv_state)
    from .checkpointing import partition_scope
    crop = lambda value, box: value[..., 2*box.top:2*box.bottom, 2*box.left:2*box.right]
    shared_graph = any(value.grad_fn is not None for value in (clean, prompt_embeds, noise, noisy))
    totals = clean.new_zeros(3, dtype=torch.float32)
    pred_items = clean.new_zeros(clean.shape[0], dtype=torch.float32)
    loss_items = torch.zeros_like(pred_items)
    capture = bool(getattr(trainer, "convergence_diagnostics_enable", False))
    stitched = (torch.empty_like(clean[:1], device="cpu", dtype=torch.float32)
                if debug_save_path is not None or capture else None)
    debug_recon = clean.new_zeros((), dtype=torch.float32)
    from .partition_timing import AnimaPartitionTiming
    timing = AnimaPartitionTiming(trainer, clean)
    from core.training.ops.crop_decode_loss import crop_decode_loss_active, compute_crop_decode_loss
    selected_region = None
    regions = list(plan.regions)
    if crop_decode_loss_active(trainer):
        probabilities = torch.tensor([r.core.tokens for r in regions], dtype=torch.float64)
        selected_region = regions.pop(int(torch.multinomial(probabilities, 1)))
        regions.append(selected_region)
    from core.training.partition import group_partition_inputs, can_share_partition_inputs
    groups = list(group_partition_inputs(regions, share=can_share_partition_inputs(model, trainer.config)))
    if global_kv_enabled:
        # Every tile touches all weights; run the largest one before their gradients exist.
        groups.sort(key=lambda group: -group.input.tokens)
    if selected_region is not None:
        selected_group = next(group for group in groups if any(r is selected_region for _, r in group.members))
        groups.remove(selected_group)
        groups.append(selected_group)
    from .partition_global_kv import backbone_hold, hold_active
    backbone_frozen = global_kv_enabled and hold_active(trainer)
    with partition_scope(model, trainer.config), backbone_hold(model, backbone_frozen):
        checkpoint_blocks = sum(block.gradient_checkpoint_mode != "none" for block in model.blocks) if model.training else 0
        if stagewise_enabled:
            if clean.requires_grad or noise.requires_grad:
                raise ValueError('Stagewise image-loss handoff requires frozen latent targets')
            from .stagewise_training import StagewisePrediction
            context = (torch.autocast(device_type=clean.device.type,dtype=trainer.training_dtype)
                       if trainer.mixed_precision else nullcontext())
            with context,timing.measure('forward'):
                stagewise = StagewisePrediction(trainer,noisy,sigma,prompt_embeds,aux,pairing,groups)
        elif global_kv_enabled:
            from .partition_global_kv import capture_global_pass
            context = (torch.autocast(device_type=clean.device.type, dtype=trainer.training_dtype)
                       if trainer.mixed_precision else nullcontext())
            with context, timing.measure('global'):
                if pairing is not None:
                    g_x = full_inputs[0]
                    g_t = pairing.expand(sigma)
                    g_ctx, g_aux = pairing.context, pairing.auxiliary
                else:
                    g_x, g_t, g_ctx, g_aux = noisy.unsqueeze(2), sigma, prompt_embeds, aux
                gkv_state = capture_global_pass(
                    model, g_x, g_t, g_ctx,
                    padding_mask=g_x.new_zeros(len(g_x), 1, *g_x.shape[-2:]),
                    target_input_ids=g_aux["t5_input_ids"],
                    target_attention_mask=g_aux["t5_attn_mask"],
                    source_attention_mask=g_aux["source_mask"],
                )
                if pairing is not None and len(pairing.indices):
                    survey_rows = torch.cat((
                        pairing.indices.to(g_x.device),
                        torch.arange(len(clean), len(clean) + len(pairing.indices), device=g_x.device),
                    ))
                    gkv_survey_state = gkv_state.select_rows(survey_rows)
        if cap is not None and penalty_weight > 0 and not shared_input:
            for group in groups:
                if len(pairing.indices):
                    with torch.no_grad(), timing.measure('survey'):
                        _, (_, conditional, unconditional) = forward_pairs(group, survey=True)
                    for _, region in group.members:
                        cap.observe(crop(conditional, region.core_in_input), crop(unconditional, region.core_in_input),
                                    region.core.tokens / plan.full_tokens)
                    del conditional, unconditional
                else:
                    cap.coverage += sum(region.core.tokens for _, region in group.members) / plan.full_tokens
            cap.finalize()
            del survey_inputs, survey_noisy, survey_noise, survey_sigma, survey_pairing
        # Guidance-target teacher over every region first, so the extrapolation
        # cap measures the whole image and the per-region mixtures add up to the
        # full-image objective.
        from core.training import guidance_loss as _guidance
        guidance_plan = _guidance.plan(trainer, sigma, cfg_drop_mask)
        uncond = effective = None
        guidance_totals = clean.new_zeros(2, dtype=torch.float32)
        if guidance_plan is not None:
            if stagewise is not None:
                raise ValueError('Stagewise guidance-target teachers require a separate full-middle execution')
            _guidance.log_selection(trainer, guidance_plan, sigma)
            if bool(guidance_plan.selected.any()):
                rows = guidance_plan.selected.nonzero(as_tuple=True)[0]
                null_context, null_aux = _guidance.null_rows(
                    trainer, int(rows.numel()), clean.device, trainer.training_dtype)
                row_noisy, row_noise = noisy[rows], noise[rows]
                uncond = torch.zeros_like(target)
                for group in groups:
                    local = crop(row_noisy, group.input)
                    context = (torch.autocast(device_type=clean.device.type, dtype=trainer.training_dtype)
                               if trainer.mixed_precision else nullcontext())
                    with torch.no_grad(), timing.measure("forward"), context:
                        prediction = trainer.transformer(
                            x=local.unsqueeze(2), timesteps=sigma[rows], context=null_context,
                            padding_mask=local.new_zeros(local.shape[0], 1, *local.shape[-2:]),
                            target_input_ids=null_aux["t5_input_ids"],
                            target_attention_mask=null_aux["t5_attn_mask"],
                            source_attention_mask=null_aux["source_mask"], partition_box=group.input,
                            partition_full_latents=row_noisy.unsqueeze(2),
                            partition_full_noise=row_noise.unsqueeze(2),
                            **prediction_kwargs,
                            **noise_kwargs(model, crop(row_noise, group.input)))
                    for _, region in group.members:
                        box = region.core
                        uncond[rows, :, 2*box.top:2*box.bottom, 2*box.left:2*box.right] = \
                            crop(prediction.squeeze(2), region.core_in_input).to(uncond.dtype)
                    del prediction
                effective = _guidance.effective_scale(trainer, guidance_plan, target, uncond, sigma)
        for index, group in enumerate(groups):
            local = crop(noisy, group.input)
            context = (torch.autocast(device_type=clean.device.type, dtype=trainer.training_dtype)
                       if trainer.mixed_precision else nullcontext())
            with timing.measure("forward"), context:
                if pairing is not None:
                    prediction, pair = forward_pairs(group)
                    prediction = prediction.unsqueeze(2)
                elif stagewise is not None:
                    prediction = stagewise.prediction(group).unsqueeze(2)
                else:
                    prediction = trainer.transformer(
                        x=local.unsqueeze(2), timesteps=sigma, context=prompt_embeds,
                        padding_mask=local.new_zeros(local.shape[0], 1, *local.shape[-2:]),
                        target_input_ids=aux["t5_input_ids"], target_attention_mask=aux["t5_attn_mask"],
                        source_attention_mask=aux["source_mask"], partition_box=group.input,
                        partition_full_latents=noisy.unsqueeze(2), partition_full_noise=noise.unsqueeze(2),
                        global_kv_state=gkv_state,
                        **prediction_kwargs,
                        **noise_kwargs(model, crop(noise, group.input)))
            if prediction.ndim != 5 or prediction.shape[2] != 1:
                raise ValueError("Anima partition prediction must be a singleton image frame")
            local_prediction = prediction.squeeze(2)
            group_loss = None
            for _, region in group.members:
                prediction = crop(local_prediction, region.core_in_input)
                if pairing is not None and shared_input:
                    prediction = prediction.detach()
                expected = crop(target, region.core)
                if prediction.shape != expected.shape:
                    raise ValueError("Anima partition prediction disagrees with its supervised core")
                if stitched is not None:
                    box = region.core
                    stitched[..., 2*box.top:2*box.bottom, 2*box.left:2*box.right] = prediction[:1].detach().float().cpu()
                if null_canvas is not None:
                    box = region.core
                    if cfg_drop_mask is not None:
                        rows = cfg_drop_mask.to(device=clean.device, dtype=torch.bool)
                        null_canvas[rows, :, 2*box.top:2*box.bottom, 2*box.left:2*box.right] = \
                            prediction[rows].detach().float()
                    if pairing is not None and len(pairing.indices):
                        null_canvas[pairing.indices, :, 2*box.top:2*box.bottom, 2*box.left:2*box.right] = \
                            crop(pair[2], region.core_in_input).detach().float()
                        null_rows[pairing.indices] = True
                if terminal_residual is not None:
                    box = region.core
                    terminal_residual[..., 2*box.top:2*box.bottom, 2*box.left:2*box.right] = \
                        crop(raw_target, box).float() - prediction.detach().float()
                if pairing is not None:
                    selected, conditional, unconditional = pair
                    if shared_input:
                        conditional, unconditional = conditional.detach(), unconditional.detach()
                    core_pair = (selected, crop(conditional, region.core_in_input), crop(unconditional, region.core_in_input))
                    per_item = paired_flow_losses(prediction, expected, core_pair, experiment.null_rate,
                                                  dropped=pairing.dropped, hold=region_hold(region.core))
                elif uncond is None:
                    per_item = (prediction.float() - expected.float()).square().mean((1, 2, 3))
                    if hold is not None and cfg_drop_mask is not None:
                        per_item = torch.where(cfg_drop_mask.to(device=per_item.device, dtype=torch.bool),
                            null_branch_loss(prediction, expected, *region_hold(region.core)), per_item)
                else:
                    per_item, normal, guided = _guidance.objective(
                        prediction, expected, crop(uncond, region.core), sigma, guidance_plan.condition,
                        mix=guidance_plan.mix, guide_scale_override=effective, reduction="none")
                    guidance_totals += region.core.tokens / plan.full_tokens * torch.stack((normal, guided))
                with torch.set_grad_enabled(weight > 0):
                    recovered = prediction.float() if clean_head else crop(noisy, region.core).float() - sigma_view.float() * prediction.float()
                    recon_items = (recovered - crop(clean, region.core).float()).square().mean((1, 2, 3))
                    debug_recon += region.core.tokens / plan.full_tokens * recon_items.mean().detach()
                    del recovered
                combined = (1 - weight) * per_item + weight * recon_items
                fraction = region.core.tokens / plan.full_tokens
                region_loss = combined.mean() * fraction
                if cap is not None:
                    if penalty_weight == 0:
                        cap.observe(core_pair[1], core_pair[2], fraction)
                    elif cap.active:
                        region_loss = region_loss + penalty_weight * cap.region_loss(core_pair[1], core_pair[2], fraction)
                aux_loss = None
                if region is selected_region:
                    box = region.core_in_input
                    aux_loss, _ = compute_crop_decode_loss(
                        trainer, velocity_from_clean(local_prediction,local,sigma,diagnostic=True) if clean_head else local_prediction,
                        local, sigma, crop(clean, region.input),
                        noise_process="flow", prediction_target="velocity",
                        noise_scheduler=getattr(trainer, "noise_scheduler", None), velocity_sign="eps_minus_x0",
                        predicted_latent=local_prediction.float() if clean_head else local.float() - sigma_view.float() * local_prediction.float(),
                        main_loss=combined.mean(),
                        crop_bounds=(2*box.top, 2*box.bottom, 2*box.left, 2*box.right))
                    if aux_loss is not None:
                        # Area-proportional selection already weights this auxiliary estimator.
                        region_loss = region_loss + aux_loss
                group_loss = region_loss if group_loss is None else group_loss + region_loss
                totals += torch.stack((region_loss.detach(), fraction * per_item.mean().detach(),
                                      fraction * recon_items.mean().detach()))
                pred_items += fraction * per_item.detach()
                loss_items += fraction * combined.detach()
                del prediction, expected, per_item, combined, recon_items, region_loss, aux_loss
            if pairing is not None and shared_input:
                # A shared input spans the entire canvas; differentiate its loss once.
                group_loss = paired_loss(trainer, local_prediction, target, pair, sigma, dropped=pairing.dropped,
                                         hold=hold)
                totals[0] = group_loss.detach()
            scaled = group_loss * backward_scale
            retain = shared_graph and index + 1 < len(groups)
            with timing.measure("backward"):
                if stagewise is not None:
                    stagewise.backward_tile(index,trainer.grad_scaler.scale(scaled)
                        if getattr(trainer,'use_grad_scaler',False) else scaled)
                elif getattr(trainer, "use_grad_scaler", False):
                    trainer.grad_scaler.scale(scaled).backward(retain_graph=retain)
                else:
                    scaled.backward(retain_graph=retain)
            del local_prediction, group_loss, scaled
            if pairing is not None:
                del pair, core_pair, conditional, unconditional
        if stagewise is not None:
            with timing.measure('backward'):
                stagewise.finish_backward()
        if cap is not None and penalty_weight == 0:
            cap.finalize()
    if terminal_residual is not None:
        shared_terminal.observe(terminal_residual, sigma, trainer)
    if null_canvas is not None:
        rows = null_rows.nonzero(as_tuple=True)[0]
        held_null.observe((noisy.float() - sigma_view.float() * null_canvas)[rows], sigma[rows], trainer)
    timing.finish(plan, checkpoint_blocks, groups=groups)
    emit = getattr(trainer, "log_extra_metric", None)
    if global_kv_enabled and emit is not None:
        from .partition_global_kv import gate_openness
        anchor_gate, kv_gate = gate_openness(model)
        emit("anima_global_kv_hold", float(backbone_frozen))
        emit("anima_global_kv_anchor_gate", anchor_gate)
        emit("anima_global_kv_kv_gate", kv_gate)
    if uncond is not None:
        normal, guided = guidance_totals.tolist()
        trainer.log_extra_metric(_guidance.PREFIX + "normal", normal)
        trainer.log_extra_metric(_guidance.PREFIX + "guided", guided)
    trainer._last_loss_per_sample = pred_items
    if getattr(trainer, "_collect_concept_sample_loss", False):
        trainer._pending_concept_sample_loss = loss_items
    if stitched is not None:
        first_noisy = noisy[:1].detach().float().cpu()
        recovered = stitched if clean_head else first_noisy - float(sigma_view[0].flatten()[0]) * stitched
        if clean_head:
            stitched = velocity_from_clean(recovered,first_noisy,sigma[:1].float().cpu(),diagnostic=True)
        if capture:
            from core.training.ops.crop_decode_loss import _capture_predicted_latent
            _capture_predicted_latent(trainer, recovered.to(clean), model_pred=stitched,
                noisy_latents=first_noisy, timesteps=sigma[:1], noise_process="flow",
                prediction_target="velocity", noise_scheduler=trainer.noise_scheduler,
                velocity_sign="eps_minus_x0")
        if debug_save_path is not None:
            from pathlib import Path
            path = Path(debug_save_path)
            path.mkdir(parents=True, exist_ok=True)
            first_clean = clean[:1].detach().float().cpu()
            data = dict(latents=first_clean, noisy_latents=first_noisy,
                predicted_velocity=stitched, actual_velocity=(noise-clean)[:1].detach().float().cpu(),
                predicted_latent=recovered, timestep=float(sigma[0]), loss=float(pred_items[0]),
                loss_batch_mean=float(totals[0]), recon_loss=float((recovered-first_clean).square().mean()),
                recon_loss_batch_mean=float(debug_recon), batch_size=int(clean.shape[0]),
                scheduler_type="FlowMatching", model_type="anima", partition_count=len(plan.regions),
                physical_input_sigma=float(sigma_view[0].flatten()[0]),
                prediction_target='sample' if clean_head else 'velocity',
                partition_grid_size=[clean.shape[-1], clean.shape[-2]],
                partition_regions=[dict(top=2*r.core.top, left=2*r.core.left,
                    bottom=2*r.core.bottom, right=2*r.core.right) for r in plan.regions])
            if plan.reason.startswith("tile_budget:"):
                data.update(partition_tile_budget=int(plan.reason.split(":", 1)[1]),
                            partition_max_input_tokens=plan.largest_input_tokens)
            if debug_captions:
                data.update(caption=debug_captions[0], all_captions=list(debug_captions))
            if debug_reference_image_paths:
                reference = next((p for p in debug_reference_image_paths if p), None)
                if reference:
                    data["reference_image_path"] = reference
            torch.save(data, path / f"latents_t{float(sigma[0]):.4f}.pt")
            from .training_debug import queue_debug_previews
            queue_debug_previews(trainer, path, data)
    return tuple(float(value) for value in totals)


def backward_regions(trainer, **kwargs):
    from core.training.ops.crop_decode_loss import crop_decode_loss_active, preserve_crop_vae_residency
    if crop_decode_loss_active(trainer):
        with preserve_crop_vae_residency(trainer):
            return _backward_regions(trainer, **kwargs)
    return _backward_regions(trainer, **kwargs)
