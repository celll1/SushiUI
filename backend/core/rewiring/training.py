"""Training configuration gates shared by requests, YAML and runtime resolution."""
from .capability import RUNTIME_ARCHITECTURES
from .spec import validate_spec


def supports_configured_training(architecture,method):
    return method in ('lora','full_finetune') or architecture=='moss_image' and method=='relora'


def validate_training_rewiring(config, architecture, *, checkpoint_inheritance=False):
    from .transition import validate
    validate(config, architecture)
    from api.param_defaults import TRAINING_DEFAULTS
    mode = config.get("dit_rewiring_mode", TRAINING_DEFAULTS["dit_rewiring_mode"])
    if mode not in ("inherit", "configure"):
        raise ValueError("dit_rewiring_mode must be inherit or configure")
    spec = config.get("dit_rewiring_spec", TRAINING_DEFAULTS["dit_rewiring_spec"])
    if spec is not None:
        spec = validate_spec(spec)
    if mode == "configure" or spec is not None:
        if architecture not in RUNTIME_ARCHITECTURES and not (mode == "inherit" and checkpoint_inheritance):
            raise ValueError(f"Residual rewiring is not yet supported for {architecture}")
        if spec is not None and spec["architecture"] != architecture:
            raise ValueError("Training topology architecture mismatch")
        if spec is not None or not config.get("dit_structure_transition", TRAINING_DEFAULTS["dit_structure_transition"]):
            validate_training_features(config, architecture)
    return mode, spec


def validate_training_features(config, architecture=None):
    from api.param_defaults import TRAINING_DEFAULTS, DIT_REWIRING_PRESETS
    method=config.get('_rewiring_training_method',config.get('training_method'))
    frozen_moss=False
    if architecture=='moss_image':
        from core.models.moss_image.partition_offload import depth_streaming
        frozen_moss=depth_streaming(config,method)
    requested = config.get("dit_rewiring_spec")
    requested = None if requested is None else validate_spec(requested)
    if requested is not None and requested.get('multiscale_regions') and method not in (None,'full','full_finetune'):
        if architecture!='moss_image' or config.get('dit_rewiring_mode')!='inherit':
            raise ValueError('Multiscale fine states require full-parameter training or equipped MOSS inheritance')
    if requested is not None and requested.get('phase_regions') and method not in (None,'full','full_finetune'):
        if architecture!='moss_image' or config.get('dit_rewiring_mode')!='inherit':
            raise ValueError('Phase-lift detail inputs require full-parameter training or equipped MOSS inheritance')
    from api.param_defaults import DIT_REWIRING_REGION_DEFAULTS
    adaptive = (requested.get('detail_skip') if requested is not None else
                DIT_REWIRING_REGION_DEFAULTS['detail_skip'] if config.get('dit_rewiring_mode') == 'configure' else None)
    if adaptive == 'adaptive_parent_v1' and architecture != 'moss_image' and method not in (None,'full','full_finetune'):
        raise ValueError('Adaptive detail skips require full-parameter training')
    if requested is not None and requested.get('parent_grid'):
        if method not in (None, 'full', 'full_finetune') and not (
                architecture=='moss_image' and method in {'lora','relora','controlnet'}
                and config.get('dit_rewiring_mode')=='inherit'):
            raise ValueError('Native parent-token IO requires full-parameter training or equipped MOSS LoRA/ReLoRA/Control inheritance')
    moss_relora = (architecture == 'moss_image' and method == 'relora'
        and config.get('dit_rewiring_mode') in ('inherit','configure')
        and (config.get('train_unet', TRAINING_DEFAULTS['train_unet'])
            or config.get('train_text_encoder', TRAINING_DEFAULTS['train_text_encoder'])
            or config.get('train_adapter') is True
            or config.get('train_image_encoder', TRAINING_DEFAULTS['train_image_encoder'])
            or config.get('train_vision_encoder', TRAINING_DEFAULTS['train_vision_encoder'])))
    hybrid = requested is not None and requested["method"] == "hybrid_unet_ssdit"
    protected = requested.get('preserve_output') if requested is not None else (
        config.get('dit_rewiring_mode') == 'configure' and DIT_REWIRING_PRESETS.get(architecture, {}).get('preserve_output'))
    if protected:
        if method not in (None, 'full', 'full_finetune') and not (architecture=='moss_image' and
                (method=='lora' or moss_relora or (method=='controlnet' and config.get('dit_rewiring_mode')=='inherit'))):
            raise ValueError('Output-preserving U-Net requires full_finetune (full-parameter training)')
        if not frozen_moss and int(config.get('blocks_to_swap', TRAINING_DEFAULTS['blocks_to_swap'])) > 0:
            raise ValueError('Output-preserving teacher replay requires blocks_to_swap=0')
    if requested is not None and requested.get('token_lift'):
        if method not in (None, 'full', 'full_finetune'):
            raise ValueError('Anima token-lift U-Net currently requires full-parameter training')
    if hybrid:
        from .hybrid_spec import skip_storage
        if requested.get('preserve_output') and any(skip_storage(item) == 'recompute' for item in requested['skips']):
            raise ValueError('Output-preserving U-Net does not support compressed-skip encoder replay')
        if (any(skip_storage(item) == "recompute" for item in requested["skips"])
                and not frozen_moss and int(config.get("blocks_to_swap", TRAINING_DEFAULTS["blocks_to_swap"])) > 0):
            raise ValueError("Hybrid encoder replay is incompatible with Block Swap; use blocks_to_swap=0")
        inherited_control=architecture=="moss_image" and method=="controlnet" and config.get("dit_rewiring_mode")=="inherit"
        if method not in (None, "full", "full_finetune", "lora") and not (inherited_control or moss_relora or architecture=="iris_3b" and method in ("controlnet","relora")):
            raise ValueError("Hybrid U-Net supports full-parameter or LoRA training")
        if int(config.get("blocks_to_swap", TRAINING_DEFAULTS["blocks_to_swap"])) > 0:
            if architecture == "iris_3b":
                from core.models.iris_3b.partition_training import config_value
                config_value(config, "training_enabled")
                if config.get("training_method") not in (None, "full", "full_finetune", "lora", "controlnet"):
                    raise ValueError("Iris hybrid Block Swap supports Full, LoRA and Control training")
                if int(config.get("num_optimizer_groups", TRAINING_DEFAULTS["num_optimizer_groups"])):
                    raise ValueError("Iris hybrid Block Swap requires zero optimizer groups")
            elif architecture not in {"anima", "moss_image"}:
                raise ValueError("Hybrid U-Net training Block Swap supports Anima full-frame or Iris full-frame/region training; use blocks_to_swap=0 and activation offload for other architectures")
    if architecture=='moss_image':
        from core.models.moss_image.training_depth import validate as validate_depth
        depth_active=validate_depth(config)
        if depth_active and (
                method=='controlnet'
                or config.get('blocks_to_swap',TRAINING_DEFAULTS['blocks_to_swap']) and not depth_streaming(config)):
            raise ValueError('MOSS U-Net training depth requires resident or conventional streaming without Control')
    elif float(config.get("block_skip_rate", TRAINING_DEFAULTS["block_skip_rate"])) > 0:
        raise ValueError("Residual rewiring is incompatible with block_skip_rate")
    if architecture=='moss_image' and any(config.get(key) for key in ('dit_partition_training_enabled','qwen_partition_training_enabled','dit_partition_global_adapter_enabled','qwen_partition_global_adapter_enabled')):
        from core.models.moss_image.partition import validate_topology
        validate_topology(requested)
    for key in ("dit_partition_training_enabled", "qwen_partition_training_enabled",
                "dit_partition_global_adapter_enabled", "qwen_partition_global_adapter_enabled",
                "tread_enable", "repa_enable", "blockskip_enable"):
        if architecture in {"ming_image_01", "anima", "qwen_image_21", "moss_image"} and key in {"dit_partition_training_enabled", "qwen_partition_training_enabled",
                "dit_partition_global_adapter_enabled", "qwen_partition_global_adapter_enabled"}:
            continue
        if architecture == "iris_3b" and key in {"dit_partition_training_enabled", "qwen_partition_training_enabled",
                "dit_partition_global_adapter_enabled", "qwen_partition_global_adapter_enabled"}:
            continue
        if architecture == 'moss_image' and key in {'repa_enable','tread_enable','blockskip_enable'}:
            continue
        if architecture == "iris_3b" and key == "repa_enable":
            continue
        if config.get(key):
            raise ValueError(f"Residual rewiring is incompatible with {key}")


NO_RESUME_SPEC = object()


def validate_loaded_hybrid_training(trainer, model):
    spec = getattr(model, "_residual_unet_spec", None)
    if spec is not None:
        from core.training.ops.training_method import resolve_training_method
        validate_training_features(dict(trainer.config, dit_rewiring_spec=spec,
            training_method=resolve_training_method(trainer)), spec["architecture"])


def prepare_topology_io_rebase(config, architecture, source_config, *, declaration=None):
    """Validate source identity before IO migration; preserve its execution layout."""
    from .spec import rebase_spec, validate_model_identity, digest
    if declaration is not None:
        declaration["rewiring_source_config_sha256"] = digest(source_config)
    _, requested = validate_training_rewiring(config, architecture)
    if requested is None:
        return None
    requested = validate_model_identity(requested, architecture, requested["streams"], source_config)

    def finish(target_config):
        config["dit_rewiring_spec"] = rebase_spec(requested, target_config)

    return finish


def resolve_training_topology(model, config, architecture, validate_topology_identity,
                              restore_topology, default_topology=None, *, resuming=False,
                              pending_adapter_resume=False, resume_spec=NO_RESUME_SPEC,
                              install=True):
    existing = getattr(model, "_residual_unet_spec", None)
    mode, requested = validate_training_rewiring(config, architecture,
        checkpoint_inheritance=existing is not None or
        (resume_spec is not NO_RESUME_SPEC and resume_spec is not None))
    if requested is not None and existing is not None:
        pair = getattr(model,"vae_latent_bridge",None)
        source_identity = (pair.declaration.get("rewiring_source_config_sha256") if pair is not None
                           else getattr(model,"_rewiring_source_config_sha256",None))
        if source_identity is not None and requested["base_config_sha256"] == source_identity:
            rebound = dict(requested,base_config_sha256=existing["base_config_sha256"])
            if rebound == existing:
                requested = existing
    from .transition import requested as transitioning, convert
    if transitioning(config):
        if pending_adapter_resume:
            raise ValueError('DiT structure transition cannot resume adapter checkpoints')
        if resume_spec is not NO_RESUME_SPEC and resume_spec != existing:
            raise ValueError('Load the full source checkpoint before a DiT structure transition')
        if mode=='inherit' and requested is not None and requested!=existing:
            raise ValueError('Explicit inherited topology does not match checkpoint')
        owner = getattr(model,'_transition_model',model)
        native = dict(model.config) if owner is not model else None
        return convert(owner, config, architecture, existing if mode == 'inherit' else requested, install=install,native=native)
    if mode == "configure" and requested is None:
        requested = None if default_topology is None else default_topology(dict(model.config))
        if requested is None:
            raise ValueError(f"No rewiring preset for this {architecture} block count; supply an explicit spec")
    if requested is not None:
        requested = validate_topology_identity(requested, dict(model.config))
    if resume_spec is not NO_RESUME_SPEC:
        if resume_spec is not None:
            resume_spec = validate_topology_identity(resume_spec, dict(model.config))
        if existing is not None and existing != resume_spec:
            raise ValueError("Resume checkpoint and base topology disagree")
        inherited = resume_spec
    else:
        inherited = requested if pending_adapter_resume and existing is None else existing
    from .multiscale_spec import override_coarse_scale, same_except_coarse_scale
    scalar_override = config.get('multiscale_coarse_scale') is not None
    omitted_scale = (requested is not None and requested.get('multiscale_regions')
                     and all('coarse_scale' not in item for item in requested['multiscale_regions']))
    if (scalar_override or mode == 'inherit' and omitted_scale) and same_except_coarse_scale(requested, inherited):
        requested = inherited
    if mode == "inherit":
        if requested is not None and requested != inherited:
            raise ValueError("Explicit inherited topology does not match checkpoint")
        resolved = inherited
    else:
        resolved = requested
        if (resuming or resume_spec is not NO_RESUME_SPEC) and resolved != inherited:
            raise ValueError("Resume requires the checkpoint topology without edits")
    resolved = override_coarse_scale(resolved, config)
    if resolved is not None:
        validate_training_features(dict(config, dit_rewiring_mode=mode, dit_rewiring_spec=resolved), architecture)
    if install:
        restore_topology(model, resolved)
        config["dit_rewiring_mode"] = mode
        config["dit_rewiring_spec"] = resolved
        if config.get('multiscale_coarse_scale') is not None:
            print(f"[Training] Multiscale coarse scale={float(config['multiscale_coarse_scale']):g}: "
                  f"{len(resolved['multiscale_regions'])} region(s); persisted in checkpoint topology")
    return resolved
