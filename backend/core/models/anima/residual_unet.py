"""Anima image-grid residual execution through native cross-attention blocks."""
from .config import ANIMA_DIT_CONFIG

from core.rewiring.runtime import run_rewired_stream
from core.rewiring.training import NO_RESUME_SPEC
from core.rewiring.spec import validate_model_identity


def native_config(config):
    fields = ANIMA_DIT_CONFIG
    if isinstance(config, dict):
        return {key: config.get(key, value) for key, value in fields.items()}
    return {key: getattr(config, key, value) for key, value in fields.items()}


def validate_topology_identity(spec, config):
    resolved = native_config(config)
    if resolved["patch_temporal"] != 1 or resolved["extra_per_block_abs_pos_emb"]:
        raise ValueError("Anima rewiring requires image patches without extra absolute positions")
    if resolved["pos_emb_cls"] != "rope3d":
        raise ValueError("Anima rewiring requires native 3D RoPE")
    spec = validate_model_identity(spec, "anima",
        [{"name": "main", "block_count": resolved["num_blocks"]}], resolved)
    if spec["method"] == "hybrid_unet_ssdit" and spec["stream_widths"] != {"main": resolved["model_channels"]}:
        raise ValueError("Hybrid Anima stream width differs from native blocks")
    return spec


def restore_topology(model, spec):
    from .token_lift import install
    if spec is not None:
        spec = validate_topology_identity(spec, model)
    install(model, spec)
    from core.rewiring.preservation import install as install_preservation
    install_preservation(model, spec)
    if spec is None:
        model.__dict__.pop("_residual_unet_spec", None)
        model.__dict__.pop("_hybrid_initialization", None)
        if hasattr(model, "rewiring_modules"):
            del model.rewiring_modules
    else:
        if spec["method"] == "hybrid_unet_ssdit":
            from core.rewiring.hybrid_modules import HybridModules
            existing = getattr(model, "rewiring_modules", None)
            if existing is None:
                reference = next(model.parameters())
                model.add_module("rewiring_modules", HybridModules(spec).to(device=reference.device, dtype=reference.dtype))
            elif existing.declaration["module_layout_sha256"] != spec["module_layout_sha256"]:
                raise ValueError("Changing hybrid modules requires an explicit fresh model")
            else:
                existing.declaration = spec
        elif hasattr(model, "rewiring_modules"):
            del model.rewiring_modules
            model.__dict__.pop("_hybrid_initialization", None)
        model._residual_unet_spec = spec


def model_topology_metadata(model):
    from core.rewiring.spec import checkpoint_metadata
    from core.rewiring.provenance import model_metadata
    spec = getattr(model, "_residual_unet_spec", None)
    metadata = {} if spec is None else checkpoint_metadata(validate_topology_identity(spec, model))
    from .stagewise_config import metadata as stagewise_metadata
    from .partition_global_kv import metadata as global_kv_metadata
    return dict(metadata, **model_metadata(model), **stagewise_metadata(model), **global_kv_metadata(model))


def run_rewired_anima(model, hidden, embedding, text, attention, use_fp32,
                       rotary, adaln, fps, spec, *, partition_box=None,
                       global_kv_state=None, global_kv_capture=None):
    spec = validate_topology_identity(spec, model)
    if hidden.ndim != 5 or hidden.shape[1] != 1:
        raise ValueError("Anima rewiring requires a single 2D image frame")
    for name in ("_fbcache", "_tread_config", "_blockskip_config",
                 "_block_skip_config", "_repa_tap_depth"):
        if getattr(model, name, None) is not None:
            raise ValueError(f"Anima rewiring is incompatible with {name}")
    batch, _, height, width, channels = hidden.shape
    if len(model.blocks) != spec["streams"][0]["block_count"]:
        raise ValueError("Anima rewiring block count mismatch")
    offloader = getattr(model, "_block_offloader", None)
    from core.rewiring.preservation import validate_execution
    validate_execution(model, offloader)

    def coarse_context(context, value, h, w, prefix, *, region=None):
        if region is not None and region['position_policy'] == 'parent_average':
            from .token_lift import pool_rotary
            parent, ph, pw = context
            return pool_rotary(parent, ph, pw, h, w), h, w
        grid = value.reshape(batch, 1, h, w, channels)
        if partition_box is not None:
            from .partition import region_rotary
            return region_rotary(model.pos_embedder, grid, partition_box,
                factor=(height // h, width // w), fps=fps), h, w
        return model.pos_embedder(grid, fps=fps), h, w

    def execute(index, value, context):
        current_rotary, h, w = context
        operator = getattr(model.blocks[index].self_attn, 'spatial_operator', None)
        if (partition_box is not None and operator is not None
                and (partition_box.top*h % height or partition_box.left*w % width)):
            raise ValueError('Anima operator grid must align with full-canvas coordinates')
        if offloader is not None:
            offloader.wait_for_block(index)
        gkv_coupling = getattr(model, "anima_global_kv", None)
        blk_global_kv = None
        blk_global_anchor = None
        if global_kv_state is not None and gkv_coupling is not None:
            key = str(index)
            if key in gkv_coupling.kvs and index in global_kv_state.kvs:
                blk_global_kv = (gkv_coupling.kvs[key], *global_kv_state.kvs[index])
            if key in gkv_coupling.anchors and index in global_kv_state.anchors and partition_box is not None:
                blk_global_anchor = (
                    gkv_coupling.anchors[key], global_kv_state.anchors[index],
                    partition_box, global_kv_state.full_h, global_kv_state.full_w,
                )
        output = model.blocks[index](value.reshape(batch, 1, h, w, channels),
            embedding, text, attention, use_fp32, rope_emb_L_1_1_D=current_rotary,
            adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=None,
            operator_origin=(0, 0) if partition_box is None else
                (partition_box.top*h//height, partition_box.left*w//width),
            global_kv=blk_global_kv, global_anchor=blk_global_anchor,
            global_kv_capture=global_kv_capture, block_index=index)
        if offloader is not None:
            offloader.submit_move_blocks_forward(index)
        return output.reshape(batch, h*w, channels)

    if spec["method"] == "hybrid_unet_ssdit":
        modules = getattr(model, "rewiring_modules", None)
        if modules is None or modules.declaration != spec:
            raise ValueError("Hybrid Anima modules are missing or disagree with the topology")
        output = modules.forward_stream(hidden.reshape(batch, height*width, channels),
            "main", height, width, 0, (rotary, height, width), execute, coarse_context,
            checkpoint_modules=any(getattr(block, "gradient_checkpoint_mode", "none") != "none" for block in model.blocks),
            checkpoint_offload=any(getattr(block, "gradient_checkpoint_mode", "none") in ("cpu_offload", "async_cpu_offload") for block in model.blocks),
            allow_encoder_replay=offloader is None,
            owner=model,
            detail_condition=embedding.reshape(batch,-1,channels).mean(1),
            preservation=getattr(model, 'rewiring_preservation', None))
    else:
        output = run_rewired_stream(hidden.reshape(batch, height*width, channels),
            spec, "main", height, width, 0, (rotary, height, width), execute, coarse_context,
            owner=model,
            detail_condition=embedding.reshape(batch,-1,channels).mean(1),
            checkpoint_detail=any(getattr(block,'gradient_checkpoint_mode','none')!='none' for block in model.blocks),
            preservation=getattr(model, 'rewiring_preservation', None))
    return output.reshape(batch, 1, height, width, channels)


def preflight_artifact(path, latent_channels=None, *, include_alignment=False):
    import json
    from pathlib import Path
    from safetensors import safe_open
    from core.rewiring.artifacts import read_artifact_topology
    source = Path(path)
    if not source.exists() and Path(str(source)+".index.json").is_file():
        source = Path(str(source)+".index.json")
    topology = read_artifact_topology(source)
    if str(source).endswith(".safetensors.index.json"):
        with source.open(encoding="utf-8") as handle:
            metadata = json.load(handle).get("metadata") or {}
    else:
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
    config = dict(ANIMA_DIT_CONFIG)
    declaration = metadata.get("transformer_config")
    if declaration:
        if not isinstance(declaration, str):
            raise ValueError("Anima native config metadata must be JSON text")
        declared = json.loads(declaration)
        if not isinstance(declared, dict):
            raise ValueError("Anima native config must be an object")
        config.update(declared)
    elif topology is not None:
        raise ValueError("Rewired Anima artifact requires native config metadata")
    from core.models.components.spatial_swap import read_declaration
    alignment=read_declaration(metadata)
    from core.models.components.native_codec_io import read as read_native
    native = read_native(metadata)
    if native is not None:
        if not declaration or (config['in_channels'], config['out_channels']) != (native['channels'], native['channels']):
            raise ValueError('Native codec IO requires matching explicit Anima channel config')
        if latent_channels is not None and int(latent_channels) != native['channels']:
            raise ValueError('Native codec IO disagrees with the declared VAE channels')
    if alignment is not None:
        if not declaration:
            raise ValueError("Aligned Anima requires native config metadata")
        from core.models.components.grid_transport import native_declaration
        if latent_channels and int(latent_channels)!=native_declaration(alignment)["new_channels"]:
            raise ValueError("Anima codec declaration disagrees with spatial alignment")
        from core.models.components.latent_adapter import backbone_width
        width=backbone_width(alignment)
        if config["in_channels"]!=width or config["out_channels"]!=width:
            raise ValueError("Aligned Anima native config disagrees with internal latent width")
    elif latent_channels:
        config["in_channels"] = config["out_channels"] = int(latent_channels)
    if topology is not None:
        topology = validate_topology_identity(topology, config)
        if topology.get('token_lift'):
            from .token_lift import supported_alignment
            if not supported_alignment(config, alignment):
                raise ValueError('Anima lifted artifact requires its matching full-passthrough alignment')
    result=(topology,native_config(config))
    return (*result,alignment) if include_alignment else result


def configure_training_topology(model, config, *, resuming=False, pending_adapter_resume=False,
                                resume_spec=NO_RESUME_SPEC, install=True):
    from core.rewiring.training import resolve_training_topology
    alignment = getattr(getattr(model, 'vae_latent_bridge', None), 'declaration', None)
    return resolve_training_topology(model, config, "anima", validate_topology_identity,
        restore_topology, lambda cfg: default_topology(cfg, alignment=alignment), resuming=resuming,
        pending_adapter_resume=pending_adapter_resume, resume_spec=resume_spec, install=install)


def default_topology(config, *, alignment=None):
    from copy import deepcopy
    from api.param_defaults import DIT_REWIRING_PRESETS
    from core.rewiring.spec import OPERATORS, build_preset_spec as build_spec
    preset = deepcopy(DIT_REWIRING_PRESETS["anima"])
    resolved = native_config(config)
    if resolved["num_blocks"] != preset["block_count"]:
        return None
    from .token_lift import supported_alignment
    lift = preset['token_lift'] if supported_alignment(resolved, alignment) else None
    return validate_topology_identity(build_spec("anima",
        [{"name": "main", "block_count": preset["block_count"]}],
        [dict(region, **dict(OPERATORS, **preset['operators'])) for region in preset["regions"]],
        resolved, token_lift=lift), config)
