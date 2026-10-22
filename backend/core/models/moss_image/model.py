"""Strict native MOSS-Image config, signatures and transformer loading."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from .vendor.pipeline_moss_image import MOSSImageTransformer, MOSSImageScheduler

CONFIG_FIELDS = frozenset({
    "dim", "ffn_dim", "freq_dim", "latent_channels", "num_heads", "num_layers",
    "rope_base", "text_dim",
})
CONFIG_ANNOTATIONS = frozenset({"_class_name", "_diffusers_version", "_name_or_path"})


def validate_config(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("MOSS-Image config must be an object")
    unknown = set(value) - CONFIG_FIELDS - CONFIG_ANNOTATIONS
    if unknown:
        raise ValueError(f"Unknown MOSS-Image config fields: {sorted(unknown)}")
    if value.get("_class_name", "MOSSImageTransformer") != "MOSSImageTransformer":
        raise ValueError("Expected MOSSImageTransformer config")
    if CONFIG_FIELDS - value.keys():
        raise ValueError(f"Incomplete MOSS-Image config: {sorted(CONFIG_FIELDS - value.keys())}")
    config = {key: value[key] for key in CONFIG_FIELDS}
    for key in CONFIG_FIELDS - {"rope_base"}:
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"MOSS-Image {key} must be a positive integer")
    base = config["rope_base"]
    if isinstance(base, bool) or not isinstance(base, (float, int)) or not 1 < base < float("inf"):
        raise ValueError("MOSS-Image rope_base must be finite and greater than one")
    if config["dim"] % config["num_heads"] or (config["dim"] // config["num_heads"]) % 8:
        raise ValueError("MOSS-Image head dimension must be divisible by eight")
    if config["freq_dim"] % 2:
        raise ValueError("MOSS-Image freq_dim must be even")
    return config


def is_moss_signature(keys) -> bool:
    required = {
        "video_embedder.weight", "text_embedder.proj.weight", "rope.bands",
        "layers.0.proj.ffn_up_gate.weight", "shared_block_modulation.weight",
        "final_linear_video.weight", "video_head_modulation.weight",
    }
    return required <= set(keys)


def linear_shapes(config: dict) -> dict[str, tuple[int, int]]:
    """Use actual module types; embeddings and non-Linears never become INT8."""
    with torch.device("meta"):
        model = MOSSImageTransformer(**validate_config(config))
    return {name: (layer.out_features, layer.in_features)
            for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)}


def _package_files(path: Path):
    if path.is_dir():
        root = path / "transformer" if (path / "transformer/config.json").is_file() else path
        config = validate_config(json.loads((root / "config.json").read_text(encoding="utf-8-sig")))
        index = root / "diffusion_pytorch_model.safetensors.index.json"
        return root, config, index if index.is_file() else root / "diffusion_pytorch_model.safetensors"
    if path.name.endswith(".index.json"):
        index = json.loads(path.read_text(encoding="utf-8-sig"))
        declared = index.get("metadata", {}).get("moss_image_config")
        value = json.loads(declared) if declared is not None else json.loads((path.parent / "config.json").read_text(encoding="utf-8-sig"))
        return path.parent, validate_config(value), path
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    if metadata.get("model_type") != "moss_image":
        raise ValueError("Missing MOSS-Image model_type metadata")
    return path.parent, validate_config(json.loads(metadata["moss_image_config"])), path


def read_weight_state(entry, *, dtype, key_filter=None,codec_records=None,fp8_record=None):
    """Read and validate the shared MOSS DiT/TE floating and ConvRot contracts."""
    from core.models.common.convrot_export import read_safetensors_header
    from core.models.common.convrot_marker import int8_convrot_layers_from_markers
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("MOSS compute dtype must be FP32, FP16 or BF16")
    entry = Path(entry)
    root = entry.parent
    weight_map = None
    if entry.name.endswith(".index.json"):
        index = json.loads(entry.read_text(encoding="utf-8-sig"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Empty MOSS-Image weight map")
        files = sorted(set(weight_map.values()))
        if any(not isinstance(name, str) or Path(name).name != name or ":" in name for name in files):
            raise ValueError("MOSS-Image shard names must be local basenames")
        files = [root / name for name in files]
    else:
        files = [entry]
    state, headers = {}, {}
    for filename in files:
        header, _ = read_safetensors_header(str(filename))
        with safe_open(str(filename), framework="pt", device="cpu") as handle:
            headers.update({key:value for key,value in header.items() if key_filter is None or key_filter(key)})
            for key in handle.keys():
                if key_filter is not None and not key_filter(key):continue
                if key in state:
                    raise ValueError(f"Duplicate MOSS-Image tensor: {key}")
                if weight_map is not None and weight_map.get(key) != filename.name:
                    raise ValueError(f"MOSS-Image weight map mismatch: {key}")
                tensor = handle.get_tensor(key)
                if codec_records is not None and key.startswith('vae_latent_bridge.'):
                    from .vae_alignment import codec_tensor_record
                    codec_records[key.removeprefix('vae_latent_bridge.')]=codec_tensor_record(tensor)
                if tensor.is_floating_point():
                    if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                        raise ValueError(f"Unsupported MOSS-Image floating codes: {key}")
                    if not torch.isfinite(tensor).all():
                        raise ValueError(f"Nonfinite MOSS-Image tensor: {key}")
                    from .target_channel_io import precise_tensor
                    from .fp8_full import precise_key as fp8_precise_key
                    if not fp8_precise_key(key,fp8_record) and not precise_tensor(key) and not key.endswith(".weight_scale") and key != "rope.bands" and not key.startswith(("rewiring_preservation.", "rewiring_detail_gates.", "rewiring_phase_lift.", "rewiring_multiscale.", "latent_detail_refiner.", "moss_partition_global_adapter.")):
                        tensor = tensor.to(dtype=dtype)
                state[key] = tensor
    if weight_map is not None and set(state) != {key for key in weight_map if key_filter is None or key_filter(key)}:
        raise ValueError("MOSS-Image weight map has missing tensors")
    quant_layers = int8_convrot_layers_from_markers(
        SimpleNamespace(get_tensor=state.__getitem__), headers, path=str(entry))
    for name in quant_layers:
        scale = state[name + ".weight_scale"]
        if not torch.all(scale > 0):
            raise ValueError(f"MOSS-Image quantization scales must be positive: {name}")
        state[name + ".weight_scale"] = scale.reshape(-1)
    for key, tensor in state.items():
        stem = key.removesuffix(".weight")
        if key.endswith(".comfy_quant") and key.removesuffix(".comfy_quant") not in quant_layers:
            raise ValueError(f"Unsupported MOSS-Image quantization marker: {key}")
        if key.endswith(".weight_scale") and key.removesuffix(".weight_scale") not in quant_layers:
            raise ValueError(f"Unmarked MOSS-Image weight scale: {key}")
        if key.endswith(".weight") and not tensor.is_floating_point() and stem not in quant_layers:
            raise ValueError(f"Unmarked MOSS-Image quantized weight: {key}")
    return state, quant_layers


def load_transformer(path, *, dtype=torch.bfloat16, device="cpu"):
    """Load native or marker-validated packed weights without silently casting codes."""
    from core.models.common.convrot_int8_linear import swap_linears_to_convrot_int8
    root, config, entry = _package_files(Path(path))
    from .full_text import read_record
    full_text=read_record(path)
    if entry.name.endswith('.index.json'):
        metadata=json.loads(entry.read_text(encoding='utf-8-sig')).get('metadata',{})
    else:
        with safe_open(str(entry),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    from .fp8_full import record as fp8_full_record
    frozen_fp8=fp8_full_record(metadata)
    codec_records={}
    from .materialization import summary as materialization_summary
    materialization_summary(metadata)
    from .execution import validate_load as validate_execution_load
    validate_execution_load(metadata,dtype)
    state, quant_layers = read_weight_state(entry, dtype=dtype,key_filter=lambda key:not key.startswith('text_encoder.'),codec_records=codec_records,fp8_record=frozen_fp8)
    if not is_moss_signature(state):
        raise ValueError("MOSS-Image native tensor signature missing")
    with torch.device("meta"):
        model = MOSSImageTransformer(**config)
    from core.rewiring.spec import read_checkpoint_metadata
    from .residual_unet import restore_topology
    from core.models.components.spatial_swap import read_declaration,install,validate_loaded
    from core.models.common.vae_source import read_vae_declaration
    from core.models.components import native_codec_io
    native_io=native_codec_io.read(metadata)
    alignment=read_declaration(metadata)
    codec=read_vae_declaration(metadata)
    from .codec_artifact import is_native_bundle
    native_bundle=is_native_bundle(codec)
    if native_bundle and (alignment is not None or native_io is not None):
        if native_io is not None:raise ValueError('Native MOSS codec cannot carry migrated IO')
        from .codec_artifact import validate_clean_alignment
        validate_clean_alignment(codec,alignment,read_checkpoint_metadata(metadata))
    if not native_bundle and (alignment is not None or native_io is not None)!=bool(codec):
        raise ValueError('MOSS saved codec and alignment declarations must appear together')
    embedded=[key for key in state if key.startswith('vae.')]
    if embedded and (not codec or not codec.get('embedded')):raise ValueError('Orphan MOSS embedded VAE tensors')
    if codec.get('embedded') and not embedded:raise ValueError('MOSS embedded VAE tensors are missing')
    state={key:value for key,value in state.items() if not key.startswith('vae.')}
    install(model,alignment)
    native_codec_io.install(model,native_io)
    from .native_io_conversion import restore_migration
    from core.depth.artifacts import restore_metadata as restore_depth
    from core.block_ops.ports import restore as restore_operators,validate_loaded as validate_operators
    restore_operators(model,'moss_image',metadata)
    restore_depth(model,metadata)
    from .depth_conversion import validate_history
    validate_history(model)
    restore_migration(model,metadata)
    restore_topology(model,read_checkpoint_metadata(metadata))
    validate_history(model,check_topology=True)
    from .local_refiner import install_from_metadata
    install_from_metadata(model,metadata,codec,state_dict=state,quant_layers=quant_layers)
    from .partition_global import install as install_global
    install_global(model,metadata)
    swap_linears_to_convrot_int8(model, state, quant_layers, dtype)
    from .fp8_full import restore as restore_fp8_full
    restore_fp8_full(model,metadata,state,dtype)
    result=model.load_state_dict(state, strict=True, assign=True)
    validate_operators(model,result.missing_keys,result.unexpected_keys)
    from core.rewiring.multiscale import validate_loaded as validate_multiscale
    validate_multiscale(model,result.missing_keys,result.unexpected_keys)
    from .partition_global import validate_loaded as validate_global
    validate_global(model)
    from .execution import restore as restore_execution
    restore_execution(model,metadata)
    from core.rewiring.provenance import restore_record,read_checkpoint_metadata as read_initialization
    restore_record(model,read_initialization(metadata,getattr(model,'_residual_unet_spec',None)))
    validate_loaded(model)
    from .parent_spatial_input import validate as validate_parent_input
    validate_parent_input(model)
    if alignment is not None:
        from .vae_alignment import codec_source_identity
        model._moss_codec_artifact_identity=codec_source_identity(model,codec_records)
    from .schedule_free_export import KEY as schedule_free_key
    if (full_text is not None or native_io is not None or getattr(model,'_residual_unet_spec',None) is not None
            or getattr(model,'latent_detail_refiner',None) is not None
            or getattr(model,'_depth_conversion',None) is not None or schedule_free_key in metadata):
        from .full_text import align_cpu_storage
        align_cpu_storage(model)
    from .optimizer_warmstart import restore as restore_warmstart
    restore_warmstart(model,metadata)
    from .decoder_rebind import summary as decoder_summary,KEY as decoder_key
    if decoder_summary(metadata) is not None:model._moss_decoder_rebind_raw=metadata[decoder_key]
    if 'moss_weight_materialization' in metadata:model._moss_weight_materialization_raw=metadata['moss_weight_materialization']
    model._moss_full_dequantized_from_int8=metadata.get('moss_full_dequantized_from_int8')=='true'
    return model.to(device=device)
