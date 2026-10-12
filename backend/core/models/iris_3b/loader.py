"""Strict Iris native and SushiUI checkpoint loading without a CUDA allocation."""

from dataclasses import asdict, replace
import json
from pathlib import Path

from api.param_defaults import TRAINING_DEFAULTS

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from safetensors import safe_open, SafetensorError
import torch

from core.models.common.single_file_format import read_state_dict, save_single_file_state
from .vendor.config import Config
from .vendor.models import IrisDiT

MODEL_TYPE = "iris_3b"
CONFIG_KEY = "iris_3b_config"


def parse_config(raw):
    if not isinstance(raw, dict) or not all(key in raw for key in ("model", "text_encoder", "flow")):
        raise ValueError("Iris requires model, text_encoder and flow configuration")
    sections = {key: raw[key] for key in ("model", "text_encoder", "flow")}
    cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Config), sections))
    cfg.model.validate()
    if cfg.model.in_channels != 3:
        raise ValueError("Iris text-to-image requires three RGB channels")
    if cfg.flow.prediction != "v":
        raise ValueError("Iris integration currently requires native velocity prediction")
    if cfg.text_encoder.dim != cfg.model.text_dim or cfg.text_encoder.max_length != cfg.model.text_len:
        raise ValueError("Iris text encoder and adapter geometry disagree")
    if cfg.model.text_adapter == "lap_blocks2" and len(cfg.text_encoder.hidden_layers) != cfg.model.text_lap_num_layers:
        raise ValueError("Iris layerwise text adapter and encoder layer selection disagree")
    if cfg.flow.num_train_timesteps < 2 or cfg.flow.shift <= 0:
        raise ValueError("Invalid Iris flow schedule")
    return cfg


def configuration(cfg):
    return {key: asdict(getattr(cfg, key)) for key in ("model", "text_encoder", "flow")}


def inspect_package(path):
    path = Path(path)
    if path.name == "model.safetensors" and (path.parent / "config.yaml").is_file():
        path = path.parent
    if path.is_dir():
        config_path, weights = path / "config.yaml", path / "model.safetensors"
        if not config_path.is_file() or not weights.is_file():
            raise ValueError("Iris package requires config.yaml and model.safetensors")
        raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        if "task" in raw:
            raise ValueError("Iris downstream packages require their dedicated depth/restoration operation")
        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        # Downstream packages wrap the backbone and must use their own operation.
        if "s_embedder.proj.weight" not in keys or "y_embedder.proj.weight" not in keys and not any(k.startswith("y_embedder.") for k in keys):
            raise ValueError("Not an Iris text-to-image package")
        return parse_config(raw), weights, False
    from core.models.common.single_file_format import read_metadata
    metadata = read_metadata(str(path))
    if metadata.get("model_type") != MODEL_TYPE or CONFIG_KEY not in metadata:
        raise ValueError("Not a SushiUI Iris checkpoint")
    return parse_config(json.loads(metadata[CONFIG_KEY])), path, True


def is_iris_package(path):
    try:
        inspect_package(path)
        return True
    except (ValueError, OSError, TypeError, KeyError, OmegaConfBaseException, SafetensorError):
        return False


def load_model(path, *, dtype=torch.bfloat16):
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Iris floating loader requires FP32, FP16 or BF16")
    cfg, weights, prefixed = inspect_package(path)
    topology, initialization = None, None
    if prefixed:
        from core.rewiring.artifacts import read_artifact_declarations
        topology, initialization = read_artifact_declarations(weights)
    with torch.device("meta"):
        model = IrisDiT(cfg.model)
    if prefixed:
        from .residual_unet import restore_topology
        restore_topology(model, topology)
        from core.models.common.single_file_format import read_metadata
        from .partition_global import install as install_global, METADATA_KEY
        raw_global = read_metadata(str(weights)).get(METADATA_KEY)
        if raw_global is not None:
            with torch.device("meta"):
                specification = json.loads(raw_global)
                if not isinstance(specification, dict):
                    raise ValueError("Iris global summary checkpoint declaration requires an object")
                install_global(model, specification, dtype=dtype)
    expected = model.state_dict()
    if prefixed:
        tensors, metadata = read_state_dict(str(weights))
        from .text_artifacts import component
        model._iris_has_bundled_text_decoder = component(tensors, metadata) is not None
        from .reference_artifacts import component as reference_component, export_component as export_reference
        reference = reference_component(tensors, metadata)
        if reference is not None:
            export_reference(reference)
        if any(not key.startswith(("transformer.", "text_encoder.", "vision_encoder.")) for key in tensors):
            raise ValueError("Unexpected Iris checkpoint component")
        source = {key.removeprefix("transformer."): value for key, value in tensors.items()
                  if key.startswith("transformer.")}
    else:
        source = None
    packed = source is not None and any(key.endswith((".weight_scale", ".comfy_quant")) for key in source)
    if packed:
        from .quantization import prepare_packed
        expected = prepare_packed(model, source, dtype)
    aligned_linear_keys = {f'{name}.{slot}' for name, layer in model.named_modules()
        if packed and isinstance(layer, torch.nn.Linear) for slot in ('weight', 'bias')}
    state = {}
    def accept(key, value):
        if key not in expected or tuple(value.shape) != tuple(expected[key].shape):
            raise ValueError(f"Unexpected Iris tensor or shape: {key}")
        target_dtype = expected[key].dtype
        if packed and (target_dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2)
                       or key.endswith(".weight_scale")):
            if value.dtype != target_dtype:
                raise ValueError(f"Iris packed tensor dtype mismatch: {key}")
            converted = value
        else:
            if value.dtype not in (torch.float32, torch.float16, torch.bfloat16) or not torch.isfinite(value).all():
                raise ValueError(f"Iris floating checkpoint has invalid tensor: {key}")
            converted = value.to(dtype=dtype)
            if not torch.isfinite(converted).all():
                raise ValueError(f"Iris tensor overflows requested dtype: {key}")
        # Packed activation rounding can amplify unaligned CPU Linear roundoff.
        if key in aligned_linear_keys and converted.device.type == 'cpu' and converted.data_ptr() % 64:
            converted = converted.clone(memory_format=torch.contiguous_format)
        state[key] = converted
    if source is None:
        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                accept(key, handle.get_tensor(key))
    else:
        for key, value in source.items():
            accept(key, value)
    missing = set(expected) - set(state)
    if missing:
        raise ValueError(f"Missing Iris tensors: {sorted(missing)[:8]}")
    model.load_state_dict(state, strict=True, assign=True)
    from .partition_global import NAME,record_base_identity
    if getattr(model,NAME,None) is not None:
        record_base_identity(model,{key.removeprefix(NAME+'.'):value for key,value in source.items() if key.startswith(NAME+'.')})
    if prefixed:
        from core.models.common.single_file_format import read_metadata
        from .quantization import restore_initialization
        from core.rewiring.provenance import restore_record
        restore_record(model, initialization)
        metadata=read_metadata(str(weights))
        restore_initialization(model,metadata.get("iris_full_initialization"))
        if "iris_relora_completed_merges" in metadata:
            from .relora_artifacts import file_digest
            model._iris_relora_base_sha256=file_digest(weights)
    if prefixed and reference is not None:
        from .conditioning_contract import validate_model_conditioning
        validate_model_conditioning(model, reference[1]['native_text'])
        model._iris_reference_conditioning_recipe = reference[1]
    return model, cfg


def save_model(model, cfg, path, *, max_shard_bytes=None, extra_metadata=None, dtype=None, text_decoder=None, reference_encoder=None):
    if dtype not in (None, torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Iris checkpoint export requires fp32, fp16 or bf16")
    packed = any(value.dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2)
                 for value in model.state_dict().values())
    if packed and dtype is not None:
        raise ValueError("Iris packed export must preserve stored dtypes")
    inherited_reference = getattr(model, '_iris_reference_conditioning_recipe', None)
    if inherited_reference is not None and reference_encoder is None:
        raise ValueError('Iris reference model export requires its reference encoder; Vision cannot be discarded')
    reference_state = {}
    from .reference_artifacts import RECIPE_KEY, FLAG_KEY
    if reference_encoder is not None:
        if text_decoder is not None:
            raise ValueError('Iris reference encoder owns its dense decoder; do not supply both components')
        from .reference_artifacts import reference_artifact, export_component as export_reference
        from .text_artifacts import decoder_artifact
        from .conditioning_contract import validate_model_conditioning
        reference = reference_artifact(reference_encoder)
        if inherited_reference is not None and reference[1] != inherited_reference:
            raise ValueError('Iris reference model export cannot change its conditioning recipe')
        validate_model_conditioning(model, reference[1]['native_text'])
        reference_state, reference_metadata = export_reference(reference, dtype)
        text_decoder = decoder_artifact(reference_encoder.decoder)
        cfg = replace(cfg, text_encoder=reference_encoder.cfg)
    metadata = {"model_type": MODEL_TYPE, "format": "pt", CONFIG_KEY: json.dumps(configuration(cfg)),
                "has_text_encoder": "false", "has_vae": "false"}
    if reference_encoder is not None:
        metadata.update(reference_metadata)
    text_state = {}
    if text_decoder is not None:
        from .text_artifacts import export_component
        text_state, text_metadata = export_component(text_decoder, dtype)
        metadata.update(text_metadata)
    from .residual_unet import model_topology_metadata
    metadata.update(model_topology_metadata(model))
    from .partition_global import metadata as global_metadata
    metadata.update(global_metadata(model))
    initialization=getattr(model,"_iris_full_initialization",None)
    if initialization is not None:
        metadata["iris_full_initialization"]=json.dumps(initialization,sort_keys=True)
    from .text_artifacts import CONFIG_KEY as TEXT_CONFIG_KEY
    if set(extra_metadata or {}) & (set(metadata) | {TEXT_CONFIG_KEY, RECIPE_KEY, FLAG_KEY}):
        raise ValueError("Iris checkpoint metadata cannot override architecture declarations")
    metadata.update(extra_metadata or {})
    state = {"transformer." + key: value.detach().to(device="cpu", dtype=dtype or value.dtype).contiguous()
             for key, value in model.state_dict().items()}
    state.update(text_state)
    state.update(reference_state)
    kwargs = {} if max_shard_bytes is None else {"max_shard_bytes": max_shard_bytes}
    return save_single_file_state(state, metadata, str(path), **kwargs)


def _local_text_config(cfg, model_path, text_encoder_path):
    base = Path(model_path)
    sibling = (base if base.is_dir() else base.parent) / "text_encoder"
    declared = Path(cfg.text_encoder.pretrained)
    selected = Path(text_encoder_path) if text_encoder_path else (sibling if sibling.is_dir() else declared)
    if not selected.is_dir() or not (selected / "config.json").is_file():
        raise ValueError("Iris requires a local Qwen3-VL text_encoder directory or explicit override")
    return replace(cfg.text_encoder, pretrained=str(selected))


def load_text_encoder(cfg, model_path, text_encoder_path=None):
    from .text_encoder import IrisTextEncoder
    return IrisTextEncoder(_local_text_config(cfg, model_path, text_encoder_path), device='cpu')


def load_components(path, *, dtype=torch.bfloat16, text_encoder_path=None, text_encoder_base_path=None):
    from core.models.common.single_file_format import read_metadata
    from .reference_artifacts import FLAG_KEY
    _, weights, prefixed = inspect_package(path)
    if prefixed and read_metadata(str(weights)).get(FLAG_KEY) == 'true':
        return load_reference_components(path, dtype=dtype, text_encoder_path=text_encoder_path,
            text_encoder_base_path=text_encoder_base_path)
    model, cfg = load_model(path, dtype=dtype)
    encoder = load_text_encoder(cfg, text_encoder_base_path or path, text_encoder_path)
    _, weights, prefixed = inspect_package(path)
    if prefixed:
        from .text_artifacts import read_decoder_artifact, restore_component
        artifact = read_decoder_artifact(weights)
        if artifact is not None:
            restore_component(encoder, artifact)
            if hasattr(model,"_iris_relora_base_sha256"):
                encoder.decoder._iris_relora_base_sha256 = model._iris_relora_base_sha256
    cfg.text_encoder = encoder.cfg
    return {"type": MODEL_TYPE, "transformer": model.eval().requires_grad_(False),
            "config": cfg, "text_encoder": encoder, "tokenizer": encoder.tokenizer,
            "vae": None, "vae_type": "none", "vae_scale_factor": 1}


def load_reference_components(path, *, dtype=torch.bfloat16, text_encoder_path=None, text_encoder_base_path=None,
                              max_reference_tokens=None):
    from .reference_artifacts import read_reference_artifact, restore_components
    from .text_artifacts import read_decoder_artifact
    from .reference_encoder import IrisReferenceTextEncoder
    from core.models.common.single_file_format import read_metadata
    from .reference_loading import bundle_budget, preflight_source
    cfg, weights, prefixed = inspect_package(path)
    metadata = read_metadata(str(weights)) if prefixed else {}
    selected_budget = bundle_budget(metadata, max_reference_tokens) if metadata.get('has_vision_encoder') == 'true' else None
    reference = read_reference_artifact(weights) if prefixed else None
    if reference is None:
        raise ValueError('Iris reference loader requires a declared Vision bundle')
    decoder = read_decoder_artifact(weights)
    if decoder is None:
        raise ValueError('Iris reference bundle requires its dense decoder component')
    source, selected_budget = preflight_source(
        _local_text_config(cfg, text_encoder_base_path or path, text_encoder_path), selected_budget)
    model, cfg = load_model(path, dtype=dtype)
    encoder = IrisReferenceTextEncoder(source, max_reference_tokens=selected_budget, device='cpu')
    restore_components(encoder, reference, decoder)
    if hasattr(model,"_iris_relora_base_sha256"):
        encoder.decoder._iris_relora_base_sha256 = model._iris_relora_base_sha256
    cfg.text_encoder = encoder.cfg
    return dict(type=MODEL_TYPE, transformer=model.eval().requires_grad_(False), config=cfg,
                text_encoder=encoder, tokenizer=encoder.tokenizer, reference_recipe=reference[1],
                vae=None, vae_type='none', vae_scale_factor=1)


def load_reference_training_components(path, *, dtype=torch.bfloat16, text_encoder_path=None,
                                       text_encoder_base_path=None, max_reference_tokens=None,
                                       vision_encoder_path=TRAINING_DEFAULTS['vision_encoder_path'],
                                       preserve_checkpoint_vision=False):
    from core.models.common.single_file_format import read_metadata
    from .reference_loading import validate_budget, preflight_source, select_training_vision
    from .reference_artifacts import read_reference_artifact
    from .text_artifacts import read_decoder_artifact, restore_component
    from .reference_encoder import IrisReferenceTextEncoder
    validate_budget(max_reference_tokens)
    cfg, weights, prefixed = inspect_package(path)
    metadata = read_metadata(str(weights)) if prefixed else {}
    if preserve_checkpoint_vision and metadata.get('has_vision_encoder') != 'true':
        raise ValueError('Iris reference Full resume requires a complete Vision checkpoint')
    if metadata.get('has_vision_encoder') == 'true':
        components = load_reference_components(path, dtype=dtype, text_encoder_path=text_encoder_path,
            text_encoder_base_path=text_encoder_base_path, max_reference_tokens=max_reference_tokens)
        components['text_encoder'] = select_training_vision(components['text_encoder'], vision_encoder_path,
            preserve_vision_weights=preserve_checkpoint_vision)
        return components
    if prefixed:
        read_reference_artifact(weights)
    source, budget = preflight_source(
        _local_text_config(cfg, text_encoder_base_path or path, text_encoder_path), max_reference_tokens)
    decoder = read_decoder_artifact(weights) if prefixed else None
    model, cfg = load_model(path, dtype=dtype)
    encoder = IrisReferenceTextEncoder(source, max_reference_tokens=budget, device='cpu')
    if decoder is not None:
        restore_component(encoder, decoder)
    encoder = select_training_vision(encoder, vision_encoder_path)
    cfg.text_encoder = encoder.cfg
    return dict(type=MODEL_TYPE, transformer=model.eval().requires_grad_(False), config=cfg,
                text_encoder=encoder, tokenizer=encoder.tokenizer, reference_recipe=encoder.conditioning_recipe(),
                vae=None, vae_type='none', vae_scale_factor=1)
