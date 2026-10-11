"""Dense Qwen3-VL decoder components; tokenizer assets stay in the local package."""

import hashlib
import json
import torch

CONFIG_KEY = "iris_text_decoder_config"
PREFIX = "text_encoder."
FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def decoder_config(config):
    raw = dict(config.to_dict() if hasattr(config, "to_dict") else config)
    if raw.get("model_type") != "qwen3_vl_text":
        raise ValueError("Iris bundled text encoder requires Qwen3-VL text configuration")
    for key in ("_name_or_path", "transformers_version", "torch_dtype", "dtype"):
        raw.pop(key, None)
    return json.loads(json.dumps(raw, sort_keys=True))


def decoder_artifact(decoder):
    return decoder.state_dict(), decoder_config(decoder.config)


def component(tensors, metadata):
    flag = metadata.get("has_text_encoder", "false")
    if flag not in ("true", "false"):
        raise ValueError("Invalid Iris text encoder component declaration")
    state = {key.removeprefix(PREFIX): value for key, value in tensors.items() if key.startswith(PREFIX)}
    raw = metadata.get(CONFIG_KEY)
    if flag == "false":
        if state or raw is not None:
            raise ValueError("Undeclared Iris text encoder component")
        return None
    if not state or raw is None:
        raise ValueError("Missing Iris text encoder component or configuration")
    try:
        config = json.loads(raw)
        if not isinstance(config, dict):
            raise ValueError("configuration must be an object")
        config = decoder_config(config)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid Iris text encoder configuration") from exc
    return state, config


def export_component(artifact, dtype=None):
    state, config = artifact
    config = decoder_config(config)
    if not state:
        raise ValueError("Missing Iris text encoder component")
    if dtype not in (None, *FLOAT_DTYPES):
        raise ValueError("Iris decoder export requires FP32, FP16 or BF16")
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel
    with torch.device("meta"):
        expected = Qwen3VLTextModel(Qwen3VLTextConfig(**config)).state_dict()
    if set(state) != set(expected) or any(state[key].shape != expected[key].shape for key in state):
        raise ValueError("Iris text encoder tensors disagree with declared decoder configuration")
    converted = {}
    for key, tensor in state.items():
        if not key or tensor.dtype not in FLOAT_DTYPES or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid Iris text encoder tensor: {key}")
        value = tensor.detach().to(device="cpu", dtype=dtype or tensor.dtype).contiguous()
        if not torch.isfinite(value).all():
            raise ValueError(f"Iris text encoder tensor overflows requested dtype: {key}")
        converted[PREFIX + key] = value
    return converted, {"has_text_encoder": "true", CONFIG_KEY: json.dumps(config, sort_keys=True)}


def validate_component_headers(handle):
    """Check optional decoder declarations without materializing weight tensors."""
    metadata=handle.metadata() or {}
    flag=metadata.get('has_text_encoder','false')
    names={key for key in handle.keys() if key.startswith(PREFIX)}
    raw=metadata.get(CONFIG_KEY)
    if flag=='false':
        if names or raw is not None:
            raise ValueError('Undeclared Iris text encoder component')
        return None
    if flag!='true' or not names or not isinstance(raw,str) or len(raw.encode('utf-8'))>1024*1024:
        raise ValueError('Missing or invalid Iris text encoder component declaration')
    try:
        config=json.loads(raw)
        if not isinstance(config,dict):raise ValueError('configuration must be an object')
        config=decoder_config(config)
        from transformers import Qwen3VLTextConfig,Qwen3VLTextModel
        with torch.device('meta'):
            expected=Qwen3VLTextModel(Qwen3VLTextConfig(**config)).state_dict()
    except (TypeError,ValueError,KeyError) as exc:
        raise ValueError('Invalid Iris text encoder configuration') from exc
    if names!={PREFIX+key for key in expected}:
        raise ValueError('Iris text encoder tensor keys disagree with configuration')
    for key,tensor in expected.items():
        header=handle.get_slice(PREFIX+key)
        if tuple(header.get_shape())!=tuple(tensor.shape) or header.get_dtype() not in ('F32','F16','BF16'):
            raise ValueError(f'Iris text encoder tensor header disagrees: {key}')
    return config


def prepare_component(encoder, artifact):
    """Validate and convert before modifying any decoder tensors."""
    state, config = artifact
    if decoder_config(encoder.decoder.config) != config:
        raise ValueError("Iris bundled text encoder configuration disagrees with local decoder")
    expected = encoder.decoder.state_dict()
    if set(state) != set(expected):
        raise ValueError("Iris bundled text encoder tensor keys disagree with local decoder")
    checked, _ = export_component(artifact)
    restored = {}
    digest = hashlib.sha256(b"iris-text-decoder-v1")
    for key, target in expected.items():
        tensor = checked[PREFIX + key]
        if tensor.shape != target.shape:
            raise ValueError(f"Iris bundled text encoder tensor shape mismatch: {key}")
        converted = tensor.to(dtype=target.dtype, device=target.device)
        if not torch.isfinite(converted).all():
            raise ValueError(f"Iris text encoder tensor overflows decoder dtype: {key}")
        restored[key] = converted
        digest.update(key.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(memoryview(tensor.view(torch.uint8).numpy()))
    return restored,digest.hexdigest()


def restore_component(encoder, artifact):
    restored,identity=prepare_component(encoder,artifact)
    encoder.decoder.load_state_dict(restored, strict=True)
    encoder._iris_decoder_checkpoint_identity=identity


def read_component_tensors(path, *, prefix, flag, declarations):
    from pathlib import Path
    from safetensors import safe_open
    from core.models.common.single_file_format import read_metadata
    path = Path(path)
    if not path.exists() and str(path).endswith(".safetensors"):
        path = Path(str(path) + ".index.json")
    metadata = read_metadata(str(path))
    state = {}
    if str(path).endswith(".index.json"):
        index = json.loads(path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Iris decoder checkpoint requires a nonempty weight map")
        shards = {}
        for key, filename in weight_map.items():
            if not isinstance(filename, str) or not filename.endswith(".safetensors"):
                raise ValueError("Invalid Iris decoder checkpoint shard filename")
            shard = (path.parent / filename).resolve()
            if shard.parent != path.parent.resolve():
                raise ValueError("Iris decoder checkpoint shard must stay in the index directory")
            shards.setdefault(shard, set()).add(key)
    else:
        shards = {path: None}
    for shard, declared in shards.items():
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            shard_metadata = handle.metadata() or {}
            if any(shard_metadata.get(key) != metadata.get(key)
                   for key in declarations):
                raise ValueError("Iris decoder checkpoint index and shard declarations disagree")
            keys = set(handle.keys())
            if declared is not None and keys != declared:
                raise ValueError("Iris decoder checkpoint index and shard tensor keys disagree")
            for key in keys:
                if key.startswith(prefix):
                    state[key] = handle.get_tensor(key) if metadata.get(flag) == "true" else None
    return state, metadata


def read_decoder_artifact(path):
    return component(*read_component_tensors(path, prefix=PREFIX, flag='has_text_encoder',
                     declarations=('has_text_encoder', CONFIG_KEY)))
