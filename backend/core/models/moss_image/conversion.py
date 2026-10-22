"""CPU, source-shard-bounded MOSS DiT ConvRot conversion and verification."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .model import linear_shapes, validate_config


def eligible_linears(config):
    shapes = linear_shapes(config)
    return {name: shape for name, shape in shapes.items()
            if shape[1] % 256 == 0 and
            (name.startswith('layers.') or name.startswith('text_embedder.blocks.'))}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def quantize_verified_weight(tensor, *, name):
    """Validate one CPU layer before its codes can enter a published artifact."""
    from core.models.common.convrot_export import rotate_and_quantize
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight

    if (tensor.device.type != 'cpu' or tensor.ndim != 2 or not tensor.numel()
            or tensor.shape[1] % 256 or tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or not torch.isfinite(tensor).all()):
        raise ValueError(f'Invalid MOSS ConvRot source: {name}')
    codes, scale = rotate_and_quantize(tensor)
    if (codes.device.type != 'cpu' or codes.dtype != torch.int8 or codes.shape != tensor.shape
            or scale.device.type != 'cpu' or scale.dtype != torch.float32
            or tuple(scale.shape) != (tensor.shape[0], 1)
            or not torch.isfinite(scale).all() or not torch.all(scale > 0)):
        raise ValueError(f'Invalid MOSS ConvRot payload: {name}')
    recovered = dequantize_int8_convrot_weight(codes, scale, 256)
    if (recovered.device.type != 'cpu' or recovered.dtype != torch.float32
            or recovered.shape != tensor.shape or not torch.isfinite(recovered).all()):
        raise ValueError(f'Invalid MOSS ConvRot reconstruction: {name}')
    original = tensor.float()
    # FP64 reduction avoids FP32 inf/inf; tiny nonzero sources need no epsilon floor.
    error = float(torch.linalg.vector_norm(recovered - original, dtype=torch.float64))
    norm = float(torch.linalg.vector_norm(original, dtype=torch.float64))
    relative = error / norm if norm else (0. if error == 0. else math.inf)
    if not math.isfinite(relative) or relative > .05:
        raise ValueError(f'MOSS ConvRot reconstruction check failed: {name}, rel_l2={relative}')
    return codes, scale, relative


def convert_shard(source, output, config, *, expected_keys, provenance, component="transformer"):
    from core.models.common.quantized_checkpoint_guard import encode_comfy_quant_marker

    source, output = Path(source), Path(output)
    if component == 'text_encoder':
        from .text import eligible_text_linears, text_config
        text_config(config)
        candidates = eligible_text_linears(config)
        model_type, config_key = 'moss_image_text', 'moss_text_config'
    elif component == 'transformer':
        config = validate_config(config)
        candidates = eligible_linears(config)
        model_type, config_key = 'moss_image', 'moss_image_config'
    else:
        raise ValueError(f'Unsupported MOSS conversion component: {component}')
    if output.exists():
        raise FileExistsError(output)
    marker = encode_comfy_quant_marker(dict(format='int8_tensorwise', convrot=True, convrot_groupsize=256))
    state, audit = {}, []
    with safe_open(str(source), framework='pt', device='cpu') as handle:
        source_metadata=handle.metadata() or {}
        if set(handle.keys()) != set(expected_keys):
            raise ValueError('MOSS source shard keys disagree with the pinned index')
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ValueError(f'Unexpected source dtype: {key} {tensor.dtype}')
            if not torch.isfinite(tensor).all():
                raise ValueError(f'Nonfinite source tensor: {key}')
            name = key.removesuffix('.weight')
            if key.endswith('.weight') and name in candidates:
                if tuple(tensor.shape) != candidates[name]:
                    raise ValueError(f'Unexpected MOSS Linear shape: {key}')
                codes, scale, relative = quantize_verified_weight(tensor, name=key)
                state[key] = codes.contiguous()
                state[name+'.weight_scale'] = scale.reshape(-1).contiguous()
                state[name+'.comfy_quant'] = marker.clone()
                audit.append(dict(name=name, shape=list(tensor.shape), rel_l2=relative))
            else:
                state[key] = tensor.clone()
    temporary = output.with_name(output.name+'.partial')
    if temporary.exists():
        raise FileExistsError(temporary)
    metadata = dict(source_metadata)
    metadata.update(model_type=model_type, **{config_key:json.dumps(config, sort_keys=True)},
                    quant_format='int8_tensorwise_convrot', provenance=json.dumps(provenance, sort_keys=True))
    try:
        save_file(state, str(temporary), metadata=metadata)
        with safe_open(str(temporary), framework='pt', device='cpu') as handle:
            if set(handle.keys()) != set(state):
                raise ValueError('MOSS converted shard keys differ')
            for key, tensor in state.items():
                if not torch.equal(handle.get_tensor(key), tensor):
                    raise ValueError(f'MOSS converted shard readback differs: {key}')
        digest = sha256_file(temporary)
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return dict(file=output.name, bytes=output.stat().st_size, sha256=digest,
                source_keys=sorted(expected_keys), keys=sorted(state), layers=audit,
                source_bytes=source.stat().st_size)
