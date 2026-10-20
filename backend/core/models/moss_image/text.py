"""Local Qwen3.5 conditioner and exact Linear inventory for MOSS shared TE."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from transformers import Qwen3_5Config, Qwen3_5Model

from .model import read_weight_state


def text_config(value):
    if not isinstance(value,dict) or value.get('model_type')!='qwen3_5':
        raise ValueError('MOSS text encoder requires a Qwen3.5 model config')
    config=Qwen3_5Config.from_dict(value)
    config._attn_implementation='sdpa'
    config.text_config._attn_implementation='sdpa'
    config.vision_config._attn_implementation='sdpa'
    return config


def build_text_encoder(value):
    config=text_config(value)
    with init_empty_weights(include_buffers=False):
        model=Qwen3_5Model(config)
    return model


def text_linear_shapes(value):
    model=build_text_encoder(value)
    return {name:(layer.out_features,layer.in_features) for name,layer in model.named_modules()
            if isinstance(layer,torch.nn.Linear)}


def eligible_text_linears(value):
    shapes=text_linear_shapes(value)
    return {name:shape for name,shape in shapes.items()
            if name.startswith('language_model.layers.') and shape[1]%256==0
            and name.rsplit('.',1)[-1] not in ('in_proj_a','in_proj_b')}


def load_text_encoder(path, *, dtype=torch.bfloat16, device='cpu', weight_path=None):
    from core.models.common.convrot_int8_linear import swap_linears_to_convrot_int8
    root=Path(path)
    config=json.loads((root/'config.json').read_text(encoding='utf-8-sig'))
    model=build_text_encoder(config)
    index=root/'model.safetensors.index.json'
    entry=Path(weight_path) if weight_path is not None else index if index.is_file() else root/'model.safetensors'
    state,quant_layers=read_weight_state(entry,dtype=dtype)
    allowed=eligible_text_linears(config)
    if set(quant_layers)-set(allowed):
        raise ValueError('MOSS text quantization targets must be eligible language Linears')
    swap_linears_to_convrot_int8(model,state,quant_layers,dtype)
    model.load_state_dict(state,strict=True,assign=True)
    return model.to(device=device).eval()
