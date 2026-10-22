"""Local reference source and immutable bundle budget selection."""
from dataclasses import replace
import json
from pathlib import Path

from api.param_defaults import IRIS_REFERENCE_DEFAULTS


def validate_budget(value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError('Iris iris_reference_max_tokens requires a positive integer or null')
    return value


def preflight_source(cfg, requested):
    validate_budget(requested)
    from .encoder_override import inspect_encoder
    selected = inspect_encoder(cfg.pretrained, cfg)
    data = json.loads((Path(selected) / 'config.json').read_text(encoding='utf-8'))
    context = data['text_config'].get('max_position_embeddings')
    if type(context) is not int or context < 1:
        raise ValueError('Iris reference source requires a positive Qwen context capacity')
    from transformers import AutoProcessor
    from .vendor.text.qwen3_vl import _PROMPT_PREFIX
    processor = AutoProcessor.from_pretrained(selected, local_files_only=True)
    prefix = processor.tokenizer.encode(_PROMPT_PREFIX, add_special_tokens=False)
    available = context - cfg.max_length - len(prefix)
    if not prefix or available < 1:
        raise ValueError('Iris reference source has no context room for image tokens')
    budget = min(IRIS_REFERENCE_DEFAULTS['max_reference_tokens'], available) if requested is None else requested
    if budget > available:
        raise ValueError('Iris reference token budget exceeds local Qwen context capacity')
    return replace(cfg, pretrained=selected), budget


def bundle_budget(metadata, requested):
    validate_budget(requested)
    from .reference_artifacts import read_recipe
    stored = read_recipe(metadata)['max_reference_tokens']
    if requested is not None and requested != stored:
        raise ValueError('Iris reference token budget must match the immutable bundle recipe')
    return stored


def select_training_vision(encoder, path, *, cancelled=None, preserve_vision_weights=False):
    if path is not None and not isinstance(path, str):
        raise ValueError('Iris vision_encoder_path requires a string or null')
    if isinstance(path, str) and path and not path.strip():
        raise ValueError('Iris vision_encoder_path requires a nonempty local Qwen directory')
    if not path:
        return encoder
    from .reference_encoder import IrisReferenceTextEncoder
    from .reference_artifacts import validate_recipe
    if not isinstance(encoder, IrisReferenceTextEncoder):
        raise ValueError('Iris Vision selection requires reference conditioning')
    expected = validate_recipe(encoder.conditioning_recipe())
    replacement = IrisReferenceTextEncoder.from_native(encoder,
        max_reference_tokens=encoder.max_reference_tokens, vision_source=path, cancelled=cancelled,
        preserve_vision_weights=preserve_vision_weights)
    if validate_recipe(replacement.conditioning_recipe()) != expected:
        raise ValueError('Iris Vision source must preserve the conditioning recipe')
    replacement._iris_training_vision_source = replacement.cfg.pretrained
    replacement.cfg = encoder.cfg
    return replacement
