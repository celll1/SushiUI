"""Dense Vision and semantic reference declarations for Iris bundles."""
import hashlib
import json
import math

import torch

from .conditioning_contract import validate_contract
from .text_artifacts import FLOAT_DTYPES

RECIPE_KEY = 'iris_reference_conditioning'
FLAG_KEY = 'has_vision_encoder'
PREFIX = 'vision_encoder.'
_KEYS = {'schema_version', 'recipe', 'native_text', 'image_processor', 'vision_config',
         'image_token_id', 'vision_start_token_id', 'vision_end_token_id',
         'max_reference_tokens', 'null_policy', 'order'}


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate Iris reference declaration key')
        result[key] = value
    return result


def validate_recipe(value):
    if not isinstance(value, dict) or set(value) != _KEYS:
        raise ValueError('Iris reference declaration keys disagree')
    if type(value['schema_version']) is not int or value['schema_version'] != 1:
        raise ValueError('Unsupported Iris reference declaration version')
    if (value['recipe'] != 'qwen3_vl_image_prefix_caption_suffix_v1' or
            value['null_policy'] != 'text_only_negative_or_empty' or value['order'] != 'per_row_prefix'):
        raise ValueError('Unsupported Iris reference conditioning policy')
    native = validate_contract(value['native_text'])
    for key in ('image_token_id', 'vision_start_token_id', 'vision_end_token_id', 'max_reference_tokens'):
        if type(value[key]) is not int or value[key] < (1 if key == 'max_reference_tokens' else 0):
            raise ValueError(f'Invalid Iris reference {key}')
    if len({value[key] for key in ('image_token_id', 'vision_start_token_id', 'vision_end_token_id')}) != 3:
        raise ValueError('Iris reference special IDs must be distinct')
    visual, image = value['vision_config'], value['image_processor']
    if not isinstance(visual, dict) or visual.get('model_type') != 'qwen3_vl_vision' or not isinstance(image, dict):
        raise ValueError('Iris reference requires Vision and image processor configurations')
    limits = dict(depth=128, hidden_size=16384, intermediate_size=65536, num_heads=256,
                  out_hidden_size=16384, patch_size=256, temporal_patch_size=64,
                  spatial_merge_size=64, num_position_embeddings=1048576)
    for key, maximum in limits.items():
        if type(visual.get(key)) is not int or not 1 <= visual[key] <= maximum:
            raise ValueError(f'Invalid Iris Vision {key}')
    if visual['hidden_size'] % visual['num_heads'] or visual['out_hidden_size'] != native['dim']:
        raise ValueError('Iris Vision/text dimensions disagree')
    taps = visual.get('deepstack_visual_indexes')
    if (not isinstance(taps, list) or
            any(type(i) is not int or not 0 <= i < visual['depth'] for i in taps) or
            taps != sorted(set(taps))):
        raise ValueError('Invalid Iris Vision DeepStack taps')
    for key, other in (('patch_size', 'patch_size'), ('temporal_patch_size', 'temporal_patch_size'),
                       ('merge_size', 'spatial_merge_size')):
        if type(image.get(key)) is not int or image[key] != visual[other]:
            raise ValueError('Iris reference processor/Vision geometry disagrees')
    for key in ('image_mean', 'image_std'):
        values = image.get(key)
        if (not isinstance(values, list) or len(values) != 3 or
                any(type(v) not in (int, float) or not math.isfinite(v) or
                    (key == 'image_std' and v <= 0) for v in values)):
            raise ValueError('Invalid Iris reference pixel normalization')
    try:
        raw = _canonical(value)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Invalid Iris reference declaration values') from exc
    if len(raw.encode('utf-8')) > 1048576:
        raise ValueError('Oversized Iris reference conditioning declaration')
    return json.loads(raw)


def read_recipe(metadata):
    raw = metadata.get(RECIPE_KEY)
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > 1048576:
        raise ValueError('Missing or oversized Iris reference conditioning declaration')
    try:
        return validate_recipe(json.loads(raw, object_pairs_hook=_unique))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Invalid Iris reference conditioning declaration') from exc


def component(tensors, metadata):
    flag = metadata.get(FLAG_KEY, 'false')
    state = {key.removeprefix(PREFIX): value for key, value in tensors.items() if key.startswith(PREFIX)}
    if flag == 'false':
        if state or RECIPE_KEY in metadata:
            raise ValueError('Undeclared Iris Vision component')
        return None
    if flag != 'true' or not state:
        raise ValueError('Missing or invalid Iris Vision component')
    if metadata.get('has_text_encoder') != 'true':
        raise ValueError('Iris reference bundle requires its dense decoder component')
    recipe = read_recipe(metadata)
    from .text_artifacts import CONFIG_KEY, decoder_config
    raw = metadata.get(CONFIG_KEY)
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > 1048576:
        raise ValueError('Iris reference bundle requires its dense decoder configuration')
    try:
        text = decoder_config(json.loads(raw, object_pairs_hook=_unique))
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid Iris reference decoder configuration') from exc
    native = recipe['native_text']
    depth, context = text.get('num_hidden_layers'), text.get('max_position_embeddings')
    vocab = text.get('vocab_size')
    ids = native['prefix_ids'] + native['suffix_ids'] + [native['pad_id']]
    ids += [recipe[key] for key in ('image_token_id', 'vision_start_token_id', 'vision_end_token_id')]
    if (type(depth) is not int or depth < 1 or type(context) is not int or context < 1 or
            type(vocab) is not int or vocab < 1 or any(i >= vocab for i in ids) or
            text.get('hidden_size') != native['dim'] or
            any(i > depth for i in native['hidden_layers']) or
            len(recipe['vision_config']['deepstack_visual_indexes']) > depth or
            recipe['max_reference_tokens'] + len(native['prefix_ids']) + native['max_length'] > context):
        raise ValueError('Iris reference decoder/conditioning dimensions or context disagree')
    return state, recipe


def reference_artifact(encoder):
    return encoder.vision.state_dict(), validate_recipe(encoder.conditioning_recipe())


def export_component(artifact, dtype=None):
    state, recipe = artifact
    recipe = validate_recipe(recipe)
    if dtype not in (None, *FLOAT_DTYPES):
        raise ValueError('Iris Vision export requires FP32, FP16 or BF16')
    from transformers import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    with torch.device('meta'):
        expected = Qwen3VLVisionModel(Qwen3VLVisionConfig(**recipe['vision_config'])).state_dict()
    if set(state) != set(expected):
        raise ValueError('Iris Vision tensor keys disagree with configuration')
    result = {}
    for key, target in expected.items():
        value = state[key]
        if (not isinstance(value, torch.Tensor) or value.shape != target.shape or
                value.dtype not in FLOAT_DTYPES or not torch.isfinite(value).all()):
            raise ValueError(f'Invalid Iris Vision tensor: {key}')
        converted = value.detach().to(device='cpu', dtype=dtype or value.dtype).contiguous()
        if not torch.isfinite(converted).all():
            raise ValueError(f'Iris Vision tensor overflows requested dtype: {key}')
        result[PREFIX + key] = converted
    return result, {FLAG_KEY: 'true', RECIPE_KEY: _canonical(recipe)}


def read_reference_artifact(path):
    from .text_artifacts import read_component_tensors, CONFIG_KEY
    return component(*read_component_tensors(path, prefix=PREFIX, flag=FLAG_KEY,
        declarations=(FLAG_KEY, RECIPE_KEY, 'has_text_encoder', CONFIG_KEY)))


def prepare_component(encoder, artifact):
    state, recipe = artifact
    recipe = validate_recipe(recipe)
    if _canonical(validate_recipe(encoder.conditioning_recipe())) != _canonical(recipe):
        raise ValueError('Iris reference conditioning/processor disagrees with loaded encoder')
    checked, _ = export_component((state, recipe))
    expected = encoder.vision.state_dict()
    if set(state) != set(expected):
        raise ValueError('Iris Vision tensor keys disagree with loaded encoder')
    restored = {}
    digest = hashlib.sha256(_canonical(recipe).encode('utf-8'))
    for key, target in expected.items():
        source = checked[PREFIX + key]
        converted = source.to(device=target.device, dtype=target.dtype)
        if not torch.isfinite(converted).all():
            raise ValueError(f'Iris Vision tensor overflows target dtype: {key}')
        restored[key] = converted
        digest.update(key.encode())
        digest.update(str((tuple(source.shape), source.dtype)).encode())
        digest.update(memoryview(source.view(torch.uint8).numpy()))
    return restored, digest.hexdigest()


def restore_components(encoder, reference, decoder):
    from .text_artifacts import prepare_component as prepare_decoder
    vision_state, vision_identity = prepare_component(encoder, reference)
    decoder_state, decoder_identity = prepare_decoder(encoder, decoder)
    modules = (encoder.vision, encoder.decoder)
    backups = [{key: value.detach().to(device='cpu', copy=True) for key, value in module.state_dict().items()}
               for module in modules]
    try:
        encoder.vision.load_state_dict(vision_state, strict=True)
        encoder.decoder.load_state_dict(decoder_state, strict=True)
    except BaseException:
        with torch.no_grad():
            for module, backup in zip(modules, backups):
                for key, target in module.state_dict().items():
                    target.copy_(backup[key])
        raise
    encoder._iris_vision_checkpoint_identity = vision_identity
    encoder._iris_decoder_checkpoint_identity = decoder_identity
