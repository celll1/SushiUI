"""Semantic continuation receipt for reference-conditioned Full ownership."""
import hashlib
import json

from .reference_artifacts import validate_recipe

STATE_KEY = 'iris_reference_resume'


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _reference_full(owner):
    from .training_references import reference_capable
    from core.training.ops.training_method import resolve_training_method
    return (reference_capable(getattr(owner, 'iris_3b_encoder', None)) and
            resolve_training_method(owner) in ('full', 'full_finetune'))


def capture(owner):
    if not _reference_full(owner):
        return None
    recipe = validate_recipe(owner.iris_3b_encoder.conditioning_recipe())
    layout = []
    for component, module in (('transformer', owner.transformer),
                              ('decoder', owner.iris_3b_encoder.decoder),
                              ('vision', owner.iris_3b_encoder.vision)):
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                layout.append([component + '.' + name, list(parameter.shape)])
    layout.sort(key=lambda item: item[0])
    if not layout:
        raise ValueError('Iris reference Full continuation requires selected parameters')
    return dict(schema_version=1, method='full_finetune', reference_enabled=bool(
        getattr(owner, '_iris_reference_enabled', owner.config.get('use_reference_images'))), recipe=recipe,
        recipe_sha256=hashlib.sha256(_canonical(recipe).encode('utf-8')).hexdigest(),
        trainable_parameters=layout)


def validate(owner, state):
    current = capture(owner)
    saved = state.get(STATE_KEY) if isinstance(state, dict) else None
    if saved is None:
        if current is not None:
            raise ValueError('Iris reference Full resume requires its semantic receipt')
        return
    if current is None:
        raise ValueError('Iris reference Full resume requires reference-conditioned Full selection')
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError('Invalid Iris reference Full semantic receipt')
    if (type(saved['schema_version']) is not int or saved['schema_version'] != 1 or
            saved['method'] != 'full_finetune' or type(saved['reference_enabled']) is not bool):
        raise ValueError('Invalid Iris reference Full semantic receipt')
    recipe = validate_recipe(saved['recipe'])
    digest = hashlib.sha256(_canonical(recipe).encode('utf-8')).hexdigest()
    if saved['recipe_sha256'] != digest:
        raise ValueError('Iris reference Full recipe receipt digest disagrees')
    if _canonical(saved) != _canonical(current):
        raise ValueError('Iris reference Full conditioning or trainable ownership changed on resume')
