"""Semantic continuation receipt for reference-conditioned Full and frozen-Vision adapter ownership."""
import hashlib
import json

from .reference_artifacts import validate_recipe

STATE_KEY = 'iris_reference_resume'


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _reference_method(owner):
    from .training_references import reference_capable
    from .reference_adapters import enabled
    from core.training.ops.training_method import resolve_training_method
    if not reference_capable(getattr(owner,'iris_3b_encoder',None)):return None
    method=resolve_training_method(owner)
    if method in ('full','full_finetune'):return 'full_finetune'
    if method in ('lora','relora','controlnet') and enabled(owner):return method
    return None


def capture(owner):
    from .training_references import routing_enabled
    method=_reference_method(owner)
    if method is None:return None
    label={'lora':'LoRA','relora':'ReLoRA','full_finetune':'Full','controlnet':'Control'}[method]
    recipe = validate_recipe(owner.iris_3b_encoder.conditioning_recipe())
    layout = []
    modules=[('transformer',owner.transformer),('decoder',owner.iris_3b_encoder.decoder),
             ('vision',owner.iris_3b_encoder.vision)]
    if method=='controlnet':modules.append(('control',owner.controlnet))
    for component,module in modules:
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                layout.append([component + '.' + name, list(parameter.shape)])
    layout.sort(key=lambda item: item[0])
    if not layout:
        raise ValueError(f'Iris reference {label} continuation requires selected parameters')
    value=dict(schema_version=2, method=method, reference_enabled=bool(
        getattr(owner, '_iris_reference_enabled', owner.config.get('use_reference_images'))), recipe=recipe,
        recipe_sha256=hashlib.sha256(_canonical(recipe).encode('utf-8')).hexdigest(),
        trainable_parameters=layout, gradient_routing_ve=routing_enabled(owner))
    if method in ('lora','relora','controlnet'):
        from .reference_adapters import capture as adapter_metadata,read
        value['reference_adapter']=read(adapter_metadata(owner))
    return value


def validate(owner, state):
    current = capture(owner)
    saved = state.get(STATE_KEY) if isinstance(state, dict) else None
    method=current['method'] if current is not None else saved.get('method') if isinstance(saved,dict) else None
    label={'lora':'LoRA','relora':'ReLoRA','controlnet':'Control'}.get(method,'Full') if isinstance(method,str) else 'Full'
    if saved is None:
        if current is not None:
            raise ValueError(f'Iris reference {label} resume requires its semantic receipt')
        return
    if current is None:
        raise ValueError(f'Iris reference {label} resume requires reference-conditioned {label} selection')
    if isinstance(saved, dict) and type(saved.get('schema_version')) is int and saved['schema_version'] == 1:
        if 'gradient_routing_ve' in saved:
            raise ValueError(f'Invalid Iris reference {label} semantic receipt')
        saved = dict(saved, schema_version=2, gradient_routing_ve=False)
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError(f'Invalid Iris reference {label} semantic receipt')
    if (type(saved['schema_version']) is not int or saved['schema_version'] != 2 or
            saved['method'] != current['method'] or type(saved['reference_enabled']) is not bool or
            type(saved['gradient_routing_ve']) is not bool):
        raise ValueError(f'Invalid Iris reference {label} semantic receipt')
    recipe = validate_recipe(saved['recipe'])
    digest = hashlib.sha256(_canonical(recipe).encode('utf-8')).hexdigest()
    if saved['recipe_sha256'] != digest:
        raise ValueError(f'Iris reference {label} recipe receipt digest disagrees')
    if _canonical(saved) != _canonical(current):
        raise ValueError(f'Iris reference {label} conditioning or trainable ownership changed on resume')
