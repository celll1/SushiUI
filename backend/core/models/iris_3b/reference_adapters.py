"""Frozen Vision identity for image-prefix Iris adapters."""
import hashlib
import json
import re

import torch

from api.param_defaults import TRAINING_DEFAULTS
from .reference_artifacts import validate_recipe
from .conditioning_contract import conditioning_contract
from .training_references import reference_capable

METADATA_KEY='sushi.iris.reference_adapter'
_KEYS={'schema_version','recipe','vision_dtype','vision_sha256'}
_DTYPES={'float32','float16','bfloat16'}


def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate Iris reference adapter declaration key')
        result[key]=value
    return result


def read(metadata):
    raw=metadata.get(METADATA_KEY)
    if raw is None:return None
    if not isinstance(raw,str) or len(raw.encode('utf-8'))>1048576:
        raise ValueError('Invalid Iris reference adapter declaration size')
    try:value=json.loads(raw,object_pairs_hook=_unique)
    except (TypeError,ValueError,RecursionError) as exc:
        raise ValueError('Invalid Iris reference adapter declaration') from exc
    if not isinstance(value,dict) or set(value)!=_KEYS:
        raise ValueError('Iris reference adapter declaration keys disagree')
    if type(value['schema_version']) is not int or value['schema_version']!=1:
        raise ValueError('Unsupported Iris reference adapter declaration version')
    if not isinstance(value['vision_dtype'],str) or value['vision_dtype'] not in _DTYPES:
        raise ValueError('Invalid Iris reference adapter Vision precision')
    if not isinstance(value['vision_sha256'],str) or re.fullmatch('[0-9a-f]{64}',value['vision_sha256']) is None:
        raise ValueError('Invalid Iris reference adapter Vision identity')
    value['recipe']=validate_recipe(value['recipe'])
    return value


def vision_digest(vision,dtype):
    digest=hashlib.sha256(b'iris-reference-adapter-vision-v1')
    for key,tensor in sorted(vision.state_dict().items()):
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError('Iris reference adapters require finite dense Vision weights')
        value=tensor.detach().to(device='cpu',dtype=getattr(torch,dtype)).contiguous()
        if not torch.isfinite(value).all():
            raise ValueError('Iris reference adapter Vision overflows recorded precision')
        digest.update(key.encode('utf-8'))
        digest.update(str((tuple(value.shape),dtype)).encode('utf-8'))
        digest.update(memoryview(value.view(torch.uint8).numpy()))
    return digest.hexdigest()


def enabled(owner):
    return bool(getattr(owner,'_iris_reference_enabled',getattr(owner,'config',{}).get('use_reference_images',TRAINING_DEFAULTS['use_reference_images'])))


def capture(owner):
    if not enabled(owner):return {}
    encoder=owner.iris_3b_encoder
    if not reference_capable(encoder):
        raise ValueError('Iris reference adapter requires its multimodal encoder')
    if encoder.vision.training or any(parameter.requires_grad for parameter in encoder.vision.parameters()):
        raise ValueError('Iris reference adapters require frozen Vision; dense Vision updates are not bundled')
    dtypes={str(parameter.dtype).removeprefix('torch.') for parameter in encoder.vision.parameters()}
    if len(dtypes)!=1 or not dtypes<=_DTYPES:
        raise ValueError('Iris reference adapter Vision requires one floating precision')
    dtype=dtypes.pop()
    value=dict(schema_version=1,recipe=validate_recipe(encoder.conditioning_recipe()),
               vision_dtype=dtype,vision_sha256=vision_digest(encoder.vision,dtype))
    return {METADATA_KEY:canonical(value)}


def validate_generation(encoder,metadata,*,image_prefix=True):
    value=read(metadata)
    if value is None:return
    if encoder is None:
        raise ValueError('Iris reference adapter requires its conditioning encoder')
    if canonical(conditioning_contract(encoder))!=canonical(value['recipe']['native_text']):
        raise ValueError('Iris reference adapter native caption contract disagrees')
    # A native encoder can execute text-only requests; prefixes promote it before this check.
    if not image_prefix or not reference_capable(encoder):return
    if canonical(validate_recipe(encoder.conditioning_recipe()))!=canonical(value['recipe']):
        raise ValueError('Iris reference adapter image-prefix recipe disagrees')
    if vision_digest(encoder.vision,value['vision_dtype'])!=value['vision_sha256']:
        raise ValueError('Iris reference adapter frozen Vision identity disagrees')


def validate_resume(owner,metadata):
    saved=read(metadata)
    if enabled(owner)!=(saved is not None):
        raise ValueError('Iris reference adapter resume conditioning selection disagrees')
    if saved is not None:
        validate_generation(owner.iris_3b_encoder,metadata)
        if capture(owner)[METADATA_KEY]!=canonical(saved):
            raise ValueError('Iris reference adapter resume precision or ownership disagrees')


def generation_budget(configs,*,resolve_path,controls=None,resolve_control_path=None):
    from collections.abc import Mapping
    from safetensors import safe_open
    required=None
    for selections,key,resolver in ((configs,'path',resolve_path),(controls,'model_path',resolve_control_path)):
        if selections is None:continue
        if not isinstance(selections,(list,tuple)):
            raise ValueError('Iris reference adapter selection requires a list')
        if not callable(resolver):raise ValueError('Iris reference controls require a path resolver')
        for config in selections:
            if not isinstance(config,Mapping):
                raise ValueError('Iris reference adapter selection requires objects')
            if key=='model_path' and (config.get('is_reference_guide') or config.get('is_style_transfer')):continue
            if key=='path' and all(k in config and not config[k] for k in ('apply_to_unet','apply_to_text_encoder')):continue
            path=resolver(config.get(key,''))
            if path is None:continue
            try:
                with safe_open(str(path),framework='pt',device='cpu') as handle:
                    metadata=handle.metadata() or {}
            except Exception as exc:
                if key=='model_path':raise ValueError('Iris Control header could not be read') from exc
                from core.adapters import AdapterLoadFailed
                raise AdapterLoadFailed('Iris adapter header could not be read') from exc
            declaration=read(metadata)
            if declaration is None:continue
            recipe=declaration['recipe']
            if required is not None and canonical(required)!=canonical(recipe):
                raise ValueError('Iris reference adapters require one compatible image-prefix recipe')
            required=recipe
    return None if required is None else required['max_reference_tokens']
