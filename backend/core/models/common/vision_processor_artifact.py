"""Portable, geometry-bound SigLIP2 image preprocessing descriptors."""
from copy import deepcopy
import hashlib
import json

KEY='sushi.siglip2.image_processor'
FORMAT='siglip2-image-processor-v1'
CLASSES=('Siglip2ImageProcessor','Siglip2ImageProcessorFast')
EFFECTIVE=('patch_size','max_num_patches','do_resize','resample','do_rescale','rescale_factor',
           'do_normalize','image_mean','image_std','do_convert_rgb')


def _unique(items):
    result={}
    for key,value in items:
        if key in result:raise ValueError('Duplicate portable vision metadata key')
        result[key]=value
    return result


def _encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _read(value,patch_size):
    if not isinstance(value,dict) or set(value)!={'format','class_name','config','sha256'} or value['format']!=FORMAT:
        raise ValueError('Invalid portable SigLIP2 processor declaration')
    body={key:part for key,part in value.items() if key!='sha256'}
    if value['class_name'] not in CLASSES or not isinstance(value['config'],dict):
        raise ValueError('Unsupported portable SigLIP2 image processor')
    if hashlib.sha256(_encoded(body).encode()).hexdigest()!=value['sha256']:
        raise ValueError('Portable SigLIP2 processor checksum differs')
    config=value['config']
    if type(config.get('patch_size')) is not int or config['patch_size']!=patch_size:
        raise ValueError('SigLIP2 processor patch size differs from its vision model')
    if type(config.get('max_num_patches')) is not int or config['max_num_patches']<1:
        raise ValueError('Invalid SigLIP2 processor patch budget')
    return deepcopy(value)


def describe(processor,patch_size):
    image=getattr(processor,'image_processor',processor)
    config=image.to_dict()
    for key in EFFECTIVE:
        if hasattr(image,key):config[key]=deepcopy(getattr(image,key))
    body=json.loads(_encoded(dict(format=FORMAT,class_name=type(image).__name__,config=config)))
    value=dict(body,sha256=hashlib.sha256(_encoded(body).encode()).hexdigest())
    return _read(value,patch_size)


def metadata(processor,patch_size):
    raw=_encoded(describe(processor,patch_size))
    if len(raw.encode())>64*1024:raise ValueError('Portable SigLIP2 processor descriptor is too large')
    return {KEY:raw}


def restore(values,patch_size):
    raw=values.get(KEY)
    if raw is None:return None
    if not isinstance(raw,str) or len(raw.encode())>64*1024:
        raise ValueError('Invalid portable SigLIP2 processor metadata')
    try:value=json.loads(raw,object_pairs_hook=_unique)
    except (ValueError,TypeError) as exc:raise ValueError('Invalid portable SigLIP2 processor JSON') from exc
    value=_read(value,patch_size)
    import transformers
    cls=getattr(transformers,value['class_name'],None)
    if cls is None:raise ValueError('Saved SigLIP2 processor implementation is unavailable')
    processor=cls.from_dict(value['config'])
    if describe(processor,patch_size)!=value:
        raise ValueError('Saved SigLIP2 processor configuration cannot be restored exactly')
    return processor

def read_prefixed_tensors(source,prefix):
    from pathlib import Path
    from safetensors import safe_open
    path=Path(source)
    mapping=None;index_metadata={}
    if path.name.endswith('.safetensors.index.json'):
        index=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=_unique)
        mapping=index.get('weight_map');index_metadata=index.get('metadata',{})
        if not isinstance(mapping,dict) or not mapping or not isinstance(index_metadata,dict):
            raise ValueError('Invalid prefixed vision shard index')
        selected={key:name for key,name in mapping.items() if isinstance(key,str) and key.startswith(prefix)}
        if any(not isinstance(name,str) or Path(name).name!=name or ':' in name for name in selected.values()):
            raise ValueError('Vision shard names must be local basenames')
        paths=[path.parent/name for name in sorted(set(selected.values()))]
    else:paths=[path]
    result={};metadata=None
    for part in paths:
        with safe_open(str(part),framework='pt',device='cpu') as handle:
            values=handle.metadata() or {}
            if metadata is not None and values!=metadata:raise ValueError('Vision shard metadata differs')
            metadata=values
            if any(value!=values.get(key) for key,value in index_metadata.items() if key!='total_size'):
                raise ValueError('Vision index metadata differs')
            for key in handle.keys():
                if not key.startswith(prefix):continue
                if mapping is not None and mapping.get(key)!=part.name:raise ValueError('Vision shard tensor ownership differs')
                name=key[len(prefix):]
                if not name or name in result:raise ValueError('Invalid or duplicate vision tensor name')
                result[name]=handle.get_tensor(key)
    if mapping is not None and {prefix+key for key in result}!=set(selected):raise ValueError('Vision shard index is incomplete')
    if not result:raise ValueError('SigLIP2 checkpoint has no tensors under its declared prefix')
    return result,metadata or {}