"""Selective local Qwen Vision loading for generation's existing decoder."""
import json
from pathlib import Path
import torch
from safetensors import safe_open


def _checkpoint_files(directory):
    root=Path(directory).resolve()
    for filename,safe in [('model.safetensors',True),('model.safetensors.index.json',True),
                          ('pytorch_model.bin',False),('pytorch_model.bin.index.json',False)]:
        path=root/filename
        if not path.is_file():continue
        if not filename.endswith('.index.json'):
            return root,safe,{path:None}
        value=json.loads(path.read_text(encoding='utf-8'))
        mapping=value.get('weight_map')
        if not isinstance(mapping,dict) or not mapping:
            raise ValueError('Iris Qwen source requires a nonempty weight map')
        shards={}
        for key,name in mapping.items():
            if not isinstance(key,str) or not isinstance(name,str):
                raise ValueError('Invalid Iris Qwen source weight map')
            shard=(root/name).resolve()
            if not shard.is_relative_to(root) or shard==root:
                raise ValueError('Iris Qwen source shard must stay in its directory')
            shards.setdefault(shard,set()).add(key)
        return root,safe,shards
    raise ValueError('Iris Qwen source requires local Safetensors or PyTorch weights')


def _torch_state(path):
    try:
        return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    except RuntimeError as exc:
        if 'mmap can only be used' not in str(exc):raise
        return torch.load(path,map_location='cpu',weights_only=True)


def load_vision(vision,directory,*,cancelled=None):
    from .generation_references import check_cancelled
    _,safe,shards=_checkpoint_files(directory)
    expected=vision.state_dict()
    prefixes=('model.visual.','visual.')
    declared=set().union(*(names for names in shards.values() if names is not None))
    if len(shards)==1 and next(iter(shards.values())) is None:
        path=next(iter(shards))
        if safe:
            with safe_open(str(path),framework='pt',device='cpu') as handle:declared=set(handle.keys())
        else:declared=set(_torch_state(path))
    present=[prefix for prefix in prefixes if any(key.startswith(prefix) for key in declared)]
    if len(present)!=1:raise ValueError('Iris Qwen source requires one declared Vision namespace')
    prefix=present[0]
    required={prefix+key for key in expected}
    if {key for key in declared if key.startswith(prefix)}!=required:
        raise ValueError('Iris Qwen source Vision keys disagree with configuration')
    loaded=set()
    for path,names in shards.items():
        selected=required if names is None else required.intersection(names)
        if not selected:continue
        check_cancelled(cancelled)
        def assign(key,value):
            target=expected[key.removeprefix(prefix)]
            if (not isinstance(value,torch.Tensor) or value.shape!=target.shape or value.dtype not in (torch.float32,torch.float16,torch.bfloat16)
                    or not torch.isfinite(value).all()):
                raise ValueError(f'Invalid Iris Qwen Vision tensor: {key}')
            cast=value.to(dtype=target.dtype)
            if not torch.isfinite(cast).all():raise ValueError(f'Iris Qwen Vision tensor overflows: {key}')
            with torch.no_grad():target.copy_(cast)
            loaded.add(key)
        if safe:
            with safe_open(str(path),framework='pt',device='cpu') as handle:
                actual={key for key in handle.keys() if key.startswith(prefix)}
                if actual!=selected:raise ValueError('Iris Qwen Vision shard and index keys disagree')
                for key in sorted(selected):
                    check_cancelled(cancelled)
                    if tuple(handle.get_slice(key).get_shape())!=tuple(expected[key.removeprefix(prefix)].shape):
                        raise ValueError(f'Invalid Iris Qwen Vision shape: {key}')
                    assign(key,handle.get_tensor(key))
        else:
            state=_torch_state(path)
            if {key for key in state if key.startswith(prefix)}!=selected:
                raise ValueError('Iris Qwen Vision shard and index keys disagree')
            for key in sorted(selected):check_cancelled(cancelled);assign(key,state[key])
    if loaded!=required:raise ValueError('Missing Iris Qwen Vision weights')
    check_cancelled(cancelled)
    vision.eval().requires_grad_(False)
    return vision
