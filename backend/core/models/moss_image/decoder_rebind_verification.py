"""Re-prove a decoder rebind from checkpoint contents, without loading backbones."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from . import decoder_rebind as rebind
from .decoder_rebind import byte_equal


def _metadata_value(key,value):
    if key=='component.vae.config':
        ignored={'_class_name','_diffusers_version','_name_or_path','_use_default_values'}
        return {name:item for name,item in json.loads(value).items() if name not in ignored}
    return value


def verify_pair(source_path,target_path,*,cancel_check=None,progress=None):
    with torch.device('cpu'),torch.no_grad():
        return _verify_pair(source_path,target_path,cancel_check=cancel_check,progress=progress)


def _verify_pair(source_path,target_path,*,cancel_check=None,progress=None):
    cancel_check=(lambda:None) if cancel_check is None else cancel_check
    progress=(lambda value:None) if progress is None else progress
    source,target=(Path(value).resolve() for value in (source_path,target_path))
    if source==target:raise ValueError('Decoder pair verification requires two different checkpoints')
    initial={path:(path.stat().st_size,path.stat().st_mtime_ns) for path in (source,target)}
    from core.models.common.single_file_format import read_metadata
    from core.training.moss_full_export import inventory
    from core.models.common.vae_source import resolve_vae_source
    from core.models.components import native_codec_io
    from .model import validate_config
    before,after=read_metadata(str(source)),read_metadata(str(target))
    for metadata in (before,after):
        if metadata.get('model_type')!='moss_image':raise ValueError('Decoder pair requires MOSS Full checkpoints')
        validate_config(json.loads(metadata.get('moss_image_config','{}')))
    rebind.summary(after)
    if rebind.KEY not in after:raise ValueError('Target is missing its decoder rebind receipt')
    receipt=json.loads(after[rebind.KEY])
    old_headers,old_locations,old_quant=inventory(source)
    new_headers,new_locations,new_quant=inventory(target)
    members=set(old_locations.values())|set(new_locations.values())|{source,target}
    for path in (source,target):
        sidecar=path.with_name(path.name+'.components.json')
        if sidecar.is_file():members.add(sidecar)
    snapshot={path:(path.stat().st_size,path.stat().st_mtime_ns) for path in members}
    snapshot.update(initial)
    cancel_check();progress(dict(phase='verifying_codec_pair'))
    from .vae_training import load_training_vae
    original,old_identity=load_training_vae(source)
    resolved=resolve_vae_source('model:'+str(target),arch='moss_image',download=False,require_backbone=False)
    replacement=resolved.load_module(torch_dtype=torch.float32)
    proof=rebind._proof(original,replacement)
    del original
    native=native_codec_io.read(after)
    if native is not None:resolved=replace(resolved,source=native['source'])
    expected,updates,details=rebind._metadata(before,old_identity,resolved,replacement)
    del replacement,resolved
    for key,value in dict(proof,**details).items():
        if rebind._canonical(receipt.get(key))!=rebind._canonical(value):raise ValueError('Decoder pair receipt differs from actual codec proof: '+key)
    if before.get(rebind.KEY) is not None and receipt.get('previous_rebind')!=json.loads(before[rebind.KEY]):
        raise ValueError('Decoder pair previous receipt differs')
    for metadata,headers in ((before,old_headers),(after,new_headers)):
        if 'total_size' in metadata:
            size=sum(value['data_offsets'][1]-value['data_offsets'][0] for value in headers.values())
            if str(metadata['total_size'])!=str(size):raise ValueError('Decoder pair shard total_size differs')
    expected.pop(rebind.KEY,None);expected.pop('total_size',None)
    actual={key:value for key,value in after.items() if key not in (rebind.KEY,'total_size')}
    if set(expected)!=set(actual):raise ValueError('Decoder pair metadata keys differ')
    for key,value in expected.items():
        if _metadata_value(key,value)!=_metadata_value(key,actual[key]):
            raise ValueError('Decoder pair shared metadata differs: '+key)
    prefix=('vae.','first_stage_model.')
    old_shared={key for key in old_headers if not key.startswith(prefix)}
    new_shared={key for key in new_headers if not key.startswith(prefix)}
    if old_shared!=new_shared or set(old_quant)!=set(new_quant):
        raise ValueError('Decoder pair shared tensor inventory differs')
    updates={key:value for key,value in updates.items() if key in old_shared}
    digest=hashlib.sha256();count=0
    for name in sorted(old_shared):
        cancel_check()
        with safe_open(str(old_locations[name]),framework='pt',device='cpu') as old:
            a=old.get_tensor(name)
        with safe_open(str(new_locations[name]),framework='pt',device='cpu') as new:
            b=new.get_tensor(name)
        if name in updates:
            original,rebound=updates[name]
            if not byte_equal(a,original):raise ValueError('Source bridge identity buffer differs: '+name)
            a=rebound
        if not byte_equal(a,b):raise ValueError('Decoder pair shared tensor bytes differ: '+name)
        digest.update(name.encode());digest.update(str((tuple(b.shape),str(b.dtype))).encode())
        digest.update(memoryview(b.contiguous().reshape(-1).view(torch.uint8).numpy()))
        count+=1
        if count%max(1,len(old_shared)//100)==0:
            progress(dict(phase='verifying_shared_pair',current=count,total=len(old_shared)))
    cancel_check()
    for path,value in snapshot.items():
        current=path.stat()
        if (current.st_size,current.st_mtime_ns)!=value:raise ValueError('Decoder pair checkpoint changed during verification')
    return dict(format='moss-decoder-pair-proof-v1',source=str(source),target=str(target),
        **proof,**{key:details[key] for key in ('source_codec_hash','target_codec_hash','target_latent_hash')},
        shared_tensors=count,shared_sha256=digest.hexdigest(),identity_buffers_rebound=sorted(updates))
