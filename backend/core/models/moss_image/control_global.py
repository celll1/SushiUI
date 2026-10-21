"""Source-bound global summaries owned by native Control artifacts."""
import json
import math
from types import SimpleNamespace
import weakref
from .partition_global import NAME,KEY as DECLARATION,PAYLOAD_KEY,identity,read_payload,codec_identity,payload_record

KEY='moss_control_global'


def metadata_for(control):
    module=getattr(control,NAME,None)
    if module is None:return {}
    return {DECLARATION:json.dumps(module.declaration(),sort_keys=True),KEY:json.dumps(payload_record(control._moss_global_source,getattr(control,'_moss_global_codec',None)),sort_keys=True)}


def read(metadata,tensors,config):
    weights={key:value for key,value in tensors.items() if key.startswith(NAME+'.')}
    present=(KEY in metadata,DECLARATION in metadata,bool(weights))
    if PAYLOAD_KEY in metadata:raise ValueError('MOSS Control cannot carry a LoRA global payload declaration')
    if not any(present):return None
    if not all(present):raise ValueError('MOSS Control requires complete declared global-summary weights/source')
    return read_payload(dict(metadata,moss_dit_lora='true',**{PAYLOAD_KEY:metadata[KEY]}),weights,config)


def install_training(adapter,control):
    model=adapter.trainer.transformer;module=getattr(model,NAME,None)
    if module is None:return
    module.requires_grad_(True)
    control.add_module(NAME,module)
    control._moss_global_source=model._moss_global_source_identity
    control._moss_global_codec=codec_identity(model)
    control._moss_global_training=True


def validate_training(adapter,control,restored,*,resuming):
    module=getattr(control,NAME,None);saved=getattr(restored,NAME,None)
    if saved is None:
        if resuming and module is not None:raise ValueError('MOSS Control summary ownership differs on resume')
        return
    if module is None or module.declaration()!=saved.declaration():raise ValueError('MOSS Control summary ownership/dimensions differ')
    if restored._moss_global_source!=control._moss_global_source or getattr(restored,'_moss_global_codec',None)!=getattr(control,'_moss_global_codec',None):raise ValueError('MOSS Control summary source differs')


def bind(control,model):
    from .frozen_refiner import KEY,validate_metadata
    record=getattr(control,'_moss_frozen_refiner_record',None)
    if record is not None:validate_metadata({KEY:json.dumps(record)},model)
    module=getattr(control,NAME,None)
    if module is None:return
    from .partition import validate_topology
    validate_topology(control.topology)
    from .vae_alignment import codec_contract
    if control.topology!=getattr(model,'_residual_unet_spec',None) or control.codec_geometry!=codec_contract(model):
        raise ValueError('MOSS Control summaries require matching topology and codec')
    if getattr(control,'_moss_global_codec',None)!=codec_identity(model):raise ValueError('MOSS Control summary frozen codec source differs')
    if module.channels!=model.config.latent_channels or module.hidden!=model.config.dim:raise ValueError('MOSS Control summary dimensions differ')
    if control._moss_global_source!=identity(getattr(model,NAME,None)):raise ValueError('MOSS Control summary source differs')
    control._moss_global_bound=weakref.ref(model)


def entries(control,model,strength=1.):
    if control is None:return []
    controls=getattr(control,'controls',None)
    rows=control.entries if controls is not None else [dict(control=control,strength=1.,start=0,end=1000,global_weight=1.)]
    result=[]
    for index,row in enumerate(rows):
        owner=row['control'];module=getattr(owner,NAME,None)
        if module is None or getattr(owner,'_moss_global_training',False):continue
        if getattr(owner,'_moss_global_bound',lambda:None)() is not model:bind(owner,model)
        scale=strength*row['strength']*row.get('global_weight',1.)
        if not math.isfinite(scale):raise ValueError('MOSS Control summary strength must be finite')
        active=lambda row=row,scale=scale:bool(scale) and row['start']<=getattr(control,'position',0)<row['end']
        result.append(dict(module=module,strength=scale,source=owner._moss_global_source,active=active,
            gate=getattr(control,f'spatial_gate_{index}',None),file=SimpleNamespace(name=getattr(owner,'_moss_global_artifact','Control'),step_range=(row['start'],row['end']))))
    return result


def strip_text_metadata(metadata):
    return {key:value for key,value in metadata.items() if key not in (KEY,DECLARATION)}
