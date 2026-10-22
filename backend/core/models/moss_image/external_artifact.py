"""Separate owned SigLIP2 assets from native Qwen, adapters and Control."""
from pathlib import Path
import json
import torch
from core.models.common.single_file_format import read_metadata
from core.models.common.convrot_export import read_safetensors_header
from .external_vision import PREFIX,read_record,load_payload,artifact_payload


def entry(path):
    path=Path(path)
    if path.is_dir():
        root=path/'transformer' if (path/'transformer').is_dir() else path
        index=root/'diffusion_pytorch_model.safetensors.index.json'
        path=index if index.is_file() else root/'diffusion_pytorch_model.safetensors'
    return path


def inspect_source(path):
    path=entry(path)
    if not path.is_file():return None
    from core.models.common.vision_processor_artifact import KEY,_unique
    metadata=read_metadata(str(path));record=read_record(metadata)
    require_reference_asset(metadata,record)
    if path.name.endswith('.index.json'):
        value=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=_unique)
        keys=value.get('weight_map') if isinstance(value,dict) else None
        if not isinstance(keys,dict):raise ValueError('Invalid MOSS external vision index')
    else:keys=read_safetensors_header(str(path))[0]
    bundled=any(key.startswith(PREFIX) for key in keys)
    if bundled!=(record is not None):raise ValueError('MOSS external vision declaration/tensor mismatch')
    if record is not None and KEY not in metadata:raise ValueError('MOSS external vision requires its portable processor')
    return record


def split_payload(tensors,metadata,*,target_dim=None):
    from core.models.common.vision_processor_artifact import restore,describe
    from core.rewiring.fitting import state_digest
    state={key[len(PREFIX):]:value for key,value in tensors.items() if key.startswith(PREFIX)}
    record=read_record(metadata)
    require_reference_asset(metadata,record)
    if bool(state)!=(record is not None):raise ValueError('MOSS external vision declaration/tensor mismatch')
    if record is None:return dict(tensors),{},None
    if target_dim is not None and record['target_dim']!=target_dim:
        raise ValueError('MOSS external vision target width differs')
    if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('MOSS external vision requires finite floating weights')
    if state_digest(state)!=record['state_sha256']:raise ValueError('MOSS external vision payload identity differs')
    from core.vision_encoder import _infer_config_from_state_dict,_normalize_vision_state_dict
    from transformers import Siglip2VisionModel,Siglip2VisionConfig
    body={key:value for key,value in state.items() if key!='header_token'}
    config=_infer_config_from_state_dict(body)
    config.pop('processor_repo');config.pop('model_type',None)
    hidden=config['hidden_size']
    if hidden>record['target_dim'] or 'header_token' not in state or state['header_token'].shape!=(1,1,hidden):
        raise ValueError('MOSS external vision header or feature geometry differs')
    with torch.random.fork_rng(devices=[]),torch.device('meta'):
        model=Siglip2VisionModel(Siglip2VisionConfig(**config))
    normalized=_normalize_vision_state_dict(body,model);expected=model.state_dict()
    if any(value.shape!=expected[key].shape for key,value in normalized.items()):
        raise ValueError('MOSS external vision model tensor geometry differs')
    processor=restore(metadata,config['patch_size'])
    if processor is None or describe(processor,config['patch_size'])['sha256']!=record['processor_sha256']:
        raise ValueError('MOSS external vision processor identity differs')
    return {key:value for key,value in tensors.items() if not key.startswith(PREFIX)},state,record


def prepare_file(file):
    if getattr(file,'_moss_external_verified',False):return
    file.tensors,_,record=split_payload(file.tensors,file.metadata)
    file._moss_external_record=record;file._moss_external_verified=True


def current(trainer):
    vision=getattr(trainer,'_moss_external_vision',None)
    source=getattr(trainer,'_moss_external_source',None)
    if vision is None and source is not None:
        with torch.random.fork_rng(devices=[]):
            vision=load_payload(source,target_dim=trainer.transformer.config.text_dim)
        expected=getattr(trainer,'_moss_external_expected',None)
        if expected is not None and vision._moss_external_record!=expected:
            raise ValueError('MOSS external vision asset changed before restoration')
        vision.model.requires_grad_(False).eval();vision.header_token.requires_grad_(False)
        trainer._moss_external_vision=vision
    return vision


def contract(trainer):
    vision=current(trainer)
    from .external_training import active,runtime
    if active(trainer):return runtime(trainer)
    if vision is None:return None
    record=dict(vision._moss_external_record)
    if trainer.config.get('gradient_routing_ve'):record['gradient_routing']='per-item-language-detach-v1'
    return record


def payload(trainer):
    vision=current(trainer)
    if vision is None:return {},{}
    return artifact_payload(vision,target_dim=trainer.transformer.config.text_dim,
        source_sha256=vision._moss_external_record['source_sha256'])


def adopt(trainer,path,*,initializing=False):
    record=inspect_source(path);owner=current(trainer)
    present=None if owner is None else owner._moss_external_record
    if record is None:
        if present is not None and not initializing:raise ValueError('MOSS continuation lost its external vision asset')
        return
    from .external_training import compatible
    if present is not None and not compatible(present,record):
        raise ValueError('MOSS external vision asset differs from the training source')
    if getattr(trainer,'moss_external_parameters',None) is not None:
        raise ValueError('MOSS external VE weights must restore before optimizer preparation')
    with torch.random.fork_rng(devices=[]):
        vision=load_payload(entry(path),target_dim=trainer.transformer.config.text_dim)
    if vision._moss_external_record!=record:raise ValueError('MOSS external vision asset changed during restoration')
    vision.model.requires_grad_(False).eval();vision.header_token.requires_grad_(False)
    trainer._moss_external_vision=vision;trainer._moss_external_source=str(entry(path))
    trainer._moss_external_expected=record


def copy_payload(path,*,target_dim,expected_record):
    from core.models.common.vision_processor_artifact import read_prefixed_tensors,KEY as PROCESSOR
    from .external_vision import KEY
    state,metadata=read_prefixed_tensors(path,PREFIX)
    tensors={PREFIX+key:value for key,value in state.items()}
    _,_,record=split_payload(tensors,metadata,target_dim=target_dim)
    if record!=expected_record:raise ValueError('MOSS external vision asset changed before copy')
    return tensors,{key:metadata[key] for key in (KEY,PROCESSOR)}


from contextlib import contextmanager


@contextmanager
def checkpoint_scope(trainer):
    missing=object()
    saved={key:getattr(trainer,key,missing) for key in ('_moss_external_source','_moss_external_vision','_moss_external_expected')}
    try:yield
    except BaseException:
        for key,value in saved.items():
            if value is missing:trainer.__dict__.pop(key,None)
            else:setattr(trainer,key,value)
        raise



def require_reference_asset(metadata,record):
    from .reference_contract import read_conditioning,EXTERNAL_FORMAT,MUTABLE_FORMAT
    reference=read_conditioning(metadata)
    if reference is not None and reference['format'] in (EXTERNAL_FORMAT,MUTABLE_FORMAT) and record is None:
        raise ValueError('MOSS external reference conditioning requires its owned VE payload')
