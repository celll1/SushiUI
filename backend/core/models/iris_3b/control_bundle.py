"""Completion receipts for native Control decoder-training continuation."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import torch
from safetensors import safe_open
from api.param_defaults import TRAINING_DEFAULTS


def is_decoder_training_checkpoint(path):
    from .control_artifacts import TRAIN_TE_KEY
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        return (handle.metadata() or {}).get(TRAIN_TE_KEY)=='true'


def requires_bundle_checkpoint(path):
    from .reference_adapters import read
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata() or {}
    return is_decoder_training_checkpoint(path) or read(metadata) is not None


def required(trainer):
    from .reference_adapters import enabled
    return trainer.train_text_encoder or enabled(trainer)


def bundle_path(path):
    path=Path(path)
    return path.with_name(path.stem+'_control_bundle.json')


def _object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate Iris Control bundle JSON key')
        result[key]=value
    return result


def _finite(value):
    if torch.is_tensor(value):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError('Nonfinite Iris Control optimizer state')
    elif isinstance(value,dict):
        for item in value.values():_finite(item)
    elif isinstance(value,(list,tuple)):
        for item in value:_finite(item)
    elif isinstance(value,float) and not math.isfinite(value):
        raise ValueError('Nonfinite Iris Control optimizer state')


def _digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024**2),b''):result.update(chunk)
    return result.hexdigest()


def _members(path,ema,gradients=False,repa=False):
    path=Path(path);stem=path.stem
    names={path.name,stem+'_state.json',stem+'_optimizer.pt'}
    if gradients:names.add(stem+"_gradients.pt")
    if repa:names.add(stem+'.repa.safetensors')
    if ema:
        run,step=stem.rsplit('_step_',1)
        names|={stem+'_ema_state.pt',run+'_ema_step_'+step+'.safetensors'}
        if repa:names.add(run+'_ema_step_'+step+'.repa.safetensors')
    return names


def _ema_enabled(trainer):
    return bool(getattr(trainer,"use_ema",trainer.config.get("use_ema",TRAINING_DEFAULTS["use_ema"])))


def _parameters(trainer):
    names=trainer._build_ema_param_name_map()
    from core.training.repa import repa_enabled
    modules=(trainer.controlnet,trainer.text_encoder)+((trainer.repa_projector,) if repa_enabled(trainer) else ())
    params={names[id(p)]:p for module in modules
            for p in module.parameters() if p.requires_grad}
    if not params or trainer.train_text_encoder and not any(name.startswith('text_encoder.') for name in params):
        raise ValueError('Iris Control TE bundle requires trainable Control/decoder ownership')
    return params


def _rng(state,device):
    saved=state.get('iris_stochastic_rng_state')
    if not isinstance(saved,dict) or set(saved)!={'version','cpu','cuda'} or type(saved['version']) is not int or saved['version']!=1:
        raise ValueError('Iris Control bundle requires valid stochastic RNG state')
    def decode(values):
        if not isinstance(values,list) or not values or any(type(v) is not int or not 0<=v<=255 for v in values):
            raise ValueError('Invalid Iris Control RNG bytes')
        return torch.tensor(values,dtype=torch.uint8)
    try:
        torch.Generator(device='cpu').set_state(decode(saved['cpu']))
        if saved['cuda'] is not None:decode(saved['cuda'])
        if torch.device(device).type=='cuda' and saved['cuda'] is None:
            raise ValueError('Iris Control CUDA RNG state is missing')
        for key in ('random_state','iris_step_python_random_state'):
            value=state.get(key)
            if not isinstance(value,dict) or set(value)!={'version','state','gauss_next'}:
                raise ValueError('Iris Control bundle requires both Python RNG states')
            random.Random().setstate((value['version'],tuple(value['state']),value['gauss_next']))
    except (RuntimeError,TypeError,KeyError) as error:
        raise ValueError('Invalid Iris Control bundle RNG state') from error


def _optimizer(path,params):
    value=torch.load(path,map_location='cpu',weights_only=True)
    groups=value.get('_sushi_fused_group_states') if isinstance(value,dict) else None
    optimizers=groups if groups is not None else [value]
    if not isinstance(optimizers,list) or not optimizers:raise ValueError('Invalid Iris Control optimizer collection')
    actual=[]
    for optimizer in optimizers:
        if not isinstance(optimizer,dict) or not isinstance(optimizer.get('state'),dict) or not isinstance(optimizer.get('param_groups'),list):
            raise ValueError('Invalid Iris Control optimizer state')
        names=optimizer.get('_sushi_param_names')
        if not isinstance(names,list) or len(names)!=len(optimizer['param_groups']):
            raise ValueError('Iris Control optimizer requires named parameter ownership')
        _finite(optimizer['state'])
        ids=[]
        for group,owned in zip(optimizer['param_groups'],names):
            if not isinstance(group,dict) or not isinstance(group.get('params'),list) or not isinstance(owned,list) or len(owned)!=len(group['params']):
                raise ValueError('Invalid Iris Control optimizer parameter group')
            if any(not isinstance(name,str) for name in owned):raise ValueError('Invalid Iris Control optimizer parameter names')
            actual.extend(owned);ids.extend(group['params'])
        if any(type(key) is not int for key in ids) or len(set(ids))!=len(ids) or not set(optimizer['state']).issubset(ids):
            raise ValueError('Invalid Iris Control optimizer parameter IDs')
    if len(set(actual))!=len(actual) or set(actual)!=set(params):
        raise ValueError('Iris Control optimizer Control/decoder ownership disagrees')


def _contents(path,trainer,record):
    from .control_artifacts import _header
    from .conditioning_contract import validate_conditioning
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        module,spec=_header(handle,trainer.transformer,trainer.controlnet.control_dimensions)
    if spec['step']!=record['step'] or spec['epoch']!=record['epoch']:
        raise ValueError('Iris Control bundle counters disagree with weights')
    if module._iris_control_train_text_encoder is not record['train_text_encoder'] or record['train_text_encoder'] and module._iris_text_decoder_config is None:
        raise ValueError('Iris Control TE bundle requires its trained-decoder declaration')
    validate_conditioning(module,trainer.iris_3b_encoder,required=True)
    from .reference_adapters import validate_resume
    validate_resume(trainer,module._iris_reference_metadata)
    from core.training.repa import repa_enabled
    from .control_projector_artifacts import prepare_projector
    if bool(record.get('repa',False))!=repa_enabled(trainer):
        raise ValueError('Iris Control REPA selection disagrees with saved bundle')
    prepare_projector(trainer,path,record['step'],record['epoch'])
    state=json.loads(path.with_name(path.stem+'_state.json').read_text(encoding='utf-8'),object_pairs_hook=_object)
    if not isinstance(state,dict) or any(type(state.get(key)) is not int or state[key]!=record[field] for key,field in [('global_step','step'),('epoch','epoch')]):
        raise ValueError('Iris Control bundle counters disagree with training state')
    if type(state.get('iris_control_condition_seed')) is not int or state['iris_control_condition_seed']<0:
        raise ValueError('Iris Control bundle requires its conditioning seed')
    from .reference_resume import validate
    validate(trainer,state)
    _rng(state,trainer.device)
    params=_parameters(trainer)
    reference=state.get('occurrence_gradients')
    if bool(reference is not None)!=bool(record.get('gradients',False)):
        raise ValueError('Iris Control bundle pending gradients declaration disagrees')
    if reference is not None:
        from core.training.occurrence_checkpoint import validate_pending
        from core.training.concept_batch_order import ConceptOrderConfig
        concept=ConceptOrderConfig.parse(trainer.config.get('concept_batch_order'))
        if concept is None or not concept.multiplied:
            raise ValueError('Iris Control pending gradients require exposure multiplier selection')
        expected=path.stem+'_gradients.pt'
        if not isinstance(reference,dict) or reference.get('file')!=expected or reference.get('step')!=record['step']:
            raise ValueError('Invalid Iris Control pending gradient member')
        validate_pending(params,reference,path.parent/expected,
                         gas=trainer.config.get("gradient_accumulation_steps"),use_grad_scaler=bool(getattr(trainer,'use_grad_scaler',False)))
    _optimizer(path.with_name(path.stem+'_optimizer.pt'),params)
    if record['ema']:
        ema=torch.load(path.with_name(path.stem+'_ema_state.pt'),map_location='cpu',weights_only=True)
        if (not isinstance(ema,dict) or set(ema)!={'decay','shadow','step_counter'}
                or type(ema['step_counter']) is not int or ema['step_counter']<0
                or type(ema['decay']) not in (int,float) or not math.isfinite(ema['decay']) or not 0<=ema['decay']<=1
                or not isinstance(ema['shadow'],dict) or set(ema['shadow'])!=set(params)):
            raise ValueError('Invalid Iris Control EMA continuation state')
        for name,value in ema['shadow'].items():
            if not torch.is_tensor(value) or value.shape!=params[name].shape or value.dtype!=torch.float32 or not torch.isfinite(value).all():
                raise ValueError('Invalid Iris Control EMA shadow tensor')
        run,step=path.stem.rsplit('_step_',1)
        with safe_open(str(path.with_name(run+'_ema_step_'+step+'.safetensors')),framework='pt',device='cpu') as handle:
            module,spec=_header(handle,trainer.transformer,trainer.controlnet.control_dimensions)
        if spec['step']!=record['step'] or spec['epoch']!=record['epoch'] or record['train_text_encoder'] and module._iris_text_decoder_config is None:
            raise ValueError('Iris Control EMA artifact counters/component disagree')
        validate_conditioning(module,trainer.iris_3b_encoder,required=True)
        if module._iris_control_train_text_encoder is not record["train_text_encoder"]:
            raise ValueError("Iris Control EMA decoder ownership disagrees")
        validate_resume(trainer,module._iris_reference_metadata)
        prepare_projector(trainer,path.with_name(run+'_ema_step_'+step+'.safetensors'),record['step'],record['epoch'])


def validate_bundle(path,trainer):
    path=Path(path)
    manifest=bundle_path(path)
    if not manifest.is_file():raise ValueError('Iris Control TE resume requires a complete bundle receipt')
    if manifest.stat().st_size>65536:raise ValueError('Oversized Iris Control bundle receipt')
    record=json.loads(manifest.read_text(encoding='utf-8'),object_pairs_hook=_object)
    if (not isinstance(record,dict) or set(record)!={'schema_version','step','epoch','train_text_encoder','ema','files'}|({'gradients'} if record.get('schema_version') in (2,3,4) else set())|({'repa'} if record.get('schema_version') in (3,4) else set())|({'reference_images'} if record.get('schema_version')==4 else set())
            or type(record['schema_version']) is not int or record['schema_version'] not in (1,2,3,4)
            or any(type(record[key]) is not int or record[key]<0 for key in ('step','epoch'))
            or type(record['train_text_encoder']) is not bool or record['schema_version']!=4 and record['train_text_encoder'] is not True or type(record['ema']) is not bool
            or record['schema_version']==4 and record['reference_images'] is not True
            or record['schema_version'] in (2,3,4) and type(record['gradients']) is not bool
            or record['schema_version'] in (3,4) and type(record['repa']) is not bool
            or not isinstance(record['files'],dict) or set(record['files'])!=_members(path,record['ema'],record.get('gradients',False),record.get('repa',False))):
        raise ValueError('Invalid Iris Control bundle receipt')
    from .reference_adapters import enabled
    if record['train_text_encoder']!=trainer.train_text_encoder or bool(record.get('reference_images',False))!=enabled(trainer) or record['ema']!=_ema_enabled(trainer):
        raise ValueError('Iris Control TE/EMA resume selection disagrees with saved bundle')
    parent=path.parent.resolve()
    for name,expected in record['files'].items():
        member=path.parent/name
        if member.resolve().parent!=parent or not isinstance(expected,str) or re.fullmatch(r'[0-9a-f]{64}',expected) is None:
            raise ValueError('Invalid Iris Control bundle member/digest')
        if not member.is_file() or _digest(member)!=expected:
            raise ValueError('Iris Control bundle member missing or SHA-256 mismatch: '+name)
    _contents(path,trainer,record)
    return record


def publish_bundle(path,trainer,step,epoch):
    path=Path(path)
    state_path=path.with_name(path.stem+'_state.json')
    if not state_path.is_file():return False
    state=json.loads(state_path.read_text(encoding='utf-8'),object_pairs_hook=_object)
    from core.training.repa import repa_enabled
    from .reference_adapters import enabled
    reference=enabled(trainer)
    record=dict(schema_version=4 if reference else 3,step=int(step),epoch=int(epoch),train_text_encoder=trainer.train_text_encoder,
                ema=_ema_enabled(trainer),gradients=state.get('occurrence_gradients') is not None,repa=repa_enabled(trainer),files={})
    if reference:record['reference_images']=True
    names=_members(path,record['ema'],record['gradients'],record['repa'])
    if not all((path.parent/name).is_file() for name in names):return False
    _contents(path,trainer,record)
    record['files']={name:_digest(path.parent/name) for name in sorted(names)}
    manifest=bundle_path(path)
    fd,temporary=tempfile.mkstemp(prefix='.'+manifest.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as output:
            json.dump(record,output,sort_keys=True);output.flush();os.fsync(output.fileno())
        os.replace(temporary,manifest)
    finally:Path(temporary).unlink(missing_ok=True)
    return True
