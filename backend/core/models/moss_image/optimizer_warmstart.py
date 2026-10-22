"""Explicit moment-only initialization for new converted-codec Full runs."""
from pathlib import Path
import json
import math
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from .native_io_conversion import changed_parameter
from .relora import tensor_digest,file_digest
from core.models.components.native_codec_io import declaration

FORMAT='moss-optimizer-seed-v1'
KEY='moss_optimizer_warmstart'
ATTR='_moss_optimizer_warmstart_receipt'
FILENAME='moss_optimizer_seed.pt'
OPTIONS={'AdamW':('betas','eps','amsgrad','maximize'),
    'Adafactor':('eps','clip_threshold','decay_rate','beta1','scale_parameter','relative_step','warmup_init')}
DTYPES=(torch.float32,torch.float16,torch.bfloat16)


def name(value):
    for prefix in ('transformer.','unet.','transformer_original.'):
        if isinstance(value,str) and value.startswith(prefix):return 'transformer.'+value[len(prefix):]
    return value if isinstance(value,str) and value.startswith('text_encoder.') else None


def options(kind,group):
    if kind not in OPTIONS or any(key not in group for key in OPTIONS[kind]):raise ValueError('Unsupported optimizer seed algorithm/options')
    return json.loads(json.dumps({key:group[key] for key in OPTIONS[kind]},allow_nan=False))


def validate_state(kind,state,shape,settings):
    if not isinstance(state,dict):raise ValueError('Malformed optimizer seed state')
    if kind=='AdamW':
        shapes={key:shape for key in ('exp_avg','exp_avg_sq')}
        if settings['amsgrad']:shapes['max_exp_avg_sq']=shape
    else:
        shapes=({'exp_avg_sq_row':shape[:-1],'exp_avg_sq_col':shape[:-2]+shape[-1:]} if len(shape)>=2 else {'exp_avg_sq':shape})
        shapes['RMS']=()
        if settings['beta1'] is not None:shapes['exp_avg']=shape
    if set(state)!=set(shapes)|{'step'}:raise ValueError('Optimizer seed state keys do not match its algorithm')
    for key,expected in shapes.items():
        value=state[key]
        if (not torch.is_tensor(value) or tuple(value.shape)!=tuple(expected) or not value.is_floating_point()
                or value.requires_grad or not torch.isfinite(value).all()):raise ValueError('Optimizer seed moment shape/values are invalid')
    step=state['step']
    if torch.is_tensor(step):
        if step.numel()!=1 or not torch.isfinite(step).all():raise ValueError('Invalid optimizer seed age')
        step=step.item()
    if type(step) not in (int,float) or not math.isfinite(step) or step<0 or step!=int(step):raise ValueError('Invalid optimizer seed age')
    return int(step)


def contract(model):
    module=getattr(model,'latent_detail_refiner',None)
    from dataclasses import asdict
    codec=declaration(model)
    from core.models.components.target_channel_io import predicts_clean
    if predicts_clean(model):codec=dict(clean_alignment=model.vae_latent_bridge.declaration)
    return json.loads(json.dumps(dict(codec=codec,topology=getattr(model,'_residual_unet_spec',None),
        refiner=None if module is None else asdict(module.spec)),sort_keys=True))


def build(source,parts,*,cancel_check):
    from core.training.base_trainer import FUSED_GROUP_STATES_KEY
    source=Path(source);stem=source.name.split('.safetensors',1)[0]
    path=source.with_name(stem+'_optimizer.pt')
    if not path.is_file():raise ValueError('Shared optimizer conversion requires its named optimizer checkpoint')
    from core.adapters import count_quantized_linears
    if count_quantized_linears(parts['transformer']) or any(not p.is_floating_point() for p in parts['transformer'].parameters()):
        raise ValueError('Shared optimizer conversion requires floating source weights')
    try:payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    except RuntimeError:payload=torch.load(path,map_location='cpu',weights_only=True)
    states=payload.get(FUSED_GROUP_STATES_KEY,[payload])
    if not isinstance(states,list) or not states:raise ValueError('Missing named source optimizer states')
    parameters={'transformer.'+key:value for key,value in parts['transformer'].named_parameters()}
    parameters.update({'text_encoder.'+key:value for key,value in parts['text_encoder'].named_parameters()})
    from core.training.local_refiner import PARKED_KEY
    states=list(states);parked=payload.get(PARKED_KEY)
    if parked is not None:
        if not isinstance(parked,dict) or parked.get('version')!=1 or not isinstance(parked.get('entries'),dict):
            raise ValueError('Malformed parked source optimizer state')
        for label,record in parked['entries'].items():
            if not isinstance(record,dict):raise ValueError('Malformed parked optimizer parameter')
            if record.get('state') is None:continue
            canonical=name(label);parameter=parameters.get(canonical)
            if (parameter is not None and not (canonical.startswith('transformer.') and changed_parameter(canonical[len('transformer.'):]))
                    and list(parameter.shape)!=record.get('shape')):raise ValueError('Parked optimizer parameter shape differs')
            states.append(dict(_sushi_opt_class=record.get('optimizer_class'),state={0:record['state']},
                param_groups=[dict(record.get('group',{}),params=[0])],_sushi_param_names=[[label]]))
    entries={};seen=set();removed=0;kind=None;ages=[]
    for chunk in states:
        algorithm=chunk.get('_sushi_opt_class')
        if algorithm not in OPTIONS or kind is not None and kind!=algorithm:raise ValueError('Shared optimizer conversion supports matching AdamW or Adafactor only')
        kind=algorithm;groups=chunk.get('param_groups');names=chunk.get('_sushi_param_names')
        if not isinstance(groups,list) or not isinstance(names,list) or len(groups)!=len(names):raise ValueError('Shared optimizer conversion requires complete named groups')
        for group,labels in zip(groups,names):
            ids=group.get('params',[])
            if not isinstance(labels,list) or len(ids)!=len(labels) or any(not isinstance(label,str) for label in labels):raise ValueError('Malformed source optimizer names')
            settings=options(kind,group)
            for key,label in zip(ids,labels):
                cancel_check();canonical=name(label)
                if canonical in seen and canonical is not None:raise ValueError('Duplicate source optimizer name')
                if canonical is not None:seen.add(canonical)
                entry=chunk.get('state',{}).get(key)
                if canonical not in parameters or canonical.startswith('transformer.') and changed_parameter(canonical[len('transformer.'):]):
                    removed+=entry is not None;continue
                if entry is None:continue
                parameter=parameters[canonical];age=validate_state(kind,entry,tuple(parameter.shape),settings);ages.append(age)
                entries[canonical]=dict(state=entry,shape=list(parameter.shape),options=settings,
                    hashes={str(dtype):tensor_digest(parameter.to(dtype=dtype)) for dtype in DTYPES})
    if not entries or not any(ages):raise ValueError('No updated shared optimizer moments are available')
    runtime=payload.get('_sushi_training_runtime') or {}
    return dict(format=FORMAT,algorithm=kind,contract=contract(parts['transformer']),entries=entries,
        source_optimizer_sha256=file_digest(path),removed_records=removed,
        discarded_pending_gradients=len(runtime.get('gradients',{})))


def validate_seed(seed):
    fields={'format','algorithm','contract','entries','source_optimizer_sha256','removed_records','discarded_pending_gradients'}
    if (not isinstance(seed,dict) or set(seed)!=fields or seed['format']!=FORMAT or seed['algorithm'] not in OPTIONS
            or not isinstance(seed['entries'],dict) or not seed['entries']
            or any(type(seed[key]) is not int or seed[key]<0 for key in ('removed_records','discarded_pending_gradients'))
            or not isinstance(seed['source_optimizer_sha256'],str) or len(seed['source_optimizer_sha256'])!=64
            or any(c not in '0123456789abcdef' for c in seed['source_optimizer_sha256'])):
        raise ValueError('Invalid named optimizer seed')
    for label,entry in seed['entries'].items():
        if (name(label)!=label or not isinstance(label,str)
                or label.startswith('transformer.') and changed_parameter(label[len('transformer.'):])
                or not isinstance(entry,dict) or set(entry)!={'state','shape','options','hashes'}
                or not isinstance(entry['shape'],list) or any(type(value) is not int or value<1 for value in entry['shape'])
                or not isinstance(entry['hashes'],dict) or set(entry['hashes'])!={str(dtype) for dtype in DTYPES}
                or any(not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value) for value in entry['hashes'].values())):
            raise ValueError('Invalid optimizer seed parameter record')
        if options(seed['algorithm'],entry['options'])!=entry['options']:raise ValueError('Invalid optimizer seed options')
        validate_state(seed['algorithm'],entry['state'],tuple(entry['shape']),entry['options'])


def validate_config(config,method):
    path=config.get('moss_optimizer_warmstart_path',D['moss_optimizer_warmstart_path'])
    if not isinstance(path,str):raise ValueError('MOSS optimizer warmstart path must be a string')
    if not path:return
    if method not in ('full','full_finetune'):raise ValueError('MOSS optimizer warmstart requires full_finetune')
    if config.get('optimizer',D['optimizer']) not in ('adamw','adafactor'):raise ValueError('MOSS optimizer warmstart requires explicit AdamW or Adafactor')
    if config.get('blocks_to_swap',D['blocks_to_swap']):
        from .partition_offload import policy
        if policy(config,method)!='host-gradients':
            raise ValueError('MOSS optimizer warmstart requires resident or conventional host-gradient parameters')
    if config.get('optimizer_schedule_free',D['optimizer_schedule_free']):raise ValueError('MOSS optimizer warmstart requires an ordinary optimizer')



def compatible_contract(trainer,saved):
    current=contract(trainer.transformer)
    if saved==current:return False
    module=getattr(trainer.transformer,'latent_detail_refiner',None)
    fresh=(isinstance(saved,dict) and set(saved)==set(current) and saved.get('refiner') is None
        and current['refiner'] is not None and trainer.config.get('latent_refiner',D['latent_refiner'])=='attach'
        and getattr(trainer,'local_refiner_newly_attached',False) and not getattr(trainer,'_optimizer_update_step',0))
    if (not fresh or dict(saved,refiner=current['refiner'])!=current
            or any(p.grad is not None for p in module.parameters())
            or any(torch.count_nonzero(p).item() for p in module.out.parameters())):
        raise ValueError('Optimizer seed codec/topology/refiner contract differs')
    return True


def parked_plan(trainer,seed,optimizers,mapping):
    from copy import deepcopy
    model=trainer.transformer
    if getattr(model,'latent_detail_refiner',None) is None:return None,0
    groups=[group for optimizer in optimizers for group in optimizer.param_groups]
    active={id(p) for group in groups for p in group['params']}
    current=getattr(trainer,'_local_refiner_parked',None)
    if current is not None and (not isinstance(current,dict) or current.get('version')!=1 or not isinstance(current.get('entries'),dict)):
        raise ValueError('Invalid inactive optimizer ownership')
    records=dict((current or {}).get('entries',{}));kept=0
    for group in getattr(trainer,'local_refiner_parameter_recipe',()):
        for path in group['names']:
            parameter=model.get_parameter(path)
            if id(parameter) in active:continue
            label=mapping[id(parameter)];entry=seed['entries'].get(name(label));state=None
            settings=options(seed['algorithm'],optimizers[0].defaults)
            if entry is not None:
                if (entry['options']!=settings or tuple(entry['shape'])!=tuple(parameter.shape)
                        or entry['hashes'].get(str(parameter.dtype))!=tensor_digest(parameter)):
                    raise ValueError('Inactive optimizer seed parameter/options differ: '+label)
                validate_state(seed['algorithm'],entry['state'],tuple(parameter.shape),settings)
                state={key:value.detach().cpu().clone() if torch.is_tensor(value) else deepcopy(value)
                    for key,value in entry['state'].items()};kept+=1
            settings=dict(settings,weight_decay=deepcopy(optimizers[0].defaults['weight_decay']))
            for key in ('betas','eps'):
                if isinstance(settings.get(key),list):settings[key]=tuple(settings[key])
            records[label]=dict(shape=list(parameter.shape),optimizer_class=seed['algorithm'],
                group=dict(settings,component=group['component']),state=state)
    return dict(version=1,entries=records),kept


def apply(trainer,*,resuming=False):
    path=trainer.config.get('moss_optimizer_warmstart_path',D['moss_optimizer_warmstart_path'])
    if not path or resuming:return
    execution=dict(trainer.config)
    for key in ('blocks_to_swap','block_swap_h2d_only','num_optimizer_groups'):
        execution[key]=getattr(trainer,key,execution.get(key,D[key]))
    validate_config(execution,'full_finetune')
    from core.training.ops.training_method import is_full_finetune
    if not is_full_finetune(trainer):raise ValueError('Optimizer warmstart requires MOSS Full training')
    if execution['blocks_to_swap']:
        from .partition_offload import HostGradientConductor
        conductor=getattr(trainer,'layer_offload_conductor',None)
        if (not isinstance(conductor,HostGradientConductor) or getattr(conductor,'_closed',False)
                or not conductor.cpu_gradient_masters or not conductor.conventional_backward):
            raise ValueError('MOSS optimizer warmstart requires an installed host-gradient conductor')
        if any(p.device.type!='cpu' for layer in conductor.layers for p in layer.parameters() if id(p) in conductor._host_ids):
            raise ValueError('MOSS optimizer warmstart requires CPU gradient masters')
    from core.models.components.target_channel_io import predicts_clean
    if declaration(trainer.transformer) is None and not predicts_clean(trainer.transformer):
        raise ValueError('Optimizer warmstart requires plain or converted clean MOSS IO')
    if not Path(path).is_file():raise ValueError('MOSS optimizer seed file is missing')
    from .native_io_conversion import MIGRATION_ATTR
    from .clean_io_conversion import ATTR as CLEAN_ATTR
    origin_attr=CLEAN_ATTR if predicts_clean(trainer.transformer) else MIGRATION_ATTR
    origin=json.loads(getattr(trainer.transformer,origin_attr,'{}')).get('optimizer_seed')
    seed_hash=file_digest(path)
    if not isinstance(origin,dict) or origin.get('sha256')!=seed_hash:raise ValueError('Optimizer seed is not bound to this converted checkpoint')
    seed=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    validate_seed(seed)
    new_refiner=compatible_contract(trainer,seed.get('contract'))
    if new_refiner and any('latent_detail_refiner.' in label for label in seed['entries']):
        raise ValueError('New local refiner cannot receive source moments')
    from core.training.base_trainer import all_optimizers
    optimizers=all_optimizers(trainer);mapping=trainer._build_ema_param_name_map();plans=[];kept=fresh=0
    for optimizer in optimizers:
        kind=type(optimizer).__name__
        if (kind!=seed.get('algorithm') or kind not in OPTIONS
                or kind=='AdamW' and type(optimizer) is not torch.optim.AdamW
                or kind=='Adafactor' and type(optimizer).__module__!='transformers.optimization'):
            raise ValueError('Optimizer seed algorithm differs from the live optimizer')
        live=optimizer.state_dict();mapped={}
        for group,saved_group in zip(optimizer.param_groups,live['param_groups']):
            settings=options(kind,group)
            for parameter,key in zip(group['params'],saved_group['params']):
                canonical=name(mapping.get(id(parameter)))
                entry=seed['entries'].get(canonical)
                if entry is None:fresh+=1;continue
                if (entry['options']!=settings or tuple(entry['shape'])!=tuple(parameter.shape)
                        or entry['hashes'].get(str(parameter.dtype))!=tensor_digest(parameter)):
                    raise ValueError('Optimizer seed parameter/options differ: '+str(canonical))
                validate_state(kind,entry['state'],tuple(parameter.shape),settings)
                mapped[key]=entry['state'];kept+=1
        plans.append((optimizer,dict(live,state=mapped),live))
    parked,parked_count=parked_plan(trainer,seed,optimizers,mapping)
    if not kept and not parked_count:raise ValueError('Optimizer seed has no matching owned parameters')
    loaded=[]
    try:
        for optimizer,state,old in plans:
            loaded.append((optimizer,old));optimizer.load_state_dict(state)
    except BaseException:
        for optimizer,old in loaded:optimizer.load_state_dict(old)
        raise
    if parked is not None:trainer._local_refiner_parked=parked
    receipt=dict(format=FORMAT,seed_sha256=seed_hash,source_optimizer_sha256=seed['source_optimizer_sha256'],
        algorithm=seed['algorithm'],kept_records=kept,fresh_records=fresh,
        discarded_pending_gradients=seed['discarded_pending_gradients'],run_state='fresh')
    if new_refiner or parked_count:receipt.update(new_refiner=new_refiner,parked_records=parked_count)
    setattr(trainer.transformer,ATTR,receipt)
    print(f'{trainer.log_prefix} Optimizer warmstart: {kept} active and {parked_count} parked states, {fresh} fresh parameters; new run state')


def metadata(model):
    record=getattr(model,ATTR,None)
    return {} if record is None else {KEY:json.dumps(record,sort_keys=True)}


def restore(model,metadata):
    if KEY not in metadata:return
    record=json.loads(metadata[KEY])
    fields={'format','seed_sha256','source_optimizer_sha256','algorithm','kept_records','fresh_records','discarded_pending_gradients','run_state'}
    if (not isinstance(record,dict) or set(record) not in (fields,fields|{'new_refiner','parked_records'}) or record.get('format')!=FORMAT or record.get('run_state')!='fresh'
            or record.get('algorithm') not in OPTIONS
            or any(type(record.get(key)) is not int or record[key]<0 for key in ('kept_records','fresh_records','discarded_pending_gradients'))
            or any(not isinstance(record.get(key),str) or len(record[key])!=64 or any(c not in '0123456789abcdef' for c in record[key])
                for key in ('seed_sha256','source_optimizer_sha256'))):raise ValueError('Invalid MOSS optimizer warmstart receipt')
    if 'new_refiner' in record and (type(record['new_refiner']) is not bool
            or type(record['parked_records']) is not int or record['parked_records']<0):
        raise ValueError('Invalid fresh-refiner optimizer receipt')
    setattr(model,ATTR,record)


def seed_description(value):
    fields={'format','file','sha256','algorithm','records','removed_records','discarded_pending_gradients'}
    if (not isinstance(value,dict) or set(value)!=fields or value.get('format')!=FORMAT or value.get('file')!=FILENAME
            or value.get('algorithm') not in OPTIONS
            or any(type(value.get(k)) is not int or value[k]<0 for k in ('records','removed_records','discarded_pending_gradients'))
            or not isinstance(value.get('sha256'),str) or len(value['sha256'])!=64
            or any(c not in '0123456789abcdef' for c in value['sha256'])):
        raise ValueError('Invalid MOSS optimizer seed description')
    return dict(value)
