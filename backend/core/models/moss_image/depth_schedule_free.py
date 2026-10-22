"""Source validation and averaging-clock carry for MOSS depth/Full transitions."""
from copy import deepcopy
import math
from .schedule_free import GROUP_STATE,_validated_average,validate_parameter_state


def validate_source(payload,recipe,state,model,prefix,metadata):
    policy=(recipe or {}).get('schedule_free')
    groups=payload.get('param_groups',[])
    if policy is None:
        if any(group.get('schedule_free') for group in groups):raise ValueError('MOSS depth Schedule-Free source recipe is missing')
        return
    keys={'format','optimizer_beta1','optimizer_beta2','optimizer_warmup_steps','optimizer_schedule_free_r',
        'optimizer_schedule_free_weight_lr_power','optimizer_use_radam','optimizer_stochastic_rounding'}
    if (not isinstance(policy,dict) or set(policy)!=keys or type(policy['optimizer_warmup_steps']) is not int
            or policy['optimizer_warmup_steps']<0 or type(policy['optimizer_use_radam']) is not bool
            or type(policy['optimizer_stochastic_rounding']) is not bool):raise ValueError('Invalid MOSS depth Schedule-Free source policy')
    for key in ('optimizer_beta1','optimizer_beta2','optimizer_schedule_free_r','optimizer_schedule_free_weight_lr_power'):
        if type(policy[key]) not in (int,float) or not math.isfinite(policy[key]):raise ValueError('Invalid MOSS depth Schedule-Free source coefficient')
    if not 0<policy['optimizer_beta1']<1 or not 0<=policy['optimizer_beta2']<1:raise ValueError('Invalid MOSS depth Schedule-Free source betas')
    from .schedule_free_export import read_record
    record=read_record(metadata)
    if (record is None or record['weight_mode']!='training_y' or record['policy']!=policy
            or policy.get('format')!='moss-sf-group-average-train-y-preview-x-v2'
            or '_sushi_fused_group_states' in payload or payload.get('_sushi_opt_class')!='AdamW8bit_RingBuffer'
            or payload.get('train_mode') is not True):raise ValueError('MOSS depth Schedule-Free requires a named training-y source')
    for key in ('k','step_count'):
        if type(payload.get(key)) is not int or payload[key]!=state['optimizer_update_step']:
            raise ValueError('MOSS depth Schedule-Free source update counter differs')
    for key in ('weight_sum','lr_max'):
        if type(payload.get(key)) not in (int,float) or not math.isfinite(payload[key]) or payload[key]<0:
            raise ValueError('Invalid MOSS depth Schedule-Free global average')
    parameters=dict(model.named_parameters())
    expected=dict(schedule_free=True,betas=(policy['optimizer_beta1'],policy['optimizer_beta2']),
        warmup_steps=policy['optimizer_warmup_steps'],r=policy['optimizer_schedule_free_r'],
        weight_lr_power=policy['optimizer_schedule_free_weight_lr_power'],use_radam=policy['optimizer_use_radam'],
        stochastic_rounding=policy['optimizer_stochastic_rounding'])
    for names,group in zip(payload['_sushi_param_names'],groups):
        _validated_average(group.get(GROUP_STATE))
        if any(group.get(key)!=value or isinstance(value,bool) and type(group.get(key)) is not bool for key,value in expected.items()):
            raise ValueError('MOSS depth Schedule-Free source group policy differs')
        if type(group.get('use_8bit')) is not bool:raise ValueError('Invalid MOSS depth Schedule-Free state precision')
        for name,number in zip(names,group['params']):
            parameter=parameters.get(name[len(prefix):]) if name.startswith(prefix) else None
            validate_parameter_state(payload['state'].get(number),parameter,use_8bit=group['use_8bit'],match_dtype=False)


def prepare(trainer,payload,updates):
    from .depth_resume import _owners
    owners,_=_owners(payload)
    if payload.get('k')!=updates or payload.get('step_count')!=updates:raise ValueError('MOSS depth Schedule-Free runtime update counter differs')
    optimizer=trainer.optimizer;names=trainer._build_ema_param_name_map()
    source={name:(index,number) for index,(paths,group) in enumerate(zip(payload['_sushi_param_names'],payload['param_groups']))
        for name,number in zip(paths,group['params'])}
    live=optimizer.state_dict();groups=[];states={};paths=[];seen=set()
    live_names={names[id(p)] for group in optimizer.param_groups for p in group['params']}
    if set(owners)!=live_names:raise ValueError('MOSS depth Schedule-Free runtime ownership differs')
    if len(live['param_groups'])!=len(payload['param_groups']):raise ValueError('MOSS depth Schedule-Free group count differs')
    for group,parameters in zip(live['param_groups'],optimizer.param_groups):
        current=[names[id(parameter)] for parameter in parameters['params']]
        indices={source[name][0] for name in current}
        if len(indices)!=1:raise ValueError('MOSS depth Schedule-Free cannot merge averaging groups')
        index=next(iter(indices))
        if index in seen:raise ValueError('MOSS depth Schedule-Free cannot split an averaging group')
        seen.add(index);saved=deepcopy(payload['param_groups'][index]);saved['params']=group['params'];groups.append(saved);paths.append(current)
        for name,number in zip(current,group['params']):
            old=source[name][1]
            if old in payload['state']:states[number]=payload['state'][old]
    payload.update(state=states,param_groups=groups,_sushi_param_names=paths)



def prepare_transition(trainer,payload,updates,shapes):
    from core.rewiring.transition import branch_name,model_receipt,prepare_optimizer
    from .depth_resume import _owners
    model=getattr(trainer.transformer,'module',trainer.transformer)
    previous=getattr(model,'local_refiner_saved_mode',None)
    if (model_receipt(trainer).get('moss_refiner') is not None and previous is not None
            and previous!=getattr(model,'local_refiner_training_mode',previous)):
        raise ValueError('MOSS Schedule-Free structure transitions cannot change refiner ownership mode')
    _owners(payload);optimizer=trainer.optimizer
    if (type(updates) is not int or updates<0 or payload.get('k')!=updates
            or payload.get('step_count')!=updates or payload.get('train_mode') is not True):
        raise ValueError('MOSS Schedule-Free transition requires its saved training-y update boundary')
    for key in ('weight_sum','lr_max'):
        if type(payload.get(key)) not in (int,float) or not math.isfinite(payload[key]) or payload[key]<0:
            raise ValueError('MOSS Schedule-Free transition global average is invalid')
    names=trainer._build_ema_param_name_map()
    live={names[id(p)]:p for group in optimizer.param_groups for p in group['params']}
    from core.training.local_refiner import _resize_names
    resized=_resize_names(trainer,names)
    for index,group in enumerate(payload['param_groups']):
        _validated_average(group.get(GROUP_STATE))
        if type(group.get('use_8bit')) is not bool:raise ValueError('Invalid MOSS Schedule-Free source state precision')
        for name,number in zip(payload['_sushi_param_names'][index],group['params']):
            row=payload['state'].get(number);parameter=live.get(name)
            shape=resized.get(name)
            if shape is None:shape=shapes.get(name) if branch_name(name) else None
            if shape is None and parameter is not None:shape=list(parameter.shape)
            if shape is None:raise ValueError('MOSS Schedule-Free transition is missing source tensor geometry')
            shape=list(shape)
            validate_parameter_state(row,None,use_8bit=group['use_8bit'])
            if row and (row['z'].numel()!=math.prod(shape) or not row['is_8bit'] and list(row['z'].shape)!=shape):
                raise ValueError('MOSS Schedule-Free transition source tensor shape differs')
    prepared=prepare_optimizer(trainer,[optimizer],[payload])[0]
    source={name:(index,number) for index,(paths,group) in enumerate(zip(prepared['_sushi_param_names'],prepared['param_groups']))
        for name,number in zip(paths,group['params'])}
    if len(optimizer.param_groups)!=len(prepared['param_groups']):
        raise ValueError('MOSS Schedule-Free transition cannot change averaging group count')
    state=optimizer.state_dict();groups=[];paths=[];states={};seen=set();mapping=[]
    for group,parameters in zip(state['param_groups'],optimizer.param_groups):
        current=[names[id(p)] for p in parameters['params']]
        indices={source[name][0] for name in current if name in source}
        if len(indices)!=1:raise ValueError('MOSS Schedule-Free transition cannot merge or invent averaging groups')
        index=next(iter(indices))
        if index in seen:raise ValueError('MOSS Schedule-Free transition cannot split an averaging group')
        seen.add(index);saved=deepcopy(prepared['param_groups'][index]);saved['params']=group['params'];groups.append(saved);paths.append(current);mapping.append(index)
        for name,number in zip(current,group['params']):
            previous=source.get(name)
            if previous is not None and previous[1] in prepared['state']:states[number]=prepared['state'][previous[1]]
    receipt=model_receipt(trainer)
    receipt['schedule_free']=dict(group_sources=mapping,reset_moments=list(receipt['optimizer']['reset_moments']),
        removed_records=receipt['optimizer']['removed_records'],fresh_records=receipt['optimizer']['fresh_records'])
    payload.update(state=states,param_groups=groups,_sushi_param_names=paths)
