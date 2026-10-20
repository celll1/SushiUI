"""Training-only image routing and stochastic depth for native MOSS joint blocks."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch
from api.param_defaults import TRAINING_DEFAULTS as D
from core.training.token_routing import select_kept_indices, gather_tokens, scatter_tokens
from core.training.block_dropout import compute_skip_mask

_ACTIVE = ContextVar('moss_training_depth', default=None)
_FOLD_BASE = ContextVar('moss_fold_base_call',default=None)


def validate(config, depth=None):
    enabled = config.get('tread_enable', D['tread_enable'])
    if type(enabled) is not bool:
        raise ValueError('MOSS tread_enable must be boolean')
    folded = config.get('blockskip_enable',D['blockskip_enable'])
    if type(folded) is not bool:
        raise ValueError('MOSS blockskip_enable must be boolean')
    rate = config.get('block_skip_rate', D['block_skip_rate'])
    if isinstance(rate, bool) or not isinstance(rate, (int,float)) or not math.isfinite(rate) or not 0 <= rate <= .35:
        raise ValueError('MOSS block_skip_rate must be finite in [0,0.35]')
    if folded:
        front,back = (config.get(key,D[key]) for key in ('blockskip_front','blockskip_back'))
        if any(type(value) is not int or value<0 for value in (front,back)) or depth is not None and front+back>=depth:
            raise ValueError('MOSS blockskip_front/back must leave at least one middle joint block')
        if enabled or rate:
            raise ValueError('MOSS DiT-BlockSkip cannot combine with TREAD or stochastic depth')
    if enabled:
        ratio = config.get('tread_drop_ratio', D['tread_drop_ratio'])
        if isinstance(ratio, bool) or not isinstance(ratio, (int,float)) or not math.isfinite(ratio) or not 0 <= ratio < 1:
            raise ValueError('MOSS tread_drop_ratio must be finite in [0,1)')
    for active, start_key, end_key in ((enabled,'tread_start_block','tread_end_block'),
            (rate>0,'block_skip_protect_start','block_skip_protect_end')):
        if not active:
            continue
        start, end = (config.get(key,D[key]) for key in (start_key,end_key))
        if type(start) is not int or type(end) is not int or not 0 <= start <= end or enabled and start_key=='tread_start_block' and start==end or depth is not None and end>depth:
            raise ValueError(f'MOSS {start_key}/{end_key} must describe a valid native block span')
    if depth is not None and config.get('repa_enable',D['repa_enable']):
        from types import SimpleNamespace
        from core.training.repa import resolve_align_depth, assert_repa_depth_compatible
        route = {name:config.get('tread_'+name,D['tread_'+name]) for name in ('start_block','end_block')} if enabled else None
        stochastic = dict(skip_rate=rate,protect_start=config.get('block_skip_protect_start',D['block_skip_protect_start']),
            protect_end=config.get('block_skip_protect_end',D['block_skip_protect_end'])) if rate else None
        assert_repa_depth_compatible(SimpleNamespace(tread_config=route,blockskip_config=dict(front=front,back=back) if folded else None,block_skip_config=stochastic),
            resolve_align_depth(config.get('repa_align_depth',D['repa_align_depth']),depth),depth)
    return enabled or rate > 0 or folded


@contextmanager
def training_forward(trainer):
    config = getattr(trainer,'config',{})
    if getattr(trainer.transformer,'_block_operators',None) and config.get('tread_enable',D['tread_enable']) and config.get('tread_drop_ratio',D['tread_drop_ratio'])>0:
        raise ValueError('MOSS spatial operators require complete image grids; active TREAD is unsupported')
    if not validate(config):
        yield
        return
    model = getattr(trainer.transformer, 'module', trainer.transformer)
    validate(config,len(model.layers))
    if getattr(trainer,'blocks_to_swap',0):
        from .partition_offload import depth_streaming,trainer_method
        conductor=getattr(model,'_layer_offload_conductor',None)
        streaming_config=dict(config,blocks_to_swap=trainer.blocks_to_swap)
        if not depth_streaming(streaming_config,trainer_method(trainer)) or not getattr(conductor,'conventional_backward',False):
            raise ValueError('MOSS training depth transforms require an installed conventional conductor')
    route = config.get('tread_enable',D['tread_enable'])
    ratio = config.get('tread_drop_ratio',D['tread_drop_ratio']) if route else 0
    start = config.get('tread_start_block',D['tread_start_block']) if route else 0
    end = config.get('tread_end_block',D['tread_end_block']) if route else 0
    rate = config.get('block_skip_rate',D['block_skip_rate'])
    state = dict(model=model,start=start,end=end,ratio=ratio,rate=rate,
        folded=(config.get('blockskip_front',D['blockskip_front']),config.get('blockskip_back',D['blockskip_back'])) if config.get('blockskip_enable',D['blockskip_enable']) else None,
        protect_start=config.get('block_skip_protect_start',D['block_skip_protect_start']),
        protect_end=config.get('block_skip_protect_end',D['block_skip_protect_end']),
        drop=None,eligible=None,indices=None,count=None,unet_root=None,unet_indices=None)
    token = _ACTIVE.set(state)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def prepare_decisions(state,depth,count,device):
    if state['count'] is not None and count != state['count']:
        raise ValueError('MOSS routing requires a common image grid across the batch')
    state['count']=count
    ratio=state['ratio'] if count>1 else 0
    if state['drop'] is None:
        state['drop'],eligible=compute_skip_mask(depth,state['rate'],state['protect_start'],state['protect_end'],device,
            exclude=set(range(state['start'],state['end'])) if ratio else None)
        state['eligible']=set(eligible)
    if ratio and state['indices'] is None:state['indices']=select_kept_indices(count,ratio,device)
    return ratio


def training_body_active(model):
    # Refiner-only training freezes/evaluates the DiT but still uses its depth plan.
    module=getattr(model,'latent_detail_refiner',None)
    return model.training or (module is not None and module.training
        and getattr(model,'local_refiner_training_mode',None)=='refiner_only')


def partition_state(model,height,width,device):
    state=_ACTIVE.get()
    if state is None or state['model'] is not model or not training_body_active(model):return None
    copied=dict(state,drop=None,eligible=None,indices=None,count=None,unet_root=None,unet_indices=None)
    if getattr(model,'_residual_unet_spec',None) is not None and copied['end']:
        prepare_unet_decisions(copied,model,height,width,device)
    elif not copied['folded'] or not any(copied['folded']):prepare_decisions(copied,len(model.layers),height*width,device)
    return copied


@contextmanager
def partition_context(state):
    token=_ACTIVE.set(state)
    try:yield
    finally:_ACTIVE.reset(token)


def unet_grids(model,height,width):
    from .partition import token_shape
    root=token_shape(model,height,width)
    sizes={None:root};grids=[root]
    for region in model._residual_unet_spec['regions']:
        h,w=sizes[region['parent']];dh,dw=region['down_factor']
        if h%dh or w%dw:raise ValueError('MOSS routing grids must align to U-Net downsampling')
        current=(h//dh,w//dw);sizes[region['id']]=current
        if current not in grids:grids.append(current)
    return grids


def prepare_unet_decisions(state,model,height,width,device):
    root=(height,width)
    if state['unet_root'] is not None:
        if state['unet_root']!=root:raise ValueError('MOSS U-Net routing requires a common external grid')
        return
    grids=unet_grids(model,height,width);ratio=state['ratio']
    routed=ratio and any(h*w>1 for h,w in grids)
    state['drop'],eligible=compute_skip_mask(len(model.layers),state['rate'],state['protect_start'],state['protect_end'],device,
        exclude=set(range(state['start'],state['end'])) if routed else None)
    state['eligible']=set(eligible)
    state['unet_indices']={(h,w):select_kept_indices(h*w,ratio,device) if ratio and h*w>1 else None for h,w in grids}
    state['unet_root']=root


def unet_kept(state,index,height,width):
    if state is None or not state['ratio'] or not state['start']<=index<state['end']:return None
    key=(height,width)
    if state['unet_indices'] is None or key not in state['unet_indices']:
        raise ValueError('MOSS U-Net routing reached an undeclared replay grid')
    return state['unet_indices'][key]


def unet_routing_recipe(config,model):
    spec=getattr(model,'_residual_unet_spec',None)
    if spec is None or not config.get('tread_enable',D['tread_enable']):return None
    return dict(format='moss-unet-routing-v1',topology=spec,
        plans='shared-batch-per-grid-in-first-topology-order-before-checkpoints',
        transport='scatter-after-each-joint-block-before-dense-structural-operators',
        positions='gather-current-dense-rotary-rows')


def unet_state(model,height,width,device):
    state=_ACTIVE.get()
    if state is None or state['model'] is not model or not training_body_active(model):return None
    if state['folded'] is not None:return state
    if state['end']:prepare_unet_decisions(state,model,height,width,device)
    elif state['drop'] is None:prepare_decisions(state,len(model.layers),height*width,device)
    return state


def fold_base_active(model):
    return _FOLD_BASE.get() is model


def unet_folded_recipe(config,model):
    spec=getattr(model,'_residual_unet_spec',None)
    if spec is None or not config.get('blockskip_enable',D['blockskip_enable']):return None
    return dict(format='moss-unet-folded-v1',topology=spec,base_values='dense-teacher',
        surrogate='identity-joint-jacobians-with-live-dense-structural-operators',
        no_grad='single-dense-pass',zero_spans='single-pass-no-op',refiner='once-after-corrected-base-and-features')


def folded_unet_base(model,call,features,*,skip_layers=None,control=None,nag=None):
    state=_ACTIVE.get()
    if (state is None or state['model'] is not model or not training_body_active(model)
            or getattr(model,'_residual_unet_spec',None) is None or not state['folded'] or not any(state['folded'])):
        return None
    if skip_layers or nag is not None:
        raise ValueError('MOSS U-Net folded BlockSkip cannot share guidance attention overrides')
    from .repa import suspended
    permitted=_FOLD_BASE.set(model)
    try:
        if not torch.is_grad_enabled():
            token=_ACTIVE.set(None)
            try:return call(features)
            finally:_ACTIVE.reset(token)
        teacher_features=[] if features is not None else None
        token=_ACTIVE.set(None)
        try:
            with suspended(),torch.no_grad():teacher=call(teacher_features)
        finally:_ACTIVE.reset(token)
        surrogate_features=[] if features is not None else None
        surrogate=call(surrogate_features)
        if features is not None:
            if len(teacher_features)!=len(surrogate_features):raise ValueError('MOSS folded base feature batch differs')
            features.extend(t+(g-g.detach()) for t,g in zip(teacher_features,surrogate_features))
        return teacher+(surrogate-surrogate.detach())
    finally:_FOLD_BASE.reset(permitted)


def unet_recipe(config,model):
    spec=getattr(model,'_residual_unet_spec',None)
    if spec is None or not config.get('block_skip_rate',D['block_skip_rate']):return None
    return dict(format='moss-unet-stochastic-v1',topology=spec,
        mask='shared-batch-per-block-index-across-resolution-and-teacher-replay',
        replay='captured-before-body-checkpoints')


def run(model, value, rope, modulation, height, width, *, sample, skip_layers, layer_kwargs, control=None, control_features=None, control_strength=1.):
    state = _ACTIVE.get()
    if state is None or state['model'] is not model or not training_body_active(model):
        return None
    if skip_layers or set(layer_kwargs)-{'operator_grid','operator_caption_copies'}:
        raise ValueError('MOSS training depth transforms cannot share guidance/attention overrides')
    layer_kwargs=layer_kwargs if getattr(model,'_block_operators',None) else {}
    if state['folded'] and any(state['folded']):
        return run_folded(model,value,rope,modulation,height,width,sample=sample,spans=state['folded'],
            control=control,control_features=control_features,control_strength=control_strength,layer_kwargs=layer_kwargs)
    if control_features is not None and control_strength:
        return run_control(model,value,rope,modulation,height,width,state,sample,control,control_features,control_strength,layer_kwargs)
    count = height*width
    ratio = prepare_decisions(state,len(model.layers),count,value.device)
    kept = state['indices']
    full = None
    current_rope = rope
    for index, layer in enumerate(model.layers):
        if ratio and index == state['start']:
            full = value
            joint_indices = torch.cat((kept,torch.arange(count,value.shape[1],device=value.device)))
            value = gather_tokens(value,joint_indices)
            current_rope = rope.index_select(1,joint_indices)
        if not state['drop'][index]:
            before = value
            if model._should_checkpoint_block(index):
                from .checkpointing import checkpoint
                from .block_offload import checkpoint_context
                value = checkpoint(model,layer,value,current_rope,modulation,use_reentrant=False,**layer_kwargs,**checkpoint_context(model))
            else:
                value = layer(value,current_rope,modulation,**layer_kwargs)
            if index in state['eligible'] and state['rate']:
                value = before+(value-before)/(1-state['rate'])
        if ratio and index == state['end']-1:
            value = scatter_tokens(full,value,joint_indices)
            current_rope = rope
        if not state['drop'][index]:
            from .repa import record
            if not ratio or not state['start'] <= index < state['end']:
                record(model,sample,index,value,height,width)
    return value


def recipe(config):
    if not validate(config):
        return None
    value=dict(format='moss-training-depth-v1', **{key:config.get(key,D[key]) for key in (
        'tread_enable','tread_drop_ratio','tread_start_block','tread_end_block',
        'block_skip_rate','block_skip_protect_start','block_skip_protect_end')})
    if config.get('blockskip_enable',D['blockskip_enable']):
        value.update(format='moss-training-depth-v2',**{key:config.get(key,D[key]) for key in ('blockskip_enable','blockskip_front','blockskip_back')})
    return value


def run_folded(model, initial, rope, modulation, height, width, *, sample, spans, control=None, control_features=None, control_strength=1.,layer_kwargs=None):
    layer_kwargs=layer_kwargs or {}
    lo,back=spans
    hi=len(model.layers)-back
    with torch.no_grad():
        teacher=initial
        low=initial.detach() if lo==0 else None
        high=None
        for index,layer in enumerate(model.layers):
            if control_features is not None and control_strength:
                teacher=control.apply_block(teacher,control_features,index,height,width,control_strength)
            teacher=layer(teacher,rope,modulation,**layer_kwargs)
            if index+1==lo:low=teacher
            if index+1==hi:high=teacher
        final=teacher
    # Zero-valued differences preserve boundary values and identity transport gradients.
    value=(initial-initial.detach())+low
    for index in range(lo,hi):
        if control_features is not None and control_strength:
            value=control.apply_block(value,control_features,index,height,width,control_strength)
        layer=model.layers[index]
        if model._should_checkpoint_block(index):
            from .checkpointing import checkpoint
            from .block_offload import checkpoint_context
            value=checkpoint(model,layer,value,rope,modulation,use_reentrant=False,**layer_kwargs,**checkpoint_context(model))
        else:
            value=layer(value,rope,modulation,**layer_kwargs)
        from .repa import record
        record(model,sample,index,value,height,width)
    return (value-high)+final


def trainable_block_span(trainer):
    config=getattr(trainer,'config',{})
    if not config.get('blockskip_enable',D['blockskip_enable']):return None
    model=getattr(trainer.transformer,'module',trainer.transformer)
    validate(config,len(model.layers))
    return config.get('blockskip_front',D['blockskip_front']),len(model.layers)-config.get('blockskip_back',D['blockskip_back'])


def adapter_target_allowed(trainer,path):
    span=trainable_block_span(trainer)
    if span is None or not path.startswith('layers.'):return True
    return span[0]<=int(path.split('.')[1])<span[1]


def freeze_skipped_blocks(trainer):
    span=trainable_block_span(trainer)
    if span is None:return
    for index,layer in enumerate(trainer.transformer.layers):
        if not span[0]<=index<span[1]:layer.requires_grad_(False)


def run_control(model,value,rope,modulation,height,width,state,sample,control,features,strength,layer_kwargs):
    count=height*width
    ratio=prepare_decisions(state,len(model.layers),count,value.device)
    value=control_backward_input(value,state)
    for index,layer in enumerate(model.layers):
        if state['drop'][index]:continue
        before=value
        value=control.apply_block(value,features,index,height,width,strength)
        full=value;current_rope=rope
        routed=ratio and state['start']<=index<state['end']
        if routed:
            indices=torch.cat((state['indices'],torch.arange(count,value.shape[1],device=value.device)))
            value=gather_tokens(value,indices);current_rope=rope.index_select(1,indices)
        if model._should_checkpoint_block(index):
            from .checkpointing import checkpoint
            from .block_offload import checkpoint_context
            value=checkpoint(model,layer,value,current_rope,modulation,use_reentrant=False,**layer_kwargs,**checkpoint_context(model))
        else:value=layer(value,current_rope,modulation,**layer_kwargs)
        if routed:value=scatter_tokens(full,value,indices)
        if index in state['eligible'] and state['rate']:value=before+(value-before)/(1-state['rate'])
        if not routed:
            from .repa import record
            record(model,sample,index,value,height,width)
    return value


def control_backward_input(value,state):
    # An all-dropped frozen body still needs backward, without fabricated owner gradients.
    if (torch.is_grad_enabled() and state is not None and state['drop'] is not None
            and all(state['drop']) and not value.requires_grad):
        return value.detach().requires_grad_(True)
    return value
