"""Explicit MOSS ConvRot modes and their saved base-function contract."""
import json
from copy import deepcopy
import torch
from core.models.common.convrot_int8_linear import ConvRotInt8Linear

KEY='moss_convrot_base_forward'
FORMAT='moss-convrot-base-v1'
MODES={'auto','dequant','transient_bf16','cached_bf16','prefetch_bf16'}
OPTIMIZED=MODES-{'auto','dequant'}
BLOCK_GROUPS=('text_embedder.blocks','layers')


def full_refiner_scope(config,method):
    from api.param_defaults import TRAINING_DEFAULTS as D
    from .local_refiner import effective_training_mode
    return (method in ('full','full_finetune') and config.get('train_unet',D['train_unet']) is True
        and config.get('latent_refiner',D['latent_refiner']) in ('attach','inherit')
        and effective_training_mode(config)=='refiner_only')


def settings(config,method):
    from api.param_defaults import TRAINING_DEFAULTS as D
    mode=config.get('qwen_convrot_training_forward',D['qwen_convrot_training_forward'])
    blocks=config.get('qwen_convrot_backward_cache_blocks',D['qwen_convrot_backward_cache_blocks'])
    depth=config.get('qwen_convrot_backward_prefetch_depth',D['qwen_convrot_backward_prefetch_depth'])
    if not isinstance(mode,str) or mode not in MODES:raise ValueError('Invalid MOSS ConvRot training forward mode')
    if type(blocks) is not int or not 1<=blocks<=8:raise ValueError('MOSS ConvRot cache blocks must be an integer in [1,8]')
    if type(depth) is not int or not 0<=depth<blocks:raise ValueError('MOSS ConvRot prefetch depth must be an integer smaller than cache blocks')
    if mode!='auto' and method not in ('lora','controlnet') and not full_refiner_scope(config,method):
        raise ValueError('MOSS ConvRot execution overrides require LoRA, Control or frozen refiner-only Full')
    if mode in OPTIMIZED:
        if any(config.get(key,D[key])!='bf16' for key in ('weight_dtype','training_dtype')):
            raise ValueError('MOSS optimized ConvRot training requires BF16 weight and training dtype')
        if config.get('blocks_to_swap',D['blocks_to_swap']) and mode in ('cached_bf16','prefetch_bf16'):
            raise ValueError('MOSS cached ConvRot backward cannot combine with Block Swap')
    return mode,blocks,depth


def packed(model):
    from core.adapters.composite import named_modules_outside_adapters,is_adapter_covered
    result={}
    for path,module in named_modules_outside_adapters(model):
        base=module.original_module if is_adapter_covered(module) else module
        if type(base) is ConvRotInt8Linear:result[path]=base
    return result


def read_record(metadata):
    if KEY not in metadata:return None
    try:
        record=json.loads(metadata[KEY])
        if (not isinstance(record,dict) or set(record)!={'format','base_function','targets'} or record['format']!=FORMAT
                or record['base_function'] not in ('dequantized','convrot_bf16')
                or not isinstance(record['targets'],list) or not record['targets']
                or any(not isinstance(p,str) or not p or any(not part for part in p.split('.')) for p in record['targets'])
                or len(set(record['targets']))!=len(record['targets'])):raise ValueError()
    except (TypeError,ValueError,KeyError) as exc:raise ValueError('Invalid MOSS ConvRot base-forward declaration') from exc
    return record


def _enable_prefetch(model):
    from core.models.common.quantized_frozen_training import enable_frozen_training_prefetch_backward
    blocks,depth=model._moss_convrot_cache_config
    count,size,cache=enable_frozen_training_prefetch_backward(model,dtype=torch.bfloat16,
        cache_blocks=blocks,prefetch_depth=depth,block_groups=BLOCK_GROUPS,label='MOSS explicit ConvRot')
    if not count:raise ValueError('MOSS optimized ConvRot mode found no eligible frozen layers')
    model._moss_convrot_cache=cache
    model._moss_convrot_report['backward_cache_bytes']=size
    return count


def _ensure_prefetch(model,args):
    if torch.is_grad_enabled() and getattr(model,'_moss_convrot_cache',None) is None:_enable_prefetch(model)


def release_cache(model,device):
    if torch.device(device).type!='cpu':return
    cache=getattr(model,'_moss_convrot_cache',None)
    if cache is None:return
    cache.stream.synchronize()
    for child in packed(model).values():
        if getattr(child,'_frozen_training_prefetch_cache',None) is cache:child._frozen_training_prefetch_cache=None
    model._moss_convrot_cache=None


def _require_bf16(module,args):
    if not args or args[0].dtype!=torch.bfloat16:raise ValueError('MOSS optimized ConvRot requires BF16 activations')


def configure_training(trainer):
    from .partition_offload import trainer_method
    method=trainer_method(trainer)
    mode,blocks,depth=settings(trainer.config,method)
    model=trainer.transformer
    source=getattr(model,'_moss_source_convrot_record',None)
    if (mode=='auto' and source is not None and getattr(model,'_moss_dit_execution',None) is not None
            and not (source['base_function']=='dequantized' and method in ('full','full_finetune') and not full_refiner_scope(trainer.config,method))):
        mode='transient_bf16' if source['base_function']=='convrot_bf16' else 'dequant'
        _,blocks,depth=settings(dict(trainer.config,qwen_convrot_training_forward=mode),method)
    if getattr(trainer.transformer,'_moss_convrot_report',None) is not None:
        raise ValueError('Reload the MOSS model before changing its ConvRot execution policy')
    trainer.moss_convrot_report=None
    if mode=='auto':return None
    layers=packed(model)
    full=method in ('full','full_finetune')
    if full and (not full_refiner_scope(trainer.config,method) or getattr(model,'local_refiner_training_mode',None)!='refiner_only'
            or getattr(model,'latent_detail_refiner',None) is None
            or any(p.requires_grad for name,p in model.named_parameters() if not name.startswith('latent_detail_refiner.'))):
        raise ValueError('MOSS Full ConvRot requires a frozen DiT and refiner_only ownership')
    if mode in OPTIMIZED and (not layers or torch.device(trainer.device).type!='cuda'
            or trainer.weight_dtype!=torch.bfloat16 or trainer.training_dtype!=torch.bfloat16):
        raise ValueError('MOSS optimized ConvRot training requires packed DiT weights, CUDA and BF16')
    for path,child in layers.items():
        if list(child.parameters(recurse=False)) or any(t.requires_grad for t in child.buffers(recurse=False)):
            raise ValueError('MOSS ConvRot base must remain frozen: '+path)
    for handle in getattr(model,'_moss_saved_convrot_activation_hooks',[]):handle.remove()
    model._moss_saved_convrot_activation_hooks=[]
    record=None if not layers else dict(format=FORMAT,base_function='dequantized' if mode=='dequant' else 'convrot_bf16',targets=sorted(layers))
    report=dict(mode=mode,record=record,eligible_layers=len(layers),backward_cache_bytes=0)
    trainer.moss_convrot_report=report;model._moss_convrot_report=report
    for child in layers.values():
        child._force_dequant=mode=='dequant'
        child._frozen_training_cached_backward=False;child._frozen_training_prefetch_backward=False
    if mode=='dequant':
        if full:
            from .execution import FORMAT as DECODED
            if layers:model._moss_dit_execution=dict(format=DECODED,targets=sorted(layers))
            else:model.__dict__.pop('_moss_dit_execution',None)
        return report
    # An explicit override replaces a decoded checkpoint's inherited execution.
    model.__dict__.pop('_moss_dit_execution',None)
    model._moss_convrot_activation_hooks=[child.register_forward_pre_hook(_require_bf16) for child in layers.values()]
    model.to(device=trainer.device)
    from core.models.common import quantized_frozen_training as shared
    if mode=='transient_bf16':count=shared.enable_frozen_training_fused(model,label='MOSS explicit ConvRot')
    elif mode=='cached_bf16':
        count,size=shared.enable_frozen_training_cached_backward(model,dtype=torch.bfloat16,label='MOSS explicit ConvRot')
        report['backward_cache_bytes']=size
    else:
        model._moss_convrot_cache_config=(blocks,depth)
        count=_enable_prefetch(model)
        model._moss_convrot_cache_hook=model.register_forward_pre_hook(_ensure_prefetch)
    if not count:raise ValueError('MOSS optimized ConvRot mode found no eligible frozen layers')
    if full:
        from .execution import OPTIMIZED_FORMAT
        model._moss_dit_execution=dict(format=OPTIMIZED_FORMAT,targets=sorted(layers))
    return report


def refiner_execution(model):
    report=getattr(model,'_moss_convrot_report',None)
    if not isinstance(report,dict) or not isinstance(report.get('mode'),str) or report['mode'] not in OPTIMIZED:return False
    try:record=read_record({KEY:json.dumps(report.get('record'))})
    except (TypeError,ValueError) as exc:
        raise ValueError('Invalid MOSS frozen-refiner optimized ConvRot declaration') from exc
    layers=packed(model);mode=report['mode']
    if record['base_function']!='convrot_bf16' or set(record['targets'])!=set(layers):
        raise ValueError('MOSS frozen-refiner optimized ConvRot targets/function changed')
    for path,child in layers.items():
        if (child.compute_dtype!=torch.bfloat16 or child._force_dequant or child._frozen_training_fused is not True
                or child._frozen_training_cached_backward!=(mode=='cached_bf16')
                or child._frozen_training_prefetch_backward!=(mode=='prefetch_bf16')):
            raise ValueError('MOSS frozen-refiner optimized ConvRot execution changed: '+path)
    return True


def checkpoint_metadata(trainer):
    report=getattr(trainer,'moss_convrot_report',None)
    return {} if not report or report['record'] is None else {KEY:json.dumps(report['record'],sort_keys=True)}


def validate_resume(trainer,metadata):
    expected=read_record(checkpoint_metadata(trainer));actual=read_record(metadata)
    if expected!=actual:raise ValueError('MOSS LoRA resume ConvRot base-forward contract differs from this run')


def validate_generation(files,model):
    from .vision_adapters import KEY as VISUAL,read as read_visual
    layers=packed(model);functions=set()
    for file in files:
        if VISUAL in file.metadata and file.strength and (file.apply_to_unet or file.apply_to_text_encoder):
            visual=read_visual(file.metadata)
            if set(visual['execution_targets']).intersection(layers):functions.add('dequantized')
        record=read_record(file.metadata)
        if record is None:continue
        if set(record['targets'])!=set(layers):raise ValueError('MOSS ConvRot base-forward targets differ from the loaded packed DiT')
        if record['base_function']=='convrot_bf16' and any(child.compute_dtype!=torch.bfloat16 for child in layers.values()):
            raise ValueError('MOSS ConvRot-forward adapter requires a BF16 packed base')
        functions.add(record['base_function'])
    if len(functions)>1 or functions=={'convrot_bf16'} and any(file.metadata.get('moss_relora_materialization') for file in files):
        raise ValueError('MOSS adapters request conflicting ConvRot base functions')


def install_generation(session,files,model):
    from core.adapters.composite import CompositeAdapterLayer,get_module_slot
    installed=[];entries=[]
    def restore():
        for parent,slot,composite,key in reversed(installed):
            composite.remove_base_execution(key)
            if not len(composite) and not composite._base_execution_requests and get_module_slot(parent,slot) is composite:composite.detach(parent,slot)
        owned=getattr(model,'_moss_convrot_generation',[])
        model._moss_convrot_generation=[entry for entry in owned if all(entry is not item for item in entries)]
    try:
        for file in files:
            record=read_record(file.metadata)
            if record is None:continue
            entry=dict(record=record,artifact=file.name)
            entries.append(entry)
            for path in record['targets']:
                parent_path,slot=path.rsplit('.',1);parent=model.get_submodule(parent_path)
                composite=CompositeAdapterLayer.attach(parent,slot)
                key=f'moss-convrot:{id(session)}:{file.branch_name}'
                composite.add_base_execution(key,record['base_function'],lambda file=file:session.file_active(file))
                installed.append((parent,slot,composite,key))
    except BaseException:
        restore();raise
    model._moss_convrot_generation=[*getattr(model,'_moss_convrot_generation',[]),*entries]
    return restore


def describe(model):
    declared=[dict(artifact=entry['artifact'],base_function=entry['record']['base_function'],target_count=len(entry['record']['targets']))
        for entry in getattr(model,'_moss_convrot_generation',[])]
    training=getattr(model,'_moss_convrot_report',None)
    if not declared and not training:return None
    return dict(format='moss-convrot-receipt-v1',declared_adapters=declared,
        training=None if not training else {key:deepcopy(training[key]) for key in ('mode','eligible_layers','backward_cache_bytes')})
