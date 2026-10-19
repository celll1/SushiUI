"""Compile pure MOSS block math while retaining eager structural orchestration."""
from api.param_defaults import TRAINING_DEFAULTS as D

MODES={'off','default','reduce-overhead','max-autotune','max-autotune-no-cudagraphs'}


def settings(config,method):
    mode=config.get('torch_compile',D['torch_compile'])
    dynamic=config.get('torch_compile_dynamic',D['torch_compile_dynamic'])
    if not isinstance(mode,str) or mode not in MODES:raise ValueError('Invalid MOSS torch_compile mode')
    if dynamic is not None and type(dynamic) is not bool:raise ValueError('MOSS torch_compile_dynamic must be boolean or null')
    if mode!='off':
        if method not in ('full','full_finetune','lora','relora','controlnet'):raise ValueError('MOSS torch.compile requires a supported training method')
    return mode,dynamic


def recipe(config):
    mode,dynamic=settings(config,'full_finetune')
    if mode=='off':return None
    streamed=bool(config.get('blocks_to_swap',D['blocks_to_swap']))
    value=dict(format='moss-block-compile-v2' if streamed else 'moss-block-compile-v1',mode=mode,dynamic=dynamic,
        scope='caption-and-joint-blocks',forward_failure='block-eager',backward_failure='propagate')
    if streamed:value.update(residency='eager-hooks-and-host-ownership',cuda_graphs=False,weight_freezing=False)
    return value


def _install(module,mode,dynamic,entry,log,*,original=None,replace=None,streamed=False):
    import torch
    from torch.utils.checkpoint import _StopRecomputationError
    original=module.forward if original is None else original
    replace=(lambda value:setattr(module,'forward',value)) if replace is None else replace
    try:
        if streamed:
            options=dict(torch._inductor.list_mode_options(mode),**{'triton.cudagraphs':False,'freezing':False})
            entry['effective_options']=dict(options)
            compiled=torch.compile(original,options=options,dynamic=dynamic)
        else:compiled=torch.compile(original,mode=mode,dynamic=dynamic)
    except Exception as exc:
        entry['status']='setup-fallback';log(f'MOSS compile setup failed: {type(exc).__name__}: {str(exc)[:200]}')
        return
    entry['status']='configured'
    def forward(*args,**kwargs):
        try:
            result=compiled(*args,**kwargs)
        except _StopRecomputationError:
            raise
        except Exception as exc:
            entry['status']='forward-fallback'
            replace(original)
            log(f'MOSS compiled block failed; using eager: {type(exc).__name__}: {str(exc)[:200]}')
            return original(*args,**kwargs)
        entry['status']='executed'
        return result
    replace(forward)


def _replace_host_math(model,index,forward):
    conductor=getattr(model,'_layer_offload_conductor',None)
    if (getattr(conductor,'cpu_gradient_masters',False) and not getattr(conductor,'_closed',True)
            and conductor.layers is model.layers and index in conductor._originals):
        conductor.replace_math_forward(index,forward)
    else:model.layers[index].forward=forward


def configure(trainer):
    from .partition_offload import trainer_method
    config=dict(trainer.config,torch_compile=trainer.torch_compile,torch_compile_dynamic=trainer.torch_compile_dynamic,
        blocks_to_swap=trainer.blocks_to_swap)
    mode,dynamic=settings(config,trainer_method(trainer))
    model=trainer.transformer
    streamed=bool(trainer.blocks_to_swap)
    conductor=getattr(model,'_layer_offload_conductor',None)
    if mode!='off' and streamed and (conductor is None or getattr(conductor,'_closed',False)
            or conductor.layers is not model.layers or conductor.blocks_to_swap!=trainer.blocks_to_swap):
        raise ValueError('MOSS compile requires the active matching Block Swap conductor')
    previous=getattr(model,'_moss_compile_report',None)
    if previous is not None:
        if previous['recipe']!=recipe(config):raise ValueError('Reload the MOSS model before changing its compile policy')
        return
    if mode=='off':return
    from .vendor.pipeline_moss_image import _Block,_TextBlock
    blocks=[(path,module) for path,module in model.named_modules() if type(module) in (_Block,_TextBlock)]
    if not blocks:raise ValueError('MOSS compile found no native caption/joint blocks')
    report=dict(recipe=recipe(config),blocks={path:dict(status='pending') for path,_ in blocks})
    model._moss_compile_report=report
    host={id(model.layers[index]):index for index in conductor._originals} if streamed and getattr(conductor,'cpu_gradient_masters',False) else {}
    for path,module in blocks:
        index=host.get(id(module))
        target={} if index is None else dict(original=conductor._originals[index],
            replace=lambda value,index=index:_replace_host_math(model,index,value))
        _install(module,mode,dynamic,report['blocks'][path],lambda message,path=path:print(f'{trainer.log_prefix} {path}: {message}'),streamed=streamed,**target)
    if streamed:print(f'{trainer.log_prefix} MOSS streamed compile keeps residency eager and disables CUDA graphs and weight freezing for reusable slots')
    trainer._transformer_compiled=any(entry['status']=='configured' for entry in report['blocks'].values())
    print(f'{trainer.log_prefix} MOSS block compile configured: {len(blocks)} blocks, mode={mode}, dynamic={dynamic}')
