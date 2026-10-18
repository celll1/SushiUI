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
        if config.get('blocks_to_swap',D['blocks_to_swap']):raise ValueError('MOSS torch.compile cannot combine with Block Swap')
    return mode,dynamic


def recipe(config):
    mode,dynamic=settings(config,'full_finetune')
    return None if mode=='off' else dict(format='moss-block-compile-v1',mode=mode,dynamic=dynamic,
        scope='caption-and-joint-blocks',forward_failure='block-eager',backward_failure='propagate')


def _install(module,mode,dynamic,entry,log):
    import torch
    from torch.utils.checkpoint import _StopRecomputationError
    original=module.forward
    try:
        compiled=torch.compile(original,mode=mode,dynamic=dynamic)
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
            module.forward=original
            log(f'MOSS compiled block failed; using eager: {type(exc).__name__}: {str(exc)[:200]}')
            return original(*args,**kwargs)
        entry['status']='executed'
        return result
    module.forward=forward


def configure(trainer):
    from .partition_offload import trainer_method
    config=dict(trainer.config,torch_compile=trainer.torch_compile,torch_compile_dynamic=trainer.torch_compile_dynamic,
        blocks_to_swap=trainer.blocks_to_swap)
    mode,dynamic=settings(config,trainer_method(trainer))
    model=trainer.transformer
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
    for path,module in blocks:
        _install(module,mode,dynamic,report['blocks'][path],lambda message,path=path:print(f'{trainer.log_prefix} {path}: {message}'))
    trainer._transformer_compiled=any(entry['status']=='configured' for entry in report['blocks'].values())
    print(f'{trainer.log_prefix} MOSS block compile configured: {len(blocks)} blocks, mode={mode}, dynamic={dynamic}')
