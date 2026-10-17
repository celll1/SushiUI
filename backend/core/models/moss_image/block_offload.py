"""Mutable joint-block residency through the shared transfer engine."""


def validate_mutable_topology(spec):
    spec=spec or {}
    if spec.get('preserve_output'):
        raise ValueError('MOSS mutable block swap cannot replay a gated teacher; use a parent grid or disable output preservation')
    if spec.get('method')=='hybrid_unet_ssdit':
        from core.rewiring.hybrid_spec import skip_storage
        if any(skip_storage(item)=='recompute' for item in spec['skips']):
            raise ValueError('MOSS mutable block swap cannot replay compressed hybrid skips; use GPU or CPU skip storage')


def setup_training_block_swap(trainer):
    if trainer.blocks_to_swap<=0 or getattr(trainer,'layer_offload_conductor',None) is not None:return
    if not trainer.gradient_checkpointing:raise ValueError('MOSS block swap requires gradient checkpointing')
    if getattr(trainer,'block_swap_h2d_only',False):raise ValueError('MOSS mutable block swap requires CPU writeback')
    validate_mutable_topology(getattr(trainer.transformer,'_residual_unet_spec',None))
    trainer.transformer.enable_gradient_checkpointing()
    from core.memory_management import LayerOffloadConductor
    conductor=LayerOffloadConductor(layers=trainer.transformer.layers,
        blocks_to_swap=trainer.blocks_to_swap,device=trainer.device,
        use_pinned_memory=trainer.use_pinned_memory,enable_prefetch=True,
        enable_activation_offload=False,ring_size=trainer.block_swap_ring_size)
    conductor.register_hooks()
    trainer.layer_offload_conductor=conductor
    trainer.transformer._layer_offload_conductor=conductor


def move_component(module,device):
    from core.training.mutable_model_residency import move_with_mutable_conductors
    conductor=getattr(module,'_layer_offload_conductor',None)
    if getattr(conductor,'_closed',False):conductor=None
    if conductor is None or not move_with_mutable_conductors(module,device,[conductor]):module.to(device)
    return module


def generation_swap_settings(model,params,device):
    import torch
    from api.param_defaults import GENERATION_DEFAULTS as D
    enabled=params.get('enable_block_swap',D['enable_block_swap'])
    if type(enabled) is not bool:raise ValueError('MOSS enable_block_swap must be boolean')
    if not enabled:return None
    count=params.get('blocks_to_swap',D['blocks_to_swap'])
    if type(count) is not int or not 0<=count<len(model.layers):raise ValueError('MOSS generation swap count must be below native depth')
    if not count:return None
    ring=params.get('block_swap_ring_size',D['block_swap_ring_size'])
    pinned=params.get('use_pinned_memory',D['use_pinned_memory'])
    if type(ring) is not int or ring<1:raise ValueError('MOSS generation ring size must be a positive integer')
    if type(pinned) is not bool:raise ValueError('MOSS generation pinned memory must be boolean')
    if torch.device(device).type!='cuda':raise ValueError('MOSS generation block swap requires CUDA')
    return dict(blocks_to_swap=count,ring_size=ring,use_pinned_memory=pinned)


def setup_generation_block_swap(model,settings,device):
    if settings is None:return None
    from core.memory_management import FrozenModuleOffloadConductor
    conductor=FrozenModuleOffloadConductor(root=model,modules=model.layers,device=device,**settings)
    try:conductor.register_hooks()
    except BaseException:
        conductor.cleanup()
        raise
    return conductor
