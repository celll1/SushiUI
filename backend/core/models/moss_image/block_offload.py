"""Mutable joint-block residency through the shared transfer engine."""


def setup_training_block_swap(trainer):
    if trainer.blocks_to_swap<=0 or getattr(trainer,'layer_offload_conductor',None) is not None:return
    if not trainer.gradient_checkpointing:raise ValueError('MOSS block swap requires gradient checkpointing')
    if getattr(trainer,'block_swap_h2d_only',False):raise ValueError('MOSS mutable block swap requires CPU writeback')
    if (getattr(trainer.transformer,'_residual_unet_spec',None) or {}).get('preserve_output'):
        raise ValueError('MOSS mutable block swap cannot replay a gated teacher; use a parent grid or disable output preservation')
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
