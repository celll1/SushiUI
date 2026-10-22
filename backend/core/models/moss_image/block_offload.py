"""Mutable and frozen joint-block residency through the shared transfer engine."""


from contextlib import contextmanager
from contextvars import ContextVar
from core.memory_management.layer_offload_conductor import LayerOffloadConductor


_RECOMPUTE=ContextVar('moss_frozen_block_recompute',default=None)


@contextmanager
def _checkpoint_phase(conductor,recompute):
    token=_RECOMPUTE.set(conductor if recompute else None)
    try:yield
    finally:_RECOMPUTE.reset(token)


def checkpoint_context(model):
    conductor=getattr(model,'_layer_offload_conductor',None)
    if getattr(conductor,'conventional_backward',False) is not True:return {}
    return dict(context_fn=lambda:(_checkpoint_phase(conductor,False),_checkpoint_phase(conductor,True)))


class FrozenTrainingConductor(LayerOffloadConductor):
    """Stream immutable base tensors while adapter leaves remain resident."""
    frozen_base_only=True
    conventional_backward=True

    def _inside_backward(self):
        return _RECOMPUTE.get() is self

    @staticmethod
    def _owned_tensors(layer):
        return (item for item in LayerOffloadConductor._owned_tensors(layer) if not item[2].requires_grad)

    def _initialize_layers(self):
        for index in self.swappable:
            for parameter in self.layers[index].parameters():
                if parameter.requires_grad:parameter.data=parameter.data.to(self.device)
        super()._initialize_layers()
        self._trainable={index:() for index in self.swappable}

    def managed_tensor_ids(self):
        return {id(getattr(owner,name)) for layout in self._layouts.values() for owner,name,*_ in layout}

    def _acquire(self,index):
        if any(getattr(owner,name).requires_grad for owner,name,*_ in self._layouts[index]):
            raise ValueError('MOSS frozen block swap cannot stream a trainable base tensor')
        super()._acquire(index)


def check_adapter_refiner_ownership(model):
    from .frozen_refiner import permitted
    if not permitted(model):raise ValueError('MOSS streamed adapter lost its frozen-refiner binding')


def check_refiner_ownership(model):
    if (getattr(model,'latent_detail_refiner',None) is None
            or getattr(model,'local_refiner_training_mode',None)!='refiner_only'
            or any(p.requires_grad for name,p in model.named_parameters() if not name.startswith('latent_detail_refiner.'))):
        raise ValueError('MOSS refiner-only H2D streaming requires a frozen DiT and active refiner-only mode')


class RefinerFrozenConductor(FrozenTrainingConductor):
    def attach_root(self,model):
        self.hook_handles.append(model.register_forward_pre_hook(lambda *_:check_refiner_ownership(model)))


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
    frozen=bool(getattr(trainer,'block_swap_h2d_only',False))
    from .partition_offload import policy,trainer_method,HostGradientConductor,RefreshableFrozenConductor,frozen_training_scope,frozen_refiner_scope
    method=trainer_method(trainer)
    stream_policy=policy(dict(getattr(trainer,'config',{}),blocks_to_swap=trainer.blocks_to_swap),method)
    if frozen:
        if not frozen_training_scope(trainer.config,method):
            raise ValueError('MOSS frozen block swap requires LoRA, Control or Full refiner-only ownership')
    elif not stream_policy:validate_mutable_topology(getattr(trainer.transformer,'_residual_unet_spec',None))
    refiner_frozen=frozen and frozen_refiner_scope(trainer.config,method)
    if refiner_frozen:check_refiner_ownership(trainer.transformer)
    trainer.transformer.enable_gradient_checkpointing()
    from core.memory_management import LayerOffloadConductor
    conductor_class=(HostGradientConductor if stream_policy=='host-gradients' else RefreshableFrozenConductor
        if stream_policy=='merge-refresh' else RefinerFrozenConductor if refiner_frozen else FrozenTrainingConductor if frozen else LayerOffloadConductor)
    from .frozen_refiner import ATTR
    adapter_refiner=getattr(trainer.transformer,ATTR,None) is not None
    if adapter_refiner:
        check_adapter_refiner_ownership(trainer.transformer)
        if not getattr(conductor_class,'frozen_base_only',False) or not getattr(conductor_class,'conventional_backward',False):
            raise ValueError('MOSS frozen adapter refiner requires conventional frozen streaming')
    conductor=conductor_class(layers=trainer.transformer.layers,
        blocks_to_swap=trainer.blocks_to_swap,device=trainer.device,
        use_pinned_memory=trainer.use_pinned_memory,enable_prefetch=True,
        enable_activation_offload=False,ring_size=trainer.block_swap_ring_size)
    conductor.register_hooks()
    if stream_policy or refiner_frozen:conductor.attach_root(trainer.transformer)
    if adapter_refiner:
        conductor.hook_handles.append(trainer.transformer.register_forward_pre_hook(
            lambda *_:check_adapter_refiner_ownership(trainer.transformer)))
    trainer.layer_offload_conductor=conductor
    trainer.transformer._layer_offload_conductor=conductor


def validate_optimizer_mode(trainer,optimizer_type):
    conductor=getattr(trainer,'layer_offload_conductor',None)
    if conductor is None or getattr(conductor,'_closed',False):return
    if getattr(conductor,'cpu_gradient_masters',False) and optimizer_type.lower() not in ('adamw','adafactor'):
        raise ValueError('MOSS host-gradient block swap requires CPU-compatible AdamW or Adafactor')
    if getattr(conductor,'conventional_backward',False):return
    from core.training.base_trainer import FUSED_BACKWARD_OPTIMIZERS
    from api.param_defaults import TRAINING_DEFAULTS as D
    if not getattr(trainer,'num_optimizer_groups',D['num_optimizer_groups']) and optimizer_type.lower() not in FUSED_BACKWARD_OPTIMIZERS:
        raise ValueError('MOSS mutable block swap requires a fused-backward optimizer or num_optimizer_groups>0; use H2D-only for conventional backward')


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
