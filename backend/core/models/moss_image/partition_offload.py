"""Host-updated joint masters with conventional backward."""
import functools
import torch
from torch import nn
from core.memory_management.layer_offload_conductor import LayerOffloadConductor
from .block_offload import FrozenTrainingConductor


def policy(config,method=None):
    from .partition import value
    from api.param_defaults import TRAINING_DEFAULTS as D
    if not config.get('blocks_to_swap',D['blocks_to_swap']) or config.get('block_swap_h2d_only',D['block_swap_h2d_only']):return None
    if config.get('num_optimizer_groups',D['num_optimizer_groups']):return None
    conventional=(value(config,'training_enabled') or config.get('optimizer',D['optimizer'])=='adamw'
        or config.get('gradient_accumulation_steps',D['gradient_accumulation_steps'])!=1
        or config.get('use_ema',D['use_ema']) or config.get('latent_refiner',D['latent_refiner']) not in ('off','detach')
        or config.get('tread_enable',D['tread_enable']) or config.get('block_skip_rate',D['block_skip_rate'])
        or config.get('blockskip_enable',D['blockskip_enable']))
    if not conventional:return None
    method=method or config.get('_moss_partition_streaming_method') or config.get('training_method') or config.get('_rewiring_training_method')
    return 'host-gradients' if method in ('full','full_finetune') else 'merge-refresh' if method=='relora' else None


def frozen_refiner_scope(config,method):
    from api.param_defaults import TRAINING_DEFAULTS as D
    from .local_refiner import effective_training_mode
    return (method in ('full','full_finetune') and config.get('train_unet',D['train_unet']) is True
        and config.get('latent_refiner',D['latent_refiner']) in ('attach','inherit')
        and effective_training_mode(config)=='refiner_only')


def frozen_training_scope(config,method):
    return method in ('lora','controlnet') or frozen_refiner_scope(config,method)


def depth_streaming(config,method=None):
    from api.param_defaults import TRAINING_DEFAULTS as D
    method=method or config.get('_moss_partition_streaming_method') or config.get('training_method') or config.get('_rewiring_training_method')
    return bool(policy(config,method) or config.get('block_swap_h2d_only',D['block_swap_h2d_only']) and frozen_training_scope(config,method))


def trainer_method(trainer):
    from core.training.ops.training_method import resolve_training_method
    if any(cls.__name__=='ControlNetTrainer' for cls in type(trainer).__mro__):return 'controlnet'
    return 'relora' if hasattr(trainer,'relora_merge_every') else resolve_training_method(trainer)


def preload_conventional_swap(trainer):
    from .discovery import is_moss_artifact
    if not is_moss_artifact(trainer.model_path):return False
    from api.param_defaults import TRAINING_DEFAULTS as D
    config=dict(trainer.config,model_path=trainer.model_path,blocks_to_swap=trainer.blocks_to_swap,num_optimizer_groups=trainer.num_optimizer_groups)
    method=trainer_method(trainer)
    return bool(policy(config,method) or config.get('block_swap_h2d_only',D['block_swap_h2d_only']) and frozen_training_scope(config,method))


class _HostWeight(torch.autograd.Function):
    """Connect a streamed view to its CPU leaf without saving a device weight."""
    @staticmethod
    def forward(ctx,master,view):
        ctx.dtype=master.dtype
        return view.detach()

    @staticmethod
    def backward(ctx,gradient):
        return gradient.to(device='cpu',dtype=ctx.dtype),None


class _Forward(nn.Module):
    def __init__(self,module,forward):
        super().__init__();self.inner=module;self.call=forward

    def forward(self,*args,**kwargs):
        return self.call(*args,**kwargs)


class RefreshableFrozenConductor(FrozenTrainingConductor):
    conventional_backward=True

    def attach_root(self,model):
        self.hook_handles.append(model.register_forward_pre_hook(lambda *_:self.engine.invalidate()))
        self.hook_handles.append(model.register_forward_hook(lambda *_:self.engine.synchronize(),always_call=True))

    def finish_backward(self):
        super().finish_backward()
        self.engine.synchronize()


class HostGradientConductor(RefreshableFrozenConductor):
    frozen_base_only=False
    cpu_gradient_masters=True
    _owned_tensors=staticmethod(LayerOffloadConductor._owned_tensors)

    def _initialize_layers(self):
        LayerOffloadConductor._initialize_layers(self)
        self._trainable={index:() for index in self.swappable}
        self._views={index:{} for index in self.swappable}
        self._originals={index:self.layers[index].forward for index in self.swappable}
        self._parameters={index:dict(self.layers[index].named_parameters()) for index in self.swappable}
        self._proxies={index:_Forward(self.layers[index],self._originals[index]) for index in self.swappable}
        self._names={index:{id(p):name for name,p in self._parameters[index].items()} for index in self.swappable}
        self._host_ids={id(p) for params in self._parameters.values() for p in params.values() if p.requires_grad}

    def _point_bundle(self,index,bundle):
        for owner,name,plane,offset,numel,shape in self._layouts[index]:
            tensor=getattr(owner,name);view=bundle[plane][offset:offset+numel].view(shape)
            if id(tensor) in self._host_ids:self._views[index][self._names[index][id(tensor)]]=view
            elif tensor.requires_grad:raise ValueError('MOSS host-gradient ownership cannot change while streaming')
            else:tensor.data=view

    def _acquire(self,index):
        LayerOffloadConductor._acquire(self,index)

    def _call(self,index,*args,**kwargs):
        state={'inner.'+name:_HostWeight.apply(parameter,self._views[index][name]) if torch.is_grad_enabled()
            else self._views[index][name] for name,parameter in self._parameters[index].items() if id(parameter) in self._host_ids}
        return torch.func.functional_call(self._proxies[index],state,args,kwargs)

    def replace_math_forward(self,index,forward):
        self._originals[index]=forward
        self._proxies[index].call=forward
        if not self.hook_handles:self.layers[index].forward=forward

    def register_hooks(self):
        if self.hook_handles:return
        for index in self.swappable:self.layers[index].forward=functools.partial(self._call,index)
        super().register_hooks()

    def remove_hooks(self):
        super().remove_hooks()
        for index,forward in self._originals.items():self.layers[index].forward=forward
