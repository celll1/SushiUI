"""Keep streamed weights fixed while region gradients accumulate on host."""
from contextlib import contextmanager


@contextmanager
def accumulated_blocks(trainer):
    resolve=getattr(trainer,'_layer_offload_conductors',None)
    conductors=tuple(resolve()) if resolve is not None else tuple(
        item for item in (getattr(trainer,'layer_offload_conductor',None),
                         getattr(trainer,'_iris_control_branch_offloader',None)) if item is not None)
    conductors=tuple(dict.fromkeys(conductors))
    if not conductors:
        yield lambda:None
        return
    if getattr(trainer,'use_fused_backward',False) or getattr(trainer,'fused_optimizer_groups',None) is not None:
        raise ValueError('Iris region Block Swap requires a conventional optimizer')
    parameters={id(p):p for conductor in conductors for values in conductor._trainable.values() for p in values}
    initial={key:p.grad for key,p in parameters.items()}
    buffers={key:grad.detach().cpu().clone() for key,grad in initial.items() if grad is not None}
    handles=[]
    success=False
    def completed():
        for conductor in conductors:conductor.finish_backward()
    def collect(parameter):
        key=id(parameter)
        gradient=parameter.grad.detach().cpu()
        if key in buffers:buffers[key].add_(gradient)
        else:buffers[key]=gradient.clone()
        parameter.grad=None
        for conductor in conductors:conductor._try_release_ready_layers()
    try:
        for conductor in conductors:
            conductor.invalidate_cached_weights()
            conductor.register_optimizer_hooks()
        for key,parameter in parameters.items():
            parameter.grad=None
            handles.append(parameter.register_post_accumulate_grad_hook(collect))
        yield completed
        completed()
        success=True
    finally:
        for handle in handles:handle.remove()
        for conductor in conductors:
            if not success:conductor.abort_step()
            conductor.invalidate_cached_weights()
        for key,parameter in parameters.items():
            parameter.grad=buffers.get(key) if success else initial[key]


def hybrid_swap_enabled(options, topology=None):
    specification=topology if topology is not None else options.get('dit_rewiring_spec')
    return bool(options.get('blocks_to_swap') and isinstance(specification,dict) and
        specification.get('method')=='hybrid_unet_ssdit')


def accumulation_swap_enabled(options, topology=None):
    if not options.get('blocks_to_swap'):return False
    from .partition_training import config_value
    return bool(config_value(options,'training_enabled') or hybrid_swap_enabled(options,topology))


def conventional_adafactor_requested(options, *, model_path=None, topology=None):
    if str(options.get('optimizer','')).lower()!='adafactor' or options.get('num_optimizer_groups'):
        return False
    if model_path is not None:
        from core.model_loader import ModelLoader
        if ModelLoader.detect_model_type(model_path)!='iris_3b':return False
    if accumulation_swap_enabled(options,topology):return True
    if model_path is None or not options.get('blocks_to_swap'):return False
    from .loader import inspect_package
    from core.rewiring.artifacts import read_artifact_topology
    _,weights,prefixed=inspect_package(model_path)
    return bool(prefixed and accumulation_swap_enabled(options,read_artifact_topology(weights)))
