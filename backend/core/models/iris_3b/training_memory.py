"""Iris mutable block ownership and initial placement."""
import torch
from api.param_defaults import TRAINING_DEFAULTS


def block_layers(model):
    return list(model.blocks)+list(model.pixel_blocks or [])


def validate_configuration(trainer,config):
    count=int(config.depth)+(int(config.pixel.depth) if config.pixel is not None and getattr(config.pixel,'enabled',True) else 0)
    blocks=trainer.blocks_to_swap
    if type(blocks) is not int or not 0<=blocks<count:
        raise ValueError(f'Iris blocks_to_swap must be between 0 and {count-1}')
    groups=getattr(trainer,'num_optimizer_groups',trainer.config.get('num_optimizer_groups',TRAINING_DEFAULTS['num_optimizer_groups']))
    if groups and (not blocks or groups<blocks+1):
        raise ValueError(f'Iris optimizer groups require Block Swap and at least {blocks+1} ownership groups')
    if not blocks:return
    if torch.device(trainer.device).type!='cuda':raise ValueError('Iris block swap requires CUDA')
    if not trainer.gradient_checkpointing:raise ValueError('Iris block swap requires gradient_checkpointing=True')
    if trainer.config.get('block_swap_h2d_only',TRAINING_DEFAULTS['block_swap_h2d_only']):
        raise ValueError('Iris mutable block swap requires block_swap_h2d_only=false')
    from core.rewiring.training import validate_training_rewiring
    validate_training_rewiring(dict(trainer.config,blocks_to_swap=blocks),'iris_3b')


def stage_model(trainer,model):
    validate_configuration(trainer,model.cfg)
    if not trainer.blocks_to_swap:return model.to(trainer.device)
    from core.models.iris_3b.training_quantization import packed_contract
    from core.training.ops.training_method import is_full_finetune
    if is_full_finetune(trainer) and packed_contract(model) is not None:
        choice=trainer.config.get('full_finetune_dequantize_int8_base',TRAINING_DEFAULTS['full_finetune_dequantize_int8_base'])
        if type(choice) is not bool or not choice:
            raise ValueError('Packed full Iris block swap requires explicit floating materialization')
        from .quantization import materialize_model
        materialize_model(model,trainer.weight_dtype)
    from core.training.model_staging import stage_block_model
    return stage_block_model(model,block_layers(model),trainer.blocks_to_swap,trainer.device)


def setup_block_swap(trainer):
    if not trainer.blocks_to_swap or getattr(trainer,'layer_offload_conductor',None) is not None:return
    validate_configuration(trainer,trainer.transformer.cfg)
    from core.memory_management import LayerOffloadConductor
    conductor=LayerOffloadConductor(layers=block_layers(trainer.transformer),
        blocks_to_swap=trainer.blocks_to_swap,device=trainer.device,
        use_pinned_memory=trainer.use_pinned_memory,ring_size=trainer.block_swap_ring_size,
        enable_prefetch=True,enable_activation_offload=False)
    trainer.layer_offload_conductor=conductor
    trainer.transformer._layer_offload_conductor=conductor
    conductor.register_hooks()


def setup_control_block_swap(trainer):
    if not trainer.blocks_to_swap:return
    setup_block_swap(trainer)
    from .standard_control import IrisStandardControl
    if not isinstance(trainer.controlnet,IrisStandardControl):return
    from core.memory_management import LayerOffloadConductor
    conductor=LayerOffloadConductor(layers=block_layers(trainer.controlnet.branch),
        blocks_to_swap=trainer.blocks_to_swap,device=trainer.device,
        use_pinned_memory=trainer.use_pinned_memory,ring_size=trainer.block_swap_ring_size,
        enable_prefetch=True,enable_activation_offload=False)
    trainer._iris_control_branch_offloader=conductor
    trainer.controlnet.branch._layer_offload_conductor=conductor
    conductor.register_hooks()


def _mutable_conductors(trainer):
    resolve = getattr(trainer, "_layer_offload_conductors", None)
    conductors = tuple(resolve()) if resolve is not None else (trainer.layer_offload_conductor,)
    conductors = tuple(conductor for conductor in conductors if conductor is not None)
    if not conductors:
        raise ValueError('Iris optimizer groups require a mutable conductor')
    return conductors


def optimizer_partitions(trainer, parameters):
    selected = {id(parameter) for parameter in parameters}
    owned = set()
    partitions = []
    for conductor in _mutable_conductors(trainer):
        for index in conductor.swappable:
            current = [parameter for parameter in conductor.layers[index].parameters()
                       if id(parameter) in selected]
            identities = {id(parameter) for parameter in current}
            if identities.intersection(owned):
                raise ValueError('Iris optimizer parameters span multiple mutable blocks')
            if current:
                partitions.append(current)
                owned.update(identities)
    resident = [parameter for parameter in parameters if id(parameter) not in owned]
    return ([resident] if resident else []) + partitions


def expected_group_parameters(trainer, parameters):
    # Rebinding streamed storage can replace the leaf's current AccumulateGrad node.
    nodes = {}
    for conductor in _mutable_conductors(trainer):
        for fence in conductor._update_fences.values():
            if fence.nodes is not None:
                nodes.update((id(parameter), node)
                             for parameter, node in zip(fence.parameters, fence.nodes))
    return {id(parameter) for parameter in parameters if torch._C._will_engine_execute_node(
        nodes.get(id(parameter)) or torch.autograd.graph.get_gradient_edge(parameter).node)}
