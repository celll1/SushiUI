"""Convert a private copy; the source graph and native parameter ownership stay intact."""
from copy import deepcopy
import weakref

import torch
from torch import nn

from .plan import build_plan, parameter_map
from .ports import port_for


def preview(model, architecture, operations):
    port = port_for(architecture)
    blocks = port.validate(model)
    return build_plan(architecture, port.config(model), len(blocks), operations,
                      getattr(model, '_residual_unet_spec', None),getattr(model,'_block_operators',()))


def clone_native(model, port):
    parent_ids = {h.id for h in model.__dict__.get('_parent_grid_hooks', [])}
    for module in model.modules():
        if any(key not in parent_ids for hooks in (module._forward_hooks, module._forward_pre_hooks) for key in hooks):
            raise ValueError('Depth conversion requires an unhooked native source; remove runtime adapters first')
    result = deepcopy(model)
    for module in result.modules():
        for hooks in (module._forward_hooks, module._forward_pre_hooks):
            for key in parent_ids:
                hooks.pop(key, None)
    result.__dict__.pop('_parent_grid_hooks', None)
    pair = getattr(result, 'vae_latent_bridge', None)
    if pair is not None and hasattr(pair, '_model_ref'):
        pair._model_ref = weakref.ref(result)
    if parent_ids:
        from core.rewiring.parent_grid import install
        install(result, getattr(result, '_residual_unet_spec', None), port.architecture)
    result.__dict__.pop('_hybrid_initialization', None)
    result.__dict__.pop('_dit_structure_transition', None)
    return result


def construct(model, architecture, operations):
    plan = preview(model, architecture, operations)
    port = port_for(architecture)
    student = clone_native(model, port)
    source = getattr(student, port.blocks)
    blocks = []
    for entry in plan['entries']:
        if entry['source'] is not None:
            blocks.append(source[entry['source']])
        else:
            block = deepcopy(source[entry['donor']])
            port.identity(block)
            blocks.append(block)
    setattr(student, port.blocks, nn.ModuleList(blocks))
    from core.block_ops.ports import install
    old={item['block']:item for item in getattr(model,'_block_operators',())}
    for index,entry in enumerate(plan['entries']):
        previous=old.get(entry['source'] if entry['source'] is not None else entry['donor'])
        current=next((item for item in plan['target_operators'] if item['block']==index),None)
        if previous is not None and current is not None and dict(previous,block=index)!=current and hasattr(blocks[index],'spatial_operator'):
            del blocks[index].spatial_operator
    student._block_operators=[]
    if plan['target_operators']:install(student,architecture,plan['target_operators'])
    port.update_count(student, len(blocks))
    for index, block in enumerate(blocks):
        if architecture=='moss_image':block._joint_index=index
        if hasattr(block, 'layer_id'):
            block.layer_id = index
        for child in block.modules():
            if getattr(child, 'is_selfattn', False) and hasattr(child, 'block_idx'):
                child.block_idx = index
    topology = plan['target_topology']
    phase=getattr(student,'rewiring_phase_lift',None)
    if phase is not None:
        old = dict(phase.inputs)
        reference = next(iter(old.values()))
        phase.inputs = nn.ParameterDict({str(index): old[str(entry['source'])]
            if entry['source'] is not None and str(entry['source']) in old else nn.Parameter(torch.zeros_like(reference))
            for index,entry in enumerate(plan['entries']) if any(r['id'] in topology.get('phase_regions', ())
                and r['start_block']<=index<r['end_block'] for r in topology['regions'])})
    compact = getattr(student,'rewiring_multiscale',None)
    if compact is not None:
        declarations = {r['id']:r for r in topology['regions']}
        for name,stage in compact.regions.items():
            region = declarations[name]
            previous = dict(stage.steps)
            remapped = {}
            for index in range(region['start_block'],region['end_block']):
                entry = plan['entries'][index]
                source = entry['source'] if entry['source'] is not None else entry['donor']
                step = previous[str(source)]
                if entry['source'] is None:
                    step = deepcopy(step)
                    for parameter in (step.conv2.weight,step.conv2.bias,step.feedback.weight):
                        torch.nn.init.zeros_(parameter)
                remapped[str(index)] = step
            stage.steps = nn.ModuleDict(remapped)
    modules = getattr(student, 'rewiring_modules', None)
    if modules is not None:
        modules.declaration = deepcopy(topology)
    detail_gates = getattr(student, 'rewiring_detail_gates', None)
    if detail_gates is not None and plan.get('multiscale_regions'):
        from core.rewiring.detail_gate import DetailGate
        reference = next(detail_gates.parameters())
        for region in topology['regions']:
            if region['id'] not in detail_gates.regions:
                detail_gates.regions[region['id']] = DetailGate().to(device=reference.device)
    port.topology_port().restore_topology(student, topology)
    if topology is not None and topology.get('parent_grid'):
        from core.rewiring.parent_grid import install
        install(student, topology, architecture)
    names = parameter_map(plan, dict(model.named_parameters()), dict(student.named_parameters()))
    plan['parameter_map'] = names
    if architecture == 'anima' and getattr(getattr(model, 'vae_latent_bridge', None), 'declaration', {}).get('passthrough') == 'full':
        plan['runtime_parameter_map'] = {
            f'{path}.weight_{part}': f'{path}.weight_{part}'
            for path in ('x_embedder.proj.1', 'final_layer.linear') for part in ('kept','fresh')}
    plan['fresh_parameters'] = sorted(set(dict(student.named_parameters())) - {v for v in names.values() if v is not None})
    plan['source_parameters'] = sum(p.numel() for p in model.parameters())
    plan['target_parameters'] = sum(p.numel() for p in student.parameters())
    if architecture=='moss_image':
        from core.models.moss_image.depth_conversion import rebind
        rebind(model,student,plan)
    student._depth_conversion = plan
    return student, plan
