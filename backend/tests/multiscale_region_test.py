"""Compact stages retain coarse work and learn full-grid local features."""
from copy import deepcopy

import pytest
import torch

from multiscale_test_models import source
from core.depth.conversion import construct
from core.depth.ports import port_for
from core.rewiring.spec import preview_plan, validate_spec
from core.rewiring.multiscale import DetailStage, validate_loaded
from core.rewiring.multiscale_spec import parameter_count


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('hybrid',[False,True])
def test_pooled_region_augmentation_preserves_output_and_has_gradients(dtype,hybrid):
    torch.manual_seed(93)
    teacher,forward=source(dtype,hybrid)
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))
    with torch.no_grad():a,b=forward(teacher),forward(student)
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    out=forward(student)
    (out.float()-torch.randn_like(out).float()).square().mean().backward()
    stage=student.rewiring_multiscale.regions['middle']
    assert stage.steps['2'].conv2.weight.grad.abs().sum()>0
    assert stage.steps['2'].feedback.weight.grad.abs().sum()>0
    assert not hasattr(teacher,'rewiring_multiscale')
    preview=preview_plan(plan['target_topology'],4,4)
    assert [b['tokens'] for b in preview['blocks']]==[16,16,4,4,16,16]
    if hybrid:
        layouts=preview['hybrid_activation_layout']['entries']
        detail=next(e for e in layouts if e['kind']=='multiscale_fine_state')
        assert detail['elements']==2*16*8


def test_coarse_blocks_see_low_grid_and_fine_resnets_see_narrow_high_grid():
    teacher,forward=source()
    student,_=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=7)]))
    shapes=[]
    stage=student.rewiring_multiscale.regions['middle']
    h1=student.blocks[2].register_forward_pre_hook(lambda m,a:shapes.append(tuple(a[0].shape)))
    h2=stage.steps['2'].register_forward_pre_hook(lambda m,a:shapes.append(tuple(a[0].shape)))
    try:forward(student)
    finally:h1.remove();h2.remove()
    assert shapes==[(1,1,2,2,24),(1,7,4,4)]
    assert sum(p.numel() for p in stage.parameters())==parameter_count(24,7,2)


def test_checkpointed_fine_state_matches_all_gradients():
    torch.manual_seed(94)
    a=DetailStage(dict(start_block=2,end_block=4),24,8)
    for name,p in a.named_parameters():
        if 'conv2' in name or 'feedback' in name:torch.nn.init.normal_(p,std=.02)
    b=deepcopy(a)
    fine=torch.randn(2,8,8,8)
    coarse=torch.randn(2,16,24)
    condition=torch.randn(2,24)
    results=[]
    for model,checkpoint in [(a,False),(b,True)]:
        z=fine.clone().requires_grad_(True)
        h=model.down(2,coarse,z,checkpoint=checkpoint)
        y=model.step(2,z,h,condition,checkpoint=checkpoint)
        y.square().mean().backward()
        results.append((y,z.grad))
    for x,y in zip(results[0],results[1]):torch.testing.assert_close(x,y,atol=0,rtol=0)
    for x,y in zip(a.parameters(),b.parameters()):
        if x.grad is None:assert y.grad is None
        else:torch.testing.assert_close(x.grad,y.grad,atol=0,rtol=0)


def test_local_resnet_is_tile_consistent_with_halo():
    torch.manual_seed(95)
    model=DetailStage(dict(start_block=2,end_block=3),24,8).steps['2']
    torch.nn.init.normal_(model.conv2.weight,std=.03)
    fine=torch.randn(1,8,16,16)
    coarse=torch.randn(1,24,8,8)
    condition=torch.randn(1,24)
    full=model(fine,coarse,condition)
    tile=model(fine[:,:,2:14,2:14],coarse[:,:,1:7,1:7],condition)
    torch.testing.assert_close(full[:,:,4:12,4:12],tile[:,:,2:10,2:10],atol=1e-6,rtol=1e-6)


def test_depth_insertion_remaps_compact_steps_and_is_identity():
    teacher,forward=source()
    compact,_=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))
    for step in compact.rewiring_multiscale.regions['middle'].steps.values():
        torch.nn.init.normal_(step.conv2.weight,std=.01)
    student,plan=construct(compact,'anima',dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    assert plan['parameter_map']['rewiring_multiscale.regions.middle.steps.3.conv1.weight']==\
        'rewiring_multiscale.regions.middle.steps.4.conv1.weight'
    with torch.no_grad():torch.testing.assert_close(forward(compact),forward(student),atol=2e-5,rtol=2e-5)


def test_structural_missing_and_nonfinite_weights_are_rejected():
    teacher,_=source()
    model,_=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))
    with pytest.raises(ValueError):validate_loaded(model,['rewiring_multiscale.regions.middle.encoder.weight'],[])
    model.rewiring_multiscale.regions['middle'].encoder.weight.data.fill_(float('nan'))
    with pytest.raises(ValueError):validate_loaded(model,[],[])


def test_construction_preserves_caller_rng_and_is_reproducible():
    teacher,_=source()
    before=torch.get_rng_state().clone()
    first,_=construct(teacher,'anima',dict(remove=[],insert=[],multiscale_regions=[dict(region='middle',width=8)]))
    assert torch.equal(before,torch.get_rng_state())
    second,_=construct(teacher,'anima',dict(remove=[],insert=[],multiscale_regions=[dict(region='middle',width=8)]))
    assert all(torch.equal(value,second.state_dict()[name]) for name,value in first.state_dict().items())


def test_new_front_and_back_stages_preserve_compatible_compressed_skips():
    from core.rewiring.hybrid_spec import build_hybrid_spec
    teacher,forward=source()
    base=dict(teacher._residual_unet_spec)
    spec=build_hybrid_spec(base,stream_widths={'main':24},boundaries=[],refiners=[],
        skips=[dict(id='paired',stream='main',source_after=1,destination_before=4,rank=4,storage='gpu')])
    port_for('anima').topology_port().restore_topology(teacher,spec)
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],multiscale_regions=[
        dict(region='front',width=8,start_block=1,end_block=2),
        dict(region='back',width=8,start_block=4,end_block=5)]))
    assert [row['tokens'] for row in preview_plan(plan['target_topology'],4,4)['blocks']]==[16,4,4,4,4,16]
    with torch.no_grad():assert torch.isfinite(forward(student)).all()
    with pytest.raises(ValueError,match='grid'):
        construct(teacher,'anima',dict(remove=[],insert=[],multiscale_regions=[
            dict(region='front',width=8,start_block=1,end_block=2)]))


def test_native_reload_and_named_optimizer_state(tmp_path):
    from safetensors.torch import save_file
    from core.depth.artifacts import publish,describe_source
    from core.depth.optimizer import remap_named_optimizer
    from core.rewiring.spec import canonical_json,checkpoint_metadata
    from core.models.anima.anima_loader import load_anima_dit
    teacher,forward=source(hybrid=True)
    path=tmp_path/'source.safetensors'
    save_file(teacher.state_dict(),str(path),metadata=dict(
        transformer_config=canonical_json(port_for('anima').config(teacher)),
        **checkpoint_metadata(teacher._residual_unet_spec)))
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))
    forward(student).float().square().mean().backward()
    torch.optim.AdamW(student.parameters(),lr=.001).step()
    published=publish(student,teacher,describe_source(path,'anima'),plan,'compact.safetensors')
    restored=load_anima_dit(published['model_path'],dtype=torch.float32)
    assert all(torch.equal(value,restored.state_dict()[name]) for name,value in student.state_dict().items())
    for model in (student,restored):
        model.eval()
        for p in model.parameters():p.data=p.data.clone()
    with torch.no_grad():torch.testing.assert_close(forward(student),forward(restored),atol=0,rtol=0)
    # Native optimizer names stay identical; new fine parameters need fresh state.
    assert all(plan['parameter_map'][name]==name for name,_ in teacher.named_parameters())
    assert not any(name.startswith('rewiring_multiscale') for name in plan['parameter_map'])
    names=[name for name,_ in teacher.named_parameters()]
    state=dict(_sushi_opt_class='AdamW',_sushi_param_names=[names],
        param_groups=[dict(params=list(range(len(names))))],
        state={i:dict(exp_avg=torch.full_like(p,.1)) for i,(_,p) in enumerate(teacher.named_parameters())})
    mapped=remap_named_optimizer(state,plan,reset_fitted=False)
    assert mapped['_sushi_param_names']==[names]
    assert all(torch.equal(mapped['state'][i]['exp_avg'],item['exp_avg']) for i,item in state['state'].items())


def test_partition_halo_accounts_for_fine_convolutions():
    from core.rewiring.hybrid_partition import convolution_halo
    teacher,_=source(hybrid=True)
    _,plan=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))
    before=convolution_halo(plan['source_topology'],'main')
    after=convolution_halo(plan['target_topology'],'main')
    assert all(a>=b+8 for a,b in zip(after,before))


@pytest.mark.parametrize('item',[dict(region='middle',width=0),dict(region='middle',width=25),
    dict(region='unknown',width=8),dict(region='middle',width=True)])
def test_invalid_conversion_rejected_before_clone(item):
    teacher,_=source()
    with pytest.raises(ValueError):construct(teacher,'anima',dict(remove=[],insert=[],multiscale_regions=[item]))


def test_phase_and_compact_regions_cannot_overlap():
    teacher,_=source()
    model,_=construct(teacher,'anima',dict(remove=[],insert=[],phase_regions=['middle']))
    with pytest.raises(ValueError):construct(model,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))


@pytest.mark.parametrize('checkpoint',[False,True])
def test_native_parent_grid_keeps_fine_condition_gradients_and_initial_output(checkpoint):
    from core.models.components.parent_grid import ParentGrid
    from core.rewiring.parent_grid import install
    teacher,forward=source()
    port=port_for('anima').topology_port()
    spec=validate_spec(dict(teacher._residual_unet_spec,parent_grid=ParentGrid(16,32).declaration()))
    port.restore_topology(teacher,spec);install(teacher,spec,'anima')
    with torch.no_grad():teacher.parent_token_io.features.fine_input.weight.normal_(std=.03)
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))
    with torch.no_grad():expected,actual=forward(teacher),forward(student)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    if checkpoint:
        student.train()
        for block in student.blocks:block.gradient_checkpoint_mode='standard'
    shapes=[];stage=student.rewiring_multiscale.regions['middle']
    h1=student.blocks[2].register_forward_pre_hook(lambda m,a:shapes.append(tuple(a[0].shape)))
    h2=stage.steps['2'].register_forward_pre_hook(lambda m,a:shapes.append(tuple(a[0].shape)))
    try:forward(student).float().square().mean().backward()
    finally:h1.remove();h2.remove()
    assert shapes[:2]==[(1,1,4,4,24),(1,8,8,8)]
    assert stage.steps['2'].conv2.weight.grad.abs().sum()>0
    assert stage.steps['2'].feedback.weight.grad.abs().sum()>0
    assert plan['target_topology']['parent_grid']==spec['parent_grid']


def test_multiscale_parent_grid_rejects_temporal_only_geometry():
    from core.models.components.parent_grid import ParentGrid
    teacher,_=source()
    with pytest.raises(ValueError,match='two-dimensional'):
        validate_spec(dict(teacher._residual_unet_spec,parent_grid=ParentGrid(16,32,1).declaration(),
                           multiscale_regions=[dict(region='middle',width=8)]))
