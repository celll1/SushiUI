"""Mean/detail preservation includes trained boundaries, skips and new gradients."""
from copy import deepcopy

import pytest
import torch

from depth_test_models import case
from core.depth.conversion import construct
from core.depth.ports import port_for
from core.rewiring.spec import build_spec, OPERATORS, preview_plan


def source(dtype=torch.float32, hybrid=False, device='cpu'):
    model,forward = case('anima',dtype=dtype,device=device)
    port = port_for('anima')
    spec = build_spec('anima',[dict(name='main',block_count=6)],
        [dict(id='middle',stream='main',parent=None,start_block=2,end_block=4,
              down_factor=[2,2],**dict(OPERATORS,up='nearest',position_policy='parent_average'))],port.config(model))
    if hybrid:
        from core.rewiring.hybrid_spec import build_hybrid_spec
        spec = build_hybrid_spec(spec,stream_widths={'main':24},
            boundaries=[dict(id='boundary',region='middle',rank=4,kernel=3)],
            refiners=[dict(id='local',stream='main',after_block=2,rank=4,kernel=3)],
            skips=[dict(id='skip',stream='main',source_after=2,destination_before=3,rank=4,storage='gpu'),
                   dict(id='outer',stream='main',source_after=0,destination_before=5,rank=4,storage='gpu')])
    spec = dict(spec,detail_skip='adaptive_parent_v1')
    port.topology_port().restore_topology(model,spec)
    if hybrid:
        for name,p in model.rewiring_modules.named_parameters():
            if 'expand' in name or 'restore' in name:torch.nn.init.normal_(p,std=.03)
    model.rewiring_detail_gates.regions['middle'].coefficients.data.copy_(torch.tensor([.1,.03,-.02,.04]))
    return model,forward


def test_mean_and_three_details_are_invertible():
    from core.rewiring.phase import mean,broadcast,detail_coefficients,detail_image
    x=torch.randn(2,24,12)
    restored=broadcast(mean(x,4,6),4,6)+detail_image(detail_coefficients(x,4,6),4,6)
    torch.testing.assert_close(restored,x,atol=5e-7,rtol=1e-6)


def test_phase_topology_and_checkpoint_contract():
    from core.rewiring.spec import validate_spec
    from core.rewiring.checkpoint_policy import checkpoint_indices
    teacher,_=source()
    _,plan=construct(teacher,'anima',dict(remove=[],insert=[],phase_regions=['middle']))
    spec=plan['target_topology']
    assert checkpoint_indices(6,4,spec,policy='token_grid')==(0,1,2,3)
    for phases in (['unknown'],['middle','middle'],[{}]):
        with pytest.raises(ValueError):validate_spec(dict(spec,phase_regions=phases))
    with pytest.raises(ValueError):construct(teacher,'anima',dict(remove=[],insert=[],phase_regions=['unknown']))


def test_phase_layer_insertion_maps_existing_gates():
    teacher,forward=source()
    lifted,_=construct(teacher,'anima',dict(remove=[],insert=[],phase_regions=['middle']))
    converted,plan=construct(lifted,'anima',dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    assert plan['parameter_map']['rewiring_phase_lift.inputs.3']=='rewiring_phase_lift.inputs.4'
    with torch.no_grad():torch.testing.assert_close(forward(lifted),forward(converted),atol=2e-5,rtol=2e-5)


@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('packed',[False,True])
def test_phase_region_preserves_trained_unet_and_learns_details(dtype,hybrid,packed):
    torch.manual_seed(81)
    teacher,forward = source(dtype,hybrid)
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],phase_regions=['middle'],
        replace=[dict(block=i,kind='packed_attention',rank=4) for i in (2,3)] if packed else []))
    with torch.no_grad():a,b=forward(teacher),forward(student)
    torch.testing.assert_close(a,b,atol=2e-5 if dtype==torch.float32 else .02,rtol=2e-5 if dtype==torch.float32 else .02)
    out=forward(student)
    out.float().square().mean().backward()
    gains=list(student.rewiring_phase_lift.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gains)
    assert sum(float(p.grad.abs().sum()) for p in gains)>0
    layout=preview_plan(plan['target_topology'],4,4)
    assert all(b['tokens']==16 for b in layout['blocks'])
    assert not hasattr(teacher,'rewiring_phase_lift')


@pytest.mark.parametrize('kind',['packed_attention','phase_cnn_attention'])
def test_phase_operator_native_reload_and_fitting(kind,tmp_path):
    from core.depth.fitting import fit
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    from safetensors.torch import save_file
    from core.rewiring.spec import canonical_json,checkpoint_metadata
    from core.depth.artifacts import publish,describe_source
    from core.models.anima.anima_loader import load_anima_dit
    torch.manual_seed(82)
    teacher,forward=source(hybrid=True)
    path=tmp_path/'source.safetensors'
    save_file(teacher.state_dict(),str(path),metadata=dict(transformer_config=canonical_json(port_for('anima').config(teacher)),
        **checkpoint_metadata(teacher._residual_unet_spec)))
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],phase_regions=['middle'],
        replace=[dict(block=i,kind=kind,rank=4) for i in (2,3)]))
    x,text,t=torch.randn(1,2,1,8,8),torch.randn(1,3,12),torch.tensor([.4])
    row=dict(args=(x,t,text),kwargs=dict(padding_mask=x.new_zeros(1,1,8,8)),prompt=0,ordinal=1)
    with torch.no_grad():row['target']=teacher(*row['args'],**row['kwargs'])
    held=deepcopy(row);held['prompt']=1
    options=dict(deepcopy(DEPTH_CONVERSION_DEFAULTS),local_updates=1,global_updates=1,precision='fp32',
        max_relative_rms=1,linear_rank=4,linear_tokens_per_example=16)
    fit(teacher,student,plan,[row],[held],options,lambda m,a,k:m(*a,**k))
    assert any(name.startswith('rewiring_phase_lift') for name in plan['fitted_parameters'])
    published=publish(student,teacher,describe_source(path,'anima'),plan,'phase.safetensors')
    restored=load_anima_dit(published['model_path'],dtype=torch.float32)
    for model in (student,restored):
        model.eval()
        for p in model.parameters():p.data=p.data.clone()
    with torch.no_grad():torch.testing.assert_close(forward(student),forward(restored),atol=0,rtol=0)
