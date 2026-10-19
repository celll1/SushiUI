"""Analytical folding algebra, native contracts and holdout isolation."""
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from core.depth.conversion import construct
from core.depth.examples import capture, prediction
from core.depth.fitting import fit
from core.depth.linear import solve, intervals
from core.depth.ports import port_for
from depth_test_models import case


def test_gated_ridge_recovers_linear_delta_without_gate_division():
    torch.manual_seed(3)
    z = torch.randn(300, 8)
    gate = torch.randn(300, 8)
    gate[:, 0] = 0
    expected = torch.randn(8, 8)*.1
    delta = gate*(z@expected)
    basis, c, record = solve([(z,gate,delta,1.)],8,1e-8,10.)
    torch.testing.assert_close((z@basis@c)*gate,delta,atol=1e-5,rtol=1e-5)
    assert torch.isfinite(c).all() and record['rank']==8
    _,c,record=solve([(z,gate,delta,1.)],8,1e-8,.01)
    assert float(torch.linalg.matrix_norm(c,ord=2))<=.010001


@pytest.mark.parametrize('architecture',['anima','qwen_image_21','krea2','moss_image'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_native_terminal_gate_and_fold_are_the_declared_affine_map(architecture,dtype):
    torch.manual_seed(19)
    model, forward = case(architecture,dtype=dtype)
    model.eval()
    port=port_for(architecture)
    block=getattr(model,port.blocks)[1]
    path, projection=port.linear_projection(block)
    import inspect
    captured=[]
    handle=block.register_forward_pre_hook(lambda m,a,k:captured.append((a,k)),with_kwargs=True)
    with torch.no_grad():forward(model)
    handle.remove()
    args,kwargs=captured[0]
    bound=inspect.signature(block.forward).bind(*args,**kwargs);bound.apply_defaults()
    with torch.no_grad():
        base=block(*args,**kwargs)
        gate=port.terminal_gate(block,bound.arguments)
        out=[]
        h=projection.register_forward_hook(lambda m,a,y:out.append(y.clone()))
        block(*args,**kwargs);h.remove()
        transform=torch.randn(projection.out_features,projection.out_features).to(dtype)*.02
        h=projection.register_forward_hook(lambda m,a,y:y+y@transform)
        expected=block(*args,**kwargs);h.remove()
        tolerance=.025 if dtype==torch.bfloat16 else 2e-5
        torch.testing.assert_close(expected.float(),(base+gate*(out[0]@transform)).float(),atol=tolerance,rtol=tolerance)
        projection.weight.copy_(projection.weight+transform.T@projection.weight)
        if projection.bias is not None:projection.bias.copy_(projection.bias+transform.T@projection.bias)
        torch.testing.assert_close(block(*args,**kwargs).float(),expected.float(),atol=tolerance,rtol=tolerance)


def _fit_native(architecture,dtype,device,rewired=False):
    torch.manual_seed(13)
    teacher,forward=case(architecture,device=device,dtype=dtype)
    teacher.eval()
    if rewired:
        from core.rewiring.spec import build_spec, OPERATORS
        port = port_for(architecture)
        spec = build_spec(architecture,[dict(name='main',block_count=6)],
            [dict(id='middle',stream='main',parent=None,start_block=1,end_block=5,down_factor=[2,2],**OPERATORS)],
            port.config(teacher))
        port.topology_port().restore_topology(teacher,spec)
    original=deepcopy(teacher.state_dict())
    with capture(teacher,limit=4,max_bytes=10000000,seed=3) as training:
        with torch.no_grad():forward(teacher)
    with capture(teacher,limit=4,max_bytes=10000000,seed=4) as held:
        with torch.no_grad():forward(teacher)
    for row in training:row['prompt']=0
    for row in held:row['prompt']=1
    student,plan=construct(teacher,architecture,dict(remove=[2],insert=[]))
    keys=set(student.state_dict())
    before=deepcopy(student.state_dict())
    options=dict(deepcopy(DEPTH_CONVERSION_DEFAULTS),compensation='linear_fold',linear_rank=16,
                 max_cache_bytes=100000000,linear_tokens_per_example=64,max_relative_rms=1.,
                 local_updates=0,global_updates=0,precision='fp32' if dtype==torch.float32 else 'bf16')
    with patch('torch.optim.AdamW',side_effect=AssertionError('No optimizer permitted')):
        fit(teacher,student,plan,training,held,options,lambda m,a,k:m(*a,**k))
    assert set(student.state_dict())==keys
    assert plan['linear_folds'][0]['source_anchor']==1
    assert plan['fitted_parameters']
    assert all(torch.equal(v,teacher.state_dict()[k]) for k,v in original.items())
    for name,value in before.items():
        if name not in plan['fitted_parameters']:assert torch.equal(value,student.state_dict()[name])
    clone=deepcopy(student);clone.load_state_dict(student.state_dict(),strict=True)
    with torch.no_grad():torch.testing.assert_close(prediction(forward(clone)),prediction(forward(student)),atol=0,rtol=0)


@pytest.mark.parametrize('architecture',['zimage','ming_image_01'])
def test_post_projection_nonlinearity_is_refused(architecture):
    teacher,_=case(architecture)
    with pytest.raises(ValueError,match='nonlinear normalization'):
        port_for(architecture).linear_projection(getattr(teacher,port_for(architecture).blocks)[0])


def test_first_block_removal_uses_following_survivor_and_disallows_cross_stage():
    model,_=case('anima')
    _,plan=construct(model,'anima',dict(remove=[0,1],insert=[]))
    assert intervals(plan)==[(0,2,2)]
    _,plan=construct(model,'anima',dict(remove=[2],insert=[dict(before=2,donor=1,count=1)]))
    with pytest.raises(ValueError,match='inserted'):intervals(plan)


@pytest.mark.parametrize('architecture',['anima','qwen_image_21','krea2','moss_image'])
def test_fold_stays_inside_a_native_unet_stage(architecture):
    _fit_native(architecture,torch.float32,'cpu',rewired=True)


@pytest.mark.parametrize('architecture',['anima','qwen_image_21','krea2','moss_image'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_linear_fit_never_uses_optimizer_and_keeps_native_state_keys(architecture,dtype):
    _fit_native(architecture,dtype,'cpu')


@pytest.mark.skipif(__import__('os').environ.get('SUSHI_DEPTH_LINEAR_GPU')!='1',reason='Explicit idle GPU acceptance only')
@pytest.mark.parametrize('architecture',['anima','qwen_image_21','krea2','moss_image'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_cuda_analytical_fold(architecture,dtype):
    _fit_native(architecture,dtype,'cuda')
    torch.cuda.empty_cache()
