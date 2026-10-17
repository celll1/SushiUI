"""Native output, gradients, RNG and auxiliary streams must survive U-Net init."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from core.rewiring.spec import build_spec, OPERATORS, checkpoint_metadata, read_checkpoint_metadata
from core.rewiring.preservation import install, retire_teacher, validate_loaded
from core.rewiring.runtime import run_rewired_stream


def graph(architecture='anima', nested=True):
    regions=[dict(id='outer',stream='main',parent=None,start_block=1,end_block=6,
                  down_factor=[2,2],**dict(OPERATORS,up='nearest'))]
    if nested:
        regions.append(dict(id='inner',stream='main',parent='outer',start_block=2,end_block=5,
                            down_factor=[2,2],**dict(OPERATORS,up='nearest')))
    return build_spec(architecture,[dict(name='main',block_count=7)],regions,{},preserve_output='gated_teacher_v1')


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('prefix,groups',[(0,1),(3,1),(5,3)])
def test_nested_initial_output_and_native_parameter_gradient_are_preserved(dtype,prefix,groups):
    torch.manual_seed(719)
    model=nn.Module(); model.layers=nn.ModuleList(nn.Linear(6,6) for _ in range(7))
    model.to(dtype=dtype)
    spec=graph()
    install(model,spec)
    x=torch.randn(2,prefix+groups*8*12,6,dtype=dtype,requires_grad=True)
    def block(i,value,context):
        # Prefix and image tokens interact, exposing joint-attention drift.
        return value+model.layers[i](value+value.mean(1,keepdim=True)).tanh()
    teacher=x
    for i in range(7): teacher=block(i,teacher,None)
    actual=run_rewired_stream(x,spec,'main',groups*8,12,prefix,None,block,
        lambda *args:None,grid_groups=groups,preservation=model.rewiring_preservation)
    assert torch.equal(actual,teacher)
    inputs=[x,*model.layers.parameters()]
    expected=torch.autograd.grad(teacher.float().square().mean(),inputs,retain_graph=True)
    gradients=torch.autograd.grad(actual.float().square().mean(),inputs,retain_graph=True)
    for left,right in zip(expected,gradients):
        torch.testing.assert_close(left,right,atol=0,rtol=0)
    actual.float().square().mean().backward()
    assert model.rewiring_preservation.regions['outer'].gate.grad is not None
    assert torch.isfinite(model.rewiring_preservation.regions['outer'].gate.grad)


def test_dropout_rng_is_the_flat_stream_rng():
    model=nn.Linear(4,4); spec=graph(); install(model,spec)
    x=torch.randn(1,8*8,4)
    def block(i,value,context):
        return torch.nn.functional.dropout(value+.01*(i+1),p=.1,training=True)
    torch.manual_seed(45)
    teacher=x
    for i in range(7):teacher=block(i,teacher,None)
    expected_rng=torch.get_rng_state()
    torch.manual_seed(45)
    actual=run_rewired_stream(x,spec,'main',8,8,0,None,block,lambda *args:None,
                              preservation=model.rewiring_preservation)
    assert torch.equal(actual,teacher)
    assert torch.equal(torch.get_rng_state(),expected_rng)


def test_negative_gate_stays_trainable():
    from core.rewiring.preservation import RegionGate
    region=RegionGate()
    region.gate.data.fill_(-.2)
    region(torch.zeros(1),torch.ones(1)).sum().backward()
    assert region.gate.grad > 0


def test_active_teacher_refuses_nonsequential_block_swap():
    from types import SimpleNamespace
    from core.rewiring.preservation import validate_execution
    model=nn.Linear(4,4); install(model,graph())
    with pytest.raises(ValueError,match='Block Swap'):
        validate_execution(model,SimpleNamespace(blocks_to_swap=1))
    validate_execution(model,SimpleNamespace(blocks_to_swap=0))
    retire_teacher(model)
    validate_execution(model,SimpleNamespace(blocks_to_swap=1))


@pytest.mark.parametrize('field,value,reason',[
    ('gate',torch.tensor(float('nan')),'finite'),
    ('coarse_only',torch.tensor(.5),'boolean'),
])
def test_saved_preservation_state_is_validated_without_a_codec(field,value,reason):
    model=nn.Linear(4,4); install(model,graph())
    state=model.state_dict()
    state['rewiring_preservation.regions.outer.'+field]=value
    with pytest.raises(ValueError,match=reason):
        model.load_state_dict(state,assign=True)


def test_gate_round_trip_and_explicit_teacher_retirement(tmp_path):
    model=nn.Linear(4,4);spec=graph(nested=False);install(model,spec)
    model.rewiring_preservation.regions['outer'].gate.data.fill_(.25)
    from safetensors.torch import save_file,load_file
    path=tmp_path/'model.safetensors'
    save_file(model.state_dict(),str(path),metadata=checkpoint_metadata(spec))
    from safetensors import safe_open
    with safe_open(str(path),framework='pt') as f:
        restored_spec=read_checkpoint_metadata(f.metadata())
    restored=nn.Linear(4,4);install(restored,restored_spec)
    restored.load_state_dict(load_file(str(path)),strict=True)
    assert restored.rewiring_preservation.regions['outer'].gate == .25
    retire_teacher(restored)
    calls=[]
    result=run_rewired_stream(torch.ones(1,64,4),spec,'main',8,8,0,None,
        lambda i,x,c:(calls.append(i) or x+1),lambda *args:None,preservation=restored.rewiring_preservation)
    assert calls==list(range(7))
    assert torch.equal(result,torch.full_like(result,8))
    with pytest.raises(ValueError,match='structural weights'):
        validate_loaded(restored,['rewiring_preservation.regions.outer.gate'])
