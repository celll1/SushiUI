"""Portable operator geometry, native conditioning, artifacts and calibration."""
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from core.block_ops.modules import pack, unpack, shared_ffn
from core.block_ops.ports import metadata, restore, read
from core.depth.conversion import construct, preview
from core.depth.ports import port_for
from depth_test_models import case


@pytest.mark.parametrize('shape', [(4,6),(3,5),(1,1)])
@pytest.mark.parametrize('origin', [(0,0),(1,3),(4,2)])
def test_phase_roundtrip_shared_ffn_and_global_anchor(shape, origin):
    h,w = shape
    x = torch.randn(2,h*w,8,requires_grad=True)
    phases,valid,layout = pack(x,h,w,2,origin)
    assert valid.sum() == h*w
    assert torch.equal(unpack(phases,layout),x)
    ffn = torch.nn.Sequential(torch.nn.LayerNorm(8),torch.nn.Linear(8,12),torch.nn.GELU(),torch.nn.Linear(12,8))
    torch.testing.assert_close(shared_ffn(x,ffn,(h,w,0,origin),2),ffn(x),atol=2e-7,rtol=2e-6)
    shared_ffn(x,ffn,(h,w,0,origin),2).square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0


@pytest.mark.parametrize('architecture',['anima','krea2'])
@pytest.mark.parametrize('kind',['packed_attention','cnn_attention'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_native_conversion_conditions_gradients_and_descriptor(architecture,kind,dtype):
    torch.manual_seed(12)
    teacher,forward = case(architecture,dtype=dtype)
    before = {n:v.clone() for n,v in teacher.state_dict().items()}
    student,plan = construct(teacher,architecture,dict(remove=[],insert=[],replace=[dict(block=2,kind=kind,rank=8)]))
    with torch.no_grad():
        a,b = forward(teacher),forward(student)
        a,b = (a.sample if hasattr(a,'sample') else a[0] if isinstance(a,tuple) else a), (b.sample if hasattr(b,'sample') else b[0] if isinstance(b,tuple) else b)
    assert a.shape==b.shape and torch.isfinite(b).all()
    assert all(torch.equal(v,teacher.state_dict()[n]) for n,v in before.items())
    port = port_for(architecture)
    attention = getattr(getattr(student,port.blocks)[2],'self_attn' if architecture=='anima' else 'attn')
    value = forward(student)
    value = value.sample if hasattr(value,'sample') else value[0] if isinstance(value,tuple) else value
    value.float().square().mean().backward()
    assert attention.spatial_operator.local.weight.grad.abs().sum()>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in student.parameters())
    md = metadata(student,architecture)
    assert read(md,architecture)[0]['kind']==kind
    if architecture=='anima' and kind=='cnn_attention':
        assert not hasattr(attention,'q_proj')
        assert plan['parameter_map']['blocks.2.self_attn.q_proj.weight'] is None
    assert plan['parameter_map'][f'{port.blocks}.2.'+('mlp.layer1.weight' if architecture=='anima' else 'ff.up.weight')]


@pytest.mark.parametrize('kind',['packed_attention','cnn_attention'])
@pytest.mark.parametrize('architecture',['anima','krea2'])
def test_native_artifact_roundtrip_and_tamper_rejection(tmp_path,kind,architecture):
    from safetensors.torch import save_file
    from core.depth.artifacts import publish,describe_source
    from core.rewiring.spec import canonical_json
    from core.models.anima.anima_loader import load_anima_dit
    teacher,forward=case(architecture)
    path=tmp_path/'source.safetensors'
    config_key='transformer_config' if architecture=='anima' else 'krea2_config'
    save_file(teacher.state_dict(),str(path),metadata={config_key:canonical_json(port_for(architecture).config(teacher)),
        'model_type':architecture,'synthetic':'yes'})
    source=describe_source(path,architecture)
    student,plan=construct(teacher,architecture,dict(remove=[],insert=[],replace=[dict(block=2,kind=kind,rank=8)]))
    published=publish(student,teacher,source,plan,'operator.safetensors')
    if architecture == 'anima':
        restored=load_anima_dit(published['model_path'],dtype=torch.float32)
    else:
        from core.models.krea2.vendor.single_file import load_single_file
        restored=load_single_file(published['model_path'],torch_dtype=torch.float32)['transformer']
    for model in (student,restored):
        for parameter in model.parameters():parameter.data=parameter.data.clone()
    with torch.no_grad():torch.testing.assert_close(forward(restored),forward(student),atol=0,rtol=0)
    md=metadata(student,architecture);md['sushi.block_operators_sha256']='0'*64
    with pytest.raises(ValueError,match='identity'):read(md,architecture)


def test_replacement_preflight_rejects_ambiguous_and_unsupported_edits():
    model,_=case('anima')
    with pytest.raises(ValueError,match='cannot remove'):
        preview(model,'anima',dict(remove=[2],insert=[],replace=[dict(block=2,kind='cnn_attention')]))
    qwen,_=case('qwen_image_21')
    with pytest.raises(ValueError,match='unsupported'):
        preview(qwen,'qwen_image_21',dict(remove=[],insert=[],replace=[dict(block=2,kind='cnn_attention')]))


@pytest.mark.parametrize('kind',['packed_attention','cnn_attention'])
def test_krea_prefix_update_is_retained_and_text_conditions_image(kind):
    from core.block_ops.ports import install
    torch.manual_seed(72)
    model,_=case('krea2')
    native=model.transformer_blocks[2].attn
    x=torch.randn(1,19,24)
    mask=torch.ones(1,1,1,19,dtype=torch.bool);mask[...,2]=False
    with torch.no_grad():before=native(x,mask)
    install(model,'krea2',[dict(block=2,kind=kind,rank=8)])
    with torch.no_grad():
        actual=native(x,mask,operator_grid=(4,4,3,(0,0)))
        changed=x.clone();changed[:,:2]+=2
        conditioned=native(changed,mask,operator_grid=(4,4,3,(0,0)))
    torch.testing.assert_close(actual[:,:3],before[:,:3],atol=1e-6,rtol=1e-6)
    assert not torch.allclose(actual[:,3:],conditioned[:,3:])


def test_replacement_fitting_uses_disjoint_prompts_and_keeps_ffn():
    from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
    from core.depth.fitting import fit
    teacher,forward=case('anima')
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],replace=[dict(block=2,kind='cnn_attention',rank=8)]))
    x,text,t=torch.randn(1,2,1,8,8),torch.randn(1,3,12),torch.tensor([.4])
    row=dict(args=(x,t,text),kwargs=dict(padding_mask=x.new_zeros(1,1,8,8)),prompt=0,ordinal=1)
    with torch.no_grad():row['target']=teacher(*row['args'],**row['kwargs']).detach()
    holdout=deepcopy(row);holdout['prompt']=1
    before=student.blocks[2].mlp.layer1.weight.detach().clone()
    options=dict(deepcopy(DEPTH_CONVERSION_DEFAULTS),local_updates=2,global_updates=1,
        precision='fp32',learning_rate=1e-4,max_relative_rms=1,linear_rank=8)
    fit(teacher,student,plan,[row],[holdout],options,lambda m,a,k:m(*a,**k))
    assert torch.equal(before,student.blocks[2].mlp.layer1.weight)
    assert plan['operator_linear_folds'] and plan['fitted_parameters']
    assert all('self_attn' in n for n in plan['fitted_parameters'])


@pytest.mark.parametrize('architecture',['anima','krea2'])
@pytest.mark.parametrize('kind',['packed_attention','cnn_attention'])
def test_parent_unet_operator_uses_actual_stage_grid(architecture,kind):
    from core.models.components.parent_grid import ParentGrid
    from core.rewiring.spec import build_spec,OPERATORS
    from core.depth.examples import prediction
    teacher,forward=case(architecture)
    port=port_for(architecture)
    spec=build_spec(architecture,[dict(name='main',block_count=6)],
        [dict(id='middle',stream='main',parent=None,start_block=2,end_block=4,down_factor=[2,2],**OPERATORS)],
        port.config(teacher),parent_grid=ParentGrid(16,32).declaration())
    port.topology_port().restore_topology(teacher,spec)
    student,plan=construct(teacher,architecture,dict(remove=[],insert=[],replace=[dict(block=1,kind=kind,rank=8)]))
    value=prediction(forward(student))
    value.float().square().mean().backward()
    assert torch.isfinite(value).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in student.parameters())
