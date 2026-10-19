"""MOSS terminal affine algebra, topology-safe calibration and publication boundaries."""
from copy import deepcopy
from unittest.mock import patch
import inspect
import pytest
import torch
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from core.depth.conversion import construct
from core.depth.fitting import fit
from core.depth.ports import port_for
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.residual_unet import restore_topology
from moss_image_training_public_test import package,topology


def call(model,args,kwargs):return model(*args,**kwargs)


def examples(model,dtype=torch.float32,*,size=4):
    rows=[]
    for index in range(6):
        args=(torch.randn(2,model.config.latent_channels,size,size,dtype=dtype),torch.tensor([100.+100*index,900.-100*index]),torch.randn(2,5,model.config.text_dim,dtype=dtype))
        kwargs=dict(encoder_attention_mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool))
        with torch.no_grad():target=model(*args,**kwargs).sample.detach()
        rows.append(dict(args=args,kwargs=kwargs,target=target,prompt=index//3,fraction=(index%3)/2))
    return rows[:3],rows[3:]


def settings(**extra):
    return dict(DEPTH_CONVERSION_DEFAULTS,**dict(compensation='linear_fold',local_updates=0,global_updates=0,precision='fp32',
        linear_rank=16,linear_tokens_per_example=32,max_cache_bytes=100000000,max_relative_rms=1.,**extra))


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_moss_batched_zero_and_signed_gate_fold_matches_native_forward(dtype):
    torch.manual_seed(506)
    model=MOSSImageTransformer(dim=32,ffn_dim=64,freq_dim=8,latent_channels=8,num_heads=2,num_layers=4,text_dim=16).to(dtype).eval()
    block=model.layers[0];projection=block.proj['ffn_down']
    x=torch.randn(2,9,32,dtype=dtype);rope=model.rope(2,3,3,'cpu').to(dtype)
    modulation=torch.randn(2,6,32,dtype=dtype);modulation[0,5]=0;modulation[1,5]=torch.linspace(-1,1,32).to(dtype)
    args=(x,rope,modulation);bound=inspect.signature(block.forward).bind(*args);bound.apply_defaults()
    gate=port_for('moss_image').terminal_gate(block,bound.arguments)
    torch.testing.assert_close(gate,modulation[:,5,None,:],rtol=0,atol=0)
    with torch.no_grad():
        base=block(*args);outputs=[]
        hook=projection.register_forward_hook(lambda m,a,y:outputs.append(y.clone()))
        block(*args);hook.remove()
        transform=torch.randn(32,32,dtype=dtype)*.03
        expected=base+(outputs[0]@transform)*modulation[:,5,None,:]
        projection.weight.copy_(projection.weight+transform.T@projection.weight)
        actual=block(*args)
    tolerance=.025 if dtype==torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual.float(),expected.float(),atol=tolerance,rtol=tolerance)
    torch.testing.assert_close(actual[0],base[0],atol=0,rtol=0)


@pytest.mark.parametrize('layout',['flat','residual','gated','hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_masked_batch_native_removal_keeps_only_declared_projection_changes(tmp_path,layout,dtype):
    torch.manual_seed(507);teacher=package(tmp_path).to(dtype).eval()
    if layout!='flat':
        spec=topology(teacher,preserve=layout=='gated')
        if layout=='hybrid':
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':teacher.config.dim})
        restore_topology(teacher,spec)
    source=deepcopy(teacher.state_dict());training,holdout=examples(teacher,dtype)
    student,plan=construct(teacher,'moss_image',dict(remove=[1],insert=[]))
    before=deepcopy(student.state_dict());ids={name:id(p) for name,p in student.named_parameters()}
    options=settings();options['precision']='bf16' if dtype==torch.bfloat16 else 'fp32'
    with patch('torch.optim.AdamW',side_effect=AssertionError('Analytical folding must not construct an optimizer')):
        fit(teacher,student,plan,training,holdout,options,call)
    assert plan['fitted_parameters'] and plan['linear_folds']
    assert all(name.endswith('.proj.ffn_down.weight') for name in plan['fitted_parameters'])
    assert {name:id(p) for name,p in student.named_parameters()}==ids
    for name,value in before.items():
        if name not in plan['fitted_parameters']:torch.testing.assert_close(student.state_dict()[name],value,rtol=0,atol=0)
    for name,value in source.items():torch.testing.assert_close(teacher.state_dict()[name],value,rtol=0,atol=0)
    assert any(not torch.equal(before[name],student.state_dict()[name]) for name in plan['fitted_parameters'])
    assert plan['metrics']['after']['all']['relative_rms']<=1.
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in student.modules())
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in teacher.modules())


@pytest.mark.parametrize('method',['linear_fold','none'])
def test_strict_heldout_gate_rejects_unacceptable_candidate(tmp_path,method):
    torch.manual_seed(508);teacher=package(tmp_path).eval();training,holdout=examples(teacher)
    student,plan=construct(teacher,'moss_image',dict(remove=[1],insert=[]))
    options=settings();options.update(compensation=method,max_relative_rms=0.)
    with pytest.raises(ValueError,match='held-out prediction tolerance'):fit(teacher,student,plan,training,holdout,options,call)
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in teacher.modules())


def test_none_preserves_native_survivors_exactly(tmp_path):
    teacher=package(tmp_path).eval();training,holdout=examples(teacher)
    student,plan=construct(teacher,'moss_image',dict(remove=[1],insert=[]));before=deepcopy(student.state_dict())
    options=settings();options['compensation']='none'
    with patch('torch.optim.AdamW',side_effect=AssertionError('No optimizer permitted')):fit(teacher,student,plan,training,holdout,options,call)
    assert plan['fitted_parameters']==[] and 'linear_folds' not in plan
    for name,value in before.items():torch.testing.assert_close(student.state_dict()[name],value,rtol=0,atol=0)


@pytest.mark.parametrize('failure',['memory','cancel','fp16'])
def test_early_fold_boundaries_release_hooks_without_changing_source(tmp_path,failure):
    from core.rewiring.fitting import InitializationCancelled
    dtype=torch.float16 if failure=='fp16' else torch.float32
    teacher=package(tmp_path).to(dtype).eval();training,holdout=examples(teacher,dtype)
    source=deepcopy(teacher.state_dict());student,plan=construct(teacher,'moss_image',dict(remove=[1],insert=[]))
    options=settings()
    if failure=='memory':options['max_cache_bytes']=1
    expected=InitializationCancelled if failure=='cancel' else ValueError
    with pytest.raises(expected):fit(teacher,student,plan,training,holdout,options,call,cancelled=lambda:failure=='cancel')
    for name,value in source.items():torch.testing.assert_close(teacher.state_dict()[name],value,rtol=0,atol=0)
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in student.modules())
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in teacher.modules())
