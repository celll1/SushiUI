"""Recorded ConvRot functions preserve precision, activity, rollback and gradients."""
import json
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from core.models.moss_image import convrot_training as policy


def artifact(root,model,function,*,name='adapter',step_range=None):
    from core.models.moss_image.lora import flatten_to_key
    path='layers.0.proj.q';base=policy.packed(model)[path];rank=3
    down=torch.randn(rank,base.in_features)*.2;up=torch.randn(base.out_features,rank)*.2
    prefix=flatten_to_key(path)
    record=dict(format=policy.FORMAT,base_function=function,targets=sorted(policy.packed(model)))
    target=root/(name+'.safetensors')
    save_file({prefix+'.lora_down.weight':down,prefix+'.lora_up.weight':up,prefix+'.alpha':torch.tensor(float(rank))},str(target),
        metadata=dict(model_type='moss_image',moss_lora_layout='paths-v1',**{policy.KEY:json.dumps(record)}))
    return target,down,up


def loaded(tmp_path,monkeypatch):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_frozen_caption_relora_test import source
    from core.models.moss_image.loader import load_components
    cpu_backend(monkeypatch);torch.manual_seed(109);source(tmp_path,'native',packed=True)
    return load_components(tmp_path/'base',torch_dtype=torch.bfloat16)['transformer']


@pytest.mark.parametrize('function',['dequantized','convrot_bf16'])
def test_recorded_branches_preserve_fp32_factor_precision_and_base(tmp_path,monkeypatch,function):
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.adapters.composite import CompositeAdapterLayer
    model=loaded(tmp_path,monkeypatch);path,down,up=artifact(tmp_path,model,function)
    base=model.layers[0].proj['q'];x=torch.randn(2,7,base.in_features,dtype=torch.bfloat16)
    before=base(x)
    session=make_session(str,lambda *a:None);owner=component(model)
    load_session(session,[dict(path=str(path))],model,owner)
    try:
        wrapper=model.layers[0].proj['q'];branch=wrapper.branches[0]
        assert branch.lora_down.weight.dtype==torch.float32 and branch.lora_up.weight.dtype==torch.float32
        expected_base=base._dequant_forward(x) if function=='dequantized' else before
        delta=F.linear(F.linear(x,down.to(x.dtype)),up.to(x.dtype))
        torch.testing.assert_close(wrapper(x),expected_base+delta,atol=0,rtol=0)
        assert not base._force_dequant
    finally:session.unload([owner])
    assert model.layers[0].proj['q'] is base and not any(isinstance(item,CompositeAdapterLayer) for item in model.modules())
    assert policy.describe(model) is None


@pytest.mark.parametrize('function',['dequantized','convrot_bf16'])
def test_step_activity_and_zero_strength_restore_native_function(tmp_path,monkeypatch,function):
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    model=loaded(tmp_path,monkeypatch);path,_,_=artifact(tmp_path,model,function)
    base=model.layers[0].proj['q'];x=torch.randn(2,4,base.in_features,dtype=torch.bfloat16);native=base(x)
    session=make_session(str,lambda *a:None);owner=component(model)
    load_session(session,[dict(path=str(path),step_range=[250,750])],model,owner)
    wrapper=model.layers[0].proj['q']
    for step in (0,7):session.set_step(step,8);torch.testing.assert_close(wrapper(x),native,atol=0,rtol=0)
    session.set_step(5,8);assert not torch.equal(wrapper(x),native)
    session.unload([owner]);load_session(session,[dict(path=str(path),strength=0.)],model,owner)
    torch.testing.assert_close(model.layers[0].proj['q'](x),native,atol=0,rtol=0)
    session.unload([owner]);assert model.layers[0].proj['q'] is base


@pytest.mark.parametrize('damage',['dtype','targets','mixed'])
def test_generation_refuses_before_mutation_and_recovers(tmp_path,monkeypatch,damage):
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    model=loaded(tmp_path,monkeypatch);base=model.layers[0].proj['q']
    good,_,_=artifact(tmp_path,model,'dequantized',name='good');bad,_,_=artifact(tmp_path,model,'convrot_bf16',name='bad')
    if damage=='dtype':
        for child in policy.packed(model).values():child.compute_dtype=torch.float32
    if damage=='targets':
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(str(bad),framework='pt',device='cpu') as h:meta=h.metadata()
        record=json.loads(meta[policy.KEY]);record['targets'].pop();meta[policy.KEY]=json.dumps(record)
        save_file(load_file(str(bad)),str(bad),metadata=meta)
    session=make_session(str,lambda *a:None);owner=component(model)
    configs=[dict(path=str(bad))]+([dict(path=str(good))] if damage=='mixed' else [])
    with pytest.raises(ValueError):load_session(session,configs,model,owner)
    assert model.layers[0].proj['q'] is base and policy.describe(model) is None
    load_session(session,[dict(path=str(good))],model,owner);session.unload([owner]);assert model.layers[0].proj['q'] is base


@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
@pytest.mark.parametrize('shape',[(2,256),(2,3,256)])
@pytest.mark.parametrize('bias',[False,True])
def test_real_autograd_equation_and_retained_tensors(tmp_path,monkeypatch,mode,shape,bias):
    from types import SimpleNamespace
    from torch import nn
    from moss_image_convrot_cpu_backend import cpu_backend
    from quantized_frozen_training_fused_test import _convrot_layer
    cpu_backend(monkeypatch);child=_convrot_layer(dtype=torch.bfloat16,bias=bias)
    model=nn.Module();model.layers=nn.ModuleList([nn.Module()]);model.layers[0].q=child
    model.text_embedder=nn.Module();model.text_embedder.blocks=nn.ModuleList([])
    trainer=SimpleNamespace(config=dict(training_method='lora',qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16'),
        transformer=model,device='cpu',weight_dtype=torch.bfloat16,training_dtype=torch.bfloat16)
    policy.configure_training(trainer)
    x=torch.randn(*shape,dtype=torch.bfloat16,requires_grad=True);saved=[]
    with torch.autograd.graph.saved_tensors_hooks(lambda t:(saved.append(t),t)[1],lambda t:t):actual=child(x)
    weight=torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(child.weight,child.weight_scale.reshape(-1,1),256,2)
    expected=F.linear(x.detach(),weight,None if child.bias is None else child.bias.to(x.dtype))+.03125
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    gradient=torch.randn_like(actual);actual.backward(gradient)
    torch.testing.assert_close(x.grad,gradient@weight,atol=0,rtol=0)
    assert child.weight.grad is None and child.weight_scale.grad is None
    if mode=='transient_bf16':assert len(saved)==2 and saved[0].data_ptr()==child.weight.data_ptr() and saved[1].data_ptr()==child.weight_scale.data_ptr()
    elif mode=='cached_bf16':assert len(saved)==1 and saved[0].data_ptr()==child._frozen_training_backward_weight.data_ptr()
    else:assert not saved
    assert not any('_frozen_training' in key for key in model.state_dict())
    assert not torch.cuda.is_initialized()
