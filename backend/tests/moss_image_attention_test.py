"""Dense MOSS attention output/backward and selection contracts."""
from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image.attention import install_attention,select_backend
from core.models.moss_image.vendor import pipeline_moss_image as native
from core.attention.registry import BACKENDS
from core.attention.observed import begin_generation,observed_backends
from moss_image_native_test import CONFIG


def legacy(q,k,v,rope,heads,**kwargs):
    shape=(*q.shape[:2],heads,q.shape[-1]//heads)
    q=native._rotate(q.reshape(shape),rope).transpose(1,2)
    k=native._rotate(k.reshape(shape),rope).transpose(1,2)
    v=v.reshape(shape).transpose(1,2)
    return F.scaled_dot_product_attention(q.to(v.dtype),k.to(v.dtype),v).transpose(1,2).flatten(2)


@pytest.mark.parametrize('topology',['native','gated','parent'])
@pytest.mark.parametrize('checkpoint',[False,True])
def test_native_full_model_output_and_parameter_gradients_match_legacy(monkeypatch,topology,checkpoint):
    torch.manual_seed(70)
    model=native.MOSSImageTransformer(**dict(CONFIG,num_layers=4)).train()
    if topology!='native':
        from core.models.moss_image.residual_unet import restore_topology
        from moss_image_parent_grid_test import parent_spec
        from moss_image_training_public_test import topology as gated
        restore_topology(model,parent_spec(model) if topology=='parent' else gated(model))
    if checkpoint:model.enable_gradient_checkpointing()
    x=torch.randn(2,8,2,4);text=torch.randn(2,5,16);mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    time=torch.tensor([200.,700.]);probe=torch.randn_like(x)
    install_attention(model,'normal',training=True)
    actual=model(x,time,text,mask).sample
    (actual*probe).sum().backward()
    gradients={name:value.grad.clone() for name,value in model.named_parameters() if value.grad is not None}
    model.zero_grad(set_to_none=True)
    monkeypatch.setattr(native,'_attention',legacy)
    expected=model(x,time,text,mask).sample
    (expected*probe).sum().backward()
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    assert gradients
    for name,value in model.named_parameters():
        if name in gradients:torch.testing.assert_close(value.grad,gradients[name],atol=4e-6,rtol=4e-5)


def test_training_handler_installs_all_blocks_and_validates_before_load():
    from core.training.ops.moss_image_ops import setup_attention_backend
    from core.models.moss_image.training_options import preflight_training
    model=native.MOSSImageTransformer(**CONFIG)
    setup_attention_backend(SimpleNamespace(transformer=model,attention_backend='flash',config={}))
    modules=[item for item in model.modules() if isinstance(item,(native._Block,native._TextBlock))]
    assert len(modules)==len(model.layers)+2 and all(item._attention_backend=='flash' for item in modules)
    for backend in ('flash','tq','auto','sdpa','normal','native','none'):
        preflight_training(dict(attention_backend=backend),method='lora')
    for backend in ('sage','sla','unknown'):
        with pytest.raises(ValueError):preflight_training(dict(attention_backend=backend),method='lora')


def test_conduit_routing_observation_and_training_failure(monkeypatch):
    calls=[]
    def kernel(q,k,v,**kwargs):
        calls.append((q.shape,q.dtype,torch.is_grad_enabled()))
        return BACKENDS['native'].fn(q,k,v,**kwargs)
    monkeypatch.setitem(BACKENDS,'flash',replace(BACKENDS['flash'],fn=kernel,needs_half_dtype=False))
    model=native.MOSSImageTransformer(**CONFIG).train()
    install_attention(model,'flash',training=True)
    x=torch.randn(1,8,2,3);text=torch.randn(1,4,16);time=torch.tensor([500.])
    begin_generation(700011)
    model(x,time,text).sample.square().mean().backward()
    assert len(calls)==len(model.layers)+2 and all(row[2] for row in calls)
    assert observed_backends(700011)==('flash',)
    monkeypatch.setitem(BACKENDS,'flash',replace(BACKENDS['flash'],fn=lambda *a,**k:None))
    with pytest.raises(RuntimeError,match='kernel failed'):model(x,time,text)
    model.eval();begin_generation(700012)
    with torch.no_grad():assert torch.isfinite(model(x,time,text).sample).all()
    assert observed_backends(700012)==('native',)


def test_generation_selection_resets_and_rejects_structural_backend(tmp_path):
    from moss_image_generation_backend_test import manager as manager_fixture,params
    from api.error_handlers import ValidationError
    from api.arch_capabilities import ARCH_UNSUPPORTED
    owner=manager_fixture.__wrapped__(tmp_path)
    assert 'attention_type' not in ARCH_UNSUPPORTED['moss_image']
    begin_generation(700013)
    values=params(attention_type='flash')
    owner.generate_txt2img(values)
    assert values['moss_image_actual']['attention_backend_requested']=='flash'
    assert observed_backends(700013)==('native',) # FP32 capability fallback
    from api.generation_utils import record_attention_backend
    assert record_attention_backend(values,700013)=='native'
    assert values['attention_backend']=='native' and values['attention_type']=='flash'
    owner.generate_txt2img(params(attention_type='normal'))
    assert owner.current_attention_type=='native'
    assert all(item._attention_backend=='native' for item in owner.moss_image_components['transformer'].layers)
    with pytest.raises(ValidationError):owner.generate_txt2img(params(attention_type='sla'))
