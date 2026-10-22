"""Real compiled adapter/control gradients against independent eager owners."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from moss_image_compile_test import backend
from core.models.moss_image.training_compile import configure


def compile_owner(model,method='lora'):
    return SimpleNamespace(config={'training_method':method},transformer=model,torch_compile='default',
        torch_compile_dynamic=False,blocks_to_swap=0,trains_base_weights=False,log_prefix='adapter-compile')


def adapted(tmp_path,algorithm,decompose,packed,dtype):
    from moss_image_adapter_test import base
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    value=base(tmp_path,packed).to(dtype=dtype).requires_grad_(False).train()
    trainer=SimpleNamespace(transformer=value,train_unet=True,train_text_encoder=False,unet_lr=.01,
        config={},adapter_algorithm=algorithm,adapter_config={'factor':4,'decompose_both':True} if algorithm=='lokr' else {},weight_decompose=decompose)
    adapter=MossImageLoRAAdapter(trainer,4,4,lora_dtype=torch.float32);layers={}
    adapter.apply_lora_to_unet(layers);adapter.setup_trainable_parameters(layers)
    with torch.no_grad():
        for layer in layers.values():
            for p in layer.trainable_parameters():p.normal_(std=.05)
    return value


def compare(reference,value,args,extra=None,reference_extra=None):
    dtype=args[0].dtype
    left=[x.detach().clone().requires_grad_() for x in args]
    right=[x.detach().clone().requires_grad_() for x in args]
    expected=reference(*left,**(reference_extra or {})).sample
    actual=value(*right,**(extra or {})).sample
    atol,rtol=(.002,.03) if dtype==torch.bfloat16 else (3e-6,2e-4)
    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
    expected.float().square().mean().backward();actual.float().square().mean().backward()
    for a,b in zip(left,right):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=atol,rtol=rtol)
    for name,p in reference.named_parameters():
        q=dict(value.named_parameters())[name];assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=atol,rtol=rtol,msg=name)
    assert all(entry['status']=='executed' for entry in value._moss_compile_report['blocks'].values())
    assert not any('_orig_mod' in key for key in value.state_dict())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('algorithm,decompose,packed',[
 ('lora',False,False),('loha',False,False),('lokr',False,False),('lora',True,False),
 ('lora',False,True),('loha',False,True),('lokr',False,True)])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_aot_adapter_all_gradients(tmp_path,monkeypatch,algorithm,decompose,packed,dtype):
    from moss_image_native_test import inputs
    graphs,calls=backend(monkeypatch);torch.manual_seed(19)
    reference=adapted(tmp_path,algorithm,decompose,packed,dtype);value=deepcopy(reference)
    reference.enable_gradient_checkpointing();value.enable_gradient_checkpointing()
    configure(compile_owner(value))
    args=[x.to(dtype=dtype) if index!=1 else x for index,x in enumerate(inputs())]
    compare(reference,value,args)
    assert graphs


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_real_aot_control_all_gradients(tmp_path,monkeypatch,packed,checkpointing):
    from moss_image_adapter_test import base
    from moss_image_native_test import inputs
    from core.models.moss_image.control import MossImageControl
    graphs,calls=backend(monkeypatch);torch.manual_seed(31)
    reference=base(tmp_path,packed).requires_grad_(False).train();value=deepcopy(reference)
    reference.gradient_checkpointing=checkpointing;value.gradient_checkpointing=checkpointing
    a=MossImageControl(reference.config,rank=2,conditioning_channels=4);b=deepcopy(a)
    with torch.no_grad():
        for module in a.blocks:
            module.up.weight.normal_(std=.05)
    b.load_state_dict(a.state_dict())
    configure(compile_owner(value,'controlnet'))
    images=torch.rand(1,3,32,48)
    compare(reference,value,inputs(),dict(control=b,control_images=images),dict(control=a,control_images=images))
    for name,p in a.named_parameters():
        q=dict(b.named_parameters())[name];assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=2e-4,msg=name)
    assert any(p.grad.abs().sum()>0 for p in b.parameters()) and graphs
