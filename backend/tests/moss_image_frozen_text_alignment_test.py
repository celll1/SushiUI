"""Fixed Qwen aligns only branch factors, leaving shared base storage untouched."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from core.adapters.groups import TensorGroup
from core.models.moss_image import lora


def unaligned(value):
    storage=torch.empty(value.numel()+1,dtype=value.dtype)
    result=storage[1:].view(value.shape);result.copy_(value)
    assert result.data_ptr()%64
    return result


@pytest.mark.parametrize('fixed',[False,True])
@pytest.mark.parametrize('path',['text_encoder.language_model.layers.0.linear_attn.in_proj_z','layers.0.proj.q'])
def test_generation_aligns_only_fixed_qwen_factors_without_copying_base(monkeypatch,fixed,path):
    base=nn.Linear(8,6);base.weight.data=unaligned(base.weight.detach())
    base_ptr=base.weight.data_ptr();base_values=base.weight.detach().clone()
    tensors={'lora_down.weight':torch.randn(2,8),'lora_up.weight':torch.randn(6,2),'alpha':torch.tensor(3.)}
    group=TensorGroup(path,tensors)
    original=lora.build_adapter_branch
    def build(*args,**kwargs):
        branch=original(*args,**kwargs)
        for parameter in branch.trainable_parameters():parameter.data=unaligned(parameter.detach())
        return branch
    monkeypatch.setattr(lora,'build_adapter_branch',build)
    file=SimpleNamespace(metadata={'moss_text_update':'frozen'} if fixed else {},unet_layer_weights={},strength=1.)
    branch=lora.build_branch(SimpleNamespace(base=base,prepared={path:group},module_path=path,file=file)).branch
    aligned=fixed and path.startswith('text_encoder.')
    for name,value in branch.branch_tensors().items():
        assert (value.data_ptr()%64==0)==aligned
        assert torch.equal(value,tensors[name])
    assert base.weight.data_ptr()==base_ptr and torch.equal(base.weight,base_values)
    if aligned:
        x=torch.randn(1,4,8)
        expected=base(x)+torch.nn.functional.linear(torch.nn.functional.linear(x,tensors['lora_down.weight']),tensors['lora_up.weight'])*1.5
        torch.testing.assert_close(branch(x),expected,atol=0,rtol=0)
