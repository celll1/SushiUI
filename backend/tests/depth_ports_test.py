"""Actual native forwards and strict reloads across declared depth ports."""
from copy import deepcopy
import json

import pytest
import torch
from safetensors.torch import save_file

from core.depth.conversion import construct
from core.depth.examples import prediction
from core.depth.ports import port_for


def native_case(architecture,dtype):
    if architecture=='qwen_image_21':
        from core.models.qwen_image_21.vendor import QwenImage21Transformer2DModel
        from qwen_partition_full_checkpoint_test import _forward
        model=QwenImage21Transformer2DModel(in_channels=8,out_channels=8,num_layers=6,
            attention_head_dim=16,num_attention_heads=2,context_in_dim=32,mlp_ratio=2,axes_dims_rope=(4,6,6))
        grid=torch.randn(1,4,4,8).to(dtype)
        return model.to(dtype),lambda m:_forward(m,grid)
    if architecture=='ming_image_01':
        from core.models.ming_image_01.model_definition import create_transformer
        config=dict(dim=24,n_layers=6,n_refiner_layers=1,n_heads=3,n_kv_heads=3,cap_feat_dim=8,
            in_channels=16,axes_dims=[2,2,4],axes_lens=[128,32,32],alignment_padding_mode='zero_masked',multi_frame_output=False)
        model=create_transformer(config,device='cpu',dtype=dtype)
        x=[torch.randn(16,1,8,8).to(dtype)]
        q=[torch.randn(3,8).to(dtype)];c=[torch.randn(3,24).to(dtype)]
        return model,lambda m:m(x,torch.tensor([.4]).to(dtype),q,cap_feats_2=c).sample
    if architecture=='krea2':
        from dit_rewiring_krea_test import KreaRuntimeContracts
        fixture=KreaRuntimeContracts();fixture.setUp()
        model=fixture.model.to(dtype)
        fixture.image=fixture.image.to(dtype);fixture.text=fixture.text.to(dtype)
        def call(m):
            return m(fixture.image,fixture.text,torch.tensor([.5]).to(dtype),fixture.positions,fixture.mask,return_dict=False)[0]
        return model,call
    if architecture=='zimage':
        from core.models.zimage_transformer import ZImageTransformer2DModel
        model=ZImageTransformer2DModel(in_channels=4,dim=24,n_layers=6,n_refiner_layers=1,
            n_heads=2,n_kv_heads=2,cap_feat_dim=12,axes_dims=[4,4,4],axes_lens=[128,32,32]).to(dtype)
        torch.nn.init.normal_(model.x_pad_token,std=.02)
        torch.nn.init.normal_(model.cap_pad_token,std=.02)
        x=[torch.randn(4,1,8,8).to(dtype)];c=[torch.randn(3,12).to(dtype)]
        return model,lambda m:m(x,torch.tensor([.4]).to(dtype),c)
    raise AssertionError(architecture)


@pytest.mark.parametrize('architecture',['qwen_image_21','ming_image_01','krea2','zimage'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_native_identity_addition_backward_and_constructor_reload(architecture,dtype):
    torch.manual_seed(11)
    model,call=native_case(architecture,dtype)
    model.eval()
    student,plan=construct(model,architecture,dict(remove=[],insert=[dict(before=3,donor=2,count=1)]))
    port=port_for(architecture)
    with torch.no_grad():
        expected=prediction(call(model));actual=prediction(call(student))
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    prediction(call(student)).float().square().mean().backward()
    block=getattr(student,port.blocks)[3]
    assert any(block.get_submodule(path).weight.grad is not None and
               block.get_submodule(path).weight.grad.abs().sum()>0 for path in port.zero_outputs)
    config=port.config(student)
    if architecture=='ming_image_01':
        from core.models.ming_image_01.model_definition import create_transformer
        restored=create_transformer(config,device='cpu',dtype=dtype)
    elif architecture=='zimage':
        restored=type(student)(**config).to(dtype)
    else:
        restored=type(student).from_config(config).to(dtype)
    topology=plan['target_topology']
    port.topology_port().restore_topology(restored,topology)
    restored.load_state_dict(student.state_dict(),strict=True)
    with torch.no_grad():torch.testing.assert_close(prediction(call(restored)),actual,atol=0,rtol=0)
