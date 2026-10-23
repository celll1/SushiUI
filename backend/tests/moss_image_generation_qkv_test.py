"""CPU concatenation/ownership checks; physical parity lives in GPU receipts."""
import json
import pytest
import torch
from core.models.common.convrot_int8_linear import ConvRotInt8Linear
from core.models.common.qkv_fusion import FusedConvRotQKV,validate_qkv,qkv_scope
from core.models.moss_image.generation_qkv import GenerationQKV,describe,ATTRIBUTE


def linear(out=256):
    module=ConvRotInt8Linear(256,out,False,torch.bfloat16,convrot_groupsize=256,marker_numel=1).eval()
    module.weight.copy_(torch.randint(-3,4,module.weight.shape,dtype=torch.int8))
    module.weight_scale.fill_(1)
    return module


@pytest.fixture
def kernel(monkeypatch):
    import comfy_kitchen
    def fake(x,weight,scale,*,bias,out_dtype,convrot,convrot_groupsize):
        assert convrot and convrot_groupsize==256
        return torch.nn.functional.linear(x.float(),weight.float()*scale.reshape(-1,1),bias).to(out_dtype)
    monkeypatch.setattr(comfy_kitchen,'int8_linear',fake)


def test_shared_fusion_outputs_and_nonpersistent_buffers(kernel):
    projections=[linear(128),linear(64),linear(64)]
    fused=FusedConvRotQKV(projections)
    x=torch.randn(1,65,256,dtype=torch.bfloat16)
    with torch.no_grad():
        expected=tuple(m(x) for m in projections)
        actual=fused(x)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert list(fused.state_dict())==[] and fused.calls==1
    assert fused.extra_bytes==sum(m.weight.nbytes+m.weight_scale.nbytes for m in projections)
    assert all(fused.weight.data_ptr()!=m.weight.data_ptr() for m in projections)


def test_source_mutation_refused_without_changing_original(kernel):
    projections=[linear() for _ in range(3)];fused=FusedConvRotQKV(projections)
    projections[0].weight[0,0]+=1
    with torch.no_grad(),pytest.raises(RuntimeError,match='source changed'):
        fused(torch.zeros(1,65,256,dtype=torch.bfloat16))


def test_training_refused(kernel):
    fused=FusedConvRotQKV([linear() for _ in range(3)])
    with torch.enable_grad(),pytest.raises(RuntimeError,match='inference-only'):
        fused(torch.zeros(1,65,256,dtype=torch.bfloat16))


@pytest.mark.parametrize('kind',['float','override','hook','dequant','train'])
def test_unsafe_projection_states_refused(kind):
    projections=[linear() for _ in range(3)]
    if kind=='float':projections[0]=torch.nn.Linear(256,256).eval()
    if kind=='override':projections[0].forward=lambda x:x
    if kind=='hook':projections[0].register_forward_hook(lambda *args:None)
    if kind=='dequant':projections[0]._force_dequant=True
    if kind=='train':projections[0].train()
    with pytest.raises(ValueError):validate_qkv(projections)


def test_cpu_and_blocked_requests_do_not_initialize_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda *a,**k:(_ for _ in ()).throw(AssertionError('CUDA touched')))
    model=torch.nn.Linear(256,256).eval()
    record=describe(True);session=GenerationQKV(model,record,device='cpu');session.close()
    assert record['reason']=='cpu' and record['closed'] and not record['applied']
    record=describe(True);session=GenerationQKV(model,record,device='cuda',blocked='adapters_or_control');session.close()
    assert record['reason']=='adapters_or_control' and record['closed']


def test_real_moss_block_and_cleanup_preserve_state(kernel):
    from core.models.moss_image.vendor.pipeline_moss_image import _Block
    from core.models.moss_image.attention import install_attention
    block=_Block(256,512,2).to(dtype=torch.bfloat16).eval()
    for name in ('q','k','v'):block.proj[name]=linear()
    install_attention(block,'native',training=False)
    state={k:v.clone() for k,v in block.state_dict().items()}
    x=torch.randn(1,66,256,dtype=torch.bfloat16);mod=torch.randn(1,6,256,dtype=torch.bfloat16)
    rope=torch.cat((torch.zeros(1,66,64),torch.ones(1,66,64)),dim=-1).to(torch.bfloat16)
    with torch.no_grad():expected=block(x,rope,mod,operator_grid=(8,8,2,(0,0)))
    with qkv_scope() as owner:
        fused=FusedConvRotQKV(tuple(block.proj[k] for k in ('q','k','v')), owner_token=owner)
        object.__setattr__(block,ATTRIBUTE,fused)
        with torch.no_grad():actual=block(x,rope,mod,operator_grid=(8,8,2,(0,0)))
        session=GenerationQKV(block,describe(False),device='cpu');session.instances=[(block,fused)]
        session.close();session.close()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert not hasattr(block,ATTRIBUTE)
    assert state.keys()==block.state_dict().keys()
    assert all(torch.equal(value,block.state_dict()[name]) for name,value in state.items())
    assert session.record['closed'] and session.record['applied'] and session.record['calls']==1


def test_option_and_schema_default():
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    from core.models.moss_image.options import normalize_options
    import yaml
    from pathlib import Path
    assert normalize_options({})['fuse_qkv'] is MOSS_IMAGE_OPTIONS['fuse_qkv'] is False
    assert normalize_options({'fuse_qkv':True})['fuse_qkv']
    with pytest.raises(ValueError,match='boolean'):normalize_options({'fuse_qkv':1})
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8-sig'))
    schema=spec['components']['schemas']['GenerationParams']['properties']['moss_image_options']
    assert schema['properties']['fuse_qkv']['default'] is False


def test_other_request_cannot_use_foreign_fusion(kernel):
    from core.models.common.qkv_fusion import request_qkv
    fused=FusedConvRotQKV([linear() for _ in range(3)])
    with qkv_scope() as owner:
        fused.owner_token=owner
        assert request_qkv(fused) is fused
        with qkv_scope(False):assert request_qkv(fused) is None
        with qkv_scope():assert request_qkv(fused) is None
        assert request_qkv(fused) is fused
    assert request_qkv(fused) is None
