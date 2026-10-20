"""Opt-in real-CUDA checks; never run with the CPU import stubs."""
import os
from urllib.request import urlopen
import json

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get('SUSHI_BLOCK_OPERATOR_GPU_SMOKE') != '1',
    reason='Explicit idle-GPU operator smoke opt-in required')


@pytest.mark.parametrize('architecture',['anima','krea2'])
@pytest.mark.parametrize('kind',['packed_attention','cnn_attention'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_cuda_native_operator_forward_backward(architecture,kind,dtype):
    with urlopen('http://127.0.0.1:8000/api/v1/training/active',timeout=15) as stream:
        assert json.load(stream).get('is_running') is False
    from depth_test_models import case
    from core.depth.conversion import construct
    from core.depth.examples import prediction
    model,forward=case(architecture,'cuda',dtype)
    student,plan=construct(model,architecture,dict(remove=[],insert=[],replace=[dict(block=2,kind=kind,rank=8)]))
    value=prediction(forward(student))
    assert torch.isfinite(value).all()
    value.float().square().mean().backward()
    active=[p for name,p in student.named_parameters() if '.spatial_operator.' in name and p.grad is not None]
    assert active and all(torch.isfinite(p.grad).all() for p in active)
    assert any(p.grad.abs().sum()>0 for p in active)
    assert torch.cuda.is_initialized()
    student.zero_grad(set_to_none=True)
