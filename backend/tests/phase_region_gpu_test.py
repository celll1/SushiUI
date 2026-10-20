"""Explicitly opted-in native CUDA mean/detail forward and backward."""
import os
import json
from urllib.request import urlopen

import pytest
import torch

pytestmark=pytest.mark.skipif(os.environ.get('SUSHI_PHASE_REGION_GPU_SMOKE')!='1',reason='Idle-GPU phase smoke opt-in required')


@pytest.mark.parametrize('kind',['packed_attention','phase_cnn_attention'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_cuda_phase_initialization_and_gradients(kind,dtype):
    with urlopen('http://127.0.0.1:8000/api/v1/training/active',timeout=15) as stream:
        assert json.load(stream).get('is_running') is False
    from phase_region_test import source
    from core.depth.conversion import construct
    teacher,forward=source(dtype,hybrid=True,device='cuda')
    student,plan=construct(teacher,'anima',dict(remove=[],insert=[],phase_regions=['middle'],
        replace=[dict(block=i,kind=kind,rank=4) for i in (2,3)]))
    with torch.no_grad():reference=forward(teacher)
    output=forward(student)
    assert torch.isfinite(output).all()
    if kind=='packed_attention':torch.testing.assert_close(output,reference,atol=.02 if dtype==torch.bfloat16 else 2e-5,
                                                          rtol=.02 if dtype==torch.bfloat16 else 2e-5)
    output.float().square().mean().backward()
    parameters=list(student.rewiring_phase_lift.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    assert sum(float(p.grad.abs().sum()) for p in parameters)>0
    assert torch.cuda.is_initialized()
