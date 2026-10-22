"""Explicit idle-GPU checks for native compact stage execution and growth."""
import json
import os
from urllib.request import urlopen

import pytest
import torch

pytestmark=pytest.mark.skipif(os.environ.get('SUSHI_MULTISCALE_GPU_SMOKE')!='1',
    reason='Idle-GPU compact stage opt-in required')


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('checkpoint',[False,True])
def test_native_cuda_compact_identity_and_growth(dtype,checkpoint):
    with urlopen('http://127.0.0.1:8000/api/v1/training/active',timeout=15) as stream:
        assert json.load(stream).get('is_running') is False
    from multiscale_test_models import source
    from core.depth.conversion import construct
    torch.manual_seed(96)
    teacher,forward=source(dtype,hybrid=True,device='cuda')
    student,_=construct(teacher,'anima',dict(remove=[],insert=[],
        multiscale_regions=[dict(region='middle',width=8)]))
    if checkpoint:
        student.enable_gradient_checkpointing()
    with torch.no_grad():
        target=forward(teacher)
        torch.testing.assert_close(forward(student),target,atol=0,rtol=0)
    target=target.float()+.1*torch.randn_like(target).float()
    student.requires_grad_(False)
    module=student.rewiring_multiscale
    module.requires_grad_(True)
    optimizer=torch.optim.AdamW(module.parameters(),lr=.002,weight_decay=0)
    for index in range(3):
        optimizer.zero_grad(set_to_none=True)
        (forward(student).float()-target).square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters())
        step=module.regions['middle'].steps['2']
        assert step.conv2.weight.grad.abs().sum()>0
        assert step.feedback.weight.grad.abs().sum()>0
        if index:
            assert step.conv1.weight.grad.abs().sum()>0
            assert step.condition.weight.grad.abs().sum()>0
            assert module.regions['middle'].encoder.weight.grad.abs().sum()>0
        optimizer.step()
    assert torch.cuda.is_initialized()
