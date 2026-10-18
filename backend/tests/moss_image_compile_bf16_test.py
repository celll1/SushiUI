"""BF16 compiled block gradients with physical-grid U-Net orchestration."""
from copy import deepcopy
import pytest
import torch
from moss_image_compile_test import backend,owner
from core.models.moss_image.training_compile import configure


@pytest.mark.parametrize('profile',['native','gated'])
@pytest.mark.parametrize('dynamic',[False,True])
def test_bf16_compiled_checkpoint_gradients(monkeypatch,profile,dynamic):
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.residual_unet import restore_topology
    from moss_image_native_test import CONFIG
    from moss_image_local_refiner_grid_test import topology
    graphs,calls=backend(monkeypatch);torch.manual_seed(71)
    reference=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).to(torch.bfloat16).train()
    restore_topology(reference,topology(reference,profile));reference.gradient_checkpointing=True
    value=deepcopy(reference);configure(owner(value,dynamic=dynamic))
    states=torch.randn(2,8,4,6,dtype=torch.bfloat16);text=torch.randn(2,5,16,dtype=torch.bfloat16)
    times=torch.tensor([100.,700.]);mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    left=[states.clone().requires_grad_(),text.clone().requires_grad_()]
    right=[states.clone().requires_grad_(),text.clone().requires_grad_()]
    expected=reference(left[0],times,left[1],mask).sample;actual=value(right[0],times,right[1],mask).sample
    torch.testing.assert_close(expected,actual,atol=.002,rtol=.02)
    expected.float().square().mean().backward();actual.float().square().mean().backward()
    for a,b in zip(left,right):torch.testing.assert_close(a.grad,b.grad,atol=.002,rtol=.02)
    wanted=[];observed=[]
    for name,p in reference.named_parameters():
        q=dict(value.named_parameters())[name]
        assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=.002,rtol=.02,msg=name)
            wanted.append(p.grad.float().flatten());observed.append(q.grad.float().flatten())
    a=torch.cat(wanted);b=torch.cat(observed)
    assert torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a)<.003
    assert graphs and all(entry['status']=='executed' for entry in value._moss_compile_report['blocks'].values())
    assert not torch.cuda.is_initialized()
