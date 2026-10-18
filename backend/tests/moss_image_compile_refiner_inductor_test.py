"""Opt-in physical CPU Inductor for eager refiners over compiled native blocks."""
import os
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch


@pytest.mark.skipif(os.environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='requires CPU C++ toolchain; opt in explicitly')
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_actual_cpu_inductor_refiner_gradients(monkeypatch,mode):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *a,**k:(8,9))
    monkeypatch.setattr(torch.cuda,'_lazy_init',lambda:None)
    monkeypatch.setattr(torch._C,'_cuda_init',lambda:None)
    def refused(*a,**k):raise AssertionError('CPU verification refuses GPU properties')
    monkeypatch.setattr(torch.cuda,'get_device_properties',refused)
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.training_compile import configure
    from core.models.moss_image.local_refiner import prepare_training
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from moss_image_native_test import CONFIG,inputs
    from moss_image_local_refiner_test import codec
    from moss_image_local_refiner_grid_test import equip
    from torch._inductor import metrics
    from torch._dynamo.utils import counters
    import torch._dynamo as dynamo
    dynamo.reset();metrics.reset();counters.clear()
    monkeypatch.setattr(dynamo.config,'suppress_errors',False)
    torch.manual_seed(31);value=MOSSImageTransformer(**CONFIG).train()
    branch=equip(value,read_vae_declaration(native_metadata(codec())))
    with torch.no_grad():branch.out.weight.normal_(std=.02)
    value.local_refiner_training_mode=mode;value.gradient_checkpointing=True;prepare_training(value)
    reference=deepcopy(value)
    trainer=SimpleNamespace(config={},transformer=value,torch_compile='default',torch_compile_dynamic=False,
        blocks_to_swap=0,trains_base_weights=True,log_prefix='refiner-inductor-cpu')
    configure(trainer)
    left=[tensor.detach().clone().requires_grad_() for tensor in inputs()]
    right=[tensor.detach().clone().requires_grad_() for tensor in left]
    expected=reference(*left).sample;actual=value(*right).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6)
    expected.float().square().mean().backward();actual.float().square().mean().backward()
    for a,b in zip(left,right):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-6)
    for name,p in reference.named_parameters():
        q=dict(value.named_parameters())[name];assert (p.grad is None)==(q.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=3e-6,msg=name)
    assert all(item['status']=='executed' for item in value._moss_compile_report['blocks'].values())
    assert metrics.generated_kernel_count>0 and counters['stats']['unique_graphs']>0
    print(dict(refiner_mode=mode,generated_kernel_count=metrics.generated_kernel_count,unique_graphs=counters['stats']['unique_graphs']))
    assert not torch.cuda.is_initialized()
