"""Opt-in physical CPU Inductor gate; run under the installed MSVC environment."""
import os
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch


@pytest.mark.skipif(os.environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='requires CPU C++ toolchain; opt in explicitly')
def test_actual_inductor_cpu_output_and_all_gradients(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *a,**k:(8,9))
    monkeypatch.setattr(torch.cuda,'_lazy_init',lambda:None)
    monkeypatch.setattr(torch._C,'_cuda_init',lambda:None)
    def refused(*a,**k):raise AssertionError('CPU verification refuses GPU properties')
    monkeypatch.setattr(torch.cuda,'get_device_properties',refused)
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.training_compile import configure
    from moss_image_native_test import CONFIG,inputs
    from torch._inductor import metrics
    from torch._dynamo.utils import counters
    import torch._dynamo as dynamo
    dynamo.reset();metrics.reset();counters.clear()
    value=MOSSImageTransformer(**CONFIG).train();reference=deepcopy(value)
    trainer=SimpleNamespace(config={},transformer=value,torch_compile='default',torch_compile_dynamic=False,
        blocks_to_swap=0,trains_base_weights=True,log_prefix='inductor-cpu')
    configure(trainer)
    result=value(*inputs()).sample;expected=reference(*inputs()).sample
    torch.testing.assert_close(result,expected,atol=2e-6,rtol=2e-6)
    result.float().square().mean().backward();expected.float().square().mean().backward()
    for name,p in value.named_parameters():torch.testing.assert_close(p.grad,dict(reference.named_parameters())[name].grad,atol=2e-6,rtol=2e-6,msg=name)
    assert all(entry['status']=='executed' for entry in value._moss_compile_report['blocks'].values())
    assert metrics.generated_kernel_count>0 and counters['stats']['unique_graphs']>0
    print(dict(generated_kernel_count=metrics.generated_kernel_count,unique_graphs=counters['stats']['unique_graphs']))
    assert not torch.cuda.is_initialized()
