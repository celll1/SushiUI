"""Physical CPU Inductor over frozen bases and live adapter/control gradients."""
import os
from copy import deepcopy
import pytest
import torch
from moss_image_compile_adapters_test import adapted,compare,compile_owner
from moss_image_native_test import inputs
from core.models.moss_image.training_compile import configure

pytestmark=pytest.mark.skipif(os.environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='requires CPU C++ toolchain; opt in explicitly')


def setup(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    def refused(*a,**k):raise AssertionError('CPU acceptance refuses GPU properties')
    monkeypatch.setattr(torch.cuda,'get_device_properties',refused)
    import torch._dynamo as dynamo
    from torch._inductor import metrics
    from torch._dynamo.utils import counters
    dynamo.reset();metrics.reset();counters.clear()
    monkeypatch.setattr(dynamo.config,'suppress_errors',False)
    return metrics,counters


def report(metrics,counters,label):
    assert metrics.generated_kernel_count>0 and counters['stats']['unique_graphs']>0
    print(dict(case=label,generated_kernels=metrics.generated_kernel_count,unique_graphs=counters['stats']['unique_graphs']))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('algorithm,decompose,packed',[
 ('lora',False,False),('loha',False,False),('lokr',False,False),('lora',True,False),
 ('lora',False,True),('loha',False,True),('lokr',False,True)])
def test_actual_inductor_adapter_gradients(tmp_path,monkeypatch,algorithm,decompose,packed):
    metrics,counters=setup(monkeypatch);torch.manual_seed(19)
    reference=adapted(tmp_path,algorithm,decompose,packed,torch.float32);value=deepcopy(reference)
    reference.enable_gradient_checkpointing();value.enable_gradient_checkpointing()
    configure(compile_owner(value));compare(reference,value,inputs())
    report(metrics,counters,f'{algorithm}-dora{decompose}-packed{packed}')


def test_actual_inductor_control_gradients(tmp_path,monkeypatch):
    from moss_image_adapter_test import base
    from core.models.moss_image.control import MossImageControl
    metrics,counters=setup(monkeypatch);torch.manual_seed(31)
    reference=base(tmp_path,False).requires_grad_(False).train();value=deepcopy(reference)
    reference.enable_gradient_checkpointing();value.enable_gradient_checkpointing()
    a=MossImageControl(reference.config,rank=2,conditioning_channels=4)
    with torch.no_grad():
        for module in a.blocks:module.up.weight.normal_(std=.05)
    b=deepcopy(a);images=torch.rand(1,3,32,48)
    configure(compile_owner(value,'controlnet'))
    compare(reference,value,inputs(),dict(control=b,control_images=images),dict(control=a,control_images=images))
    for name,p in a.named_parameters():
        q=dict(b.named_parameters())[name];assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=2e-4,msg=name)
    assert any(p.grad.abs().sum()>0 for p in b.parameters())
    report(metrics,counters,'control')
