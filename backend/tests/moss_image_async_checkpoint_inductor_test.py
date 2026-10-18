"""Physical CPU Inductor with simulated asynchronous checkpoint transport."""
import os
from copy import deepcopy
import pytest
import torch
from moss_image_async_checkpoint_test import arm_protocol,owner
from moss_image_compile_adapters_test import adapted,compare,compile_owner
from moss_image_compile_adapters_inductor_test import setup,report
from core.models.moss_image.training_compile import configure
from core.models.moss_image import checkpointing as policy


@pytest.mark.skipif(os.environ.get('SUSHIUI_MOSS_CPU_INDUCTOR')!='1',reason='requires CPU C++ toolchain; opt in explicitly')
@pytest.mark.parametrize('packed',[False,True])
def test_real_cpu_inductor_preserves_async_checkpoint_all_gradients(tmp_path,monkeypatch,packed):
    metrics,counters=setup(monkeypatch);engines=arm_protocol(monkeypatch);torch.manual_seed(19)
    from moss_image_native_test import inputs
    reference=adapted(tmp_path,'lora',False,packed,torch.float32);value=deepcopy(reference)
    reference.enable_gradient_checkpointing();value.enable_gradient_checkpointing()
    trainer=owner(value);configure(compile_owner(value))
    with policy.execution(trainer):compare(reference,value,inputs())
    assert engines and any('unpack' in engine.events for engine in engines) and all(not engine._active for engine in engines)
    assert trainer.moss_checkpoint_offload_report['stats']['async_bytes']>0
    report(metrics,counters,f'async-checkpoint-packed{packed}')
    policy.close(trainer)
