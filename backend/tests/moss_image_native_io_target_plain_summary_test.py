"""Source plain summaries retain exact rollback through target IO conversion."""
from copy import deepcopy
import pytest
import torch
from moss_image_native_io_target_test import source
from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
from core.models.moss_image.native_io_calibration import calibrate


@pytest.mark.parametrize('bias',[False,True])
def test_target_source_plain_summary_cancel_restores_values_and_identity(bias):
    model=source(factor=2)
    model.moss_partition_global_adapter=MossPartitionGlobalAdapter(20,model.config.dim,4,3,projection_bias=bias)
    with torch.no_grad():model.moss_partition_global_adapter.out.weight.normal_(std=.1)
    model.eval();before=dict(model.named_parameters());values=deepcopy(model.state_dict());module=model.moss_partition_global_adapter
    generator=torch.Generator().manual_seed(983)
    def cases():return [dict(state=torch.randn(1,20,4,6,generator=generator),text=torch.randn(1,5,16,generator=generator),timestep=torch.tensor([300.]),mask=None) for _ in range(2)]
    training,validation=cases(),cases()
    def stop(event):
        if event['phase']=='validation_fitted':raise RuntimeError('cancel plain summary')
    with pytest.raises(RuntimeError,match='cancel plain summary'):calibrate(model,training,validation,ridge=.01,progress=stop)
    assert model.moss_partition_global_adapter is module
    assert all(dict(model.named_parameters())[k] is v for k,v in before.items())
    for key,value in values.items():torch.testing.assert_close(model.state_dict()[key],value,rtol=0,atol=0)
