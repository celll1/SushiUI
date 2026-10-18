"""Compiled adapter math under eager shape/partition/summary/REPA orchestration."""
from copy import deepcopy
import pytest
import torch
from moss_image_compile_test import backend
from moss_image_compile_adapters_test import adapted,compare,compile_owner
from moss_image_compile_adapters_integration_test import ready
from core.models.moss_image.training_compile import configure


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_actual_dynamic_adapter_shapes_and_all_gradients(tmp_path,monkeypatch,algorithm,decompose):
    graphs,calls=backend(monkeypatch);torch.manual_seed(29)
    reference=adapted(tmp_path,algorithm,decompose,False,torch.float32);value=deepcopy(reference)
    reference.enable_gradient_checkpointing();value.enable_gradient_checkpointing()
    owner=compile_owner(value);owner.torch_compile_dynamic=True;configure(owner)
    for height,width,tokens in [(2,3,5),(3,4,3)]:
        args=[torch.randn(1,8,height,width),torch.tensor([400.]),torch.randn(1,tokens,16)]
        compare(reference,value,args);reference.zero_grad(set_to_none=True);value.zero_grad(set_to_none=True)
    assert graphs and all(dynamic is True for mode,dynamic in calls)


def owners(monkeypatch):
    import moss_image_unet_partition_test as existing
    original=existing.training_owner;result=[]
    def owner(*args,extra=None,**kwargs):
        trainer=original(*args,extra=dict(extra or {},torch_compile='default',torch_compile_dynamic=False),**kwargs)
        result.append(trainer);return trainer
    monkeypatch.setattr(existing,'training_owner',owner)
    return result


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
def test_actual_packed_unet_summary_live_qwen_resume(tmp_path,monkeypatch,method,profile):
    from moss_image_unet_partition_test import test_actual_unet_summary_continuation
    graphs,calls=backend(monkeypatch);values=owners(monkeypatch)
    test_actual_unet_summary_continuation(tmp_path,profile,method,True,text=True)
    ready(values,graphs)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_actual_partition_summary_generation_reload(tmp_path,monkeypatch,method):
    from moss_image_unet_partition_test import test_trained_unet_summary_restores_in_generation
    graphs,calls=backend(monkeypatch);values=owners(monkeypatch)
    test_trained_unet_summary_restores_in_generation(tmp_path,'hybrid',method)
    ready(values,graphs)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_actual_partition_repa_projector_update(tmp_path,monkeypatch,method):
    from moss_image_unet_partition_test import test_actual_coarse_grid_repa_projector_updates
    graphs,calls=backend(monkeypatch);values=owners(monkeypatch)
    test_actual_coarse_grid_repa_projector_updates(tmp_path,monkeypatch,method)
    ready(values,graphs)
