"""Packed Iris NAG compared with its independently materialized weight basis."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_native_test import fixture_model
from iris_3b_quantization_test import fixture, assert_aliases
from core.models.iris_3b.quantization import convert_model, materialize_model
from core.models.iris_3b.loader import save_model,load_model
from core.models.iris_3b.runtime import sample
from core.models.iris_3b.training_quantization import generation_policy, packed_contract

@pytest.mark.parametrize("format",["int8","int8_convrot","fp8"])
@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
@pytest.mark.parametrize("cfg_scale",[1.,3.])
def test_packed_nag_matches_materialized_reference_and_artifact_reload(tmp_path,format,sampler,cfg_scale):
    model,cfg=fixture()
    _,_,positive,negative=fixture_model()
    report=convert_model(model,format)
    assert report["converted"]>0
    assert_aliases(model)
    before={key:value.detach().clone() for key,value in model.state_dict().items()}
    reference=deepcopy(model)
    materialize_model(reference,torch.float32)
    assert_aliases(reference)
    kwargs=dict(height=8,width=12,steps=3,cfg_scale=cfg_scale,seed=23,device="cpu",sampler=sampler,guidance=dict(nag_enable=True,nag_scale=4.,nag_tau=1.3,nag_alpha=.4,nag_sigma_end=0.),nag_negative=negative)
    expected=sample(reference,cfg,positive,negative,**kwargs)
    actual=sample(model,cfg,positive,negative,**kwargs)
    assert torch.isfinite(actual).all()
    file=SimpleNamespace(metadata={"iris_packed_base_training":json.dumps(packed_contract(model))})
    with generation_policy(model,[file]):
        pinned=sample(model,cfg,positive,negative,**kwargs)
    torch.testing.assert_close(pinned,expected,rtol=5e-5,atol=5e-6)
    path=save_model(model,cfg,tmp_path/"packed.safetensors")
    loaded,loaded_cfg=load_model(path,dtype=torch.float32)
    loaded.eval().requires_grad_(False)
    assert_aliases(loaded)
    for key,value in loaded.state_dict().items():
        assert torch.equal(value.contiguous().view(torch.uint8),before[key].contiguous().view(torch.uint8)),key
    restored=sample(loaded,loaded_cfg,positive,negative,**kwargs)
    # ConvRot quantizes activations; bound the tiny fixture below 0.128 RGB levels.
    torch.testing.assert_close(restored,actual,rtol=2e-6,atol=.001 if format=="int8_convrot" else 2e-7)
    with generation_policy(loaded,[file]):
        restored_pinned=sample(loaded,loaded_cfg,positive,negative,**kwargs)
    torch.testing.assert_close(restored_pinned,pinned,rtol=2e-6,atol=2e-7)
    for key,value in model.state_dict().items():
        assert torch.equal(value.contiguous().view(torch.uint8),before[key].contiguous().view(torch.uint8)),key
    assert all("forward" not in module.__dict__ for module in model.modules() if type(module).__name__ in ("JointAttention","SingleStreamBlock","SelfAttention"))
