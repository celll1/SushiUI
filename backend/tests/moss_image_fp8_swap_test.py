"""Frozen FP8 slot replay, real optimizers and pending continuation on CPU."""
import pytest
import torch
from core.models.moss_image import fp8_base as fp8
from moss_image_fp8_base_test import fp8_comparisons


def comparisons(monkeypatch):
    fp8_comparisons(monkeypatch);original=torch.equal
    def equal(a,b):
        if a.dtype in fp8.DTYPES.values() or b.dtype in fp8.DTYPES.values():
            return a.dtype==b.dtype and original(a.view(torch.uint8),b.view(torch.uint8))
        return original(a,b)
    monkeypatch.setattr(torch,'equal',equal)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('profile',['native','parent_hybrid','hybrid_recompute'])
@pytest.mark.parametrize('ring',[1,2])
@pytest.mark.parametrize('partitioned',[False,True])
def test_fp8_slots_match_resident_outputs_all_gradients_and_raw_codes(monkeypatch,kind,profile,ring,partitioned,dtype):
    from types import SimpleNamespace
    import moss_image_frozen_swap_test as helpers
    original=helpers.model
    def build(*args,**kwargs):
        model=original(*args,**kwargs)
        owner=SimpleNamespace(transformer=model,weight_dtype=torch.float32,config=dict(fp8_base_dtype=kind,training_method='lora'))
        fp8.configure_training(owner)
        return model
    monkeypatch.setattr(helpers,'model',build);comparisons(monkeypatch)
    helpers.test_frozen_slot_replay_matches_resident_all_gradients(monkeypatch,profile,dtype,ring,partitioned)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('packed',[False,True])
def test_fp8_frozen_swap_real_ema_text_optimizer_pending_resume(monkeypatch,tmp_path,kind,method,packed):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    comparisons(monkeypatch)
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,method,'hybrid_recompute',packed,True,fp8_kind=kind)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet'])
def test_fp8_frozen_swap_public_api_yaml_real_worker(monkeypatch,tmp_path,kind,method):
    from moss_image_frozen_swap_integration_test import cpu_setup
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    cpu_setup(monkeypatch)
    test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'priority',extra_options=dict(
        fp8_base_dtype=kind,blocks_to_swap=1,block_swap_h2d_only=True,block_swap_ring_size=1,gradient_checkpointing=True))
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('algorithm',['loha','lokr'])
def test_fp8_frozen_swap_additive_algebras_keep_resident_leaves(monkeypatch,tmp_path,method,algorithm):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    comparisons(monkeypatch)
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,method,'parent',True,True,
        fp8_kind='fp8_e4m3fn',algorithm=algorithm)


def test_fp8_frozen_swap_control_floating_text_dora(monkeypatch,tmp_path):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    comparisons(monkeypatch)
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,'controlnet','hybrid_recompute',False,True,
        fp8_kind='fp8_e4m3fn',decompose=True)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet'])
def test_fp8_mutable_swap_uses_existing_preload_contract(kind,method):
    from core.models.moss_image.training_options import preflight_training
    config=dict(fp8_base_dtype=kind,blocks_to_swap=1,gradient_checkpointing=True,
        controlnet_type='lllite',block_swap_h2d_only=False,optimizer='adafactor',gradient_accumulation_steps=1)
    preflight_training(config,method=method)
    with pytest.raises(ValueError,match='GAS1'):preflight_training(dict(config,gradient_accumulation_steps=2),method=method)

@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet'])
def test_fp8_frozen_swap_preview_and_exact_recipe_refusal(monkeypatch,tmp_path,kind,method):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    comparisons(monkeypatch)
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,method,'hybrid_recompute',False,True,
        fp8_kind=kind,preview=True,corrupt_recipe=True)
    assert list((tmp_path/'baseline'/'run'/'samples').glob('*.png'))

@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('partitioned',[False,True])
def test_fp8_frozen_swap_tread_real_pending_resume(monkeypatch,tmp_path,kind,partitioned):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    comparisons(monkeypatch)
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,'lora','parent',True,partitioned,
        fp8_kind=kind,depth_kind='tread')