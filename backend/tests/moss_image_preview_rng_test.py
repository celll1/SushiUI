"""Preview RNG domains and actual initial/ancestral draws across four methods."""
import random
import pytest
import torch
from core.models.moss_image.sampling import SAMPLERS,STOCHASTIC
from core.models.moss_image.training_sampling import preview_ancestral_seed


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('seed',[0,17,2**63-1])
def test_preview_seed_domains_repeat_without_touching_rng(seed,sampler):
    before=torch.get_rng_state().clone();python_state=random.getstate()
    value=preview_ancestral_seed(seed,sampler)
    assert value==preview_ancestral_seed(seed,sampler)
    if sampler in STOCHASTIC:
        assert 0<=value<2**31 and value!=seed
        first=torch.randn(48,generator=torch.Generator().manual_seed(seed))
        second=torch.randn(48,generator=torch.Generator().manual_seed(value))
        assert not torch.equal(first,second)
    else:assert value==seed
    assert torch.equal(before,torch.get_rng_state()) and random.getstate()==python_state


@pytest.mark.parametrize('sampler',sorted(STOCHASTIC))
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_real_preview_uses_distinct_recorded_noise_streams(tmp_path,monkeypatch,method,sampler):
    from core.models.moss_image import runtime
    import diffusers.schedulers.scheduling_dpmsolver_singlestep as sde
    from moss_image_lms_test import run_preview_continuation
    draws=[];original=runtime.randn_tensor
    def capture(*args,**kwargs):
        value=original(*args,**kwargs)
        generator=kwargs['generator']
        draws.append((generator.initial_seed(),value.detach().cpu().clone()))
        return value
    monkeypatch.setattr(runtime,'randn_tensor',capture)
    monkeypatch.setattr(sde,'randn_tensor',capture)
    run_preview_continuation(tmp_path,method,'uniform',sampler)
    assert draws
    seed,initial=draws[0];ancestral=preview_ancestral_seed(seed,sampler)
    added=[value for key,value in draws if key==ancestral]
    assert added and not torch.equal(initial,added[0])
    assert not torch.cuda.is_initialized()
