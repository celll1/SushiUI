"""Region replay retains native full-image SNR/Energy statistics and gradients."""
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_partition_training_test import (
    test_core_weighted_loss_all_parameter_and_bridge_gradients as gradient_oracle,
    test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run,
    test_public_api_yaml_runner_contract_and_restore as public_contract)
from iris_3b_control_partition_test import (
    test_control_region_gradients_match_independent_stitched_objective as control_oracle,
    test_actual_partition_control_update_sample_save_and_resume as actual_control)
from iris_3b_partition_stochastic_depth_test import shared_mask


def options(mode='both', adaptive=False, normalized=True, one_sided=False):
    return dict(regularization_type=mode,snr_regularization_weight=.05,energy_regularization_weight=.2,
        snr_timestep_adaptive=adaptive,energy_timestep_adaptive=adaptive,
        snr_penalty_mode='relu' if one_sided else 'abs',
        energy_penalty_mode='under' if one_sided else 'abs',energy_normalize_by_pixels=normalized)


def spy_regularizers(monkeypatch,shape):
    from core.training.losses.snr_regularization import SNRRegularizationLoss
    from core.training.losses.energy_regularization import EnergyRegularizationLoss
    calls={'snr':[],'energy':[]}
    for name,cls in [('snr',SNRRegularizationLoss),('energy',EnergyRegularizationLoss)]:
        original=cls.forward
        def forward(self,predicted,true,times,_original=original,_name=name):
            assert tuple(predicted.shape[1:])==(3,*shape) and predicted.shape==true.shape
            assert times.shape==(predicted.shape[0],)
            loss=_original(self,predicted,true,times)
            assert torch.isfinite(loss)
            calls[_name].append(float(loss.detach()))
            return loss
        monkeypatch.setattr(cls,'forward',forward)
    return calls


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('mode',['snr','energy','both'])
@pytest.mark.parametrize('variant',[False,True])
def test_full_canvas_loss_and_all_gradients(monkeypatch,count,mode,variant):
    calls=spy_regularizers(monkeypatch,(16,24))
    gradient_oracle(count,2,.35,monkeypatch,
        regularization_options=options(mode,adaptive=variant,normalized=not variant,one_sided=variant))
    for name,values in calls.items():assert len(values)==(2 if mode in (name,'both') else 0)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('seam',[0.,.3])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_control_seam_condition_and_bridge_gradients(kind,seam,checkpointing):
    control_oracle(kind,4,True,checkpointing,seam,regularization_options=options())


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('fail',[False,True])
def test_rng_scaler_and_failure_restore(kind,fail):
    control_oracle(kind,4,True,True,.3,replay_probe=True,fail_replay=fail,
        regularization_options=options(adaptive=True))


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
def test_actual_updates_generation_optimizer_rng_continuation(tmp_path,monkeypatch,method,profile):
    calls=spy_regularizers(monkeypatch,(32,32))
    actual_run(tmp_path,monkeypatch,method,profile,4,extra_options=options())
    assert all(values and any(value>0 for value in values) for values in calls.values())


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_actual_control_guidance_seam_mnt_gas_latest(tmp_path,monkeypatch,kind):
    calls=spy_regularizers(monkeypatch,(32,32))
    actual_control(tmp_path,monkeypatch,kind,'outpaint',4,True,extra_options=options())
    assert all(values and any(value>0 for value in values) for values in calls.values())


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_configuration_and_runner_admission(tmp_path,monkeypatch,method,source):
    public_contract(tmp_path,monkeypatch,method,source,stochastic_options=options())


@pytest.mark.parametrize('count',[2,4])
def test_dropout_and_regularization_share_one_canvas(monkeypatch,count):
    kwargs,calls=shared_mask(monkeypatch)
    gradient_oracle(count,2,.35,monkeypatch,skip_kwargs=kwargs,regularization_options=options())
    assert calls==[(2,.2,1,2)]


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_control_dropout_regularization_without_seam(monkeypatch,kind):
    kwargs,calls=shared_mask(monkeypatch)
    control_oracle(kind,4,True,True,0.,skip_kwargs=kwargs,regularization_options=options())
    assert calls==[(2,.2,1,2)]


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_global_summary_regularized_updates_and_resume(tmp_path,monkeypatch,method):
    calls=spy_regularizers(monkeypatch,(32,32))
    actual_run(tmp_path,monkeypatch,method,'native',4,
        global_options=dict(dit_partition_global_adapter_enabled=True,
                            dit_partition_global_rank=3,dit_partition_global_tokens=2),
        extra_options=options())
    assert all(values and any(value>0 for value in values) for values in calls.values())
