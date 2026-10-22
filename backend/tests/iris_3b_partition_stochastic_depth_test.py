"""One full-canvas dropout draw is shared by sequential regions and Control replay."""
import pytest
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_partition_training_test import (
    test_core_weighted_loss_all_parameter_and_bridge_gradients as gradient_oracle,
    test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run,
    test_public_api_yaml_runner_contract_and_restore as public_contract)
from iris_3b_control_partition_test import (
    test_control_region_gradients_match_independent_stitched_objective as control_oracle,
    test_actual_partition_control_update_sample_save_and_resume as actual_control)


def shared_mask(monkeypatch):
    calls=[]
    state=((True,False),(0,))
    def draw(depth,rate,start,end,device,**kwargs):
        calls.append((depth,rate,start,end))
        assert depth==2 and rate==.2 and start==1 and end==2
        return state
    monkeypatch.setattr('core.training.block_dropout.compute_skip_mask',draw)
    return dict(block_skip_config=dict(skip_rate=.2,protect_start=1,protect_end=2),
                block_skip_state=state),calls


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('weight',[0.,.35,1.])
def test_all_gradients_match_shared_mask_oracle(monkeypatch,count,weight):
    kwargs,calls=shared_mask(monkeypatch)
    gradient_oracle(count,2,weight,monkeypatch,skip_kwargs=kwargs)
    assert calls==[(2,.2,1,2)]


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('seam',[0.,.3])
def test_control_condition_bridge_and_branch_gradients(monkeypatch,kind,checkpointing,seam):
    kwargs,calls=shared_mask(monkeypatch)
    control_oracle(kind,4,True,checkpointing,seam,skip_kwargs=kwargs)
    assert calls==[(2,.2,1,2)]


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('fail',[False,True])
def test_seam_rng_scaler_and_failure_rollback(monkeypatch,kind,fail):
    kwargs,calls=shared_mask(monkeypatch)
    control_oracle(kind,4,True,True,.3,replay_probe=True,fail_replay=fail,skip_kwargs=kwargs)
    assert calls==[(2,.2,1,2)]


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('count',[2,4])
def test_actual_training_samples_optimizer_and_rng_continuation(tmp_path,monkeypatch,method,count):
    actual_run(tmp_path,monkeypatch,method,'native',count,
        extra_options=dict(block_skip_rate=.9 if count==4 else .2,
                           block_skip_protect_start=1,block_skip_protect_end=2))


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_yaml_and_runner_admission(tmp_path,monkeypatch,method,source):
    public_contract(tmp_path,monkeypatch,method,source,
        stochastic_options=dict(block_skip_rate=.2,block_skip_protect_start=1,block_skip_protect_end=2))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('count',[2,4])
def test_actual_control_guidance_seam_mnt_gas_sample_and_latest(tmp_path,monkeypatch,kind,count):
    actual_control(tmp_path,monkeypatch,kind,'outpaint',count,True,
        extra_options=dict(block_skip_rate=.2,block_skip_protect_start=1,block_skip_protect_end=2))


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_global_summary_training_and_resume(tmp_path,monkeypatch,method):
    actual_run(tmp_path,monkeypatch,method,'native',4,
        global_options=dict(dit_partition_global_adapter_enabled=True,
                            dit_partition_global_rank=3,dit_partition_global_tokens=2),
        extra_options=dict(block_skip_rate=.2,block_skip_protect_start=1,block_skip_protect_end=2))
