"""Cached local token routes survive region and full-canvas auxiliary replay."""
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

OPTIONS=dict(tread_enable=True,tread_drop_ratio=.5,tread_start_block=1,tread_end_block=2)
ROUTE=dict(drop_ratio=.5,start_block=1,end_block=2)


def deterministic_routes(monkeypatch):
    calls=[]
    def select(tokens,ratio,device):
        calls.append((tokens,ratio))
        kept=max(1,tokens-round(tokens*ratio))
        return torch.linspace(0,tokens-1,kept,device=device).long()
    monkeypatch.setattr('core.training.token_routing.select_kept_indices',select)
    return calls


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('weight',[0.,.35,1.])
def test_routed_core_gradients(monkeypatch,count,weight):
    calls=deterministic_routes(monkeypatch)
    gradient_oracle(count,2,weight,monkeypatch,skip_kwargs=dict(tread_config=ROUTE))
    assert len(calls)==2*count


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('seam',[0.,.3])
def test_routed_control_gradients(monkeypatch,kind,checkpointing,seam):
    calls=deterministic_routes(monkeypatch)
    control_oracle(kind,4,True,checkpointing,seam,skip_kwargs=dict(tread_config=ROUTE))
    assert len(calls)==8


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('fail',[False,True])
def test_routed_seam_rng_scaler_and_failure_restore(monkeypatch,kind,fail):
    calls=deterministic_routes(monkeypatch)
    control_oracle(kind,4,True,True,.3,replay_probe=True,fail_replay=fail,skip_kwargs=dict(tread_config=ROUTE))
    assert len(calls)==8


@pytest.mark.parametrize('count',[2,4])
def test_routed_crop_regularization_oracle(monkeypatch,count):
    from iris_3b_partition_crop_loss_test import settings,crop_oracle
    deterministic_routes(monkeypatch)
    gradient_oracle(count,2,.35,monkeypatch,skip_kwargs=dict(tread_config=ROUTE),
        regularization_options=dict(regularization_type='both'),crop_options=settings('mse',8),crop_oracle=crop_oracle)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_routed_control_crop_regularization_seam(monkeypatch,kind):
    from iris_3b_partition_crop_loss_test import settings,crop_oracle
    deterministic_routes(monkeypatch)
    control_oracle(kind,4,True,True,.3,skip_kwargs=dict(tread_config=ROUTE),
        regularization_options=dict(regularization_type='both'),crop_options=settings('mse',8),crop_oracle=crop_oracle)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('count',[2,4])
def test_actual_routed_region_save_sample_resume(tmp_path,monkeypatch,method,count):
    actual_run(tmp_path,monkeypatch,method,'native',count,extra_options=OPTIONS)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('dropout',[False,True])
def test_actual_routed_control_guidance_seam_mnt_gas_latest(tmp_path,monkeypatch,kind,count,dropout):
    options=OPTIONS|dict(block_skip_rate=.2 if dropout else 0.,block_skip_protect_start=0,block_skip_protect_end=0)
    actual_control(tmp_path,monkeypatch,kind,'outpaint',count,True,extra_options=options)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_routed_region_settings(tmp_path,monkeypatch,method,source):
    public_contract(tmp_path,monkeypatch,method,source,stochastic_options=OPTIONS)


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_routed_summary_and_dropout(tmp_path,monkeypatch,method):
    actual_run(tmp_path,monkeypatch,method,'native',4,
        global_options=dict(dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,
                            dit_partition_global_tokens=2),
        extra_options=OPTIONS|dict(block_skip_rate=.2,block_skip_protect_start=0,block_skip_protect_end=0,
            regularization_type='both',crop_decode_loss_enable=True,crop_decode_loss_weight=.2,
            crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8,crop_decode_loss_snr_range=''))


@pytest.mark.parametrize('shape',[(16,16),(16,20)])
def test_noop_and_mixed_local_routes_share_filtered_dropout(monkeypatch,shape):
    deterministic_routes(monkeypatch)
    def draw(depth,rate,start,end,device,exclude=None,**kwargs):
        excluded=exclude or set()
        return [False,1 not in excluded],[index for index in range(depth) if index not in excluded]
    monkeypatch.setattr('core.training.block_dropout.compute_skip_mask',draw)
    gradient_oracle(4,0,.35,monkeypatch,canvas_shape=shape,skip_kwargs=dict(
        tread_config=ROUTE|dict(drop_ratio=.1),
        block_skip_config=dict(skip_rate=.2,protect_start=0,protect_end=0)))
