"""Native folded trunk gradients and full-canvas auxiliaries in sequential regions."""
import pytest
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_partition_training_test import (
    test_core_weighted_loss_all_parameter_and_bridge_gradients as gradient_oracle,
    test_real_iris_partition_updates_checkpoint_and_optimizer_resume as actual_run,
    test_public_api_yaml_runner_contract_and_restore as public_contract)
from iris_3b_control_partition_test import (
    test_control_region_gradients_match_independent_stitched_objective as control_oracle,
    test_actual_partition_control_update_sample_save_and_resume as actual_control)


OPTIONS = dict(blockskip_enable=True, blockskip_front=1, blockskip_back=0)


def four_block_fixture(monkeypatch, module):
    from iris_3b_blockskip_test import model4
    from iris_3b_training_test import fixture
    def create():
        owner, ctx, positive, negative = fixture()
        owner.transformer, owner.iris_3b_config = model4()
        return owner, ctx, positive, negative
    monkeypatch.setattr(module, 'fixture', create)


@pytest.mark.parametrize('count',[2,4])
def test_both_folded_edges_full_gradients(monkeypatch,count):
    import iris_3b_partition_training_test as module
    four_block_fixture(monkeypatch,module)
    gradient_oracle(count,2,.35,monkeypatch,
        skip_kwargs=dict(blockskip_config=OPTIONS|dict(blockskip_back=1)))


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_both_folded_edges_control_seam_gradients(monkeypatch,kind):
    import iris_3b_control_partition_test as module
    four_block_fixture(monkeypatch,module)
    control_oracle(kind,4,True,True,.3,
        skip_kwargs=dict(blockskip_config=OPTIONS|dict(blockskip_back=1)))


@pytest.mark.parametrize('count',[2,4])
@pytest.mark.parametrize('weight',[0.,.35,1.])
@pytest.mark.parametrize('front,back',[(1,0),(0,1),(0,0)])
def test_all_gradients_match_folded_region_objective(monkeypatch,count,weight,front,back):
    gradient_oracle(count,2,weight,monkeypatch,
        skip_kwargs=dict(blockskip_config=OPTIONS|dict(blockskip_front=front,blockskip_back=back)))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('seam',[0.,.3])
def test_control_folded_condition_and_branch_gradients(kind,checkpointing,seam):
    control_oracle(kind,4,True,checkpointing,seam,skip_kwargs=dict(blockskip_config=OPTIONS))


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('fail',[False,True])
def test_folded_auxiliary_rng_scaler_and_failure_restore(kind,fail):
    control_oracle(kind,4,True,True,.3,replay_probe=True,fail_replay=fail,
        skip_kwargs=dict(blockskip_config=OPTIONS))


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_control_folded_tail_seam_gradients(kind):
    control_oracle(kind,4,True,True,.3,
        skip_kwargs=dict(blockskip_config=OPTIONS|dict(blockskip_front=0,blockskip_back=1)))


@pytest.mark.parametrize('count',[2,4])
def test_folded_crop_and_regularization_full_canvas_oracle(monkeypatch,count):
    from iris_3b_partition_crop_loss_test import settings, crop_oracle
    gradient_oracle(count,2,.35,monkeypatch,skip_kwargs=dict(blockskip_config=OPTIONS),
        regularization_options=dict(regularization_type='both'),
        crop_options=settings('mse',8),crop_oracle=crop_oracle)


@pytest.mark.parametrize('kind',['standard','lllite'])
def test_folded_control_crop_and_regularization_seam_oracle(kind):
    from iris_3b_partition_crop_loss_test import settings, crop_oracle
    control_oracle(kind,4,True,True,.3,skip_kwargs=dict(blockskip_config=OPTIONS),
        regularization_options=dict(regularization_type='both'),
        crop_options=settings('mse',8),crop_oracle=crop_oracle)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('count',[2,4])
def test_actual_folded_region_update_sample_and_resume(tmp_path,monkeypatch,method,count):
    actual_run(tmp_path,monkeypatch,method,'native',count,extra_options=OPTIONS)


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('source',['canonical','legacy'])
def test_public_folded_region_admission(tmp_path,monkeypatch,method,source):
    public_contract(tmp_path,monkeypatch,method,source,stochastic_options=OPTIONS)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('count',[2,4])
def test_actual_folded_control_seam_mnt_gas_and_latest(tmp_path,monkeypatch,kind,count):
    actual_control(tmp_path,monkeypatch,kind,'outpaint',count,True,extra_options=OPTIONS)


@pytest.mark.parametrize('method',['full_finetune','lora'])
def test_actual_folded_summary_regularization_and_crop(tmp_path,monkeypatch,method):
    options=OPTIONS|dict(regularization_type='both',crop_decode_loss_enable=True,
        crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',crop_decode_loss_snr_range='')
    actual_run(tmp_path,monkeypatch,method,'native',4,
        global_options=dict(dit_partition_global_adapter_enabled=True,dit_partition_global_rank=3,
                            dit_partition_global_tokens=2),extra_options=options)
