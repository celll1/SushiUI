"""EMA cadence and artifacts survive hybrid conventional mutable Swap."""
import pytest
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
@pytest.mark.parametrize('regions',[False,True])
def test_hybrid_swap_ema_cadence_artifact_and_resume(tmp_path,monkeypatch,method,optimizer,regions):
    from iris_3b_partition_swap_test import emulate_cuda_contract
    from iris_3b_ema_test import test_real_trainer_ema_periodic_exports_and_resume_cadence as actual
    active=emulate_cuda_contract(monkeypatch)
    actual(tmp_path,monkeypatch,method,True,extra_options=dict(blocks_to_swap=1,
        block_swap_h2d_only=False,gradient_checkpointing=True,num_optimizer_groups=0,
        dit_partition_training_enabled=regions,dit_partition_mode='fixed',
        dit_partition_fixed_count=4,dit_partition_halo_tokens=2),optimizer=optimizer)
    assert active and all(c.engine.stats().d2h_bytes>0 and not c.engine.active for c in active)


@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
@pytest.mark.parametrize('regions',[False,True])
def test_public_hybrid_control_swap_ema_numeric_continuation(tmp_path,monkeypatch,kind,optimizer,regions):
    from iris_3b_partition_control_swap_continuation_test import test_packed_control_swap_repa_crop_optimizer_rng_continuation as actual
    import iris_3b_control_runner_test as runner
    original=runner.runner_constructor;owners=[]
    def constructor(*args,**kwargs):
        owner,result=original(*args,**kwargs);owners.append(owner)
        train=owner.train
        def run(*args,**kw):
            kw['optimizer_type']=optimizer
            value=train(*args,**kw)
            assert owner.use_ema and owner._ema_step_counter==2
            assert owner.ema_shadow and all(t.dtype.is_floating_point and t.isfinite().all() for t in owner.ema_shadow.values())
            assert not any(name.startswith('_unnamed.') for name in owner.ema_shadow)
            path=owner.output_dir/'public_ema_step_000004.safetensors'
            assert path.is_file()
            assert owner._is_complete_controlnet_checkpoint(path)
            return value
        owner.train=run
        return owner,result
    monkeypatch.setattr(runner,'runner_constructor',constructor)
    actual(tmp_path,monkeypatch,'int8_convrot',kind,'hybrid',False,
        extra_options=dict(optimizer=optimizer,dit_partition_training_enabled=regions,
            use_ema=True,ema_decay=.5,ema_update_every=2,ema_device='cpu'))
    assert len(owners)==2
