"""Public packed Control swap continuation matches uninterrupted shared training."""
from copy import deepcopy
import random
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_partition_packed_control_swap_test import sources,bytes_of
from iris_3b_partition_swap_test import emulate_cuda_contract


def snapshot(owner):
    result=dict(control=deepcopy(owner.controlnet.state_dict()),projector=deepcopy(owner.repa_projector.state_dict()),
        optimizer=deepcopy(owner.optimizer.state_dict()),scheduler=deepcopy(owner.lr_scheduler.state_dict()),
        rng=torch.get_rng_state().clone(),python=random.getstate())
    if owner.use_ema:result.update(ema=deepcopy(owner.ema_shadow),ema_counter=owner._ema_step_counter)
    return result


def close(actual,expected):
    if torch.is_tensor(expected):
        if expected.is_floating_point():torch.testing.assert_close(actual,expected,rtol=0,atol=3e-7)
        else:assert torch.equal(actual,expected)
    elif isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key,value in expected.items():close(actual[key],value)
    elif isinstance(expected,(tuple,list)):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):close(a,b)
    else:assert actual==expected


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('kind',['standard','lllite'])
@pytest.mark.parametrize('profile,folded',[('native',False),('native',True),('residual',False),('hybrid',False)])
def test_packed_control_swap_repa_crop_optimizer_rng_continuation(tmp_path,monkeypatch,format,kind,profile,folded,extra_options=None):
    from iris_3b_control_runner_test import prepare,runner_constructor
    from iris_3b_partition_repa_test import Teacher
    from core.training import repa
    from iris_3b_partition_crop_loss_test import spy_actual_crop
    from iris_3b_partition_regularization_test import spy_regularizers
    crop_calls=spy_actual_crop(monkeypatch);regularizer_calls=spy_regularizers(monkeypatch,(32,32))
    sources(monkeypatch,format);active=emulate_cuda_contract(monkeypatch)
    monkeypatch.setattr(repa,'assert_repa_teacher_fixed_resolution',lambda *a,**k:16)
    monkeypatch.setattr(repa,'load_repa_encoder',lambda *a,**k:(Teacher(),3,16))
    # Resolve patched factories after installing source fixtures.
    import iris_3b_full_trainer_test as full
    import iris_3b_control_public_topology_test as topology
    if profile=='native':
        donor,data,root=full.setup(tmp_path,monkeypatch,'cpu_prefetch');donor.cleanup()
    else:root,data,_=topology.saved_base(tmp_path,monkeypatch,profile)
    data.items[0]['reference_images']=[data.items[0]['image_path']]
    settings=dict(blocks_to_swap=6,block_swap_h2d_only=False,gradient_checkpointing=True,
        repa_enable=True,repa_encoder_source='siglip2',repa_siglip2_repo='tiny-test',
        repa_align_depth=1 if folded else 0,repa_encoder_resolution=16,repa_weight=.6,repa_proj_lr_factor=2.,
        dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=4,
        dit_partition_halo_tokens=2,regularization_type='both',snr_penalty_mode='abs',energy_penalty_mode='abs',crop_decode_loss_enable=True,
        crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',crop_decode_loss_out_cells=8,crop_decode_loss_snr_range='')
    if folded:settings.update(blockskip_enable=True,blockskip_front=1,blockskip_back=0)
    settings.update(extra_options or {})
    options=dict(num_epochs=4,batch_size=1,multi_noise_timesteps=2,gradient_accumulation_steps=2,
        save_every_n_steps=2,sample_every_n_steps=0,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,enable_bucketing=False,base_resolutions=[32],
        text_encoding_mode='cpu_prefetch',latent_encoding_mode='onthefly_gpu')
    def run(trainer,resume=None):
        from core.training.losses.regularization import setup_regularization_losses
        from core.models.iris_3b.training_contract import CROP_LOSS_KEYS
        setup_regularization_losses(trainer,trainer.config)
        crop={key:trainer.config[key] for key in CROP_LOSS_KEYS if key in trainer.config}
        trainer.train([data],total_steps=4,resume_from_checkpoint=resume,**options,**crop)
    output=tmp_path/'continuous'
    process,train,network=prepare(root,output,'preprocessor','cpu_prefetch',control_type=kind,**settings)
    owner,_=runner_constructor(process,train,network,root,output)
    try:
        base={key:bytes_of(value) for key,value in owner.transformer.state_dict().items()}
        run(owner)
        reference=snapshot(owner)
        checkpoint=output/'public_step_000002.safetensors'
        assert owner._is_complete_controlnet_checkpoint(checkpoint)
        assert checkpoint.with_name(checkpoint.stem+'_optimizer.pt').is_file()
        for key,value in owner.transformer.state_dict().items():assert torch.equal(bytes_of(value),base[key])
    finally:owner.cleanup()
    resumed_output=tmp_path/'resumed'
    process,train,network=prepare(root,resumed_output,'preprocessor','cpu_prefetch',resume=str(checkpoint),control_type=kind,**settings)
    resumed,_=runner_constructor(process,train,network,root,resumed_output,resume=str(checkpoint))
    loaded=[];restore=resumed.load_optimizer_state
    def load(*args,**kwargs):
        result=restore(*args,**kwargs);loaded.append(result);return result
    monkeypatch.setattr(resumed,'load_optimizer_state',load)
    try:
        run(resumed,str(checkpoint))
        assert loaded==[True]
        close(snapshot(resumed),reference)
        for key,value in resumed.transformer.state_dict().items():assert torch.equal(bytes_of(value),base[key])
        assert resumed._is_complete_controlnet_checkpoint(resumed_output/'public_step_000004.safetensors')
    finally:resumed.cleanup()
    assert crop_calls and any(value>0 for value in crop_calls)
    assert all(values and any(value>0 for value in values) for values in regularizer_calls.values())
    assert len(active)==(4 if kind=='standard' else 2)
    assert all(conductor.engine.stats().acquire_misses>0 and not conductor.engine.active for conductor in active)
    assert not torch.cuda.is_initialized()
