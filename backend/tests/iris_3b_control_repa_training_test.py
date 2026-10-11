"""Actual Control REPA projector ownership, dense decoder and EMA continuation."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_full_text_training_test import setup
from iris_3b_control_text_training_test import public_control_te,close
from iris_3b_repa_test import Teacher
from core.training.iris_3b_control_trainer import Iris3BControlTrainer
from core.training.repa import repa_sidecar_path
from core.models.iris_3b.control_bundle import validate_bundle


@pytest.mark.parametrize('kind',['lllite','standard'])
@pytest.mark.parametrize('te',[False,True])
def test_actual_control_repa_updates_save_resume_and_ema(tmp_path,monkeypatch,public_control_te,kind,te):
    from core.training import repa
    monkeypatch.setattr(repa,'assert_repa_teacher_fixed_resolution',lambda *a,**k:16)
    monkeypatch.setattr(repa,'load_repa_encoder',lambda *a,**k:(Teacher(),3,16))
    root,data=setup(tmp_path,monkeypatch)
    for item in data.items:item['reference_images']=[item['image_path']]
    config=dict(seed=17,train_text_encoder=te,gradient_checkpointing=True,cfg_uncond_drop_rate=0.,
                use_ema=te,ema_decay=.5,ema_device='cpu',repa_enable=True,repa_encoder_source='siglip2',
                repa_siglip2_repo='tiny-test',repa_align_depth=1,repa_weight=.6,repa_proj_lr_factor=.7)
    def make(folder,resume=None):
        return Iris3BControlTrainer(model_path=str(root),output_dir=str(folder),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
            controlnet_type=kind,lllite_conditioning_channels=5,lllite_rank=3,text_encoder_lr=.0002,
            train_config=deepcopy(config),resume_from_checkpoint=resume)
    def train(owner):
        owner.train([data],num_epochs=4,total_steps=4,batch_size=2,optimizer_type='adamw',
                    multi_noise_timesteps=2,gradient_accumulation_steps=2,save_every_n_steps=2,
                    sample_every_n_steps=0,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,
                    enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='onthefly_gpu',
                    text_encoding_mode='pre_encoded_cache',resume_from_checkpoint=owner.resume_from_checkpoint)
    owner=make(tmp_path/'source/run');resumed=None
    before=deepcopy(owner.repa_projector.state_dict());base=deepcopy(owner.transformer.state_dict())
    groups=owner.setup_trainable_parameters()
    projector=next(group for group in groups if group['component']=='repa_projector')
    assert projector['lr']==pytest.approx(owner.unet_lr*.7)
    assert {id(p) for p in projector['params']}=={id(p) for p in owner.repa_projector.parameters()}
    try:
        train(owner)
        assert any(not torch.equal(value,owner.repa_projector.state_dict()[name]) for name,value in before.items())
        close(owner.transformer.state_dict(),base)
        assert all(p.grad is None for p in owner.repa_encoder.parameters())
        checkpoint=owner.output_dir/'run_step_000002.safetensors'
        assert owner._is_complete_controlnet_checkpoint(checkpoint)
        from core.training.base_trainer import _checkpoint_member_files
        assert checkpoint.with_suffix('.repa.safetensors') in _checkpoint_member_files(checkpoint)
        if te:
            record=validate_bundle(checkpoint,owner)
            assert record['schema_version']==3 and record['repa']
            assert checkpoint.with_suffix('.repa.safetensors').name in record['files']
            assert 'run_ema_step_000002.repa.safetensors' in record['files']
        from safetensors import safe_open
        from safetensors.torch import save_file
        sidecar=checkpoint.with_suffix('.repa.safetensors');original_sidecar=sidecar.read_bytes()
        before_refusal=[deepcopy(module.state_dict()) for module in (owner.controlnet,owner.text_encoder,owner.repa_projector)]
        for fault in ('missing','epoch','nan','shape','keys','dtype'):
            if fault=='missing':sidecar.unlink()
            else:
                with safe_open(str(sidecar),framework='pt',device='cpu') as handle:
                    state={key:handle.get_tensor(key) for key in handle.keys()};metadata=handle.metadata()
                name=next(iter(state))
                if fault=='epoch':metadata['epoch']=str(int(metadata['epoch'])+1)
                elif fault=='nan':state[name].fill_(float('nan'))
                elif fault=='shape':state[name]=state[name].flatten()[:1]
                elif fault=='keys':state.pop(name)
                else:state[name]=state[name].half()
                save_file(state,str(sidecar),metadata=metadata)
            assert not owner._is_complete_controlnet_checkpoint(checkpoint)
            with pytest.raises(Exception):owner.adapter.load_checkpoint(owner.controlnet,checkpoint)
            for module,wanted in zip((owner.controlnet,owner.text_encoder,owner.repa_projector),before_refusal):
                for name,value in module.state_dict().items():torch.testing.assert_close(value,wanted[name],rtol=0,atol=0)
            sidecar.write_bytes(original_sidecar)
        from core.models.iris_3b import control_projector_artifacts
        def fail(*args,**kwargs):raise OSError('Injected projector publication failure')
        with monkeypatch.context() as local:
            local.setattr(control_projector_artifacts.os,'replace',fail)
            with pytest.raises(OSError,match='Injected'):control_projector_artifacts.save_projector(owner,checkpoint,2,0)
        assert sidecar.read_bytes()==original_sidecar
        assert not list(owner.output_dir.glob('.*repa.safetensors*.tmp'))
        if te:
            owner.repa_enable=False
            with pytest.raises(ValueError,match='REPA selection'):validate_bundle(checkpoint,owner)
            owner.repa_enable=True
        expected=dict(control=deepcopy(owner.controlnet.state_dict()),decoder=deepcopy(owner.text_encoder.state_dict()),
                      projector=deepcopy(owner.repa_projector.state_dict()),optimizer=deepcopy(owner.optimizer.state_dict()),
                      shadow=deepcopy(owner.ema_shadow),counter=owner._ema_step_counter,rng=torch.get_rng_state().clone(),scheduler=owner.lr_scheduler.last_epoch)
        resumed=make(tmp_path/'resumed/run',str(checkpoint))
        from safetensors.torch import load_file
        close(resumed.repa_projector.state_dict(),load_file(repa_sidecar_path(checkpoint)))
        train(resumed)
        close(dict(control=deepcopy(resumed.controlnet.state_dict()),decoder=deepcopy(resumed.text_encoder.state_dict()),
                   projector=deepcopy(resumed.repa_projector.state_dict()),optimizer=deepcopy(resumed.optimizer.state_dict()),
                   shadow=deepcopy(resumed.ema_shadow),counter=resumed._ema_step_counter,rng=torch.get_rng_state().clone(),scheduler=resumed.lr_scheduler.last_epoch),expected)
        owner._cleanup_old_checkpoints(1)
        assert not checkpoint.exists() and not checkpoint.with_suffix(".repa.safetensors").exists()
        assert (owner.output_dir/"run_step_000004.repa.safetensors").is_file()
        if te:
            assert not (owner.output_dir/"run_ema_step_000002.repa.safetensors").exists()
            assert (owner.output_dir/"run_ema_step_000004.repa.safetensors").is_file()
    finally:
        for actual in (resumed,owner):
            if actual is not None:actual.cleanup()
