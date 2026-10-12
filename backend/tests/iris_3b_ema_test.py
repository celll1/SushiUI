"""Iris EMA update cadence, exported ownership and resumed continuation."""
from copy import deepcopy
import pytest
import torch
from iris_3b_full_trainer_test import setup,cpu_threads
from iris_3b_quantization_test import cpu_only
from iris_3b_rewiring_test import fixture
from core.models.iris_3b.loader import save_model,load_model
from core.models.iris_3b.residual_unet import stream_widths
from core.rewiring.hybrid_spec import default_hybrid_spec
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.lora_trainer import LoRATrainer


@pytest.mark.parametrize('method,hybrid',[('full',False),('full',True),('lora',False)])
def test_real_trainer_ema_periodic_exports_and_resume_cadence(tmp_path,monkeypatch,method,hybrid,extra_options=None,optimizer=None):
    initial,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache');initial.cleanup()
    model,cfg,spec=fixture();root=save_model(model,cfg,tmp_path/'native.safetensors')
    if hybrid:spec=default_hybrid_spec(spec,stream_widths(cfg.model))
    kind=FullParameterTrainer if method=='full' else LoRATrainer
    options=dict(model_path=str(root),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='native')
    if extra_options and 'blocks_to_swap' in extra_options:options['blocks_to_swap']=extra_options['blocks_to_swap']
    config=dict(seed=17,use_ema=True,ema_decay=.5,ema_update_every=2,ema_device='cpu',
        dit_rewiring_mode='configure',dit_rewiring_spec=spec)
    config.update(extra_options or {})
    if optimizer is not None:config['optimizer']=optimizer
    owner=kind(**options,train_config=config)
    initialized={}
    original_setup=owner._setup_ema
    def capture_initial():
        original_setup();initialized.update(deepcopy(owner.ema_shadow))
    monkeypatch.setattr(owner,'_setup_ema',capture_initial)
    def run(trainer,steps):
        trainer.train([data],num_epochs=steps,total_steps=steps,batch_size=1,
            resume_from_checkpoint=trainer.resume_from_checkpoint,
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu',
            **({'optimizer_type':optimizer} if optimizer is not None else {}))
    try:
        run(owner,1)
        assert owner._ema_step_counter==1 and initialized
        for name,value in initialized.items():assert torch.equal(owner.ema_shadow[name],value),name
        assert not any(name.startswith('_unnamed.') for name in initialized)
        if hybrid:assert any('.rewiring_modules.' in name for name in initialized)
        path=owner.output_dir/'run_step_000001.safetensors'
        state=torch.load(owner.output_dir/'run_step_000001_ema_state.pt',map_location='cpu',weights_only=True)
        assert state['step_counter']==1
        resumed=kind(**options,resume_from_checkpoint=str(path),
            train_config=dict(dict(extra_options or {}),use_ema=True,ema_decay=.5,ema_update_every=2,ema_device='cpu',
                **({'optimizer':optimizer} if optimizer is not None else {})))
        try:
            run(resumed,2)
            assert resumed._ema_step_counter==2
            assert resumed.use_ema and resumed.ema_update_every==2 and resumed.ema_decay==.5
            assert set(initialized)==set(resumed.ema_shadow)
            for name,param in resumed._ema_param_order:
                expected=initialized[name]*.25+param.detach().cpu().float()*.75
                torch.testing.assert_close(resumed.ema_shadow[name],expected,rtol=1e-6,atol=1e-8,msg=name)
            ema_path=resumed.output_dir/'run_ema_step_000002.safetensors'
            assert ema_path.is_file()
            if method=='full':
                loaded,_=load_model(ema_path,dtype=torch.float32)
                live=dict(resumed.transformer.named_parameters())
                for name,param in loaded.named_parameters():
                    target=next(key for key,value in resumed._ema_param_order if value is live[name])
                    torch.testing.assert_close(param,resumed.ema_shadow[target],rtol=0,atol=0,msg=name)
                assert loaded._residual_unet_spec==spec
            else:
                from core.models.iris_3b.lora import generation_adapters
                base,_=load_model(root,dtype=torch.float32)
                with generation_adapters(base,[{'path':str(ema_path)}],resolve_path=lambda value:value):
                    assert base._residual_unet_spec==spec
                    inputs=(torch.randn(1,3,16,16),torch.tensor([400.]),torch.randn(1,8,2,32))
                    mask=torch.ones(1,8,dtype=torch.long)
                    from core.training.ema_stash import EmaParameterStash
                    stash=EmaParameterStash(resumed._ema_param_order)
                    try:
                        stash.capture();stash.mutating=True
                        with torch.no_grad():
                            for name,param in resumed._ema_param_order:param.copy_(resumed.ema_shadow[name].to(param))
                        expected=resumed.transformer(*inputs,y_mask=mask).x
                        actual=base(*inputs,y_mask=mask).x
                        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
                    finally:stash.restore();stash.close()
        finally:resumed.cleanup()
    finally:owner.cleanup()
