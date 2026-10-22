"""Iris diagnostics use normalized RGB and cannot change optimizer updates."""
import math
from pathlib import Path
import pytest
import torch
from PIL import Image
from iris_3b_full_trainer_test import setup,cpu_threads


@pytest.mark.parametrize('reference',[False,True])
def test_rgb_single_prediction_and_reference_without_vae(tmp_path,monkeypatch,reference):
    owner,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache')
    owner.convergence_diagnostics_enable=True
    owner._sample_prompts=[];owner._diag_gt_img=None;owner._diag_gt_latent=None
    metrics={};owner.log_extra_metric=lambda key,value:metrics.__setitem__(key,value)
    pred=torch.zeros(1,3,32,32);pred[:,0]=-.5;pred[:,1]=.5;pred[:,2]=2.
    owner.capture_predicted_latent(pred)
    try:
        assert owner.vae is None
        ref=data.items[0]['image_path'] if reference else None
        owner._run_convergence_diagnostics(1,Image.new('RGB',(32,32),(80,60,40)),ref)
        image=owner.output_dir/'samples/step_000001_diag_single_x0.png'
        assert image.is_file()
        with Image.open(image) as result:assert result.getpixel((0,0))==(63,191,255)
        assert (owner.output_dir/'samples/step_000001_diag_rollout.png').is_file()
        assert all(math.isfinite(value) for value in metrics.values())
        if reference:
            gt=torch.tensor([100,80,60],dtype=torch.float32).view(1,3,1,1)/127.5-1
            torch.testing.assert_close(owner._diag_gt_latent,gt.expand_as(pred),rtol=0,atol=1e-7)
            expected=(pred.mean((0,2,3))-gt.flatten()).abs().mean().item()
            assert metrics['diag_latent_mean_err']==pytest.approx(expected,abs=1e-7)
            assert metrics['diag_latent_std_err']==pytest.approx(0.,abs=1e-7)
            assert (owner.output_dir/'samples/step_000001_diag_gt_roundtrip.png').is_file()
        else:assert 'diag_latent_mean_err' not in metrics
    finally:owner.cleanup()


def test_diagnostics_debug_and_tracking_do_not_change_updates_and_resume(tmp_path,monkeypatch):
    from core.training.full_parameter_trainer import FullParameterTrainer
    outputs=[];losses=[];enabled_root=None;enabled_data=None;enabled_opts=None
    for enabled in [False,True]:
        target=tmp_path/('enabled' if enabled else 'disabled');target.mkdir()
        owner,data,root=setup(target,monkeypatch,'pre_encoded_cache')
        events=[];metrics=[]
        owner.log_extra_metric=lambda key,value:metrics.append((key,value))
        opts=dict(num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,
            sample_every_n_steps=1,sample_prompts=[dict(positive='red fox',negative='',
                reference_image_path=data.items[0]['image_path'])],
            sample_width=32,sample_height=32,sample_steps=2,sample_sampler='dpmpp_2m',
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode='pre_encoded_cache',
            latent_encoding_mode='onthefly_gpu',optimizer_type='adamw',
            convergence_diagnostics_enable=enabled,convergence_diagnostics_interval=1,
            debug_latents=enabled,debug_latents_every=1,param_tracking=enabled,param_tracking_interval=1)
        def progress(**event):
            if event.get('phase')=='training':events.append(event['loss'])
        try:
            owner.train([data],**opts,progress_callback=progress)
            outputs.append({key:p.detach().clone() for key,p in owner.transformer.named_parameters()})
            losses.append(events)
            if enabled:
                enabled_root,enabled_data,enabled_opts=root,data,opts
                assert owner._param_tracker is not None and owner._param_tracker.interval==1
                assert any(torch.count_nonzero(a-b) for a,b in zip(
                    owner._param_tracker._prev['unet'],owner._param_tracker._reference['unet']))
                for step in [1,2]:
                    assert (owner.output_dir/f'samples/step_{step:06d}_diag_single_x0.png').is_file()
                for step in [0,1]:
                    payload=torch.load(owner.output_dir/f'debug/step_{step:06d}/debug_latents.pt',weights_only=False)
                    assert payload['model_type']=='iris_3b' and payload['is_latent'] is False
                    assert payload['vae_type']=='none'
                    for key in ['latents','noisy_latents','predicted_latent','predicted_velocity']:
                        assert payload[key].shape==(1,3,32,32) and torch.isfinite(payload[key]).all()
                assert {'diag_latent_mean_err','diag_latent_std_err','diag_pixel_luminance_err',
                        'diag_trajectory_gap','diag_low_freq_power_ratio','diag_cell_periodicity_power'}<=set(k for k,v in metrics)
                assert all(math.isfinite(v) for k,v in metrics)
            else:
                assert owner._last_predicted_latent is None and owner._param_tracker is None
                assert not (owner.output_dir/'debug').exists()
        finally:owner.cleanup()
    assert losses[0]==losses[1]
    for key in outputs[0]:torch.testing.assert_close(outputs[0][key],outputs[1][key],rtol=0,atol=0)
    output=tmp_path/'enabled/run'
    resumed=FullParameterTrainer(model_path=str(enabled_root),output_dir=str(output),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,attention_backend='native',
        resume_from_checkpoint=str(output/'run_step_000002.safetensors'),train_config={'seed':17})
    try:
        resumed.train([enabled_data],**(enabled_opts|{'num_epochs':3,'total_steps':3}))
        assert (output/'samples/step_000003_diag_single_x0.png').is_file()
        assert (output/'debug/step_000002/debug_latents.pt').is_file()
        assert {float(s['step']) for s in resumed.optimizer.state.values()}=={3.}
    finally:resumed.cleanup()


@pytest.mark.parametrize('method',['lora','full_finetune'])
@pytest.mark.parametrize('interval',[0,1,2,5])
def test_diagnostic_request_yaml_and_edit_roundtrip(tmp_path,method,interval):
    import yaml
    from api.routes import TrainingRunCreateRequest,_extract_request_params_from_yaml
    from core.training.training_config import TrainingConfigGenerator
    from core.models.iris_3b.loader import save_model
    from iris_3b_native_test import fixture_model
    model,cfg,_,_=fixture_model();root=save_model(model,cfg,tmp_path/'base.safetensors')
    values=dict(convergence_diagnostics_enable=True,convergence_diagnostics_interval=interval,
                debug_latents=True,debug_latents_every=2,param_tracking=True,param_tracking_interval=2)
    request=TrainingRunCreateRequest(base_model_path=str(root),training_method=method,total_steps=2,**values)
    generator=TrainingConfigGenerator()
    generate=generator.generate_lora_config if method=='lora' else generator.generate_full_finetune_config
    process=yaml.safe_load(generate(request.model_dump(),run_name='diag',base_model_path=str(root),
        output_dir=str(tmp_path/'out'),dataset_configs=[{'dataset_id':1,'path':str(tmp_path)}],sample_prompts=[]))['config']['process'][0]
    restored=_extract_request_params_from_yaml(process,job=method)
    for key,value in values.items():assert process['train'][key]==restored[key]==value


@pytest.mark.parametrize('interval,expected',[(0,[]),(2,[0,2,4]),(3,[0,3])])
def test_runtime_diagnostic_interval_is_consumed(tmp_path,monkeypatch,interval,expected):
    owner,data,_=setup(tmp_path,monkeypatch,'pre_encoded_cache')
    metrics=[];owner.log_extra_metric=lambda key,value:metrics.append((key,value))
    try:
        owner.train([data],num_epochs=4,total_steps=4,batch_size=1,save_every_n_steps=0,
            sample_every_n_steps=1,sample_prompts=[dict(positive='red fox',negative='')],
            sample_width=32,sample_height=32,sample_steps=2,sample_sampler='dpmpp_2m',
            enable_bucketing=False,base_resolutions=[32],text_encoding_mode='pre_encoded_cache',
            latent_encoding_mode='onthefly_gpu',optimizer_type='adamw',
            convergence_diagnostics_enable=True,convergence_diagnostics_interval=interval)
        actual=sorted(int(path.name.split('_')[1]) for path in
                      (owner.output_dir/'samples').glob('step_*_diag_rollout.png'))
        assert actual==expected
        assert len(list((owner.output_dir/'samples').glob('step_*_sample_*.webp')))>=4
        if not expected:assert not any(key.startswith('diag_') for key,value in metrics)
    finally:owner.cleanup()
