"""MOSS paired latent diagnostics and post-backward debug artifacts."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
import torch
from PIL import Image
from core.training.ops.moss_image_ops import train_step
from core.models.moss_image import training_debug as debug
from core.training.base_trainer import BaseTrainer


OPTIONS=dict(debug_latents=True,debug_latents_every=1,convergence_diagnostics_enable=True,convergence_diagnostics_interval=1)


def fixture(tmp_path,device='cpu',view='pixel'):
    from moss_image_crop_decode_test import fixture as native
    owner,ctx,noise=native(tmp_path,device)
    owner.crop_decode_loss_enable=False;owner.config['qwen_debug_latent_view']=view
    owner.convergence_diagnostics_enable=True;owner.convergence_diagnostics_interval=1
    owner._moss_diagnostic_steps=2;owner.output_dir=tmp_path/'output';owner._check_stop_requested=lambda:None
    owner.capture_predicted_latent=lambda value:BaseTrainer.capture_predicted_latent(owner,value)
    ctx.debug_save_path=tmp_path/'debug';ctx.debug_captions=['first','second','third']
    return owner,ctx,noise


@pytest.mark.parametrize('view',['latent','pixel'])
def test_deferred_debug_values_pixels_and_rng_match_native_oracle(tmp_path,view,device='cpu'):
    from core.models.moss_image.conditioning import decode_latents,unpack_latents
    owner,ctx,noise=fixture(tmp_path,device,view)
    ctx.debug_save_path=None;owner.convergence_diagnostics_enable=False
    ordinary,_,_=train_step(owner,ctx);ordinary.backward()
    gradients={name:None if value.grad is None else value.grad.clone() for name,value in owner.transformer.named_parameters()}
    owner.transformer.zero_grad(set_to_none=True)
    owner.convergence_diagnostics_enable=True;ctx.debug_save_path=tmp_path/'debug'
    actual,_,_=train_step(owner,ctx);assert torch.equal(actual,ordinary)
    assert not ctx.debug_save_path.exists()
    actual.backward()
    for name,value in owner.transformer.named_parameters():
        if gradients[name] is None:assert value.grad is None
        else:assert torch.equal(gradients[name],value.grad)
    modes=[(value,value.training) for value in owner.vae.modules()];owner.vae.encoder.training=True
    modes=[(value,value.training) for value in owner.vae.modules()]
    rng=torch.get_rng_state().clone();debug.flush(owner);assert torch.equal(rng,torch.get_rng_state())
    assert all(value.training==mode for value,mode in modes)
    data=torch.load(next(ctx.debug_save_path.glob('latents_*.pt')),weights_only=True)
    sigma=ctx.timesteps[0];torch.testing.assert_close(data['latents'],ctx.latents[:1].cpu())
    torch.testing.assert_close(data['actual_velocity'],(noise-ctx.latents)[:1].cpu())
    torch.testing.assert_close(data['predicted_latent'],data['noisy_latents']-float(sigma)*data['predicted_velocity'])
    assert data['caption']=='first' and data['batch_size']==3 and data['native_model_time']==pytest.approx(float(sigma)*1000)
    assert data['latent_layout']=='moss_outer_2x2_packed_normalized_bchw'
    assert data['uncond_prediction_status']=='not_selected' and data['cfg_null'] is False
    assert data['recon_loss_batch_mean']>=0 and data['loss_per_item_scope']=='prediction_or_guidance_plus_reconstruction'
    assert all(value.device.type=='cpu' and not value.requires_grad for value in owner._moss_diagnostic_pair.values() if torch.is_tensor(value))
    torch.testing.assert_close(owner._last_predicted_latent.cpu(),unpack_latents(data['predicted_latent'].to(device),owner.vae).cpu())
    pictures=list(ctx.debug_save_path.glob('decode_*.webp'))
    assert len(pictures)==(3 if view=='pixel' else 0)
    if pictures:
        expected=debug.decode_views(owner,dict(target=data['latents']))['target']
        assert Image.open(next(ctx.debug_save_path.glob('*_target.webp'))).tobytes()==expected.tobytes()


def test_paired_euler_rollout_metrics_match_manual_model_and_target(tmp_path,device='cpu'):
    from core.models.moss_image.conditioning import unpack_latents
    from core.training.diagnostics.convergence_stats import channel_mean_std_gap
    owner,ctx,noise=fixture(tmp_path,device)
    ctx.timesteps=torch.tensor([.4,.5,1.],device=device)
    loss,_,_=train_step(owner,ctx);loss.backward();debug.flush(owner)
    pair=owner._moss_diagnostic_pair;reference=deepcopy(owner.transformer).eval()
    value=pair['noisy'].to(device);levels=torch.linspace(float(pair['sigma'][0]),0,3,device=device)
    with torch.no_grad():
        for index in range(2):value=value+(levels[index+1]-levels[index])*reference(value,levels[index:index+1]*1000,pair['text'].to(device)).sample.float()
    expected=debug.decode_views(owner,dict(rollout=value.cpu(),single_x0=pair['recovered'],gt_roundtrip=pair['clean']))
    rng=torch.get_rng_state().clone();modes=[(module,module.training) for root in (owner.transformer,owner.text_encoder,owner.vae) for module in root.modules()]
    debug.run(owner,1,Image.new('RGB',(9,7),'white'),'/unrelated/preview.png')
    assert torch.equal(rng,torch.get_rng_state()) and all(module.training==mode for module,mode in modes)
    for key,picture in expected.items():assert Image.open(owner.output_dir/f'samples/step_000001_diag_{key}.png').tobytes()==picture.tobytes()
    receipt=json.loads((owner.output_dir/'samples/step_000001_diag.json').read_text(encoding='utf-8'))
    assert receipt['preview_reference_used'] is False and receipt['solver']=='conditional_euler_from_training_exposure'
    mean,std=channel_mean_std_gap(unpack_latents(pair['recovered'].to(device),owner.vae),unpack_latents(pair['clean'].to(device),owner.vae))
    assert owner.metrics['diag_latent_mean_err']==pytest.approx(mean,abs=1e-6)
    assert owner.metrics['diag_latent_std_err']==pytest.approx(std,abs=1e-6)
    assert len(receipt['metrics'])==6


@pytest.mark.parametrize('interval,step',[(0,1),(3,1)])
def test_no_pair_or_inactive_interval_does_no_decode(tmp_path,monkeypatch,interval,step):
    owner,ctx,_=fixture(tmp_path);owner.convergence_diagnostics_interval=interval
    ctx.debug_save_path=None;train_step(owner,ctx);debug.flush(owner)
    def forbidden(*a,**k):raise AssertionError('inactive diagnostics executed')
    monkeypatch.setattr(debug,'paired_rollout',forbidden);debug.run(owner,step)
    assert not owner.output_dir.exists()


def test_decode_failure_restores_rng_and_modes(tmp_path,monkeypatch,device='cpu'):
    owner,ctx,_=fixture(tmp_path,device)
    loss,_,_=train_step(owner,ctx);loss.backward()
    original=owner.vae.decode
    def fail(*a,**k):torch.rand(1);raise RuntimeError('injected decode failure')
    monkeypatch.setattr(owner.vae,'decode',fail)
    rng=torch.get_rng_state().clone();modes=[(module,module.training) for module in owner.vae.modules()]
    debug.flush(owner)
    assert torch.equal(rng,torch.get_rng_state()) and all(module.training==mode for module,mode in modes)
    assert list(ctx.debug_save_path.glob('*.pt')) and not list(ctx.debug_save_path.glob('*.webp'))


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_diagnostics_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options={**OPTIONS,'qwen_debug_latent_view':'pixel'})


@pytest.mark.parametrize('method,profile',[('lora','native'),('full','native'),('lora','parent'),('full','parent'),('full','swap')])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_debug_shared_continuation(tmp_path,monkeypatch,method,profile,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,
        parent=profile=='parent',swap=profile=='swap',resolution=64,crop_options=OPTIONS,
        regularization_options={'qwen_debug_latent_view':'pixel'})
    assert list((tmp_path/'baseline/run/debug').glob('step_*/*.pt'))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual mutable CUDA training')
@pytest.mark.parametrize('method,profile',[('full','native'),('lora','packed'),('controlnet','native'),('relora','parent'),
    ('full','parent_hybrid'),('lora','parent_hybrid'),('controlnet','parent_hybrid'),('full','swap')])
def test_cuda_diagnostics_mutable_resume(tmp_path,method,profile):
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,method,profile,crop_options=OPTIONS,
        regularization_options={'qwen_debug_latent_view':'pixel'})
    for run in ('run','baseline/run'):
        files=list((tmp_path/run).glob('samples/step_*_diag.json'))
        if files:
            assert all(len(json.loads(file.read_text(encoding='utf-8'))['metrics'])==6 for file in files)
            break
    else:raise AssertionError('Real diagnostic receipt was not produced')


def test_snapshot_is_independent_of_reused_training_storage(tmp_path):
    owner,ctx,_=fixture(tmp_path);ctx.debug_save_path=None
    train_step(owner,ctx);debug.flush(owner)
    expected=owner._moss_diagnostic_pair['clean'].clone()
    ctx.latents.add_(100)
    assert torch.equal(owner._moss_diagnostic_pair['clean'],expected)


def test_cadence_crossing_and_duplicate_preview_do_not_repeat_rollout(tmp_path,monkeypatch):
    owner,ctx,_=fixture(tmp_path);ctx.debug_save_path=None;owner.convergence_diagnostics_interval=3
    train_step(owner,ctx);debug.flush(owner)
    calls=[]
    monkeypatch.setattr(debug,'paired_rollout',lambda owner,pair,steps:calls.append(steps) or pair['clean'])
    debug.run(owner,4);debug.run(owner,5)
    assert calls==[2]
    receipt=json.loads((owner.output_dir/'samples/step_000004_diag.json').read_text(encoding='utf-8'))
    assert receipt['scheduled_due_step']==3 and receipt['step']==4


def test_diagnostic_cancellation_restores_component_modes(tmp_path):
    owner,ctx,_=fixture(tmp_path);ctx.debug_save_path=None
    train_step(owner,ctx);debug.flush(owner)
    modes=[(child,child.training) for root in (owner.transformer,owner.text_encoder,owner.vae) for child in root.modules()]
    def stop():raise RuntimeError('injected stop')
    owner._check_stop_requested=stop
    with pytest.raises(RuntimeError,match='injected stop'):debug.run(owner,1)
    assert all(child.training==mode for child,mode in modes)
    assert not owner.output_dir.exists()


@pytest.mark.parametrize('parent',[False,True])
def test_native_control_diagnostics_without_scheduled_previews(tmp_path,monkeypatch,parent):
    from moss_image_control_training_test import test_control_shared_dataset_and_continuation
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,2,4,8,2,unet=parent,parent=parent,crop_options=OPTIONS)
    assert list((tmp_path/'baseline/run/samples').glob('*_diag.json'))


from moss_image_vae_swap_test import trained_swap

@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_inherited_target_codec_diagnostics_train_export_generate(trained_swap,tmp_path,method):
    from moss_image_vae_swap_test import test_inherited_codec_adapter_training_and_generation
    test_inherited_codec_adapter_training_and_generation(trained_swap,tmp_path,method,crop_options=OPTIONS)
    assert list(tmp_path.rglob('step_*_diag.json'))


@pytest.mark.parametrize('config',[dict(debug_latents='yes'),dict(debug_latents=True,qwen_debug_latent_view='unknown'),
    dict(debug_latents=True,debug_latents_every=-1),dict(convergence_diagnostics_enable=True,convergence_diagnostics_interval=-1),
    dict(convergence_diagnostics_enable=True,sample_steps=0)])
def test_invalid_debug_configuration_is_refused(config):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(config,method='lora')


def test_debug_api_openapi_defaults_match_ssot():
    import yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest
    properties=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['TrainingRunCreateRequest']['properties']
    for key in (*OPTIONS,'qwen_debug_latent_view'):
        assert properties[key]['default']==TRAINING_DEFAULTS[key]
        assert TrainingRunCreateRequest.model_fields[key].default==TRAINING_DEFAULTS[key]


def test_paired_rollout_uses_safe_shared_progress_and_restores_rng(tmp_path):
    owner,ctx,_=fixture(tmp_path);ctx.debug_save_path=None
    train_step(owner,ctx);debug.flush(owner)
    events=[];owner._moss_diagnostic_progress=lambda **event:events.append(event)
    rng=torch.get_rng_state().clone();debug.run(owner,1)
    assert events and events[0]['phase']=='sampling' and events[-1]['step']==2
    assert 'Paired MOSS diagnostics' in events[0]['detail']
    assert torch.equal(rng,torch.get_rng_state())


def test_debug_decode_disables_ambient_autocast(tmp_path,monkeypatch):
    owner,ctx,_=fixture(tmp_path);seen=[];original=owner.vae.decode
    def record(value,*args,**kwargs):
        seen.append((value.dtype,torch.is_autocast_enabled('cpu')))
        return original(value,*args,**kwargs)
    monkeypatch.setattr(owner.vae,'decode',record)
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16):debug.decode_views(owner,{'target':ctx.latents[:1]})
    assert seen==[(torch.float32,False)]


@pytest.mark.parametrize('selected',[False,True])
def test_debug_null_teacher_respects_first_item_selection(tmp_path,selected):
    from types import SimpleNamespace
    owner,ctx,_=fixture(tmp_path,view='latent')
    loss,_,_=train_step(owner,ctx)
    pair=owner._pending_moss_debug;null=torch.ones_like(ctx.latents)*.25
    debug.capture(owner,ctx,clean=ctx.latents,noisy=pair['noisy'].expand_as(ctx.latents),prediction=torch.zeros_like(ctx.latents),
        target=torch.zeros_like(ctx.latents),recovered=ctx.latents,sigma=ctx.timesteps,per_item=torch.zeros(3),
        reconstruction=torch.zeros(3),loss=loss,null_prediction=null,plan=SimpleNamespace(selected=torch.tensor([selected,True,False])))
    debug.flush(owner)
    data=torch.load(next(ctx.debug_save_path.glob('*.pt')),weights_only=True)
    assert data['uncond_prediction_status']==('computed' if selected else 'not_selected')
    assert ('uncond_predicted_velocity' in data)==selected
    if selected:torch.testing.assert_close(data['uncond_predicted_velocity'],null[:1])
