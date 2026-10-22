"""Independent physical-grid regularization objectives, gradients and continuation."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.regularization import configure,validate
from core.models.components.vae_registry import _unpack_2x2
from core.training.ops.moss_image_ops import train_step


OPTIONS=dict(regularization_type='both',snr_regularization_weight=.17,snr_timestep_adaptive=True,snr_penalty_mode='abs',
    energy_regularization_weight=.13,energy_timestep_adaptive=True,energy_penalty_mode='abs',energy_normalize_by_pixels=True)


def oracle(x,truth,sigma,config):
    x=_unpack_2x2(x).contiguous();truth=_unpack_2x2(truth).contiguous()
    values={};kind=(config.get('regularization_type') or 'none').strip().lower()
    if kind in ('snr','both'):
        def statistic(value):
            flat=value.flatten(2)
            return 10*torch.log10(flat.square().mean((1,2))/(flat.var(2).mean(1)+1e-8)+1e-8)
        delta=statistic(x)-statistic(truth)
        penalty=delta.relu() if config['snr_penalty_mode']=='relu' else delta.abs()
        if config['snr_timestep_adaptive']:penalty=penalty*(1-sigma)
        values['snr']=config['snr_regularization_weight']*penalty.mean()
    if kind in ('energy','both'):
        def magnitude(value):
            energy=value.flatten(1).square().sum(1).sqrt()
            return energy/value[0].numel()**.5 if config['energy_normalize_by_pixels'] else energy
        ratio=magnitude(x)/(magnitude(truth)+1e-8)
        penalty=(1-ratio).relu() if config['energy_penalty_mode']=='under' else (ratio-1).abs()
        if config['energy_timestep_adaptive']:penalty=penalty*(1-sigma)
        values['energy']=config['energy_regularization_weight']*penalty.mean()
    return values


@pytest.mark.parametrize('kind',['snr','energy','both'])
@pytest.mark.parametrize('adaptive',[False,True])
@pytest.mark.parametrize('alternate',[False,True])
@pytest.mark.parametrize('recon',[0.,.3])
def test_loss_and_all_gradients_match_independent_grid_oracle(tmp_path,kind,adaptive,alternate,recon,device='cpu'):
    from moss_image_crop_decode_test import fixture
    owner,ctx,noise=fixture(tmp_path,device);owner.crop_decode_loss_enable=False
    config=dict(OPTIONS,regularization_type=kind,snr_timestep_adaptive=adaptive,energy_timestep_adaptive=adaptive,
        snr_penalty_mode='relu' if alternate else 'abs',energy_penalty_mode='under' if alternate else 'abs',
        energy_normalize_by_pixels=not alternate)
    configure(owner,config);owner.reconstruction_loss_weight=recon
    reference=deepcopy(owner.transformer)
    actual,primary,reconstruction=train_step(owner,ctx)
    fraction=ctx.timesteps[:,None,None,None];noisy=(1-fraction)*ctx.latents+fraction*noise
    prediction=reference(noisy,ctx.timesteps*1000,ctx.text_embeddings).sample.float()
    recovered=noisy-fraction*prediction
    base=(prediction-(noise-ctx.latents)).square().mean();recovered_loss=(recovered-ctx.latents).square().mean()
    terms=oracle(recovered,ctx.latents,ctx.timesteps,config)
    expected=(1-recon)*base+recon*recovered_loss+sum(terms.values())
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6)
    torch.testing.assert_close(primary,base.detach());torch.testing.assert_close(reconstruction,recovered_loss.detach())
    for name,term in terms.items():torch.testing.assert_close(owner.metrics[name+'_regularization_loss'],term.detach())
    actual.backward();expected.backward()
    for left,right in zip(owner.transformer.parameters(),reference.parameters()):
        if right.grad is None:assert left.grad is None
        else:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=4e-5)
    assert all(value.grad is None for value in owner.vae.parameters())


@pytest.mark.parametrize('kind',[None,'none','', 'snr','energy','both'])
def test_disabled_or_zero_weight_preserves_native_path(tmp_path,kind):
    from moss_image_crop_decode_test import fixture
    owner,ctx,_=fixture(tmp_path);owner.crop_decode_loss_enable=False
    native,_,_=train_step(owner,ctx)
    configure(owner,dict(OPTIONS,regularization_type=kind,snr_regularization_weight=0.,energy_regularization_weight=0.))
    assert owner.snr_regularization_loss is None and owner.energy_regularization_loss is None
    actual,_,_=train_step(owner,ctx);assert torch.equal(actual,native)


@pytest.mark.parametrize('change',[dict(regularization_type='unknown'),dict(regularization_type=True),
    dict(snr_regularization_weight=float('inf')),dict(energy_regularization_weight=-1),dict(energy_regularization_weight=True),
    dict(snr_penalty_mode='under'),dict(energy_penalty_mode='relu'),dict(snr_timestep_adaptive=1),
    dict(energy_normalize_by_pixels='true')])
def test_invalid_active_regularization_refused_before_loading(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(OPTIONS,**change),method='lora')


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('kind',['snr','energy','both'])
def test_public_regularization_create_edit_yaml(tmp_path,monkeypatch,method,kind):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(OPTIONS,regularization_type=kind))


def capture_metrics(monkeypatch):
    from core.training.base_trainer import BaseTrainer
    original=BaseTrainer.log_extra_metric;metrics={}
    def record(owner,name,value):
        if name in ('snr_regularization_loss','energy_regularization_loss'):
            metrics.setdefault(name,[]).append(float(value.detach().cpu() if torch.is_tensor(value) else value))
        return original(owner,name,value)
    monkeypatch.setattr(BaseTrainer,'log_extra_metric',record)
    return metrics


def assert_metrics(metrics):
    for name in ('snr_regularization_loss','energy_regularization_loss'):
        assert name in metrics and any(value>0 for value in metrics[name]),metrics


@pytest.mark.parametrize('method,profile',[('lora','native'),('full','native'),('lora','parent'),('full','parent'),('full','swap')])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_regularization_shared_continuation(tmp_path,monkeypatch,method,profile,mnt,gas,total,checkpoint):
    metrics=capture_metrics(monkeypatch)
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,
        parent=profile=='parent',swap=profile=='swap',resolution=64,regularization_options=OPTIONS)
    assert_metrics(metrics)


@pytest.mark.parametrize('parent',[False,True])
def test_regularization_control_continuation(tmp_path,monkeypatch,parent):
    metrics=capture_metrics(monkeypatch)
    from moss_image_control_training_test import test_control_shared_dataset_and_continuation
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,2,4,8,2,
        unet=parent,parent=parent,regularization_options=OPTIONS)
    assert_metrics(metrics)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual mutable CUDA training')
@pytest.mark.parametrize('method,profile',[('full','native'),('lora','packed'),('controlnet','native'),('relora','parent'),
    ('full','parent_hybrid'),('lora','parent_hybrid'),('controlnet','parent_hybrid'),('full','swap')])
def test_cuda_regularization_mutable_resume(tmp_path,monkeypatch,method,profile):
    metrics=capture_metrics(monkeypatch)
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,method,profile,regularization_options=OPTIONS)
    assert_metrics(metrics)


def test_regularization_warning_matches_native_control_dispatch(capsys):
    from unused_loss_regularization_warning_test import _fake_trainer,_warn
    for control in (False,True):
        _warn(_fake_trainer(use_condition_images=control,snr_regularization_loss=object(),energy_regularization_loss=object()),'moss_image')
        assert capsys.readouterr().out==''


def test_combined_crop_and_regularization_matches_independent_objective(tmp_path):
    from moss_image_crop_decode_test import fixture
    from core.models.moss_image.conditioning import decode_latents
    owner,ctx,noise=fixture(tmp_path);configure(owner,OPTIONS)
    reference=deepcopy(owner.transformer)
    actual,_,_=train_step(owner,ctx)
    sigma=ctx.timesteps[:,None,None,None];noisy=(1-sigma)*ctx.latents+sigma*noise
    prediction=reference(noisy,ctx.timesteps*1000,ctx.text_embeddings).sample.float()
    recovered=noisy-sigma*prediction
    rgb=decode_latents(owner.vae,recovered)
    with torch.no_grad():target=decode_latents(owner.vae,ctx.latents)
    expected=(prediction-(noise-ctx.latents)).square().mean()+sum(oracle(recovered,ctx.latents,ctx.timesteps,OPTIONS).values())+.2*(rgb-target).square().mean()
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-6)
    assert 'crop_decode_grad_norm_ratio' in owner.metrics
    actual.backward();expected.backward()
    for left,right in zip(owner.transformer.parameters(),reference.parameters()):
        if right.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=4e-5)


@pytest.mark.parametrize('mode',['abs','under'])
@pytest.mark.parametrize('normalize',[False,True])
def test_energy_zero_prediction_has_finite_subgradient(mode,normalize,device='cpu'):
    from core.training.losses.energy_regularization import EnergyRegularizationLoss
    prediction=torch.zeros(2,3,4,4,device=device,requires_grad=True)
    target=torch.ones_like(prediction)
    loss=EnergyRegularizationLoss(weight=.2,penalty_mode=mode,normalize_by_pixels=normalize)(prediction,target,torch.tensor([0.,.4],device=device))
    torch.testing.assert_close(loss,torch.tensor(.16,device=device))
    loss.backward();assert torch.isfinite(prediction.grad).all() and torch.equal(prediction.grad,torch.zeros_like(prediction))


def test_regularization_openapi_and_api_defaults_match_ssot():
    from pathlib import Path
    import yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest
    schema=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    properties=schema['components']['schemas']['TrainingRunCreateRequest']['properties']
    for key in OPTIONS:
        assert properties[key]['default']==TRAINING_DEFAULTS[key]
        assert TrainingRunCreateRequest.model_fields[key].default==TRAINING_DEFAULTS[key]
