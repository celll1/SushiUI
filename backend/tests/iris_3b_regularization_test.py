"""Independent RGB auxiliary-loss/gradient oracles and public selection gates."""
from copy import deepcopy
from types import SimpleNamespace
import math
import pytest
import torch
from iris_3b_training_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_quantization_test import cpu_only
from core.training.arch.iris_3b import Iris3BArchHandler
from core.training.losses.regularization import setup_regularization_losses


def manual_penalties(predicted, target, sigma, config):
    def snr(value):
        value=value.flatten(2)
        mean=value.mean(-1,keepdim=True)
        variance=((value-mean)**2).sum(-1)/(value.shape[-1]-1)
        power=value.square().mean(-1).mean(-1)
        return 10*torch.log10(power/(variance.mean(-1)+1e-8)+1e-8)
    def energy(value):
        result=value.flatten(1).square().sum(-1).sqrt()
        return result/math.sqrt(value[0].numel()) if config['energy_normalize_by_pixels'] else result
    snr_delta=snr(predicted)-snr(target)
    snr_loss=snr_delta.relu() if config['snr_penalty_mode']=='relu' else snr_delta.abs()
    ratio=energy(predicted)/(energy(target)+1e-8)
    energy_loss=(ratio-1).abs() if config['energy_penalty_mode']=='abs' else (1-ratio).relu()
    if config['snr_timestep_adaptive']:snr_loss=snr_loss*(1-sigma)
    if config['energy_timestep_adaptive']:energy_loss=energy_loss*(1-sigma)
    return snr_loss.mean()*config['snr_regularization_weight'],energy_loss.mean()*config['energy_regularization_weight']


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('mode',['snr','energy','both'])
@pytest.mark.parametrize('penalties',[('relu','abs'),('abs','under')])
@pytest.mark.parametrize('adaptive',[False,True])
@pytest.mark.parametrize('normalize',[False,True])
def test_rgb_auxiliary_losses_and_gradients_match_manual_math(dtype,mode,penalties,adaptive,normalize):
    owner,ctx,_,_=fixture();owner.transformer.to(dtype)
    owner.weight_dtype=owner.training_dtype=dtype;owner.log_prefix='[Iris regularization]'
    owner.reconstruction_loss_weight=.4
    config=dict(regularization_type=mode,snr_regularization_weight=.3,energy_regularization_weight=.2,
        snr_timestep_adaptive=adaptive,energy_timestep_adaptive=adaptive,
        snr_penalty_mode=penalties[0],energy_penalty_mode=penalties[1],energy_normalize_by_pixels=normalize)
    setup_regularization_losses(owner,config)
    reference=deepcopy(owner.transformer)
    pixels=ctx.latents.to(dtype);noise=owner._active_mnt_noise.to(dtype)
    flow=owner.iris_3b_config.flow
    base=1-torch.linspace(1.,.001,flow.num_train_timesteps,dtype=torch.float64)
    shifted=flow.shift*base/(1+(flow.shift-1)*base)
    indices=(ctx.timesteps*flow.num_train_timesteps).long();sigma=shifted.float()[indices]
    interpolation=sigma.to(dtype).view(-1,1,1,1)
    noisy=(1-interpolation)*pixels+interpolation*noise
    model_time=(shifted*flow.num_train_timesteps).long()[indices].float()
    velocity=reference(noisy,model_time,ctx.text_embeddings.to(dtype),y_mask=ctx.attention_mask).x.float()
    clean=noisy.float()-sigma.view(-1,1,1,1)*velocity
    prediction_loss=(velocity-(noise-pixels).float()).square().mean()
    reconstruction=(clean-pixels.float()).square().mean()
    snr,energy=manual_penalties(clean,pixels.float(),sigma,config)
    expected=.6*prediction_loss+.4*reconstruction
    if mode in {'snr','both'}:expected=expected+snr
    if mode in {'energy','both'}:expected=expected+energy
    expected.backward()
    actual,pred_metric,recon_metric=Iris3BArchHandler().train_step(owner,ctx)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(pred_metric,prediction_loss.detach())
    torch.testing.assert_close(recon_metric,reconstruction.detach())
    actual.backward()
    tolerance={torch.float32:1e-5,torch.float16:3e-3,torch.bfloat16:3e-2}[dtype]
    for (name,left),(_,right) in zip(owner.transformer.named_parameters(),reference.named_parameters()):
        if right.grad is not None:
            assert left.grad is not None and torch.isfinite(left.grad).all(),name
            torch.testing.assert_close(left.grad,right.grad,rtol=tolerance,
                atol=1e-7 if dtype==torch.float32 else tolerance*1e-3,msg=lambda detail:f"{name}\n{detail}")


@pytest.mark.parametrize('mode',[None,'none','snr','energy','both'])
def test_api_defaults_selection_and_yaml_forwarding(mode):
    from api.routes import TrainingRunCreateRequest
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.training_config import _build_train_section
    request=TrainingRunCreateRequest(training_method="full_finetune",base_model_path="iris.safetensors",regularization_type=mode)
    config=_build_train_section(request.model_dump(),total_steps=1,epochs=None,train_unet=True,train_text_encoder=False)
    owner=SimpleNamespace(log_prefix='[Regularization selection]')
    setup_regularization_losses(owner,config)
    assert (owner.snr_regularization_loss is not None)==(mode in {'snr','both'})
    assert (owner.energy_regularization_loss is not None)==(mode in {'energy','both'})
    for kind in ['snr','energy']:
        module=getattr(owner,kind+'_regularization_loss')
        if module is not None:assert module.weight==TRAINING_DEFAULTS[kind+'_regularization_weight']
    setup_regularization_losses(owner,{'regularization_type':None})
    assert owner.snr_regularization_loss is owner.energy_regularization_loss is None


def test_invalid_auxiliary_selection_refuses_without_changing_existing_losses():
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    owner=SimpleNamespace(log_prefix='[Regularization refusal]',snr_regularization_loss=object(),energy_regularization_loss=object())
    old=(owner.snr_regularization_loss,owner.energy_regularization_loss)
    for config in [{'regularization_type':'invalid'},{'snr_regularization_weight':float('nan')},
                   {'energy_regularization_weight':-1},{'snr_penalty_mode':'invalid'},
                   {'energy_penalty_mode':'invalid'},{'snr_timestep_adaptive':'false'}]:
        with pytest.raises(ValueError):setup_regularization_losses(owner,config)
        assert (owner.snr_regularization_loss,owner.energy_regularization_loss)==old
    for config in [{'regularization_type':'invalid'},{'energy_regularization_weight':-1},
                   {'snr_regularization_weight':float('inf')},{'snr_penalty_mode':'invalid'}]:
        with pytest.raises(ValidationError) as error:
            TrainingRunCreateRequest(training_method="full_finetune",base_model_path="iris.safetensors",**config)
        assert any(item["loc"]==(next(iter(config)),) for item in error.value.errors())


def test_iris_warns_only_for_unused_min_snr(capsys):
    from core.training.base_trainer import BaseTrainer
    owner=SimpleNamespace(log_prefix='[Regularization warning]',min_snr_gamma=5.,
        snr_regularization_loss=object(),energy_regularization_loss=object(),reconstruction_loss_weight=0.)
    BaseTrainer._warn_unused_loss_weighting_keys(owner,'iris_3b')
    notice=capsys.readouterr().out
    assert 'min_snr_gamma=5.0' in notice
    assert 'snr_regularization_*' not in notice and 'energy_regularization_*' not in notice


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('mode',['snr','energy','both'])
def test_real_shared_training_consumes_selected_auxiliary_losses(tmp_path,monkeypatch,method,mode):
    from iris_3b_full_trainer_test import setup
    from core.training.lora_trainer import LoRATrainer
    owner,data,root=setup(tmp_path,monkeypatch,'pre_encoded_cache')
    if method=='lora':
        owner.cleanup()
        owner=LoRATrainer(model_path=str(root),output_dir=str(tmp_path/'adapter'),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            attention_backend='native',lora_rank=4,lora_alpha=6,
            train_config={'seed':17,'text_encoding_mode':'pre_encoded_cache'})
    calls=[];handles=[]
    try:
        setup_regularization_losses(owner,dict(regularization_type=mode,snr_penalty_mode='abs'))
        for kind in ['snr','energy']:
            regularizer=getattr(owner,kind+'_regularization_loss')
            if regularizer is not None:
                def observed(module,args,result,label=kind):
                    assert args[0].requires_grad and args[0].shape[1]==3
                    assert args[2].shape==(1,) and bool(((args[2]>=0)&(args[2]<=1)).all())
                    assert torch.isfinite(result)
                    calls.append(label)
                handles.append(regularizer.register_forward_hook(observed))
        before={name:value.detach().clone() for name,value in owner.transformer.named_parameters() if value.requires_grad}
        owner.train([data],num_epochs=1,total_steps=1,batch_size=1,optimizer_type='adamw',
            save_every_n_steps=1,sample_every_n_steps=0,enable_bucketing=False,
            base_resolutions=[32],text_encoding_mode='pre_encoded_cache',latent_encoding_mode='onthefly_gpu')
        assert set(calls)==({'snr','energy'} if mode=='both' else {mode})
        assert any(not torch.equal(value,before[name]) for name,value in owner.transformer.named_parameters() if name in before)
        assert list(owner.output_dir.glob('*step_000001.safetensors'))
    finally:
        for handle in handles:handle.remove()
        owner.cleanup()
