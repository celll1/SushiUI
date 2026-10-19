"""MOSS clean-head math, direct x0 training and offline CPU calibration."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from torch.nn import functional as F
from core.models.components.target_channel_io import velocity_from_clean,predicts_clean
from core.models.moss_image.clean_io_conversion import convert,calibrate
from core.models.moss_image.target_channel_io import fuse,MossTargetChannelIO
from core.training.arch.base_arch import TrainStepContext
from core.training.ops.moss_image_ops import train_step
from moss_image_native_io_test import source
from moss_image_native_io_calibration_test import cases


def clean_model(gaussian=False):
    torch.manual_seed(47);model=source(3,5,gaussian);fuse(model,model.vae_latent_bridge)
    coefficient=torch.randn(20,model.config.dim*2)*.03
    convert(model,coefficient)
    return model,coefficient


@pytest.mark.parametrize('gaussian',[False,True])
def test_native_clean_head_matches_independent_phase_projection_and_velocity(gaussian):
    model,coefficient=clean_model(gaussian)
    assert predicts_clean(model) and not hasattr(model.vae_latent_bridge,'output_noise')
    item=cases(model,62,1)[0];features=[]
    hook=model.final_linear_video.register_forward_pre_hook(lambda layer,args:features.append(args[0].detach()))
    try:actual=model(item['state'],item['timestep'],item['text'],item['mask'],return_clean_prediction=True).sample
    finally:hook.remove()
    sigma=item['timestep']/1000
    manual=torch.cat([F.linear(feature,coefficient[:,:model.config.dim])+level*F.linear(feature,coefficient[:,model.config.dim:]) for feature,level in zip(features,sigma)])
    expected=manual.transpose(1,2).reshape_as(actual)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
    physical=model(item['state'],item['timestep'],item['text'],item['mask']).sample
    torch.testing.assert_close(physical,(item['state']-actual)/sigma[:,None,None,None],rtol=1e-6,atol=1e-6)
    assert not any(name.startswith('layers.') and parameter.grad is not None for name,parameter in model.named_parameters())


@pytest.mark.parametrize('weight',[0.,.3,1.])
@pytest.mark.parametrize('gaussian',[False,True])
def test_direct_clean_training_and_gradients_match_manual_including_sigma_zero(weight,gaussian):
    model,_=clean_model(gaussian);reference=deepcopy(model)
    generator=torch.Generator().manual_seed(72)
    clean=torch.randn(3,20,4,6,generator=generator);noise=torch.randn(clean.shape,generator=generator)
    text=torch.randn(3,5,16,generator=generator);mask=torch.ones(3,5,dtype=torch.bool);mask[1,3:]=False
    sigma=torch.tensor([0.,1e-7,1.]);noisy=(1-sigma[:,None,None,None])*clean+sigma[:,None,None,None]*noise
    owner=SimpleNamespace(transformer=model,device='cpu',training_dtype=torch.float32,mixed_precision=False,
        reconstruction_loss_weight=weight,_active_mnt_noise=noise,_collect_concept_sample_loss=True,config={})
    loss,pred,recon=train_step(owner,TrainStepContext(latents=clean,text_embeddings=text,attention_mask=mask,timesteps=sigma))
    expected=(reference(noisy,sigma*1000,text,mask,return_clean_prediction=True).sample-clean).square().mean()
    torch.testing.assert_close(loss,expected,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(pred,expected.detach(),rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(recon,expected.detach(),rtol=1e-6,atol=1e-6)
    loss.backward();expected.backward()
    for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a.grad,b.grad,rtol=1e-6,atol=1e-6)
    assert torch.isfinite(model.final_linear_video.weight.grad).all()
    assert model.final_linear_video.weight.grad.abs().sum()>0
    torch.testing.assert_close(owner._pending_concept_sample_loss.mean(),loss.detach())


@pytest.mark.parametrize('sigma',[0.,-1.,float('nan'),float('inf'),torch.ones(3)])
def test_invalid_inference_sigma_is_refused(sigma):
    with pytest.raises(ValueError,match='positive'):velocity_from_clean(torch.zeros(2,3),torch.ones(2,3),sigma)


def test_sigma_zero_has_direct_clean_output_but_no_physical_velocity():
    model,_=clean_model(True);item=cases(model,63,1)[0];item['timestep'].zero_()
    assert torch.isfinite(model(item['state'],item['timestep'],item['text'],item['mask'],return_clean_prediction=True).sample).all()
    with pytest.raises(ValueError,match='positive'):model(item['state'],item['timestep'],item['text'],item['mask'])
    diagnostic=velocity_from_clean(torch.zeros(2,3),torch.ones(2,3),torch.tensor([0.,.5]),diagnostic=True)
    torch.testing.assert_close(diagnostic,torch.tensor([[0.,0.,0.],[2.,2.,2.]]))


@pytest.mark.parametrize('gaussian',[False,True])
@pytest.mark.parametrize('disk',[False,True])
def test_source_clean_calibration_matches_independent_ridge(tmp_path,gaussian,disk):
    from core.models.moss_image.native_io_calibration import RidgeProjection,capture,prediction,rows
    from core.models.moss_image.native_io_storage import NativeIOStorage
    model=source(3,5,gaussian);fuse(model,model.vae_latent_bridge)
    training=cases(model,64);validation=cases(model,65,1);ridge=.01;oracle=RidgeProjection()
    with torch.no_grad(),capture(model) as tapped:
        for item in training:
            tapped['case']=item;tapped['readout'].clear()
            velocity=prediction(model,item);sigma=item['timestep']/1000
            clean=item['state']-sigma[:,None,None,None]*velocity
            for index,feature in enumerate(tapped['readout']):oracle.add(torch.cat((feature,sigma[index]*feature),-1),rows(clean[index:index+1]))
        expected=oracle.finish(ridge)
        teacher=prediction(model,validation[0]);held_clean=validation[0]['state']-validation[0]['timestep'][:,None,None,None]/1000*teacher
    rng=torch.get_rng_state().clone()
    with NativeIOStorage(tmp_path) as storage:
        result=calibrate(model,training,validation,ridge=ridge,_storage=storage if disk else None)
    torch.testing.assert_close(model.final_linear_video.weight,expected[:,:model.config.dim].float(),rtol=0,atol=0)
    torch.testing.assert_close(model.vae_latent_bridge.output_time,expected[:,model.config.dim:].float(),rtol=0,atol=0)
    item=validation[0];actual=model(item['state'],item['timestep'],item['text'],item['mask'],return_clean_prediction=True).sample
    assert result['calibration']['clean_mse']==pytest.approx(float((actual.detach().double()-held_clean.double()).square().mean()))
    assert result['quality_acceptance']=='not-established' and torch.equal(torch.get_rng_state(),rng)


def test_cancelled_clean_validation_restores_source_parameters():
    model=source(3,5,True);fuse(model,model.vae_latent_bridge)
    pair=model.vae_latent_bridge;parameters=dict(model.named_parameters());state={k:v.clone() for k,v in model.state_dict().items()}
    def progress(event):
        if event['phase']=='validation_fitted':raise RuntimeError('cancel-clean')
    with pytest.raises(RuntimeError,match='cancel-clean'):calibrate(model,cases(model,66),cases(model,67,1),ridge=.01,progress=progress)
    assert model.vae_latent_bridge is pair and all(dict(model.named_parameters())[k] is v for k,v in parameters.items())
    assert all(torch.equal(model.state_dict()[k],v) for k,v in state.items())
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in model.modules())


def test_plain_velocity_conversion_cannot_drop_clean_time_projection():
    from core.models.moss_image.native_io_conversion import convert as plain
    model,_=clean_model();state={k:v.clone() for k,v in model.state_dict().items()}
    with pytest.raises(ValueError,match='discard a clean'):plain(model)
    assert all(torch.equal(model.state_dict()[k],v) for k,v in state.items())
