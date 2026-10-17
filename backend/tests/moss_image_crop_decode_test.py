"""Independent decoded-loss/gradient oracles for native packed MOSS flow latents."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from torch.nn import functional as F
from core.training.arch.base_arch import TrainStepContext
from core.training.ops.moss_image_ops import train_step
from core.models.moss_image.conditioning import decode_latents
from core.models.components.wiring import MOSS_IMAGE_WIRING


def fixture(tmp_path,device='cpu'):
    from moss_image_loader_test import saved_components
    parts=saved_components(tmp_path)
    model=parts['transformer'].to(device).train();vae=parts['vae'].to(device).eval()
    with torch.no_grad():
        vae.bn.running_mean.copy_(torch.linspace(-.3,.4,8,device=device))
        vae.bn.running_var.copy_(torch.linspace(.5,1.5,8,device=device))
    clean=torch.randn(3,8,2,2,device=device);noise=torch.randn_like(clean)
    text=torch.randn(3,5,256,device=device);sigma=torch.tensor([0.,.4,1.],device=device)
    owner=SimpleNamespace(**{**parts,'transformer':model,'vae':vae},device=torch.device(device),training_dtype=torch.float32,
        vae_dtype=torch.float32,mixed_precision=False,reconstruction_loss_weight=0.,_active_mnt_noise=noise,
        config={},wiring=MOSS_IMAGE_WIRING.replace(latent_channels=2,te_out_dim=256),noise_scheduler=parts['scheduler'],
        crop_decode_loss_enable=True,crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',
        crop_decode_loss_margin_cells=0,crop_decode_loss_out_cells=4,crop_decode_loss_snr_range='',log_prefix='[test]')
    # Components expose scheduler; native training's alias is explicit above.
    owner.metrics={};owner.log_extra_metric=lambda key,value:owner.metrics.__setitem__(key,value)
    ctx=TrainStepContext(latents=clean,text_embeddings=text,timesteps=sigma)
    return owner,ctx,noise


@pytest.mark.parametrize('metric',['mse','l1'])
@pytest.mark.parametrize('weight',[0.,.3])
@pytest.mark.parametrize('band',['',',4','1,4'])
def test_full_crop_loss_and_gradients_match_independent_decoder(tmp_path,metric,weight,band,device='cpu'):
    owner,ctx,noise=fixture(tmp_path,device);owner.reconstruction_loss_weight=weight
    owner.crop_decode_loss_metric=metric;owner.crop_decode_loss_snr_range=band
    reference=getattr(owner,'reference_transformer',None)
    if reference is None:reference=deepcopy(owner.transformer)
    vae_before={key:value.clone() for key,value in owner.vae.state_dict().items()}
    actual,pred,recon=train_step(owner,ctx)
    sigma=ctx.timesteps[:,None,None,None];noisy=(1-sigma)*ctx.latents+sigma*noise
    estimate=reference(noisy,ctx.timesteps*1000,ctx.text_embeddings).sample.float()
    recovered=noisy-sigma*estimate
    primary=(estimate-(noise-ctx.latents)).square().flatten(1).mean(1).mean()
    reconstruction=(recovered-ctx.latents).square().flatten(1).mean(1).mean()
    selected=torch.ones(3,device=device,dtype=torch.bool) if not band else torch.tensor([False,True,True] if band==',4' else [False,True,False],device=device)
    rgb=decode_latents(owner.vae,recovered[selected])
    with torch.no_grad():target=decode_latents(owner.vae,ctx.latents[selected])
    auxiliary=F.mse_loss(rgb,target) if metric=='mse' else F.l1_loss(rgb,target)
    expected=(1-weight)*primary+weight*reconstruction+.2*auxiliary
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(pred,primary.detach());torch.testing.assert_close(recon,reconstruction.detach())
    assert 'crop_decode_grad_norm_ratio' in owner.metrics
    actual.backward();expected.backward()
    for left,right in zip(owner.transformer.parameters(),reference.parameters()):
        if right.grad is None:assert left.grad is None
        else:torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=3e-5)
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in owner.vae.parameters())
    assert all(torch.equal(value,owner.vae.state_dict()[key]) for key,value in vae_before.items())


@pytest.mark.parametrize('change',[dict(crop_decode_loss_enable=False),dict(crop_decode_loss_weight=0.),dict(crop_decode_loss_snr_range='100,200')])
def test_inactive_or_empty_band_preserves_native_loss_without_decoder(tmp_path,monkeypatch,change):
    owner,ctx,noise=fixture(tmp_path)
    plain=deepcopy(owner.transformer)
    owner.__dict__.update(change)
    def forbidden(*a,**k):raise AssertionError('Inactive crop decoded')
    monkeypatch.setattr(owner.vae,'decode',forbidden)
    actual,_,_=train_step(owner,ctx)
    sigma=ctx.timesteps[:,None,None,None];noisy=(1-sigma)*ctx.latents+sigma*noise
    expected=(plain(noisy,ctx.timesteps*1000,ctx.text_embeddings).sample-(noise-ctx.latents)).square().mean()
    torch.testing.assert_close(actual,expected)
    assert not hasattr(owner,'_crop_decode_loss_module')


@pytest.mark.parametrize('text,expected',[('',(None,None)),('none',(None,None)),(',4',(None,4.)),('1,',(1.,None)),('none,4',(None,4.)),('1,none',(1.,None)),('0,4',(0.,4.))])
def test_open_snr_bounds(text,expected):
    from core.training.ops.crop_decode_loss import parse_snr_range
    assert parse_snr_range(text)==expected


@pytest.mark.parametrize('change',[dict(crop_decode_loss_weight=-1.),dict(crop_decode_loss_weight=float('nan')),
    dict(crop_decode_loss_margin_cells=-1),dict(crop_decode_loss_out_cells=3),dict(crop_decode_loss_metric='unknown'),
    dict(crop_decode_loss_snr_range='4,1'),dict(crop_decode_loss_snr_range='nan,4'),dict(crop_decode_loss_snr_range='1,2,3')])
def test_crop_contract_refuses_invalid_options(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(crop_decode_loss_enable=True,**change),method='lora')


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_crop_public_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=dict(
        crop_decode_loss_enable=True,crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',
        crop_decode_loss_margin_cells=3,crop_decode_loss_out_cells=4,crop_decode_loss_snr_range=',4'))


@pytest.mark.parametrize('margin',[0,2])
def test_random_unpacked_crop_and_context_halo_match_native_decode(tmp_path,margin,device='cpu'):
    from core.models.moss_image.conditioning import unpack_latents
    owner,ctx,_=fixture(tmp_path,device);owner.crop_decode_loss_margin_cells=margin
    clean=torch.randn(1,8,5,6,device=device);noise=torch.randn_like(clean)
    ctx=TrainStepContext(latents=clean,text_embeddings=ctx.text_embeddings[:1],timesteps=torch.tensor([.4],device=device))
    owner._active_mnt_noise=noise;reference=deepcopy(owner.transformer)
    torch.manual_seed(97);actual,_,_=train_step(owner,ctx)
    torch.manual_seed(97);y=int(torch.randint(0,7,(1,)));x=int(torch.randint(0,9,(1,)))
    noisy=.6*clean+.4*noise;prediction=reference(noisy,ctx.timesteps*1000,ctx.text_embeddings).sample.float()
    recovered=noisy-.4*prediction
    py,px=max(0,y-margin),max(0,x-margin)
    ey,ex=min(10,y+4+margin),min(12,x+4+margin)
    def patch(value):
        raw=unpack_latents(value,owner.vae)
        rgb=owner.vae.decode(raw[...,py:ey,px:ex],return_dict=False)[0]
        return rgb[...,(y-py)*8:(y-py+4)*8,(x-px)*8:(x-px+4)*8]
    rgb=patch(recovered)
    with torch.no_grad():target=patch(clean)
    expected=(prediction-(noise-clean)).square().mean()+.2*F.mse_loss(rgb,target)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
    actual.backward();expected.backward()
    for left,right in zip(owner.transformer.parameters(),reference.parameters()):
        if right.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=3e-6,rtol=3e-5)


@pytest.mark.parametrize('metric',['lpips','ycbcr_dc'])
def test_real_perceptual_and_color_metrics_have_finite_model_gradients(tmp_path,metric,device='cpu'):
    owner,ctx,_=fixture(tmp_path,device);owner.crop_decode_loss_metric=metric
    loss,_,_=train_step(owner,ctx)
    assert torch.isfinite(loss) and owner.metrics['crop_decode_loss']>0
    loss.backward()
    assert any(value.grad is not None and torch.isfinite(value.grad).all() and value.grad.abs().max()>0 for value in owner.transformer.parameters())
    assert all(value.grad is None and not value.requires_grad for value in owner._crop_decode_loss_module.loss_bank.parameters())


CROP=dict(crop_decode_loss_enable=True,crop_decode_loss_weight=.2,crop_decode_loss_metric='mse',
    crop_decode_loss_margin_cells=2,crop_decode_loss_out_cells=4,crop_decode_loss_snr_range='')


@pytest.mark.parametrize('method,profile',[('lora','native'),('full','native'),('lora','parent'),('full','parent'),('full','swap')])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_crop_shared_resume_and_accumulation(tmp_path,monkeypatch,method,profile,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,
        parent=profile=='parent',swap=profile=='swap',crop_options=CROP,resolution=64)


@pytest.mark.parametrize('parent',[False,True])
def test_crop_control_shared_resume(tmp_path,monkeypatch,parent):
    from moss_image_control_training_test import test_control_shared_dataset_and_continuation
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,1,1,3,1,unet=parent,parent=parent,crop_options=CROP)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA mutable training')
@pytest.mark.parametrize('method,profile',[('full','native'),('lora','packed'),('controlnet','native'),
    ('relora','parent'),('full','parent_hybrid'),('lora','parent_hybrid'),('controlnet','parent_hybrid'),('full','swap')])
def test_cuda_crop_mutable_training_resume(tmp_path,method,profile):
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,method,profile,crop_options=CROP)


from moss_image_vae_swap_test import trained_swap

@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_crop_inherited_swapped_codec_train_and_generate(trained_swap,tmp_path,method):
    from moss_image_vae_swap_test import test_inherited_codec_adapter_training_and_generation
    test_inherited_codec_adapter_training_and_generation(trained_swap,tmp_path,method,crop_options=CROP)



def test_direct_train_crop_override_is_validated(tmp_path):
    from core.training.lora_trainer import LoRATrainer
    from moss_image_loader_test import saved_components
    saved_components(tmp_path)
    owner=LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,lora_rank=2,lora_alpha=2)
    with pytest.raises(ValueError,match='crop decode metric'):
        owner.train([],num_epochs=1,total_steps=1,crop_decode_loss_enable=True,crop_decode_loss_weight=.1,
            crop_decode_loss_metric='unknown')


def test_swapped_codec_decoded_objective_matches_native_boundary(trained_swap,tmp_path,monkeypatch):
    import sys
    from core.models.moss_image.loader import load_components
    from core.training.arch.moss_image import MossImageArchHandler
    owner,ctx,_=fixture(tmp_path/'oracle_native')
    parts=load_components(trained_swap,torch_dtype=torch.float32)
    owner.transformer=parts['transformer'].train();owner.vae=parts['vae'].eval();owner.noise_scheduler=parts['scheduler']
    owner.reference_transformer=load_components(trained_swap,torch_dtype=torch.float32)['transformer'].train()
    owner.wiring=MossImageArchHandler(None).resolve_wiring(owner)
    ctx.latents=torch.randn(3,12,2,2);noise=torch.randn_like(ctx.latents);owner._active_mnt_noise=noise
    monkeypatch.setattr(sys.modules[__name__],'fixture',lambda *a,**k:(owner,ctx,noise))
    test_full_crop_loss_and_gradients_match_independent_decoder(tmp_path,'mse',0.,'')



def test_fp32_codec_cpu_alignment_and_explicit_assign_storage(tmp_path):
    from dataclasses import replace
    from moss_image_vae_swap_test import target_codec
    from core.models.common.vae_source import resolve_vae_source
    source=resolve_vae_source('file:'+str(target_codec(tmp_path,16,3)))
    loaded=source.load_module(torch_dtype=torch.float32)
    assert all(value.data_ptr()%64==0 for value in loaded.state_dict().values() if value.dtype==torch.float32)
    state={}
    for key,value in loaded.state_dict().items():
        if value.dtype==torch.float32:
            backing=torch.empty(value.numel()+1,dtype=value.dtype)
            shifted=backing[1:].view(value.shape);shifted.copy_(value);state[key]=shifted
        else:state[key]=value.clone()
    memory=replace(source,path=None,state_dict=state)
    assigned=memory.load_module(torch_dtype=torch.float32,assign=True)
    assert all(assigned.state_dict()[key].data_ptr()==value.data_ptr() for key,value in state.items())
    copied=memory.load_module(torch_dtype=torch.float32)
    for key,value in copied.state_dict().items():
        assert torch.equal(value,state[key])
        if value.dtype==torch.float32:assert value.data_ptr()%64==0
