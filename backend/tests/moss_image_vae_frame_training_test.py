"""Actual Qwen codecs train single RGB/RGBA images without losing alpha."""
import json
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from core.models.common.vae_source import resolve_vae_source
from core.models.common.single_file_format import build_component_metadata
from core.training.vae.vae_dataset import load_image_tensor, VaeRawImageDataset, make_validation_batch
from core.training.vae.vae_config import VaeConfigError
from moss_image_vae_decoder_test import trainer, update
from moss_image_loader_test import saved_components


def codec(kind):
    if kind=='rgb':
        from diffusers import AutoencoderKLQwenImage
        return AutoencoderKLQwenImage(base_dim=4,z_dim=4,dim_mult=[1]*4,num_res_blocks=1,
            temperal_downsample=[False]*3,latents_mean=[0.]*4,latents_std=[1.]*4)
    if kind=='rgba':
        from core.models.ming_image_01.vendor.diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
        return AutoencoderKLQwenImage(base_dim=4,z_dim=4,dim_mult=[1]*4,num_res_blocks=1,
            temperal_downsample=[False]*3,input_channels=4,latents_mean=[0.]*4,latents_std=[1.]*4)
    from core.models.qwen_image_21.vendor.autoencoder import AutoencoderKLQwenImage21
    return AutoencoderKLQwenImage21(base_dim=4,decoder_base_dim=4,z_dim=4,dim_mult=[1]*5,num_res_blocks=1,
        temperal_downsample=[False]*4,in_channels=4,out_channels=4,latents_mean=[0.]*4,latents_std=[1.]*4,
        scale_factor_spatial=16,scale_factor_temporal=1,is_residual=False)


def artifact(tmp_path,kind,embedded):
    module=codec(kind);directory=tmp_path/'target';module.save_pretrained(directory)
    if not embedded:return directory
    parts=saved_components(tmp_path)
    resolved=resolve_vae_source('file:'+str(directory),download=False,arch='moss_image')
    metadata=build_component_metadata(vae_type='custom',vae_channels=resolved.latent_channels,vae_embedded=True,
        vae_prefix='vae.',vae_class=resolved.vae_class,vae_config=resolved.config,
        vae_scale_factor=resolved.scale_factor,vae_scale_temporal=resolved.scale_temporal,
        vae_norm=resolved.norm,vae_norm_pack=resolved.norm_pack,vae_hash=resolved.content_hash,
        vae_struct_native=False,vae_identity_native=False)
    metadata['model_type']='moss_image'
    state=dict(parts['transformer'].state_dict())
    state.update({'vae.'+key:value for key,value in module.state_dict().items()})
    source=tmp_path/'full.safetensors';save_file(state,str(source),metadata=metadata)
    return source


@pytest.mark.parametrize('kind',['rgb','rgba','qwen21'])
@pytest.mark.parametrize('embedded',[False,True])
def test_real_single_frame_codec_update_export_resume(tmp_path,kind,embedded):
    source=artifact(tmp_path,kind,embedded)
    options={} if embedded else dict(vae_source='path',vae_path=str(source))
    owner=trainer(tmp_path/'run',source,**options)
    channels=3 if kind=='rgb' else 4
    pixels=torch.rand(1,channels,64,64)*2-1
    frozen=owner._compute_frozen_fingerprint()
    before=owner.vae.decoder.conv_out.weight.detach().clone()
    assert owner._image_contract==dict(ndim=5,pixel_channels=channels,spatial_scale=16 if kind=='qwen21' else 8)
    posterior=owner._encode_pixels(pixels)
    assert posterior.mean.shape[2]==1
    assert owner._decode_pixels(posterior.mode()).shape==pixels.shape
    assert update(owner,pixels)>0
    assert not torch.equal(before,owner.vae.decoder.conv_out.weight)
    if channels==4:assert not torch.equal(before[3],owner.vae.decoder.conv_out.weight[3])
    assert owner._compute_frozen_fingerprint()==frozen
    checkpoint=owner.save_checkpoint(1)
    resumed=trainer(tmp_path/'resume',source,**options);resumed.load_checkpoint(checkpoint)
    assert update(owner,pixels)==pytest.approx(update(resumed,pixels),rel=1e-6,abs=1e-7)
    for key,value in owner.vae.state_dict().items():torch.testing.assert_close(resumed.vae.state_dict()[key],value,rtol=1e-6,atol=1e-7)
    export=owner.save_diffusers_vae(2)
    restored=trainer(tmp_path/'reload',source,vae_source='path',vae_path=str(export))
    with torch.no_grad():
        actual=restored._decode_pixels(restored._encode_pixels(pixels).mode())
        expected=owner._decode_pixels(owner._encode_pixels(pixels).mode())
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    assert json.loads((export/'sushi_vae_training.json').read_text(encoding='utf-8'))['base_vae']['image_contract']['pixel_channels']==channels
    assert not torch.cuda.is_initialized()


def test_rgba_dataset_preserves_alpha_and_rgb_default(tmp_path):
    array=np.zeros((64,64,4),dtype=np.uint8);array[:,:,:3]=[80,120,200]
    array[:,:,3]=np.arange(64,dtype=np.uint8)[None,:]*4
    path=tmp_path/'alpha.png';Image.fromarray(array,'RGBA').save(path)
    actual=load_image_tensor(str(path),64,channels=4,random_crop=False)
    expected=torch.from_numpy(array.copy()).permute(2,0,1).float()/127.5-1
    torch.testing.assert_close(actual,expected)
    items=[{'image_path':str(path)}]
    torch.testing.assert_close(VaeRawImageDataset(items,64,channels=4,random_crop=False)[0],expected)
    torch.testing.assert_close(make_validation_batch(items,64,1,channels=4)[0],expected)
    assert load_image_tensor(str(path),64).shape[0]==3
    rgb=tmp_path/'opaque.png';Image.new('RGB',(64,64)).save(rgb)
    assert torch.equal(load_image_tensor(str(rgb),64,channels=4)[3],torch.ones(64,64))


def test_rgba_alpha_has_mse_gradient_and_rgb_losses_ignore_alpha(tmp_path):
    from core.training.vae.vae_losses import VaeLossBank
    from api.param_defaults import VAE_TRAINING_DEFAULTS
    cfg=dict(VAE_TRAINING_DEFAULTS,lpips_weight=0,pattern_weight=.1,l_invented_weight=.1,l1_weight=.2)
    bank=VaeLossBank(cfg,torch.device('cpu'))
    target=torch.rand(1,4,64,64)*2-1
    recon=target.clone();recon[:,3]+=.2;recon.requires_grad_()
    loss,parts=bank(recon,target);loss.backward()
    assert recon.grad[:,3].abs().sum()>0
    assert parts['ycbcr_dc']==pytest.approx(bank._ycbcr_dc(recon[:,:3],target[:,:3]).item())
    for name in ('pattern','l_invented'):assert torch.isfinite(torch.tensor(parts[name]))
    source=artifact(tmp_path,'qwen21',False)
    with pytest.raises(VaeConfigError,match='supervise alpha'):
        trainer(tmp_path/'denied',source,vae_source='path',vae_path=str(source),mse_weight=0,l1_weight=0,ycbcr_dc_weight=1)


def test_single_frame_kl_has_independent_all_latent_element_sum():
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from core.training.vae.vae_losses import VaeLossBank
    from api.param_defaults import VAE_TRAINING_DEFAULTS
    mean=torch.randn(2,4,1,3,5,requires_grad=True);logvar=torch.zeros_like(mean)
    posterior=DiagonalGaussianDistribution(torch.cat((mean,logvar),dim=1))
    cfg=dict(VAE_TRAINING_DEFAULTS,lpips_weight=0,mse_weight=1,ycbcr_dc_weight=0,kl_weight=.1)
    bank=VaeLossBank(cfg,torch.device('cpu'),kl_enabled=True)
    pixels=torch.zeros(2,4,64,64)
    loss,parts=bank(pixels,pixels,posterior)
    expected=.5*mean.square().flatten(1).sum(1).mean()
    assert parts['kl']==pytest.approx(expected.item())
    torch.testing.assert_close(loss,expected*.1/(4*64*64))
    loss.backward();assert torch.isfinite(mean.grad).all() and mean.grad.abs().sum()>0


@pytest.mark.parametrize('kind',['rgb','rgba','qwen21'])
@pytest.mark.parametrize('scope',['all','up_blocks','mid_block','conv_out'])
def test_frame_decoder_scopes_keep_encoder_and_unselected_state(tmp_path,kind,scope):
    source=artifact(tmp_path,kind,False)
    owner=trainer(tmp_path/'run',source,vae_source='path',vae_path=str(source),decoder_blocks=scope)
    frozen=owner._compute_frozen_fingerprint()
    channels=owner._image_contract['pixel_channels']
    assert update(owner,torch.rand(1,channels,64,64)*2-1)>0
    assert owner._compute_frozen_fingerprint()==frozen
    if scope=='conv_out':assert any(name.startswith('decoder.norm_out.') for name in owner.trainable_names)


@pytest.mark.parametrize('kind',['rgb','rgba','qwen21'])
def test_single_frame_encoder_training_has_kl_and_frozen_complement(tmp_path,kind):
    source=artifact(tmp_path,kind,False)
    owner=trainer(tmp_path/'run',source,vae_source='path',vae_path=str(source),decoder_blocks='conv_out',
        train_encoder=True,acknowledge_latent_space_break=True,encoder_blocks='conv_out',kl_weight=.1)
    before=owner.vae.encoder.conv_out.weight.detach().clone()
    frozen=owner._compute_frozen_fingerprint()
    assert update(owner,torch.rand(1,owner._image_contract['pixel_channels'],64,64)*2-1)>0
    assert not torch.equal(before,owner.vae.encoder.conv_out.weight)
    assert owner._compute_frozen_fingerprint()==frozen


def test_qwen21_rgba_actual_pixel_loop_validation_and_ema(tmp_path):
    from core.training.vae.vae_config import resolve_vae_training_config
    from core.training.vae.vae_trainer import VaeTrainer
    source=artifact(tmp_path,'qwen21',False)
    items=[]
    for index in range(3):
        image=Image.new('RGBA',(72,80),(120,80,40,50+index*60))
        path=tmp_path/f'alpha{index}.png';image.save(path);items.append({'image_path':str(path)})
    cfg=resolve_vae_training_config({'vae':dict(vae_source='path',vae_path=str(source),dtype='fp32',
        resolution=64,validation_resolution=64,validation_num_images=1,validation_every=1,
        lpips_weight=0,num_workers=0,ema_enabled=True,crop_scale_policy='mixed',crop_scale_max_downscale=2),
        'train':dict(steps=2,gradient_accumulation_steps=2,optimizer='adamw',lr=.001)},base_model_path=str(source))
    owner=VaeTrainer(cfg,output_dir=str(tmp_path/'loop'),run_name='alpha')
    assert owner.train(items) is False
    assert owner.global_step==2 and owner._ema_updates==2 and owner._last_val_step==2
    assert owner.val_batch.shape==(1,4,64,64)
    assert owner.val_batch[:,3].max()<1
    assert (owner.output_dir/'alpha_vae/config.json').is_file()
    assert (owner.output_dir/'alpha_vae_noema/config.json').is_file()
    assert not torch.cuda.is_initialized()



def test_qwen21_resolution_alignment_refuses_before_updates(tmp_path):
    source=artifact(tmp_path,'qwen21',False)
    for key in ('resolution','validation_resolution'):
        with pytest.raises(VaeConfigError,match='spatial scale 16'):
            trainer(tmp_path/'run',source,vae_source='path',vae_path=str(source),**{key:72})



def test_public_moss_qwen21_vae_create_edit_and_worker_config(tmp_path,monkeypatch):
    from moss_image_vae_decoder_test import test_public_create_read_edit_and_worker_vae_config as exercise
    source=artifact(tmp_path,'qwen21',True)
    exercise(tmp_path,monkeypatch,model_path_override=source)


def test_multiple_frames_are_refused_without_silent_truncation():
    from types import SimpleNamespace
    from core.training.vae.vae_trainer import VaeTrainer
    owner=VaeTrainer.__new__(VaeTrainer);owner._image_contract={'ndim':5}
    owner.vae=SimpleNamespace(encode=lambda pixels:SimpleNamespace(latent_dist=SimpleNamespace(mean=torch.zeros(1,4,2,8,8))),
        decode=lambda latent:SimpleNamespace(sample=torch.zeros(1,4,2,64,64)))
    with pytest.raises(VaeConfigError,match='exactly one latent frame'):owner._encode_pixels(torch.zeros(1,4,64,64))
    with pytest.raises(VaeConfigError,match='exactly one image frame'):owner._decode_pixels(torch.zeros(1,4,2,8,8))



def test_moss_saved_qwen21_consumes_all_offline_reconstruction_losses(tmp_path):
    source=artifact(tmp_path,'qwen21',True)
    owner=trainer(tmp_path/'run',source,mse_weight=.5,l1_weight=.2,ycbcr_dc_weight=.1,
        pattern_weight=.15,pattern_size=3,l_invented_weight=.1)
    pixels=torch.zeros(1,4,128,128);pixels[:,3]=-.5
    before=owner.vae.decoder.conv_out.weight.detach().clone()
    loss,parts=owner._train_micro_step(pixels,1)
    expected=sum(parts[key]*weight for key,weight in dict(mse=.5,l1=.2,ycbcr_dc=.1,pattern=.15,l_invented=.1).items())
    assert loss==pytest.approx(expected,rel=1e-6)
    assert parts['pattern']>0 and parts['l_invented']>0
    owner.optimizer.step()
    assert not torch.equal(before[3],owner.vae.decoder.conv_out.weight[3])
    assert torch.isfinite(owner.vae.decoder.conv_out.weight).all()



def test_explicit_unknown_video_codec_refuses_before_optimizer():
    from types import SimpleNamespace
    from core.training.vae.image_contract import module_contract
    class Video(torch.nn.Module):
        def __init__(self):
            super().__init__();self.encoder=torch.nn.Conv3d(3,4,3)
            self.config=SimpleNamespace(in_channels=3,out_channels=3)
    with pytest.raises(ValueError,match='not arbitrary video codecs'):module_contract(Video())
