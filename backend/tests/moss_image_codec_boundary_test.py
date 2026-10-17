"""MOSS codec boundaries: native state geometry, affine flow and real normalized VAEs."""
from copy import deepcopy
import pytest
import torch
from torch.nn import functional as F
from diffusers import AutoencoderKL
from core.models.components.latent_adapter import SpatialAlignmentPair,PairedSpatialCalibration,NormalizedImageVAE,backbone_width
from core.models.components.grid_transport import align_declaration
from core.models.components.vae_registry import _pack_2x2,_unpack_2x2
from core.models.moss_image.model import MOSSImageTransformer,MOSSImageScheduler
from core.models.moss_image.conditioning import encode_images,decode_latents,pack_latents,unpack_latents
from core.models.moss_image.vae_alignment import latent_geometry,input_boundary,codec_contract
from moss_image_native_test import CONFIG
from moss_image_generation_backend_test import manager


def declaration(scale,old=4,new=2):
    return align_declaration(dict(version=1,method='paired_spatial',token_policy='target_native',
        source='registry:test',old_channels=old,new_channels=new,old_scale=8,new_scale=scale,
        input_channels=3,ndim=4,norm='shift_scale',norm_pack=1),{},source_patch=2,target_patch=2)


def equipped(scale=16,*,old=4,new=2,text_dim=16):
    d=declaration(scale,old,new)
    with torch.device('cpu'):
        pair=SpatialAlignmentPair(d)
        fit=PairedSpatialCalibration(pair,ridge=.01)
        for _ in range(3):fit.add(torch.randn(2,old,8,12),torch.randn(2,new,8,12))
        fit.finish();assert pair.ready
    config=dict(CONFIG,num_layers=4,latent_channels=4*backbone_width(d),text_dim=text_dim)
    model=MOSSImageTransformer(**config).to(torch.get_default_device())
    model.add_module('vae_latent_bridge',pair.to(torch.get_default_device()))
    from core.rewiring.spec import build_spec
    from core.models.moss_image.residual_unet import native_config,restore_topology
    spec=build_spec('moss_image',[dict(name='main',block_count=4)],[],native_config(model),parent_grid=d['hidden_grid'])
    restore_topology(model,spec)
    return model


def codec(scale=2,channels=2):
    stages=scale.bit_length()
    inner=AutoencoderKL(in_channels=3,out_channels=3,latent_channels=channels,
        block_out_channels=(8,)*stages,down_block_types=('DownEncoderBlock2D',)*stages,
        up_block_types=('UpDecoderBlock2D',)*stages,norm_num_groups=4,layers_per_block=1,
        scaling_factor=1.7,shift_factor=.23).eval()
    return NormalizedImageVAE(inner,declaration(scale,new=channels))


@pytest.mark.parametrize('scale',[2,8,16])
def test_real_normalized_codec_is_not_normalized_twice(scale):
    vae=codec(scale)
    pixels=torch.randn(1,3,32,64)
    expected=vae.encode(pixels).latent_dist.mode()
    actual=encode_images(vae,pixels,sample=False)
    assert torch.equal(actual,_pack_2x2(expected))
    assert torch.equal(unpack_latents(actual,vae),expected)
    assert torch.equal(decode_latents(vae,actual),vae.decode(expected,return_dict=False)[0])
    assert decode_latents(vae,actual).shape==pixels.shape


@pytest.mark.parametrize('scale',[2,8,16])
def test_aligned_flow_matches_independent_affine_boundary_and_backpropagates(scale):
    torch.manual_seed(41)
    model=equipped(scale).train();pair=model.vae_latent_bridge
    from core.models.moss_image.residual_unet import restore_topology,native_config
    native=MOSSImageTransformer(**native_config(model)).to(torch.get_default_device()).train()
    restore_topology(native,model._residual_unet_spec)
    native.load_state_dict({key:value for key,value in model.state_dict().items() if not key.startswith('vae_latent_bridge.')})
    channels,stride=latent_geometry(model)
    assert channels==8 and stride==2*scale
    raw=torch.randn(2,2,64//scale,96//scale)
    times=torch.tensor([200.,800.]);sigma=(times/1000)[:,None,None,None]
    text=torch.randn(2,5,16);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]])
    incoming=F.conv2d(raw,pair.input.projection.weight,padding=1)+(1-sigma)*pair.input.projection.bias[None,:,None,None]
    velocity=native(_pack_2x2(incoming),times,text,mask).sample
    expected=_pack_2x2(F.conv2d(_unpack_2x2(velocity),pair.output.projection.weight,padding=1)-pair.output.projection.bias[None,:,None,None])
    actual=model(_pack_2x2(raw),times,text,mask).sample
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    assert actual.shape==(2,8,64//stride,96//stride)
    actual.square().mean().backward()
    assert pair.input.projection.weight.grad.abs().sum()>0 and pair.output.projection.weight.grad.abs().sum()>0
    assert any(value.grad is not None and value.grad.abs().sum()>0 for value in model.layers[0].parameters())


@pytest.mark.parametrize('scale',[2,16])
def test_native_codec_runtime_cfg_edit_and_control_use_external_grid(scale):
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.control import MossImageControl
    torch.manual_seed(42)
    model=equipped(scale).eval();channels,stride=latent_geometry(model)
    text=torch.randn(1,5,16);mask=torch.ones(1,5,dtype=torch.bool)
    options=dict(negative=text*.5,negative_mask=mask,height=64,width=96,steps=2,cfg=3.,
        uncond_skip_layers=(1,),slg_layers=(0,),slg_scale=.1,slg_start=0,slg_stop=1,cancel_check=lambda:None)
    def run(**extra):
        return sample_latents(model,MOSSImageScheduler(),text,mask,
            generator=torch.Generator().manual_seed(11),**dict(options,**extra))
    result=run();assert result.shape==(1,channels,64//stride,96//stride) and torch.isfinite(result).all()
    source=torch.randn_like(result)
    assert torch.equal(run(source=source,strength=.5,mask=torch.zeros_like(source[:,:1])),source)
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=model._residual_unet_spec,codec_geometry=codec_contract(model))
    image=torch.rand(1,3,64,96)
    assert torch.equal(run(control=control,control_images=image,control_strength=0.),result)
    for layer in control.blocks:torch.nn.init.normal_(layer.up.weight,std=.1)
    assert not torch.equal(run(control=control,control_images=image),result)


def test_uncalibrated_and_malformed_external_states_are_refused():
    model=equipped()
    pair=model.vae_latent_bridge
    pair.input._ready=False
    with pytest.raises(ValueError,match='not calibrated'):model(torch.randn(1,8,2,3),400.,torch.randn(1,3,16))
    pair.input._ready=True
    for time in (float('nan'),-1.,1001.):
        with pytest.raises(ValueError,match='timestep'):input_boundary(model,torch.randn(1,8,2,3),time)
    with pytest.raises(ValueError,match='native packed'):input_boundary(model,torch.randn(1,16,2,3),400.)


@pytest.mark.parametrize('scale',[2,16])
def test_production_generation_with_equipped_codec(manager,scale):
    from PIL import Image
    from moss_image_generation_backend_test import params
    components=manager.moss_image_components
    components.update(transformer=equipped(scale,text_dim=256).eval(),vae=codec(scale))
    manager._install_moss_image(components,model_id='codec-probe',source_type='test',source='synthetic-calibrated')
    values=params(width=96,height=64,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(values)
    assert images[0].size==(96,64)
    assert manager.current_model_info['latent_pixel_stride']==2*scale
    source=Image.new('RGB',(96,64),(30,80,160))
    edit={**values,'denoising_strength':.5}
    images,_,_=manager.generate_img2img(edit,source)
    assert images[0].size==source.size
    mask=Image.new('L',(96,64),0)
    for x in range(48,96):
        for y in range(64):mask.putpixel((x,y),255)
    images,_,_=manager.generate_inpaint({**edit,'mask_blur':0},source,mask)
    assert images[0].getpixel((10,10))==source.getpixel((10,10))


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_estimated_noise_boundary_accepts_native_fp32_sampler_state(dtype):
    from core.models.components.gaussian_alignment import POLICY
    from core.models.moss_image.residual_unet import restore_topology,native_config
    from core.rewiring.spec import build_spec
    d=declaration(16,old=2,new=3)
    d=align_declaration(dict(d,noise_policy=POLICY),{},source_patch=2,target_patch=2)
    with torch.device('cpu'):
        pair=SpatialAlignmentPair(d)
        fit=PairedSpatialCalibration(pair,ridge=.01)
        targets=[]
        for _ in range(3):
            target=torch.randn(2,3,4,6);targets.append(target)
            fit.add(torch.randn(2,2,4,6),target)
        fit.finish();pair.noise_prior.capture(targets)
    assert pair.ready and d['version']==2
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4,latent_channels=4*backbone_width(d)))
    model.add_module('vae_latent_bridge',pair)
    restore_topology(model,build_spec('moss_image',[dict(name='main',block_count=4)],[],native_config(model),parent_grid=d['hidden_grid']))
    model.to(device=torch.get_default_device(),dtype=dtype).train()
    states=torch.randn(2,12,2,3,dtype=torch.float32)
    actual=model(states,torch.tensor([200.,800.]),torch.randn(2,5,16,dtype=dtype)).sample
    assert actual.shape==states.shape and torch.isfinite(actual).all()
    actual.float().square().mean().backward()
    assert torch.isfinite(model.vae_latent_bridge.input.projection.weight.grad).all()
    assert model.vae_latent_bridge.input.projection.weight.grad.abs().sum()>0


def test_shared_flow_loss_accepts_external_channels_and_trains_bridges():
    from types import SimpleNamespace
    from core.training.arch.base_arch import TrainStepContext
    from core.training.ops.moss_image_ops import train_step
    model=equipped().train()
    clean=torch.randn(2,8,2,3);noise=torch.randn_like(clean)
    trainer=SimpleNamespace(transformer=model,device=clean.device,training_dtype=torch.float32,
        mixed_precision=False,reconstruction_loss_weight=.3,_active_mnt_noise=noise,
        _collect_concept_sample_loss=False,config={})
    ctx=TrainStepContext(latents=clean,text_embeddings=torch.randn(2,5,16),timesteps=torch.tensor([.2,.8]))
    loss,prediction,reconstruction=train_step(trainer,ctx)
    assert torch.isfinite(loss) and torch.isfinite(prediction) and torch.isfinite(reconstruction)
    loss.backward()
    assert model.vae_latent_bridge.input.projection.weight.grad.abs().sum()>0
    assert model.vae_latent_bridge.output.projection.weight.grad.abs().sum()>0
