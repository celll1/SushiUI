"""Anima's clean migration uses replacement geometry, never fixed 16/64/80 IO."""
import json
from types import SimpleNamespace

import pytest
import torch

from backend.tests.target_channel_io_test import make_model
from core.models.anima.clean_io_conversion import convert
from core.models.components.latent_adapter import SpatialAlignmentPair
from core.models.components.native_io_calibration import NativeImageReadout


CODECS=[(16,4,4,'shift_scale',4,False),(4,16,8,'per_channel',5,False),
        (16,64,16,'per_channel',5,True),(64,16,8,'batchnorm',4,False),
        (4,4,32,'identity',4,True),(7,3,3,'identity',4,False)]


@pytest.mark.parametrize('old,new,scale,norm,rank,gaussian',CODECS)
def test_arbitrary_codec_channels_scale_and_normalization_survive_real_reload(
        old,new,scale,norm,rank,gaussian,tmp_path):
    from safetensors.torch import save_file
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config
    from core.models.components.spatial_swap import artifact_metadata
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.components.target_channel_io import predicts_clean
    model,incoming,outgoing=make_model(old,new,gaussian)
    declaration=dict(model.vae_latent_bridge.declaration,new_scale=scale,norm=norm,ndim=rank,
                     source=f'registry:test_{new}ch_{scale}x',norm_pack=2 if norm=='batchnorm' else 1)
    pair=SpatialAlignmentPair(declaration)
    pair.initialize_from_pair(incoming,outgoing)
    if gaussian:pair.noise_prior.capture([torch.randn(1,new,16,16) for _ in range(3)])
    model.vae_latent_bridge=pair
    common={name:p for name,p in model.named_parameters() if name.startswith(('blocks.','pos_embedder.'))}
    layout=NativeImageReadout.from_alignment(declaration,patch=2,channel_order='inner')
    receipt=convert(model,torch.randn(layout.features,128)*.01)
    assert receipt['to_channels']==new and receipt['native_scale']==scale
    assert model.in_channels==model.out_channels==new
    assert model.x_embedder.proj[1].in_features==(new+1)*4
    assert model.final_layer.linear.out_features==new*4
    assert model.vae_latent_bridge.output_time.shape==(new*4,64)
    assert not hasattr(model.vae_latent_bridge,'output_noise')
    assert not hasattr(model.vae_latent_bridge,'input')
    assert all(dict(model.named_parameters())[name] is value for name,value in common.items())
    metadata=dict(artifact_metadata(model),transformer_config=json.dumps(native_config(model)))
    path=tmp_path/'native.safetensors'
    save_file({'net.'+key:value.detach().contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)
    restored=load_anima_dit(str(path),dtype=torch.float32,latent_channels=new)
    assert predicts_clean(restored)
    assert all(torch.equal(value,restored.state_dict()[name]) for name,value in model.state_dict().items())
    context=dict(prompt_embeds=torch.randn(1,3,32),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    height,width=8*scale,12*scale
    with torch.no_grad():
        actual=ops.sample_txt2img(restored,AnimaFlowMatchScheduler(),context,context,height,width,2,1.,
            torch.Generator().manual_seed(9),'cpu',torch.float32,spectrum_params={})
    assert actual.shape==layout.state_shape(height,width) and torch.isfinite(actual).all()
    restored.requires_grad_(True).train()
    clean=torch.randn_like(actual)
    prediction=restored(x=actual,timesteps=torch.tensor([0.]),context=context['prompt_embeds'],
        padding_mask=torch.zeros(1,1,8,12),return_clean_prediction=True)
    (prediction-clean).square().mean().backward()
    assert restored.final_layer.linear.weight.grad.abs().sum()>0
    assert torch.isfinite(restored.final_layer.linear.weight.grad).all()


def test_wrong_channel_fit_rejected_without_parameter_mutation():
    model,_,_=make_model(7,3)
    before=dict(model.named_parameters())
    with pytest.raises(ValueError,match='native output weights'):
        convert(model,torch.randn(64*4,128))
    assert all(dict(model.named_parameters())[name] is value for name,value in before.items())


@pytest.mark.parametrize('channels,scale,height,width',[(3,3,24,36),(16,8,128,192),(96,32,256,384)])
def test_generation_harness_reads_codec_and_rectangular_image_geometry(
        channels,scale,height,width,tmp_path,monkeypatch):
    from PIL import Image
    from backend.tests.latent_adapter_contract_test import declaration
    from examples import anima_direct_native_support as support
    from core.models.anima import anima_pipeline_ops as ops
    record=declaration(4,channels,scale)
    model=SimpleNamespace(vae_latent_bridge=SimpleNamespace(declaration=record),patch_spatial=2,model_channels=64)
    model.eval=lambda:model
    vae=SimpleNamespace(cuda=lambda:None,cpu=lambda:None)
    monkeypatch.setattr(support,'context_on_device',lambda context,dtype:context)
    monkeypatch.setattr(torch,'Generator',lambda **kwargs:SimpleNamespace(manual_seed=lambda seed:None))
    observed={}
    def sample(model,scheduler,conditional,unconditional,h,w,*args,**kwargs):
        observed.update(height=h,width=w)
        return torch.zeros(1,channels,1,h//scale,w//scale)
    monkeypatch.setattr(ops,'sample_txt2img',sample)
    monkeypatch.setattr(ops,'vae_decode_latents',lambda *a:[Image.new('RGB',(8,8))])
    result=support.generate(model,vae,[dict(label='case',height=height,width=width,seed=7,cfg=1.)],
        {'case':{},'':{}},tmp_path,'native')['case']
    assert observed==dict(height=height,width=width)
    assert result['latent_shape']==[1,channels,1,height//scale,width//scale]
    assert result['native_tokens']==height//scale//2*(width//scale//2)
