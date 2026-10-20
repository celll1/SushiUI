"""Physical codec oracles and public transports for MOSS edit resampling."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from api.error_handlers import ValidationError
from api.param_defaults import IMG2IMG_DEFAULTS, INPAINT_DEFAULTS
from core.models.moss_image.edit_input import FILTERS,latent_resize,resize_raw
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def pattern(size=(63,47)):
    y,x=np.indices((size[1],size[0]));return Image.fromarray(np.stack(((x*41+y*23)%256,(x*7+y*59)%256,(x*83+y*3)%256),axis=-1).astype('uint8'))


@pytest.mark.parametrize('method',list(FILTERS))
@pytest.mark.parametrize('mode',['img2img','inpaint'])
def test_image_filter_and_mask_match_pillow_with_zero_work(manager,monkeypatch,mode,method):
    vae=manager.moss_image_components['vae']
    monkeypatch.setattr(vae,'encode',lambda *a,**k:pytest.fail('pixel passthrough encoded'))
    source=pattern();before=source.tobytes()
    values=params(INPAINT_DEFAULTS if mode=='inpaint' else IMG2IMG_DEFAULTS,
        resize_mode='image',resampling_method=method,denoising_strength=0.,mask_blur=0)
    if mode=='img2img':images,_,_=manager.generate_img2img(values,source)
    else:images,_,_=manager.generate_inpaint(values,source,Image.new('L',source.size,0))
    assert images[0].tobytes()==source.resize((48,32),FILTERS[method]).tobytes()
    assert source.tobytes()==before
    assert values['moss_image_actual']['input_preparation']==dict(resize_mode='image',resampling_method=method,
        source_size=[63,47],target_size=[48,32],encoder_size=None,vae_roundtrip=False)


@pytest.mark.parametrize('key,value',[('resize_mode','bad'),('resampling_method','bad'),('resize_mode',None),('resampling_method',[])])
def test_invalid_resize_fails_before_codec(manager,monkeypatch,key,value):
    monkeypatch.setattr(manager.moss_image_components['vae'],'encode',lambda *a,**k:pytest.fail('invalid request encoded'))
    with pytest.raises(ValidationError,match=key):manager.generate_img2img(params(IMG2IMG_DEFAULTS,**{key:value}),pattern())


@pytest.mark.parametrize('method',['nearest','bilinear','bicubic','lanczos'])
def test_native_latent_resize_matches_raw_codec_and_keeps_rng(manager,method):
    vae=manager.moss_image_components['vae'];vae.eval();source=pattern((95,63))
    vae.bn.running_mean.copy_(torch.linspace(-3.,4.,vae.bn.running_mean.numel()))
    vae.bn.running_var.copy_(torch.linspace(.2,2.,vae.bn.running_var.numel()))
    rng=torch.get_rng_state().clone()
    pixels=torch.from_numpy(np.asarray(source.resize((80,48),FILTERS[method])).copy()).float().permute(2,0,1)[None]/127.5-1
    with torch.no_grad():
        raw=vae.encode(pixels).latent_dist.mode()
        if method=='lanczos':resized=resize_raw(raw,(4,6),method)
        else:resized=F.interpolate(raw,size=(4,6),mode=method,**({} if method=='nearest' else {'align_corners':False}))
        expected=vae.decode(resized,return_dict=False)[0].float().clamp(-1,1)
    expected=((expected+1)*127.5).round().byte().permute(0,2,3,1)[0].numpy()
    values=params(IMG2IMG_DEFAULTS,resize_mode='latent',resampling_method=method,denoising_strength=0.)
    result,_,_=manager.generate_img2img(values,source)
    assert np.array_equal(np.asarray(result[0]),expected)
    receipt=values['moss_image_actual']['input_preparation']
    assert receipt['vae_roundtrip'] and receipt['encoder_size']==[80,48] and receipt['interpolation_domain']=='raw_codec'
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('size',[(2,3),(9,2),(2,12)])
def test_lanczos_matches_independent_scalar_kernel(size):
    import math
    raw=torch.arange(20,dtype=torch.float32).reshape(1,1,4,5)
    def weights(src,dst):
        result=np.zeros((dst,src))
        sinc=lambda x:1. if x==0 else math.sin(math.pi*x)/(math.pi*x)
        for j in range(dst):
            center=(j+.5)*src/dst-.5;scale=max(1.,src/dst)
            for i in range(math.floor(center-3*scale),math.ceil(center+3*scale)+1):
                d=(center-i)/scale
                if abs(d)<3:result[j,min(src-1,max(0,i))]+=sinc(d)*sinc(d/3)
            result[j]/=result[j].sum()
        return result
    expected=weights(4,size[0])@raw.numpy()[0,0]@weights(5,size[1]).T
    np.testing.assert_allclose(resize_raw(raw,size,'lanczos').numpy()[0,0],expected,rtol=2e-6,atol=3e-6)


@pytest.mark.parametrize('mode',['img2img','inpaint'])
@pytest.mark.parametrize('resize',['image','latent'])
def test_http_routes_retain_resize_and_saved_receipts(manager,store,monkeypatch,mode,resize):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,
        guidance_override={'resize_mode':resize,'resampling_method':'nearest'})
    files=list(Path(settings.outputs_dir).glob('*.png'));assert files
    for path in files:
        with Image.open(path) as image:values=json.loads(image.text['sushi_parameters'])
        assert values['resize_mode']==resize and values['resampling_method']=='nearest'
        assert values['moss_image_actual']['input_preparation']['resize_mode']==resize
        assert values['moss_image_actual']['input_preparation']['vae_roundtrip']==(resize=='latent')


def test_latent_error_releases_components_and_image_mode_recovers(manager,monkeypatch):
    vae=manager.moss_image_components['vae'];original=vae.decode
    monkeypatch.setattr(vae,'decode',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('resize decoder failed')))
    with pytest.raises(RuntimeError,match='resize decoder failed'):
        manager.generate_img2img(params(IMG2IMG_DEFAULTS,resize_mode='latent',denoising_strength=0.),pattern())
    assert all(p.device.type=='cpu' for key in ('vae','transformer','text_encoder') for p in manager.moss_image_components[key].parameters())
    monkeypatch.setattr(vae,'decode',original)
    images,_,_=manager.generate_img2img(params(IMG2IMG_DEFAULTS,resize_mode='image',denoising_strength=0.),pattern())
    assert images[0].size==(48,32)


@pytest.mark.parametrize('scale',[2,8,16])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_normalized_swap_resize_matches_inner_raw_codec(scale,dtype):
    from moss_image_codec_boundary_test import codec
    vae=codec(scale,channels=2).to(dtype=dtype);source=pattern((95,63))
    size=(64,32);alignment=vae.pixel_alignment(2)
    aligned=tuple(max(alignment,n//alignment*alignment) for n in source.size)
    pixels=(torch.from_numpy(np.asarray(source.resize(aligned,Image.Resampling.BILINEAR)).copy()).float().permute(2,0,1)[None]/127.5-1).to(dtype)
    with torch.no_grad():
        raw=vae.inner.encode(pixels).latent_dist.mode()
        raw=F.interpolate(raw.float(),size=(size[1]//scale,size[0]//scale),mode='bilinear',align_corners=False).to(dtype)
        expected=vae.inner.decode(raw,return_dict=False)[0].float().clamp(-1,1)
    actual,encoder_size=latent_resize(source,vae,size,'bilinear','cpu')
    expected=((expected+1)*127.5).round().byte().permute(0,2,3,1)[0].numpy()
    assert np.array_equal(np.asarray(actual),expected)
    assert encoder_size==list(aligned)


@pytest.mark.parametrize('method',list(FILTERS))
@pytest.mark.parametrize('resize',['image','latent'])
def test_mask_filter_and_batch_protect_prepared_source(manager,monkeypatch,method,resize):
    from core.models.moss_image import conditioning
    vae=manager.moss_image_components['vae'];source=pattern();mask=pattern().convert('L')
    prepared=(latent_resize(source,vae,(48,32),method,'cpu')[0] if resize=='latent'
              else source.resize((48,32),FILTERS[method]))
    def solid(vae,latents):return torch.ones(latents.shape[0],3,32,48)*.25
    monkeypatch.setattr(conditioning,'decode_latents',solid)
    values=params(INPAINT_DEFAULTS,resize_mode=resize,resampling_method=method,mask_blur=0,batch_size=2)
    images,_,_=manager.generate_inpaint(values,source,mask)
    expected=Image.composite(Image.new('RGB',(48,32),(159,159,159)),prepared,mask.resize((48,32),FILTERS[method]))
    assert len(images)==2 and all(image.tobytes()==expected.tobytes() for image in images)


def test_tiny_source_latent_resize_aligns_up_and_honors_current_tiling(manager,monkeypatch):
    vae=manager.moss_image_components['vae'];encode=vae.encode;seen=[]
    def capture(pixels,*args,**kwargs):
        seen.append((tuple(pixels.shape),vae.use_tiling));return encode(pixels,*args,**kwargs)
    monkeypatch.setattr(vae,'encode',capture)
    values=params(IMG2IMG_DEFAULTS,resize_mode='latent',vae_tiling=True,denoising_strength=0.)
    images,_,_=manager.generate_img2img(values,pattern((7,9)))
    assert images[0].size==(48,32) and seen==[((1,3,16,16),True)]
    assert values['moss_image_actual']['input_preparation']['encoder_size']==[16,16]


@pytest.mark.parametrize('kind',['rgb','rgba','qwen21'])
def test_real_frame_codecs_resize_with_declared_pixels_and_one_frame(kind):
    from moss_image_vae_frame_training_test import codec
    from core.models.components.latent_adapter import NormalizedImageVAE
    inner=codec(kind).eval();scale=16 if kind=='qwen21' else 8;channels=3 if kind=='rgb' else 4
    declaration=dict(version=1,method='paired_spatial',token_policy='target_native',source='registry:test',
        old_channels=2,old_scale=8,new_channels=4,new_scale=scale,input_channels=channels,ndim=5,
        norm='per_channel',norm_pack=1)
    vae=NormalizedImageVAE(inner,declaration);source=pattern((95,63));alignment=scale*2
    aligned=tuple(max(alignment,n//alignment*alignment) for n in source.size)
    pixels=(torch.from_numpy(np.array(source.resize(aligned,Image.Resampling.BICUBIC),dtype=np.float32)/127.5-1).permute(2,0,1)[None])
    if channels==4:pixels=torch.cat((pixels,torch.ones_like(pixels[:,:1])),dim=1)
    with torch.no_grad():
        raw=inner.encode(pixels.unsqueeze(2)).latent_dist.mode()[:,:,0]
        resized=F.interpolate(raw,size=(32//scale,64//scale),mode='bicubic',align_corners=False)
        expected=inner.decode(resized.unsqueeze(2),return_dict=False)[0][:,:3,0].float().clamp(-1,1)
    expected=((expected+1)*127.5).round().byte().permute(0,2,3,1)[0].numpy()
    actual,encoder_size=latent_resize(source,vae,(64,32),'bicubic','cpu')
    assert encoder_size==list(aligned) and np.array_equal(np.asarray(actual),expected)


def test_api_defaults_and_checked_in_schema_match_resize_contract():
    import inspect
    import yaml
    from api import routes
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    for handler,schema,defaults in ((routes.generate_img2img,'Img2ImgRequest',IMG2IMG_DEFAULTS),
                                   (routes.generate_inpaint,'InpaintRequest',INPAINT_DEFAULTS)):
        fields=inspect.signature(handler).parameters
        properties=spec['components']['schemas'][schema]['allOf'][1]['properties']
        for key in ('resize_mode','resampling_method'):
            assert fields[key].default.default==properties[key]['default']==defaults[key]
            assert properties[key]['example'] in properties[key]['enum']
