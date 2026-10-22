"""Actual MOSS CFG capability and shared decoded chroma smoothing."""
import asyncio
import json
import numpy as np
import pytest
import torch
import httpx
from fastapi import FastAPI
from PIL import Image
from api import routes
from api.error_handlers import ValidationError
from api.param_defaults import GENERATION_DEFAULTS,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from core.inference.color_flatten import flatten_chroma
from core.inference.outpaint_utils import build_outpaint_canvas,build_outpaint_mask
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def request(mode,strength,batch=1):
    defaults={'txt2img':GENERATION_DEFAULTS,'img2img':IMG2IMG_DEFAULTS,'inpaint':INPAINT_DEFAULTS,'outpaint':OUTPAINT_DEFAULTS}[mode]
    values=params(defaults,color_flatten_strength=strength,batch_size=batch,mask_blur=0,denoising_strength=.6)
    if mode=='outpaint':values.update(canvas_width=80,canvas_height=48,place_x=16,place_y=0,outpaint_seam_fix=False,outpaint_paste_feather_px=0)
    return values


def run(owner,mode,values,source,mask):
    if mode=='txt2img':return owner.generate_txt2img(values)
    if mode=='img2img':return owner.generate_img2img(values,source)
    if mode=='inpaint':return owner.generate_inpaint(values,source,mask)
    return owner.generate_outpaint(values,source)


def test_cfg_capability_matches_served_contract_and_actual_guidance(manager):
    from api.arch_capabilities import arch_supports_feature,check_arch_capabilities
    assert arch_supports_feature('moss_image','cfg')
    for cfg in (0.,1.,3.,7.):assert not check_arch_capabilities({'cfg_scale':cfg},'moss_image')
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    async def get():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            response=await client.get('/api/v1/schema/arch-capabilities');assert response.status_code==200
            return response.json()
    assert 'cfg' not in asyncio.run(get())['unsupported']['moss_image']
    traces=[]
    for cfg in (1.,3.):
        values=[];manager.generate_txt2img(params(cfg_scale=cfg),progress_callback=lambda *args:values.append(args[2].clone()))
        traces.append(values)
    assert not torch.equal(traces[0][0],traces[1][0])


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('batch',[1,2])
def test_color_flatten_uses_shared_rgb_math_before_protected_pixels(manager,monkeypatch,mode,batch):
    from core.models.moss_image import conditioning
    original=conditioning.decode_latents;decoded=[]
    def capture(*args,**kwargs):
        value=original(*args,**kwargs);decoded.append(value.detach().float().clamp(-1,1));return value
    monkeypatch.setattr(conditioning,'decode_latents',capture)
    source=Image.new('RGB',(48,32),(30,90,150));mask=Image.new('L',source.size,0);mask.paste(255,(24,0,48,32))
    values=request(mode,65,batch);rng=torch.get_rng_state().clone()
    images,_,_=run(manager,mode,values,source,mask)
    assert len(decoded)==1 and len(images)==batch
    normalized=(decoded[0]+1)*.5
    expected=flatten_chroma(normalized[:,:3],65).clamp(0,1)
    pixels=(expected*255).round().byte().permute(0,2,3,1).numpy()
    originals=((decoded[0]+1)*127.5).round().byte().permute(0,2,3,1).numpy()
    assert not np.array_equal(pixels,originals)
    for index,image in enumerate(images):
        wanted=Image.fromarray(pixels[index])
        if mode=='inpaint':wanted=Image.composite(wanted,source,mask)
        if mode=='outpaint':
            canvas,placed,rect=build_outpaint_canvas(source,values,align=16)
            wanted=Image.composite(wanted,canvas,build_outpaint_mask(canvas.size,rect,0));wanted.paste(placed,rect[:2])
        assert image.tobytes()==wanted.tobytes()
    assert values['moss_image_actual']['postprocessing']['color_flatten']=={'strength':65,'applied':True}
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['img2img','inpaint'])
def test_passthrough_does_not_filter_or_claim_applied_strength(manager,tmp_path,monkeypatch,mode):
    from core.models.moss_image import conditioning
    from utils import image_utils
    def forbidden(*a,**k):raise AssertionError('passthrough decoded')
    monkeypatch.setattr(conditioning,'decode_latents',forbidden)
    source=Image.new('RGB',(48,32),(30,90,150));mask=Image.new('L',source.size,0)
    values=request(mode,65);values['denoising_strength']=0. if mode=='img2img' else .6
    images,_,_=run(manager,mode,values,source,mask)
    assert images[0].tobytes()==source.tobytes()
    assert values['moss_image_actual']['postprocessing']['color_flatten']=={'strength':65,'applied':False}
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    path=image_utils.save_image_with_metadata(images[0],values,output_filename='pass.png')
    with Image.open(tmp_path/path) as saved:
        assert 'color_flatten_strength' not in saved.text
        assert json.loads(saved.text['sushi_parameters'])['color_flatten_strength']==65


@pytest.mark.parametrize('strength',[-1,101,True,1.5,None])
def test_invalid_strength_refuses_before_decode(manager,monkeypatch,strength):
    from core.models.moss_image import conditioning
    def forbidden(*a,**k):raise AssertionError('invalid request decoded')
    monkeypatch.setattr(conditioning,'decode_latents',forbidden)
    with pytest.raises(ValidationError,match='Color Flatten'):
        manager._moss_image_run(request('txt2img',strength))


def test_zero_reset_and_synthetic_rgba_preserve_original_alpha(manager,monkeypatch):
    from core.models.moss_image import conditioning
    original=conditioning.decode_latents
    def rgba(*args,**kwargs):
        value=original(*args,**kwargs);b,_,h,w=value.shape
        alpha=torch.linspace(-.8,.8,h*w).view(1,1,h,w).expand(b,1,h,w)
        return torch.cat((value,alpha),1)
    monkeypatch.setattr(conditioning,'decode_latents',rgba)
    before,_,_=manager.generate_txt2img(request('txt2img',0))
    filtered,_,_=manager.generate_txt2img(request('txt2img',65))
    after,_,_=manager.generate_txt2img(request('txt2img',0))
    assert before[0].mode==filtered[0].mode=='RGBA'
    assert before[0].tobytes()==after[0].tobytes()
    assert before[0].getchannel('A').tobytes()==filtered[0].getchannel('A').tobytes()
    assert before[0].convert('RGB').tobytes()!=filtered[0].convert('RGB').tobytes()




@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_public_http_color_strength_and_actual_metadata(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    from pathlib import Path
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,
        guidance_override={'color_flatten_strength':65})
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            assert picture.text['color_flatten_strength']=='65'
            full=json.loads(picture.text['sushi_parameters'])
        assert full['color_flatten_strength']==65
        assert full['moss_image_actual']['postprocessing']['color_flatten']=={'strength':65,'applied':True}


def test_filter_failure_releases_components_and_next_disabled_request_recovers(manager,monkeypatch):
    from core.inference import color_flatten
    def fail(*a,**k):raise RuntimeError('filter failed')
    monkeypatch.setattr(color_flatten,'flatten_chroma',fail)
    values=request('txt2img',65)
    with pytest.raises(RuntimeError,match='filter failed'):manager.generate_txt2img(values)
    assert values['moss_image_actual']['postprocessing']['color_flatten']['applied'] is False
    assert all(p.device.type=='cpu' for key in ('transformer','vae','text_encoder')
        for p in manager.moss_image_components[key].parameters())
    images,_,_=manager.generate_txt2img(request('txt2img',0))
    assert images[0].size==(48,32) and not torch.cuda.is_initialized()
