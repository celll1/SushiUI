"""Exact edit loop counts, native time constraints, solver math and HTTP replay."""
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from api.error_handlers import ValidationError
from api.param_defaults import IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES,prepare_schedule,prepare_edit_schedule,schedule_start
from core.models.moss_image.runtime import sample_latents
from moss_image_sampling_test import Oracle
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('strength',[.25,.5,1.])
@pytest.mark.parametrize('sampler',SAMPLERS)
def test_every_solver_runs_exact_fixed_count_and_recovers_clean(schedule,strength,sampler):
    model=Oracle();receipt={};events=[];positive=torch.zeros(2,3,16)
    source=torch.full((2,8,2,3),.3);mask=torch.ones(2,1,2,3);mask[...,0]=0
    rng=torch.get_rng_state().clone()
    output=sample_latents(model,MOSSImageScheduler(),positive,None,negative=None,negative_mask=None,
        height=32,width=48,steps=5,cfg=1.,generator=[torch.Generator().manual_seed(i) for i in (14,15)],
        ancestral_generator=[torch.Generator().manual_seed(i) for i in (71,72)],
        uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,
        sampler=sampler,schedule_type=schedule,source=source,strength=strength,mask=mask,fix_steps=True,
        receipt=receipt,progress=lambda i,n,x:events.append((i,n,x.clone())),cancel_check=lambda:None)
    assert [(i,n) for i,n,_ in events]==[(i,5) for i in range(1,6)]
    torch.testing.assert_close(output,source,atol=3e-5,rtol=0)
    assert all(torch.equal(x[...,0],source[...,0]) for _,_,x in events)
    sigmas=torch.tensor(receipt['sigmas']);assert torch.all(sigmas[:-1]>sigmas[1:]) and sigmas[-1]==0
    assert receipt['edit_schedule']['applied'] and receipt['edit_schedule']['requested_steps']==5
    assert receipt['model_evaluations']==len(model.calls) and torch.equal(rng,torch.get_rng_state())
    assert all(time>0 for time in model.calls)


@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('strength',[.1,.4,1.])
def test_false_preserves_the_original_native_grid_exactly(schedule,strength):
    old=MOSSImageScheduler();prepare_schedule(old,17,'cpu',schedule);expected_start=schedule_start(old,strength)
    actual=MOSSImageScheduler();start,receipt=prepare_edit_schedule(actual,17,'cpu',schedule,strength=strength,fix_steps=False)
    assert start==expected_start and torch.equal(old.sigmas,actual.sigmas) and torch.equal(old.timesteps,actual.timesteps)
    assert not receipt['applied'] and receipt['effective_steps']==len(old.timesteps)-start


@pytest.mark.parametrize('schedule',SCHEDULES)
def test_txt2img_and_strength_one_retain_native_identity(schedule):
    for strength in (None,1.):
        old=MOSSImageScheduler();prepare_schedule(old,50,'cpu',schedule)
        native=MOSSImageScheduler();start,receipt=prepare_edit_schedule(native,50,'cpu',schedule,strength=strength,fix_steps=True)
        assert start==0 and torch.equal(native.sigmas,old.sigmas)


@pytest.mark.parametrize('schedule',SCHEDULES)
def test_fixed_uniform_virtual_suffix_matches_independent_formula(schedule):
    import numpy as np
    scheduler=MOSSImageScheduler();start,receipt=prepare_edit_schedule(scheduler,7,'cpu',schedule,strength=.4,fix_steps=True)
    count=int(7/.4);ramp=np.linspace(0,1,count)[-7:];low=5/1004
    if schedule=='uniform':
        values=1+ramp*(low-1);desired=5*values/(1+4*values)
    else:
        low=round((5*low/(1+4*low))*1000)/1000
        desired=(1+ramp*(low**(1/7)-1))**7 if schedule=='karras' else np.exp(ramp*np.log(low))
    expected=np.round(desired*1000)/1000
    np.testing.assert_allclose(scheduler.sigmas[:-1].numpy(),expected,atol=1e-7,rtol=0)
    assert receipt['expanded_steps']==count and receipt['expanded_start_index']==count-7


@pytest.mark.parametrize('schedule',SCHEDULES)
def test_dense_suffix_is_strict_and_impossible_interval_refuses(schedule):
    native=MOSSImageScheduler()
    with pytest.raises(ValueError,match='allows at most'):
        prepare_edit_schedule(native,50,'cpu',schedule,strength=.0001,fix_steps=True)
    with pytest.raises(ValueError,match='maximum 1000'):
        prepare_edit_schedule(native,1001,'cpu',schedule,strength=.5,fix_steps=True)


@pytest.mark.parametrize('mode',['img2img','inpaint','outpaint'])
@pytest.mark.parametrize('fixed',[False,True])
def test_public_http_saves_effective_steps_and_matching_text_timeline(manager,store,monkeypatch,mode,fixed):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,
        guidance_override={'steps':5,'denoising_strength':.4,'img2img_fix_steps':fixed})
    for file in Path(settings.outputs_dir).glob('*.png'):
        with Image.open(file) as image:metadata=json.loads(image.text['sushi_parameters'])
        actual=metadata['moss_image_actual'];sampling=actual['sampling'];expected=5 if fixed else 2
        assert sampling['effective_steps']==expected==actual['text_conditioning']['effective_steps']
        assert metadata['img2img_fix_steps'] is fixed
        assert sampling['edit_schedule']['fix_steps'] is fixed and sampling['edit_schedule']['applied'] is fixed


@pytest.mark.parametrize('value',[1,'true',[],False])
def test_manager_rejects_bad_option_or_infeasible_interval_and_recovers(manager,value):
    values=params(IMG2IMG_DEFAULTS,steps=50,denoising_strength=.0001,img2img_fix_steps=value)
    if value is False:
        images,_,_=manager.generate_img2img(values,Image.new('RGB',(48,32)));assert images
    else:
        with pytest.raises(ValidationError,match='boolean'):manager.generate_img2img(values,Image.new('RGB',(48,32)))
    images,_,_=manager.generate_txt2img(params(steps=1));assert images


def test_infeasible_interval_releases_adapters_and_components(manager,monkeypatch):
    values=params(IMG2IMG_DEFAULTS,steps=50,denoising_strength=.0001,img2img_fix_steps=True)
    with pytest.raises(ValidationError,match='allows at most'):
        manager.generate_img2img(values,Image.new('RGB',(48,32)))
    assert all(p.device.type=='cpu' for key in ('vae','text_encoder','transformer') for p in manager.moss_image_components[key].parameters())
    assert manager.generate_img2img(params(IMG2IMG_DEFAULTS,steps=2),Image.new('RGB',(48,32)))[0]


@pytest.mark.parametrize('schedule',SCHEDULES)
def test_dense_fixed_grid_preserves_endpoints_without_duplicate_times(schedule):
    native=MOSSImageScheduler();prepare_schedule(native,500,'cpu',schedule)
    assert len(native.timesteps)<500
    original_ends=native.sigmas[[0,-2]].clone()
    start,receipt=prepare_edit_schedule(native,500,'cpu',schedule,strength=1.,fix_steps=True)
    assert start==0 and len(native.timesteps)==500 and receipt['native_available_points']>=500
    assert torch.all(native.sigmas[:-1]>native.sigmas[1:])
    assert torch.equal(native.sigmas[[0,-2]],original_ends)


@pytest.mark.parametrize('mode',['img2img','inpaint'])
@pytest.mark.parametrize('resize',['image','latent'])
def test_passthrough_records_zero_actual_steps_even_for_fixed_policy(manager,mode,resize):
    defaults=IMG2IMG_DEFAULTS if mode=='img2img' else INPAINT_DEFAULTS
    values=params(defaults,img2img_fix_steps=True,resize_mode=resize,denoising_strength=0.,mask_blur=0)
    source=Image.new('RGB',(48,32))
    if mode=='img2img':manager.generate_img2img(values,source)
    else:manager.generate_inpaint(values,source,Image.new('L',source.size,0))
    actual=values['moss_image_actual']['sampling']
    assert actual['effective_steps']==0 and actual['edit_schedule']['applied'] is False
    assert actual['edit_schedule']['grid_scope']=='passthrough'


@pytest.mark.parametrize('mode',['img2img','inpaint'])
def test_real_http_infeasible_grid_returns_400_and_following_request_recovers(manager,store,monkeypatch,mode):
    import asyncio,httpx
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    from api import routes
    from api.error_handlers import register_error_handlers
    from core.gpu_coordinator import gpu_coordinator
    from moss_image_results_test import png
    @asynccontextmanager
    async def slot(**kwargs):yield
    monkeypatch.setattr(gpu_coordinator,'generation_slot',slot);monkeypatch.setattr(routes,'pipeline_manager',manager)
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1');register_error_handlers(app)
    app.dependency_overrides[routes.get_gallery_db]=lambda:store
    data=dict(prompt='a cat',width=48,height=32,steps=50,denoising_strength=.0001,img2img_fix_steps='true',
        attention_type='normal',skip_gallery='true',moss_image_options=json.dumps(dict(uncond_skip_layers=[1])))
    source=Image.new('RGB',(48,32));files={'image':('source.png',png(source),'image/png')}
    if mode=='inpaint':files['mask']=('mask.png',png(Image.new('L',source.size,255)),'image/png')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            rejected=await client.post('/api/v1/generate/'+mode,data=data,files=files)
            assert rejected.status_code==400 and 'allows at most' in rejected.text
            data.update(steps=2,denoising_strength=.6)
            recovered=await client.post('/api/v1/generate/'+mode,data=data,files=files)
            assert recovered.status_code==200,recovered.text
    asyncio.run(request())


def test_infeasible_latent_edit_refuses_before_codec_and_adapter_work(manager,monkeypatch):
    from core.models.moss_image import edit_input,lora
    def forbidden(*args,**kwargs):raise AssertionError('infeasible edit allocated components')
    monkeypatch.setattr(edit_input,'latent_resize',forbidden);monkeypatch.setattr(lora,'make_session',forbidden)
    with pytest.raises(ValidationError,match='allows at most'):
        manager.generate_img2img(params(IMG2IMG_DEFAULTS,steps=50,denoising_strength=.0001,
            img2img_fix_steps=True,resize_mode='latent'),Image.new('RGB',(63,47)))
