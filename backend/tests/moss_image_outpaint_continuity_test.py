"""Independent native-flow B1 and display-only preview acceptance."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from scipy.ndimage import convolve1d,distance_transform_edt
from PIL import Image
from api.param_defaults import OUTPAINT_DEFAULTS
from core.models.moss_image.outpaint_continuity import settings,describe,OutpaintContinuity
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def lowpass(x):
    grid=np.arange(-9,10,dtype=np.float64);kernel=np.exp(-grid**2/18);kernel/=kernel.sum()
    return convolve1d(convolve1d(x,kernel,axis=-1,mode='nearest'),kernel,axis=-2,mode='nearest')


def data(batch=2):
    source=torch.sin(torch.arange(batch*8*8*10).reshape(batch,8,8,10)*.023)
    mask=torch.ones(batch,1,8,10);mask[0,...,2:7,:5]=0
    if batch>1:mask[1,...,:4,5:]=0
    return source,mask


class Model(torch.nn.Module):
    def __init__(self):super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None,None];self.calls=[]
    def forward(self,value,time,*a,**k):
        self.calls.append(float(time));return SimpleNamespace(sample=.17*value+.25)


def run(sampler,schedule,preview=False,controller=OutpaintContinuity):
    source,mask=data();options=settings(dict(outpaint_boundary_color_strength=.4,outpaint_preview_unpinned_x0=preview));record=describe(options)
    events=[];model=Model();receipt={};rng=torch.get_rng_state().clone()
    value=sample_latents(model,MOSSImageScheduler(),torch.zeros(2,3,16),None,negative=None,negative_mask=None,
        height=128,width=160,steps=6,cfg=1.,generator=[torch.Generator().manual_seed(i) for i in (10,20)],
        ancestral_generator=[torch.Generator().manual_seed(i) for i in (30,40)],uncond_skip_layers=[],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,source=source,strength=.8,mask=mask,
        outpaint=controller(options,source,mask,record),receipt=receipt,cancel_check=lambda:None,
        progress=lambda index,total,clean:events.append(clean.clone()))
    assert torch.equal(rng,torch.get_rng_state())
    assert torch.equal(value*(1-mask),source*(1-mask))
    assert receipt['model_evaluations']==len(model.calls)
    return value,events,record,receipt


class Independent(OutpaintContinuity):
    def velocity(self,value,prediction,sigma,*,index,stage,progress,boundary=None):
        x=value.numpy().astype('float64');v=prediction.numpy().astype('float64');s=float(sigma)
        clean=x-s*v;m=self.effective.numpy();source=self.source.numpy();corrected=(1-m)*source+m*clean
        if progress>=.2:
            for row in range(len(source)):
                gen=self.mask[row,0].numpy()>.5
                weight=np.clip(1-distance_transform_edt(gen)/6,0,1)*gen
                corrected[row]+=self.options['outpaint_boundary_color_strength']*weight*(lowpass(source[row])-lowpass(corrected[row]))
        return torch.from_numpy((x-corrected)/s).float()


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_all_solvers_match_independent_flow_projection_and_color(sampler,schedule):
    actual,_,record,receipt=run(sampler,schedule)
    expected,_,_,_=run(sampler,schedule,controller=Independent)
    torch.testing.assert_close(actual,expected,atol=2e-4,rtol=3e-5)
    assert all(item['color_applied'] for item in record['items'])
    assert all(step['progress']>=.2 for step in record['stages'] if step['color_items'])
    assert receipt['effective_steps']>0


@pytest.mark.parametrize('sampler',SAMPLERS)
def test_unpinned_preview_never_changes_final_latents_or_evaluations(sampler):
    baseline,normal,record,receipt=run(sampler,'uniform')
    actual,raw,record_raw,receipt_raw=run(sampler,'uniform',True)
    assert torch.equal(actual,baseline) and receipt_raw['model_evaluations']==receipt['model_evaluations']
    assert len(raw)==len(normal)==receipt['effective_steps']
    assert any(not torch.equal(a,b) for a,b in zip(raw,normal))
    assert not record['preview']['applied'] and record_raw['preview']['frames']==len(raw)


@pytest.mark.parametrize('strength',[0,.25,1])
@pytest.mark.parametrize('progress',[0,.2,.9])
def test_color_collar_and_projection_are_independent_and_rng_free(strength,progress):
    source,mask=data();options=settings(dict(outpaint_boundary_color_strength=strength));record=describe(options)
    obj=OutpaintContinuity(options,source,mask,record);obj.prepare(mask)
    x=torch.cos(source);v=torch.full_like(x,.7);s=.4;rng=torch.get_rng_state().clone()
    actual=x-s*obj.velocity(x,v,s,index=0,stage='test',progress=progress)
    expected=(1-mask)*source+mask*(x-s*v)
    if progress>=.2:
        for row in range(len(source)):
            gen=mask[row,0].numpy()>.5;weight=np.clip(1-distance_transform_edt(gen)/6,0,1)*gen
            correction=strength*weight*(lowpass(source[row].numpy())-lowpass(expected[row].numpy()))
            expected[row]+=torch.from_numpy(correction).float()
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
    assert torch.equal(rng,torch.get_rng_state())


def test_bdr_soft_known_estimate_is_preserved(monkeypatch):
    from moss_image_boundary_relaxation_test import controller
    source,mask=data();boundary=controller(source,mask,monkeypatch,outpaint=True)
    scheduler=MOSSImageScheduler();scheduler.set_timesteps(6);boundary.prepare(scheduler,torch.ones_like(source),mask)
    x=torch.cos(source);v=torch.full_like(x,.7);s=.8
    softened=boundary.velocity(x,v,s,index=0,stage='test')
    options=settings(dict(outpaint_boundary_color_strength=0));obj=OutpaintContinuity(options,source,mask,describe(options));obj.prepare(mask)
    result=obj.velocity(x,softened,s,index=0,stage='test',progress=.5,boundary=boundary)
    assert torch.equal(result,softened)
    assert not torch.equal((x-s*result)*(1-mask),source*(1-mask))


@pytest.mark.parametrize('key,value',[('outpaint_boundary_color_strength',-1),('outpaint_boundary_color_strength',float('nan')),('outpaint_boundary_color_strength',True),('outpaint_boundary_color_strength',1.1),('outpaint_preview_unpinned_x0',1)])
def test_invalid_values_fail_before_codec(manager,monkeypatch,key,value):
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',lambda *a,**k:pytest.fail('codec ran'))
    with pytest.raises(Exception,match='MOSS outpaint_'):manager.generate_outpaint(params(OUTPAINT_DEFAULTS,**{key:value}),Image.new('RGB',(32,32)))


def test_passthrough_has_no_codec_or_preview(manager,monkeypatch):
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',lambda *a,**k:pytest.fail('codec ran'))
    request=params(OUTPAINT_DEFAULTS,denoising_strength=0.,outpaint_preview_unpinned_x0=True)
    manager.generate_outpaint(request,Image.new('RGB',(32,32)))
    record=request['moss_image_actual']['outpaint_continuity'];assert not record['applied'] and not record['preview']['applied']


def test_http_png_db_continuity_receipts(manager,store,monkeypatch):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings as app
    from database.models import GeneratedImage
    test_real_routes_save_every_image(manager,store,monkeypatch,'outpaint',False,guidance_override=dict(outpaint_boundary_color_strength=.4,outpaint_preview_unpinned_x0=True))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        record=saved['moss_image_actual']['outpaint_continuity']
        assert record['image_index']==saved['moss_image_actual']['batch_index'] and record['items']
        assert row.to_dict()['parameters']['moss_image_actual']['outpaint_continuity']==record


def test_schema_and_capability_match_existing_defaults():
    import yaml
    from api.arch_capabilities import arch_supports_feature
    props=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['OutpaintRequest']['allOf'][1]['properties']
    for key,value in settings({}).items():assert props[key]['default']==OUTPAINT_DEFAULTS[key]==value
    assert arch_supports_feature('moss_image','outpaint_continuity')
    assert not arch_supports_feature('ltx2','outpaint_continuity')


def test_cancel_during_color_correction_restores_components_and_next_request(manager,monkeypatch):
    import core.inference.custom_sampling as shared
    original=shared._outpaint_apply_boundary_color
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=5,outpaint_preview_unpinned_x0=True)
    source=Image.new('RGB',(32,32),(50,90,140))
    def cancel(*a,**k):
        result=original(*a,**k);manager.cancel_requested=True;return result
    monkeypatch.setattr(shared,'_outpaint_apply_boundary_color',cancel)
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_outpaint(deepcopy(request),source)
    assert all(p.device.type=='cpu' for key in ('transformer','vae','text_encoder') for p in manager.moss_image_components[key].parameters())
    manager.cancel_requested=False;monkeypatch.setattr(shared,'_outpaint_apply_boundary_color',original)
    assert manager.generate_outpaint(request,source)[0]


def test_unpinned_callback_cannot_mutate_saved_result_and_no_callback_is_not_displayed(manager):
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=5,outpaint_preview_unpinned_x0=True)
    source=Image.new('RGB',(32,32),(50,90,140))
    without=deepcopy(request);expected=manager.generate_outpaint(without,source)[0][0]
    assert not without['moss_image_actual']['outpaint_continuity']['preview']['applied']
    def corrupt(*event):event[2].zero_()
    actual=manager.generate_outpaint(request,source,progress_callback=corrupt)[0][0]
    assert expected.tobytes()==actual.tobytes()
    assert request['moss_image_actual']['outpaint_continuity']['preview']['frames']>0


@pytest.mark.parametrize('sampler',['euler','heun','dpm2','pndm'])
def test_bdr_and_b1_share_actual_packed_channel_corner_mask(monkeypatch,sampler):
    from moss_image_boundary_relaxation_test import controller
    source,mask=data();effective=mask.expand_as(source).clone();effective[...,2:4,3:5]=.65
    model=Model();options=settings({});record=describe(options);b1=OutpaintContinuity(options,source,mask,record)
    boundary=controller(source,mask,monkeypatch,outpaint=True,paste='feather')
    value=sample_latents(model,MOSSImageScheduler(),torch.zeros(2,3,16),None,negative=None,negative_mask=None,
        height=128,width=160,steps=5,cfg=1.,generator=[torch.Generator().manual_seed(i) for i in (10,20)],
        uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,
        source=source,strength=.8,mask=effective,outpaint=b1,boundary=boundary,cancel_check=lambda:None)
    assert torch.isfinite(value).all() and record['packed_channel_pin_mask'] and boundary.record['applied']
    assert not any(s['stage'] in ('midpoint_pin','corrector_pin','rk_pin','post_step_pin') for s in boundary.record['stages'])
    assert not record['preview']['applied']


def test_stochastic_b1_trajectory_retains_fresh_known_noise_between_steps():
    class Trace(Model):
        def __init__(self):super().__init__();self.inputs=[]
        def forward(self,value,time,*a,**k):
            self.inputs.append(value.clone());return super().forward(value,time,*a,**k)
    source,mask=data(1);model=Trace();scheduler=MOSSImageScheduler()
    options=settings(dict(outpaint_boundary_color_strength=0));obj=OutpaintContinuity(options,source,mask,describe(options))
    sample_latents(model,scheduler,torch.zeros(1,3,16),None,negative=None,negative_mask=None,
        height=128,width=160,steps=5,cfg=1.,generator=torch.Generator().manual_seed(10),
        ancestral_generator=torch.Generator().manual_seed(30),uncond_skip_layers=[],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,sampler='euler_a',source=source,strength=1.,mask=mask,
        outpaint=obj,cancel_check=lambda:None)
    initial=torch.randn(source.shape,generator=torch.Generator().manual_seed(10));fresh_generator=torch.Generator().manual_seed(30)
    assert torch.equal(model.inputs[0],initial)
    for index in range(1,len(model.inputs)):
        fresh=torch.randn(source.shape,generator=fresh_generator);sigma=scheduler.sigmas[index]
        expected=(1-sigma)*source+sigma*fresh
        torch.testing.assert_close(model.inputs[index]*(1-mask),expected*(1-mask),atol=2e-6,rtol=2e-6)
        assert not torch.equal(model.inputs[index]*(1-mask),((1-sigma)*source+sigma*initial)*(1-mask))
