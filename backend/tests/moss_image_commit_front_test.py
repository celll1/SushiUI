"""Independent EMA/front/low-pass oracles and native MOSS commitment wiring."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from scipy.ndimage import distance_transform_edt,convolve1d
from PIL import Image
from api.param_defaults import OUTPAINT_DEFAULTS
from core.models.moss_image.commit_front import settings,describe,CommitFront,KEYS
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES
from core.models.moss_image.outpaint_continuity import settings as b1settings,describe as b1describe,OutpaintContinuity
from core.models.moss_image.outpaint_resampling import settings as b2settings,describe as b2describe,Resampling
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def blur(value):
    x=np.arange(-6,7,dtype='float64');kernel=np.exp(-x*x/8);kernel/=kernel.sum()
    return convolve1d(convolve1d(value,kernel,axis=-1,mode='nearest'),kernel,axis=-2,mode='nearest')


class Independent:
    def __init__(self,options,source,mask,record):
        self.options=options;self.shape=tuple(source.shape);self.mask=mask.numpy().astype('float64');self.anchor=None;self.maximum=-1
        self.front=np.zeros_like(self.mask)
        for i in range(len(mask)):
            d=distance_transform_edt(self.mask[i,0]>.5);cap=max(min(d.max(),options[KEYS[-1]]),1e-6)
            self.front[i,0]=options[KEYS[1]]+(options[KEYS[2]]-options[KEYS[1]])*np.minimum(d/cap,1)
    def velocity(self,value,prediction,sigma,*,index,stage,progress):
        clean=value.numpy().astype('float64')-float(sigma)*prediction.numpy().astype('float64')
        if progress>=.1 and index>self.maximum:
            self.anchor=clean.copy() if self.anchor is None else .5*self.anchor+.5*clean
            self.maximum=index
        if self.anchor is None:return prediction
        z=np.clip((progress-self.front+.04)/.08,0,1);gate=self.mask*z*z*(3-2*z)
        corrected=clean+self.options[KEYS[0]]*gate*(blur(self.anchor)-blur(clean))
        return torch.from_numpy(prediction.numpy().astype('float64')+(clean-corrected)/float(sigma)).float()


def data():
    source=torch.zeros(2,8,6,8);mask=torch.ones(2,1,6,8);mask[0,...,:3]=0;mask[1,...,3:,:4]=0
    return source,mask


@pytest.mark.parametrize('near,far,distance',[(.1,.5,2.),(.8,.2,32.),(.4,.4,1.)])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_front_ema_and_revisit_math_match_independent_numpy(near,far,distance,dtype):
    source,mask=data();options=settings(dict(outpaint_commit_strength=.6,outpaint_commit_near=near,outpaint_commit_far=far,outpaint_commit_distance=distance));record=describe(options)
    actual=CommitFront(options,source,mask,record);oracle=Independent(options,source,mask,{})
    rng=torch.get_rng_state().clone();indices=[0,1,1,2,3,1,2,3,4,5,6,7,8,9]
    for visit,index in enumerate(indices):
        raw=torch.sin(torch.arange(source.numel()).reshape(source.shape)*.02+visit*.13).to(dtype).float()
        prediction=torch.cos(raw);sigma=.8;progress=index/10;stage='predictor' if visit!=2 else 'corrector'
        result=actual.velocity(raw,prediction,sigma,index=index,stage=stage,progress=progress)
        expected=oracle.velocity(raw,prediction,sigma,index=index,stage=stage,progress=progress)
        torch.testing.assert_close(result,expected,atol=2e-6,rtol=2e-6)
        assert torch.equal((raw-sigma*result)*(1-mask),(raw-sigma*prediction)*(1-mask))
    assert [item['index'] for item in record['anchor_updates']]==list(range(1,10))
    np.testing.assert_allclose(actual.anchor.numpy(),oracle.anchor,atol=2e-6,rtol=2e-6)
    assert record['applied'] and all(item['applied'] for item in record['items'])
    assert torch.equal(rng,torch.get_rng_state())


class Model(torch.nn.Module):
    def __init__(self):super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None,None];self.calls=[]
    def forward(self,value,time,*a,**k):self.calls.append(float(time));return SimpleNamespace(sample=.17*value+.25+.1*time/1000)


def run(sampler,schedule,repeat,controller=CommitFront,enabled=True,strength=.5,edit_strength=1.,fixed=False):
    source,mask=data();model=Model();options=settings(dict(outpaint_commit_strength=strength,outpaint_commit_near=.1,outpaint_commit_far=.5))
    record=describe(options);b1=b1settings(dict(outpaint_boundary_color_strength=0));b2=b2settings(dict(outpaint_resample_count=repeat,outpaint_jump_length=1));sampling={};resample=b2describe(b2)
    output=sample_latents(model,MOSSImageScheduler(),torch.zeros(2,3,16),None,negative=None,negative_mask=None,
        height=96,width=128,steps=6,cfg=1.,generator=[torch.Generator().manual_seed(i) for i in (10,11)],
        ancestral_generator=[torch.Generator().manual_seed(i) for i in (30,31)],uncond_skip_layers=[],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,source=source,strength=edit_strength,fix_steps=fixed,mask=mask,
        outpaint=OutpaintContinuity(b1,source,mask,b1describe(b1)),resampling=Resampling(b2,resample),
        commit=controller(options,source,mask,record) if enabled else None,cancel_check=lambda:None,receipt=sampling)
    return output,record,model.calls,sampling,resample


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('repeat',[1,2])
def test_all_solvers_match_independent_clean_front_with_repaint(sampler,schedule,repeat):
    actual,record,calls,sampling,resample=run(sampler,schedule,repeat)
    expected,_,other,_,_=run(sampler,schedule,repeat,Independent)
    torch.testing.assert_close(actual,expected,atol=1e-4,rtol=3e-5)
    assert len(calls)==len(other)==sampling['model_evaluations'] and record['applied']
    assert [row['index'] for row in record['anchor_updates']]==list(range(1,sampling['effective_steps']))
    assert torch.equal(actual[0,...,:3],torch.zeros_like(actual[0,...,:3]))


def test_zero_does_not_prepare_front_blur_capture_or_draw_rng(monkeypatch):
    import scipy.ndimage
    def forbidden(*a,**k):pytest.fail('disabled front performed work')
    monkeypatch.setattr(scipy.ndimage,'distance_transform_edt',forbidden)
    monkeypatch.setattr('core.inference.custom_sampling._outpaint_gaussian_lowpass',forbidden)
    source,mask=data();options=settings({});record=describe(options);rng=torch.get_rng_state().clone()
    obj=CommitFront(options,source,mask,record);value=torch.ones_like(source);prediction=value*.3
    assert obj.velocity(value,prediction,.5,index=3,stage='predictor',progress=.5) is prediction
    assert obj.anchor is None and obj.front is None and record['reason']=='disabled'
    assert torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('mask_value',[0,1])
def test_missing_boundary_does_not_capture_or_apply(mask_value):
    source,mask=data();mask.fill_(mask_value);options=settings(dict(outpaint_commit_strength=.5));record=describe(options)
    obj=CommitFront(options,source,mask,record);prediction=torch.ones_like(source)
    assert obj.velocity(source,prediction,.5,index=3,stage='predictor',progress=.5) is prediction
    assert obj.anchor is None and record['reason']=='no_boundary'


@pytest.mark.parametrize('key,value',[(KEYS[0],True),(KEYS[0],1.1),(KEYS[1],-.1),(KEYS[2],float('nan')),(KEYS[3],0),(KEYS[3],float('inf'))])
def test_invalid_settings_refuse_before_codec(manager,monkeypatch,key,value):
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',lambda *a,**k:pytest.fail('codec ran'))
    with pytest.raises(Exception,match='MOSS outpaint_commit_'):manager.generate_outpaint(params(OUTPAINT_DEFAULTS,**{key:value}),Image.new('RGB',(32,32)))


def test_actual_default_zero_and_passthrough_do_not_construct_front(manager,monkeypatch):
    def forbidden(*a,**k):pytest.fail('inactive front constructed')
    monkeypatch.setattr('core.models.moss_image.commit_front.CommitFront',forbidden)
    source=Image.new('RGB',(32,32),(70,100,140));request=params(OUTPAINT_DEFAULTS)
    manager.generate_outpaint(request,source);assert request['moss_image_actual']['commit_front']['reason']=='disabled'
    other=params(OUTPAINT_DEFAULTS,outpaint_commit_strength=.5,denoising_strength=0.)
    manager.generate_outpaint(other,source);assert other['moss_image_actual']['commit_front']['reason']=='passthrough'


def test_public_png_db_commit_receipts(manager,store,monkeypatch):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings as app
    test_real_routes_save_every_image(manager,store,monkeypatch,'outpaint',False,
        guidance_override=dict(steps=6,outpaint_commit_strength=.5,outpaint_commit_near=.1,outpaint_commit_far=.4))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        record=saved['moss_image_actual']['commit_front'];assert record['applied'] and record['anchor_updates'] and record['image_index']==0
        assert row.to_dict()['parameters']['moss_image_actual']['commit_front']==record


def test_openapi_defaults_and_capability_match():
    import yaml
    from api.arch_capabilities import arch_supports_feature
    props=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['OutpaintRequest']['allOf'][1]['properties']
    for key,value in settings({}).items():assert props[key]['default']==OUTPAINT_DEFAULTS[key]==value
    assert arch_supports_feature('moss_image','outpaint_commit_front')
    assert not arch_supports_feature('anima','outpaint_commit_front')


@pytest.mark.parametrize('profile',['parent_hybrid','packed'])
@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','pndm'])
def test_real_lora_control_unet_convrot_streaming_with_bdr_and_ssc(tmp_path,monkeypatch,profile,sampler):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    from moss_image_generation_compile_test import fake_compiler
    from moss_image_boundary_relaxation_test import fake_state as bdr_state
    from moss_image_seam_structure_test import fake_state as ssc_state
    fake_compiler(monkeypatch)
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',bdr_state)
    monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',ssc_state)
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,'out',False,
        guidance_override=dict(steps=8,sampler=sampler,ancestral_seed=71,use_torch_compile=True,
            outpaint_resample_count=2,outpaint_jump_length=1,boundary_relax_strength=.3,seam_structure_strength=.3,
            outpaint_commit_strength=.5,outpaint_commit_near=.1,outpaint_commit_far=.4))


@pytest.mark.parametrize('scale,dtype',[(2,torch.float32),(8,torch.bfloat16),(16,torch.float32)])
def test_actual_normalized_codec_grid_with_commit_and_repaint(manager,scale,dtype):
    from moss_image_codec_boundary_test import equipped,codec
    parts=dict(manager.moss_image_components);parts['transformer']=equipped(scale,old=2,new=2,text_dim=parts['transformer'].config.text_dim)
    parts['vae']=codec(scale,channels=2).to(dtype=dtype)
    manager._install_moss_image(parts,model_id='aligned',source_type='test',source='test')
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=32,place_height=32,steps=6,denoising_strength=1.,
        outpaint_commit_strength=.5,outpaint_commit_near=.1,outpaint_commit_far=.4,outpaint_resample_count=2,outpaint_jump_length=1)
    result=manager.generate_outpaint(request,Image.new('RGB',(32,32),(70,100,140)))[0][0]
    record=request['moss_image_actual']['commit_front']
    assert result.size==(96,64) and record['applied'] and record['items'][0]['prepared']
    assert [row['index'] for row in record['anchor_updates']]==list(range(1,6))


@pytest.mark.parametrize('mode',['output','block','fbcache'])
def test_actual_cache_with_commit_repaint_and_preview_is_deterministic(manager,mode):
    from moss_image_cache_test import MODES
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=12,denoising_strength=1.,ancestral_seed=71,
        outpaint_commit_strength=.5,outpaint_commit_near=.1,outpaint_commit_far=.4,
        outpaint_resample_count=2,outpaint_jump_length=2,**MODES[mode])
    source=Image.new('RGB',(32,32),(70,100,140))
    baseline=manager.generate_outpaint(deepcopy(request),source)[0][0]
    actual=dict(request,outpaint_preview_unpinned_x0=True);frames=[]
    result=manager.generate_outpaint(actual,source,progress_callback=lambda *event:frames.append(event[2].clone()))[0][0]
    assert baseline.tobytes()==result.tobytes() and actual['moss_image_actual']['commit_front']['applied']
    assert len(frames)==actual['moss_image_actual']['outpaint_resampling']['planned_visits']


@pytest.mark.parametrize('failure',['cancel','nonfinite'])
def test_commit_failure_restores_components_and_next_request(manager,monkeypatch,failure):
    original=CommitFront.velocity
    def fail(self,*a,**k):
        result=original(self,*a,**k)
        if self.record['applied']:
            if failure=='cancel':manager.cancel_requested=True
            else:return torch.full_like(result,float('nan'))
        return result
    monkeypatch.setattr(CommitFront,'velocity',fail)
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=6,
        outpaint_commit_strength=.5,outpaint_commit_near=.1,outpaint_commit_far=.4)
    source=Image.new('RGB',(32,32),(70,100,140))
    with pytest.raises((ValueError,RuntimeError),match='cancelled|nonfinite'):manager.generate_outpaint(deepcopy(request),source)
    assert all(p.device.type=='cpu' for name in ('transformer','text_encoder','vae') for p in manager.moss_image_components[name].parameters())
    manager.cancel_requested=False;monkeypatch.setattr(CommitFront,'velocity',original)
    assert manager.generate_outpaint(request,source)[0]


def test_saved_mixed_batch_commit_status_is_per_image(manager,store,monkeypatch):
    import core.models.moss_image.commit_front as module
    original=module.CommitFront
    def only_first(options,source,mask,record,**kwargs):
        geometry=mask.clone();geometry[1:]=0
        return original(options,source,geometry,record,**kwargs)
    monkeypatch.setattr(module,'CommitFront',only_first)
    from api.moss_image_results import finish_moss_generation
    from database.models import GeneratedImage
    from config.settings import settings as app
    source=Image.new('RGB',(32,32),(70,100,140))
    request=params(OUTPAINT_DEFAULTS,batch_size=2,canvas_width=96,canvas_height=64,steps=6,
        outpaint_commit_strength=.5,outpaint_commit_near=.1,outpaint_commit_far=.4)
    images,seed,ancestral=manager.generate_outpaint(request,source)
    request.update(seed=seed,ancestral_seed=ancestral)
    finish_moss_generation(images,db=store,params=request,generation_type='outpaint',generation_id=None,
        model_info=manager.current_model_info,lora_configs=[],skip_gallery=False,source_image=source)
    rows=store.query(GeneratedImage).all();assert len(rows)==2
    for row in rows:
        actual=row.to_dict()['parameters']['moss_image_actual'];record=actual['commit_front']
        assert record['applied']==(actual['batch_index']==0) and record['batch_applied']
        with Image.open(Path(app.outputs_dir)/row.filename) as image:
            saved=json.loads(image.text['sushi_parameters'])['moss_image_actual']['commit_front']
            assert saved==record


@pytest.mark.parametrize('sampler',SAMPLERS)
def test_zero_strength_keeps_all_solver_results_and_calls_identical(sampler):
    actual,record,calls,_,_=run(sampler,'uniform',2,strength=0)
    expected,_,other,_,_=run(sampler,'uniform',2,enabled=False,strength=0)
    assert torch.equal(actual,expected) and calls==other and not record['anchor_updates']


@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','pndm'])
@pytest.mark.parametrize('fixed',[False,True])
def test_partial_edit_commit_clock_uses_full_grid_or_fixed_suffix(sampler,fixed):
    actual,record,calls,sampling,_=run(sampler,'uniform',2,edit_strength=.55,fixed=fixed)
    expected,_,other,_,_=run(sampler,'uniform',2,Independent,edit_strength=.55,fixed=fixed)
    torch.testing.assert_close(actual,expected,atol=1e-4,rtol=3e-5)
    start=sampling['start_index'];count=sampling['effective_steps'];total=len(sampling['sigmas'])-1
    expected_updates=[i for i in range(count) if (start+i)/total>=.1]
    assert [row['index'] for row in record['anchor_updates']]==expected_updates
    assert expected_updates[0]==(1 if fixed else 0) and len(calls)==len(other)


def test_inactive_commit_preferences_do_not_warn_on_other_architectures():
    from api.arch_capabilities import check_arch_capabilities
    request=dict(outpaint_commit_strength=0,outpaint_commit_near=.1,outpaint_commit_far=.4,outpaint_commit_distance=64.)
    inactive=check_arch_capabilities(request,'anima',defaults=OUTPAINT_DEFAULTS)
    assert not any('commitment front' in item['message'] for item in inactive)
    active=check_arch_capabilities(dict(request,outpaint_commit_strength=.5),'anima',defaults=OUTPAINT_DEFAULTS)
    assert sum('commitment front' in item['message'] for item in active)==1
