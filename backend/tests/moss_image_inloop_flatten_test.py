"""MOSS late-step pixel correction and native-flow history boundaries."""
import pytest
from moss_image_generation_backend_test import manager,params


def test_moss_advertises_inloop_flatten():
    from api.arch_capabilities import arch_supports_feature
    assert arch_supports_feature('moss_image','flatten_in_loop')


def test_enabled_executes_existing_pixel_flatten_on_last_step(manager,monkeypatch):
    from core.inference import inloop_flatten
    calls=[]
    def flatten(image,**kwargs):calls.append(image.shape);return image,True
    monkeypatch.setattr(inloop_flatten,'hard_flatten',flatten)
    values=params(flatten_in_loop=True,flatten_in_loop_last_steps=1)
    manager.generate_txt2img(values)
    assert calls==[(32,48,3)]
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from api.error_handlers import ValidationError
from api.param_defaults import GENERATION_DEFAULTS as D,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS
from core.models.moss_image import inloop_flatten as policy
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES
from moss_image_results_test import store


class Zero(torch.nn.Module):
    def __init__(self):
        super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None,None]
    def forward(self,value,*args,**kwargs):return SimpleNamespace(sample=torch.zeros_like(value))


class Correction:
    def __init__(self,tail=1,delta=.125):
        self.tail=tail;self.delta=delta;self.record=dict(history_resets=0,steps=[])
    def active(self,index,total):return index>=total-self.tail
    def correct(self,clean,index,total):
        row=dict(index=index,items=[dict(applied=True,batch_index=i) for i in range(clean.shape[0])])
        self.record['steps'].append(row)
        return clean+self.delta,row


def runtime_values(sampler,schedule,**changes):
    return dict(model=Zero(),scheduler=MOSSImageScheduler(),positive=torch.zeros(2,3,16),positive_mask=None,
        negative=None,negative_mask=None,height=32,width=48,steps=5,cfg=1.,
        generator=[torch.Generator().manual_seed(i) for i in [14,15]],
        ancestral_generator=[torch.Generator().manual_seed(i) for i in [71,72]],uncond_skip_layers=[],
        slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,
        cancel_check=lambda:None,**changes)


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('masked',[False,True])
def test_final_injection_matches_independent_delta_and_source_pin_oracle(sampler,schedule,masked):
    extra={}
    if masked:
        mask=torch.tensor([0.,.25,1.]).reshape(1,1,1,3).expand(2,1,2,3)
        source=torch.full((2,8,2,3),.7);before=source.clone()
        extra=dict(source=source,strength=.6,mask=mask)
    plain=sample_latents(**runtime_values(sampler,schedule,**extra))
    correction=Correction()
    actual=sample_latents(**runtime_values(sampler,schedule,flatten=correction,**extra))
    expected=plain.numpy().astype('float64')+.125*(mask.numpy() if masked else 1)
    np.testing.assert_allclose(actual.numpy(),expected,atol=2e-6,rtol=1e-6)
    assert correction.record['steps'][0]['source_weight']==1
    if masked:assert torch.equal(source,before) and torch.equal(actual[...,0],source[...,0])


@pytest.mark.parametrize('sampler',['euler','heun','ddim','dpm2','dpmpp_2m','unipc','lms','pndm'])
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_nonfinal_flow_delta_scales_clean_contribution_and_resets_history(sampler,schedule):
    scheduler=MOSSImageScheduler();correction=Correction(tail=2)
    values=runtime_values(sampler,schedule);values['scheduler']=scheduler
    plain=sample_latents(**runtime_values(sampler,schedule))
    actual=sample_latents(**values,flatten=correction)
    weight=1-float(scheduler.sigmas[-2])
    expected=plain.double()+.125*(1+weight)
    torch.testing.assert_close(actual.double(),expected,atol=3e-6,rtol=2e-6)
    assert correction.record['history_resets']==int(sampler in ['dpmpp_2m','unipc','lms','pndm'])
    assert [s['source_weight'] for s in correction.record['steps']]==pytest.approx([weight,1.],abs=torch.finfo(torch.float32).eps,rel=0)


@pytest.mark.parametrize('change',[dict(flatten_in_loop=1),dict(flatten_in_loop=None),dict(flatten_in_loop_last_steps=0),
 dict(flatten_in_loop_last_steps=17),dict(flatten_in_loop_last_steps=True),dict(flatten_in_loop_last_steps=1.5),
 dict(flatten_in_loop_min_region=.001),dict(flatten_in_loop_min_region=.6),dict(flatten_in_loop_min_region=float('nan')),
 dict(flatten_in_loop_min_region=True)])
def test_invalid_options_refuse_before_codec(manager,monkeypatch,change):
    from core.models.moss_image import conditioning
    monkeypatch.setattr(conditioning,'decode_latents',lambda *a:pytest.fail('codec decoded'))
    with pytest.raises(ValidationError,match='flatten_in_loop'):manager.generate_txt2img(params(**change))


def test_actual_pixel_helper_per_image_area_gate_and_exact_encode_input(manager,monkeypatch):
    from core.models.moss_image import conditioning
    from core.inference.inloop_flatten import hard_flatten
    h,w=32,48
    first=np.broadcast_to(np.linspace(.4,.42,w,dtype=np.float32)[None,:,None],(h,w,3)).copy()
    second=np.random.default_rng(91).random((h,w,3),dtype=np.float32)
    expected,hit=hard_flatten(first,min_region_frac=.02);assert hit
    _,hit=hard_flatten(second,min_region_frac=.02);assert not hit
    decoded=[first,second];encoded=[];vae=manager.moss_image_components['vae']
    def decode(vae,value):return torch.from_numpy(decoded.pop(0)).permute(2,0,1)[None]*2-1
    def encode(vae,pixels,**kwargs):encoded.append(pixels.clone());assert kwargs['sample'] is False;return torch.full((1,8,2,3),.9)
    monkeypatch.setattr(conditioning,'decode_latents',decode);monkeypatch.setattr(conditioning,'encode_images',encode)
    record=policy.describe(policy.settings(dict(flatten_in_loop=True)))
    control=policy.InLoopFlatten(vae,'cpu',lambda:None,lambda *a:pytest.fail(str(a)),record)
    clean=torch.full((2,8,2,3),.3);before=clean.clone();rng=torch.get_rng_state().clone()
    corrected,row=control.correct(clean,0,1)
    np.testing.assert_allclose(encoded[0].numpy(),(expected*2-1).transpose(2,0,1)[None],atol=2e-7)
    assert torch.equal(corrected[1],before[1]) and torch.equal(clean,before)
    assert record['decodes']==2 and record['encodes']==1 and record['applied']
    assert [item['applied'] for item in row['items']]==[True,False]
    assert row['items'][1]['reason']=='no_confident_region'
    assert torch.equal(rng,torch.get_rng_state()) and all(p.device.type=='cpu' for p in vae.parameters())


@pytest.mark.parametrize('failure',['decode','detect','encode','decode_nonfinite','detect_nonfinite','encode_nonfinite'])
def test_failures_skip_just_that_image_without_mutating_latents(manager,monkeypatch,failure):
    from core.models.moss_image import conditioning
    from core.inference import inloop_flatten
    warnings=[];vae=manager.moss_image_components['vae']
    def fail():raise RuntimeError('injected codec failure')
    monkeypatch.setattr(conditioning,'decode_latents',lambda *a:fail() if failure=='decode' else torch.full((1,3,32,48),float('nan') if failure=='decode_nonfinite' else 0.))
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda arr,**kw:fail() if failure=='detect' else (np.full_like(arr,np.nan) if failure=='detect_nonfinite' else arr,True))
    monkeypatch.setattr(conditioning,'encode_images',lambda *a,**kw:fail() if failure=='encode' else torch.full((1,8,2,3),float('nan') if failure=='encode_nonfinite' else .9))
    record=policy.describe(policy.settings(dict(flatten_in_loop=True)))
    controller=policy.InLoopFlatten(vae,'cpu',lambda:None,lambda *a:warnings.append(a),record)
    clean=torch.full((1,8,2,3),.3);before=clean.clone();actual,row=controller.correct(clean,0,1)
    assert actual is clean and torch.equal(clean,before) and not record['applied']
    assert row['items'][0]['reason']==failure.split('_')[0]+'_failed'
    assert len(warnings)==1 and warnings[0][1]=='moss_flatten_step_skipped'
    assert all(p.device.type=='cpu' for p in vae.parameters())


@pytest.mark.parametrize('mode',['output','block','fbcache'])
@pytest.mark.parametrize('sampler',['euler','dpmpp_2m','unipc','lms','pndm'])
def test_selected_steps_force_real_predictions_and_invalidate_old_history(monkeypatch,mode,sampler):
    from moss_image_cache_test import MODES
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.inference_cache import TrajectoryCache
    model,p,n=fixture();values=arguments(model,p,n);values.update(cfg=1.,steps=12,sampler=sampler)
    correction=Correction(tail=3);receipt={};calls=[];predict=TrajectoryCache.predict
    def check(self,*a,**kw):
        assert self.index<9
        calls.append(self.index)
        return predict(self,*a,**kw)
    monkeypatch.setattr(TrajectoryCache,'predict',check)
    actual=sample_latents(**values,flatten=correction,cache_params=MODES[mode],receipt=receipt)
    assert calls and torch.isfinite(actual).all()
    assert receipt['acceleration']['invalidations']==2
    assert [s['index'] for s in correction.record['steps']]==[9,10,11]
    assert correction.record['history_resets']==(0 if sampler=='euler' else 2)
    assert {row['step'] for row in receipt['guidance_trace'] if row['step']>=9}=={9,10,11}
    assert not any('forward' in layer.__dict__ or layer._forward_hooks for layer in model.layers)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('detected',[False,True])
def test_http_png_db_effective_state_and_no_confidence(manager,store,monkeypatch,mode,detected):
    from moss_image_results_test import test_real_routes_save_every_image
    from core.inference import inloop_flatten
    from config.settings import settings
    from database.models import GeneratedImage
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda a,**kw:(np.full_like(a,.6),detected))
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,
        guidance_override=dict(flatten_in_loop=True,flatten_in_loop_last_steps=1))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:
            actual=json.loads(image.text['sushi_parameters'])['moss_image_actual']['postprocessing']['flatten_in_loop']
            assert ('flatten_in_loop' in image.text)==detected
        assert actual['applied']==actual['batch_applied']==detected
        assert row.to_dict()['parameters']['moss_image_actual']['postprocessing']['flatten_in_loop']==actual
        assert actual['decodes']>=1 and actual['encodes']==(actual['decodes'] if detected else 0)


def test_mixed_batch_saved_status_is_image_specific(manager,store,monkeypatch):
    from moss_image_results_test import test_real_routes_save_every_image
    from core.inference import inloop_flatten
    from config.settings import settings
    from database.models import GeneratedImage
    calls=[];requests=[];generate=manager.generate_txt2img
    def flatten(a,**kw):calls.append(1);return np.full_like(a,.6),len(calls)%2==1
    def capture(values,**kw):requests.append(values);return generate(values,**kw)
    monkeypatch.setattr(inloop_flatten,'hard_flatten',flatten);monkeypatch.setattr(manager,'generate_txt2img',capture)
    test_real_routes_save_every_image(manager,store,monkeypatch,'txt2img',False,
        guidance_override=dict(flatten_in_loop=True,flatten_in_loop_last_steps=1))
    assert requests[0]['moss_image_actual']['postprocessing']['flatten_in_loop']['applied']
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:
            actual=json.loads(image.text['sushi_parameters'])['moss_image_actual']
            expected=actual['batch_index']==0
            assert actual['postprocessing']['flatten_in_loop']['applied']==expected
            assert actual['postprocessing']['flatten_in_loop']['batch_applied']
            assert ('flatten_in_loop' in image.text)==expected


@pytest.mark.parametrize('operation',['mask','out'])
@pytest.mark.parametrize('sampler',['euler','dpm2_a','pndm'])
def test_unet_adapters_control_streaming_compile_and_postprocessing_compose(tmp_path,monkeypatch,operation,sampler):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    from moss_image_generation_compile_test import fake_compiler
    from core.inference import inloop_flatten
    fake_compiler(monkeypatch)
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda a,**kw:(np.full_like(a,.6),True))
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'parent_hybrid',operation,False,
        guidance_override=dict(flatten_in_loop=True,flatten_in_loop_last_steps=2,use_torch_compile=True,
            sampler=sampler,ancestral_seed=71,vae_drift_correction=True,color_flatten_strength=30,inpaint_fill_mode='noise'))


@pytest.mark.parametrize('scale,dtype',[(2,torch.float32),(8,torch.bfloat16),(16,torch.float32),(16,torch.bfloat16)])
def test_swapped_normalized_codecs_use_actual_grid_and_preserve_source(manager,monkeypatch,scale,dtype):
    from moss_image_codec_boundary_test import equipped,codec
    from moss_image_drift_correction_test import patterned
    from core.inference import inloop_flatten
    parts=dict(manager.moss_image_components);parts['transformer']=equipped(scale,old=2,new=2,text_dim=parts['transformer'].config.text_dim)
    parts['vae']=codec(scale,2).to(dtype=dtype);manager._install_moss_image(parts,model_id='swap',source_type='test',source='test')
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda a,**kw:(np.full_like(a,.6),True))
    image=patterned();mask=Image.new('L',image.size,0);mask.paste(255,(32,0,64,32))
    values=params(INPAINT_DEFAULTS,width=64,height=32,steps=3,mask_blur=0,denoising_strength=.4,
        flatten_in_loop=True,flatten_in_loop_last_steps=2)
    images,_,_=manager.generate_inpaint(values,image,mask)
    assert np.array_equal(np.asarray(images[0])[:,:32],np.asarray(image)[:,:32])
    actual=values['moss_image_actual']['postprocessing']['flatten_in_loop']
    assert actual['applied'] and actual['decodes']==actual['encodes']==2


def test_passthrough_and_disabled_add_no_extra_codec_work(manager,monkeypatch):
    from core.inference import inloop_flatten
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda *a,**kw:pytest.fail('inactive effect executed'))
    first=manager.generate_txt2img(params())[0][0]
    second=manager.generate_txt2img(params(flatten_in_loop=False))[0][0]
    assert first.tobytes()==second.tobytes()
    values=params(IMG2IMG_DEFAULTS,flatten_in_loop=True,denoising_strength=0)
    manager.generate_img2img(values,Image.new('RGB',(48,32)))
    actual=values['moss_image_actual']['postprocessing']['flatten_in_loop']
    assert not actual['steps'] and not actual['decodes'] and not actual['applied']


def test_cancel_during_decode_propagates_and_releases_for_next_request(manager,monkeypatch):
    from core.models.moss_image import conditioning
    from core.inference import inloop_flatten
    decode=conditioning.decode_latents;calls=[]
    def cancel(vae,latents):
        calls.append(1);result=decode(vae,latents);manager.cancel_requested=True;return result
    monkeypatch.setattr(conditioning,'decode_latents',cancel)
    values=params(flatten_in_loop=True,flatten_in_loop_last_steps=1)
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_txt2img(values)
    assert len(calls)==1
    assert all(p.device.type=='cpu' for m in manager.moss_image_components.values() if hasattr(m,'parameters') for p in m.parameters())
    manager.cancel_requested=False;monkeypatch.setattr(conditioning,'decode_latents',decode)
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda a,**kw:(a,True))
    manager.generate_txt2img(params(flatten_in_loop=True))


def test_no_confidence_keeps_seeded_pixels_and_previews_exact(manager,monkeypatch):
    from core.inference import inloop_flatten
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda arr,**kw:(arr,False))
    events=[];reference=[]
    before=manager.generate_txt2img(params(ancestral_seed=71),progress_callback=lambda *a:reference.append(a[2].clone()))[0]
    after=manager.generate_txt2img(params(flatten_in_loop=True,ancestral_seed=71),progress_callback=lambda *a:events.append(a[2].clone()))[0]
    assert [i.tobytes() for i in before]==[i.tobytes() for i in after]
    assert all(torch.equal(a,b) for a,b in zip(events,reference))


def test_reference_guides_run_before_flatten_then_source_pins():
    from core.models.moss_image.reference_guide import PreparedGuide
    from moss_image_reference_guide_test import config
    guide=PreparedGuide(torch.full((2,8,2,3),.8),torch.zeros(2,8,2,3),config(strength=1.),(41,42))
    mask=torch.tensor([0.,1.,1.]).view(1,1,1,3).expand(2,1,2,3);source=torch.full((2,8,2,3),.2)
    correction=Correction()
    value=sample_latents(**runtime_values('euler','uniform',source=source,strength=.5,mask=mask,flatten=correction,reference_guides=[guide]))
    torch.testing.assert_close(value[...,1:],torch.full_like(value[...,1:],.925),atol=1e-7,rtol=0)
    assert torch.equal(value[...,0],source[...,0])


def test_real_aot_generation_composes_with_inloop_roundtrip(manager,monkeypatch):
    from moss_image_compile_test import backend
    from core.inference import inloop_flatten
    monkeypatch.setattr(inloop_flatten,'hard_flatten',lambda a,**kw:(np.full_like(a,.6),True))
    values=params(flatten_in_loop=True,flatten_in_loop_last_steps=1)
    expected=manager.generate_txt2img(deepcopy(values))[0]
    graphs,calls=backend(monkeypatch);values['use_torch_compile']=True
    actual=manager.generate_txt2img(values)[0]
    assert graphs and calls and values['moss_image_actual']['torch_compile']['applied']
    assert values['moss_image_actual']['postprocessing']['flatten_in_loop']['applied']
    assert [i.tobytes() for i in expected]==[i.tobytes() for i in actual]
    assert not torch.cuda.is_initialized()


def test_openapi_forms_bounds_and_capabilities_are_consistent():
    import inspect,yaml
    from api import routes
    keys=['flatten_in_loop','flatten_in_loop_last_steps','flatten_in_loop_min_region']
    for fn in [routes.generate_txt2img,routes.generate_img2img,routes.generate_inpaint,routes.generate_outpaint]:
        for key in keys:assert inspect.signature(fn).parameters[key].default.default==D[key]
    fields=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['GenerationParams']['properties']
    assert 'MOSS' in fields['flatten_in_loop']['description']
    for key in keys:assert fields[key]['default']==D[key]
    assert fields['flatten_in_loop_last_steps']['minimum']==1 and fields['flatten_in_loop_last_steps']['maximum']==16
    assert fields['flatten_in_loop_min_region']['minimum']==.005 and fields['flatten_in_loop_min_region']['maximum']==.5


@pytest.mark.parametrize('tail',[None,0,'omitted'])
def test_legacy_png_default_fallback_stays_compatible(store,tail):
    from utils.image_utils import save_image_with_metadata
    from config.settings import settings
    values=dict(prompt='legacy',seed=14,width=8,height=8,flatten_in_loop=True)
    if tail!='omitted':values['flatten_in_loop_last_steps']=tail
    filename=save_image_with_metadata(Image.new('RGB',(8,8)),values,output_filename='legacy.png')
    with Image.open(Path(settings.outputs_dir)/filename) as image:
        assert image.text['flatten_in_loop']=='true'
        assert image.text['flatten_in_loop_last_steps']==str(D['flatten_in_loop_last_steps'])
        assert image.text['flatten_in_loop_min_region']==str(D['flatten_in_loop_min_region'])
