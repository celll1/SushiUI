"""Native cache math, branch lifetimes and exact disabled-path regression."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.inference_cache import TrajectoryCache,normalize
from core.models.moss_image.runtime import sample_latents
from moss_image_runtime_test import fixture,arguments


MODES={'output':dict(spectrum_enable=True,spectrum_feature_mode='output',spectrum_warmup_steps=2,spectrum_window_size=3,spectrum_flex_window=0.,spectrum_tail=0.),
    'block':dict(spectrum_enable=True,spectrum_feature_mode='block',spectrum_cache_branch=0,spectrum_warmup_steps=2,spectrum_window_size=3,spectrum_flex_window=0.,spectrum_tail=0.),
    'fbcache':dict(fbcache_enable=True,fbcache_threshold=1e9,fbcache_cache_branch=0,fbcache_warmup_steps=1)}


@pytest.mark.parametrize('options',[{},dict(spectrum_enable=False,fbcache_enable=False),dict(fbcache_enable=True,fbcache_threshold=0.),dict(spectrum_enable=True)])
def test_disabled_and_short_trajectories_remain_bitwise_native(options):
    model,p,n=fixture();values=arguments(model,p,n)
    plain=sample_latents(**values)
    values['generator']=torch.Generator().manual_seed(148);receipt={}
    actual=sample_latents(**values,cache_params=options,receipt=receipt)
    assert torch.equal(actual,plain) and receipt['acceleration']['effective_mode']=='off'


@pytest.mark.parametrize('mode',MODES)
def test_actual_joint_compute_counts_and_cleanup(mode):
    model,p,n=fixture();values=arguments(model,p,n);values.update(cfg=1.,steps=12)
    counts=[0]*len(model.layers);originals=[]
    for index,layer in enumerate(model.layers):
        original=layer.forward
        def spy(*args,_index=index,_original=original,**kwargs):counts[_index]+=1;return _original(*args,**kwargs)
        layer.forward=spy;originals.append(spy)
    receipt={};actual=sample_latents(**values,cache_params=MODES[mode],receipt=receipt)
    assert torch.isfinite(actual).all()
    stats=receipt['acceleration']
    if mode=='output':assert receipt['model_evaluations']<12 and stats['output_forecasts']>0
    elif mode=='block':assert counts[0]<12 and counts[1]==12 and stats['block_forecasts']>0
    else:assert counts[0]==12 and counts[1]==1 and stats['joint_cache_hits']==11
    assert all(layer.forward is original for layer,original in zip(model.layers,originals))
    assert all(not layer._forward_hooks for layer in model.layers)


def test_native_sigma_forecast_matches_independent_linear_trajectory():
    options=normalize(dict(MODES['output'],spectrum_m=2,spectrum_lam=0.,spectrum_w=1.,spectrum_max_cache=2),2)
    cache=TrajectoryCache(SimpleNamespace(training=False),12,options)
    sigmas=[1.,.96,.91,.85,.69,.55,.44,.32,.22,.1,.04,0.]
    forecasts=0
    for index,sigma in enumerate(sigmas):
        cache.step(index,None)
        expected=torch.tensor([1+2*(1-sigma),3-4*(1-sigma)])
        value,actual=cache.predict('positive',sigma,lambda:expected.clone())
        forecasts+=not actual
        torch.testing.assert_close(value,expected,atol=3e-6,rtol=3e-6)
    assert forecasts>0
    receipt={};cache.close(receipt);assert not cache.banks
    assert receipt['acceleration']['coordinate']=='1-native_flow_sigma'


@pytest.mark.parametrize('mode',MODES)
def test_context_revision_resets_caches_and_forces_real_eval(mode):
    model,p,n=fixture();values=arguments(model,p,n);values.update(cfg=1.,steps=12)
    receipt={};values['before_step']=lambda index,total:('changed' if index>=6 else 'initial')
    actual=sample_latents(**values,cache_params=MODES[mode],receipt=receipt)
    assert torch.isfinite(actual).all() and receipt['acceleration']['invalidations']==1


@pytest.mark.parametrize('mode',MODES)
def test_cancel_restores_methods_hooks_and_context(mode):
    model,p,n=fixture();values=arguments(model,p,n);values.update(steps=12)
    def stop(index,*args):
        if index==4:raise RuntimeError('injected cancellation')
    values['progress']=stop
    with pytest.raises(RuntimeError,match='injected cancellation'):sample_latents(**values,cache_params=MODES[mode])
    assert all('forward' not in layer.__dict__ and not layer._forward_hooks for layer in model.layers)
    values=arguments(model,p,n);plain=sample_latents(**values)
    model2,p2,n2=fixture();torch.testing.assert_close(plain,sample_latents(**arguments(model2,p2,n2)),rtol=0,atol=0)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('sampler',['euler','euler_a','heun','dpmpp_2m','dpmpp_sde','unipc','lms','dpm2','dpm2_a','ddim','ddpm','pndm'])
@pytest.mark.parametrize('schedule',['uniform','karras','exponential'])
def test_cfg_slg_masks_and_all_flow_solvers_keep_finite_outputs(mode,sampler,schedule):
    model,p,n=fixture();values=arguments(model,p,n)
    values.update(steps=12,sampler=sampler,schedule_type=schedule,slg_layers=[1],slg_scale=.5,slg_start=.2,slg_stop=.8)
    source=torch.randn(1,8,2,3);mask=torch.ones(1,1,2,3);mask[:,:,:,0]=0
    receipt={};actual=sample_latents(**values,source=source,strength=.8,mask=mask,cache_params=MODES[mode],receipt=receipt)
    assert torch.isfinite(actual).all() and torch.equal(actual[:,:,:,0],source[:,:,:,0])
    assert receipt['acceleration']['effective_mode']!='off'


@pytest.mark.parametrize('options',[dict(spectrum_enable=True,spectrum_m=0),dict(spectrum_enable=True,spectrum_lam=-1),
    dict(spectrum_enable=True,spectrum_w=float('nan')),dict(fbcache_enable=True,fbcache_threshold=-1),
    dict(fbcache_enable=True,fbcache_cache_branch=2),dict(spectrum_enable=True,spectrum_feature_mode='block',spectrum_cache_branch=2)])
def test_invalid_cache_options_refused(options):
    with pytest.raises(ValueError):normalize(options,2)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','gated','parent','hybrid','parent_hybrid','packed'])
def test_cache_profiles_variable_text_and_nag(tmp_path,profile,mode):
    from moss_image_generation_offload_test import install
    owner=install(tmp_path,profile);model=owner.moss_image_components['transformer'].eval()
    dim=model.config.text_dim
    positive=torch.randn(2,5,dim);negative=torch.randn(2,7,dim)
    pmask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    nmask=torch.tensor([[1,1,1,1,1,1,1],[1,1,0,0,0,0,0]],dtype=torch.bool)
    values=arguments(model,positive,negative)
    values.update(positive_mask=pmask,negative_mask=nmask,height=64,width=64,steps=12,slg_layers=[2],slg_scale=.5,
        nag={'nag_enable':True,'nag_scale':2.,'nag_sigma_end':0.},nag_negative=negative,nag_negative_mask=nmask)
    original={key:value.clone() for key,value in model.state_dict().items()}
    receipt={};actual=sample_latents(**values,cache_params=MODES[mode],receipt=receipt)
    assert actual.shape[0]==2 and torch.isfinite(actual).all()
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in original.items())
    assert all('forward' not in layer.__dict__ and not layer._forward_hooks for layer in model.layers)
    assert receipt['acceleration'][{'output':'output_forecasts','block':'block_forecasts','fbcache':'joint_cache_hits'}[mode]]>0


from moss_image_generation_backend_test import manager
from moss_image_results_test import store

@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_public_cached_routes_and_png_receipts(manager,store,monkeypatch,mode,operation):
    from moss_image_results_test import test_real_routes_save_every_image
    test_real_routes_save_every_image(manager,store,monkeypatch,operation,False,guidance_override={**MODES[mode],'steps':12})
    from database.models import GeneratedImage
    from config.settings import settings
    from PIL import Image
    from pathlib import Path
    import json
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            receipt=json.loads(picture.text['sushi_parameters'])['moss_image_actual']['sampling']['acceleration']
        assert receipt['effective_mode']==('fbcache' if mode=='fbcache' else 'spectrum_'+mode)
        assert receipt[{'output':'output_forecasts','block':'block_forecasts','fbcache':'joint_cache_hits'}[mode]]>0


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','gated','parent','hybrid','parent_hybrid','packed'])
def test_cpu_streaming_cache_matches_resident_with_adapters_control(tmp_path,monkeypatch,mode,profile):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,'mask',False,
        guidance_override={**MODES[mode],'steps':12})


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA caches')
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_cuda_caches_cfg_nag_and_heun(mode,dtype):
    model,p,n=fixture();model=model.to(device='cuda',dtype=dtype);p=p.to(device='cuda',dtype=dtype);n=n.to(device='cuda',dtype=dtype)
    values=arguments(model,p,n);values.update(steps=12,sampler='heun',slg_layers=[1],slg_scale=.5,
        nag={'nag_enable':True,'nag_scale':2.,'nag_sigma_end':0.},nag_negative=n)
    receipt={};actual=sample_latents(**values,cache_params=MODES[mode],receipt=receipt)
    assert torch.isfinite(actual).all()
    assert receipt['acceleration'][{'output':'output_forecasts','block':'block_forecasts','fbcache':'joint_cache_hits'}[mode]]>0
    assert all('forward' not in layer.__dict__ and not layer._forward_hooks for layer in model.layers)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA immutable streaming')
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','gated','parent','hybrid','parent_hybrid','packed'])
def test_cuda_cache_streaming_matches_resident(tmp_path,monkeypatch,mode,profile):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,'txt',False,cuda=True,
        guidance_override={**MODES[mode],'steps':12})


@pytest.mark.parametrize('mode',MODES)
def test_force_real_execution_is_bitwise_native(mode):
    model,p,n=fixture();values=arguments(model,p,n);values.update(steps=12)
    expected=sample_latents(**values)
    options=dict(MODES[mode])
    if mode=='fbcache':options['fbcache_warmup_steps']=99
    else:options['spectrum_flex_window']=1.
    values['generator']=torch.Generator().manual_seed(148)
    actual=sample_latents(**values,cache_params=options)
    assert torch.equal(actual,expected)


def test_spectrum_precedence_and_source_noop_report():
    model,p,n=fixture();values=arguments(model,p,n);values.update(steps=12)
    receipt={};sample_latents(**values,cache_params={**MODES['fbcache'],**MODES['output']},receipt=receipt)
    assert receipt['acceleration']['effective_mode']=='spectrum_output'
    assert receipt['acceleration']['spectrum_precedes_fbcache'] and receipt['acceleration']['joint_cache_hits']==0
    values['generator']=torch.Generator().manual_seed(148);source=torch.randn(1,8,2,3);receipt={}
    actual=sample_latents(**values,source=source,strength=0.,cache_params=MODES['fbcache'],receipt=receipt)
    assert torch.equal(actual,source) and receipt['acceleration']['disabled_reason']=='no_denoising'

@pytest.mark.parametrize('options',[{},dict(w_decay=2.,delta_cap=.8,max_cache=3)])
def test_shared_forecaster_default_coordinates_remain_bitwise_compatible(options):
    from core.inference.spectrum_forecaster import SpectrumForecaster
    legacy=SpectrumForecaster(20,**options);explicit=SpectrumForecaster(20,**options)
    for index in range(20):
        if legacy.is_anchor(index):
            value=torch.tensor([float(index*index),float(index+3)])
            legacy.record(index,value);explicit.record(index,value,coordinate=float(index))
        else:assert torch.equal(legacy.forecast(index),explicit.forecast(index,coordinate=float(index)))


def test_fbcache_reuses_complete_joint_residual_with_current_input():
    class Add(torch.nn.Module):
        def forward(self,value):return value+1
    class Double(torch.nn.Module):
        def forward(self,value):return value*2
    model=torch.nn.Module();model.layers=torch.nn.ModuleList([Add(),Double()]);model.eval()
    cache=TrajectoryCache(model,12,normalize(MODES['fbcache'],2))
    cache.role='positive';cache.step(0,None)
    first=torch.full((1,2,1),2.)
    actual=cache.joint(0,first,1,lambda:model.layers[1](model.layers[0](first)))
    assert torch.equal(actual,first*2+2)
    cache.step(1,None);current=first+5
    cached=cache.joint(0,current,1,lambda:model.layers[1](model.layers[0](current)))
    assert torch.equal(cached,current+(actual-first)) and not torch.equal(cached,current*2+2)
    assert cache.joint_hits==1 and not model.layers[0]._forward_hooks


@pytest.mark.parametrize('mode',MODES)
def test_exception_inside_joint_restores_hooks_and_methods(mode):
    model,p,n=fixture();values=arguments(model,p,n);values.update(steps=12)
    original=model.layers[1].forward
    def fail(*args,**kwargs):raise RuntimeError('joint failure')
    model.layers[1].forward=fail
    with pytest.raises(RuntimeError,match='joint failure'):
        sample_latents(**values,cache_params=MODES[mode])
    assert model.layers[1].forward is fail
    assert 'forward' not in model.layers[0].__dict__ and not model.layers[0]._forward_hooks
    model.layers[1].forward=original
    assert torch.isfinite(sample_latents(**arguments(model,p,n))).all()


@pytest.mark.parametrize('mode',['output','block'])
def test_nonfinite_forecast_falls_back_to_real_execution(mode,monkeypatch):
    from core.inference.spectrum_forecaster import SpectrumForecaster
    monkeypatch.setattr(SpectrumForecaster,'forecast',lambda self,*a,**k:torch.full(self._shape,float('nan'),dtype=self._dtype,device=self._device))
    model,p,n=fixture();values=arguments(model,p,n);values.update(steps=12);receipt={}
    actual=sample_latents(**values,cache_params=MODES[mode],receipt=receipt)
    assert torch.isfinite(actual).all() and receipt['acceleration']['forecast_fallbacks']>0


def test_control_activity_signature_tracks_real_window_boundaries():
    from core.models.moss_image.control import MossControlStack
    stack=object.__new__(MossControlStack)
    stack.entries=[dict(start=250,end=750,strength=1.),dict(start=0,end=1000,strength=0.)]
    signatures=[]
    for index in range(4):
        stack.set_step(index,4);signatures.append(stack.execution_signature())
    assert signatures==[(False,False),(True,False),(True,False),(False,False)]

@pytest.mark.parametrize('mode',MODES)
def test_production_adapter_and_control_windows_invalidate_caches(tmp_path,monkeypatch,mode):
    from moss_image_generation_offload_test import install,adapters,request,generate,cpu_transfers
    cpu_transfers(monkeypatch)
    owner=install(tmp_path,'native');model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model)
    extra['loras'][0]['step_range']=[250,750]
    for key in ('controlnets','controlnet_images'):
        extra[key][0].update(start_step=250,end_step=750)
    values=request('txt',extra,enabled=False,pinned=False);values.update(MODES[mode],steps=12)
    assert generate(owner,'txt',values)
    assert values['moss_image_actual']['sampling']['acceleration']['invalidations']==3
    assert not any(layer._forward_hooks for layer in model.layers)

def test_cache_api_defaults_and_openapi_schema_agree():
    import inspect
    import yaml
    from pathlib import Path
    from api import routes
    from api.param_defaults import GENERATION_DEFAULTS
    from core.models.moss_image.inference_cache import KEYS
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    properties=spec['components']['schemas']['GenerationParams']['properties']
    assert len(KEYS)==17
    for key in KEYS:
        assert properties[key]['default']==GENERATION_DEFAULTS[key]
        assert routes.GenerationParams.model_fields[key].default==GENERATION_DEFAULTS[key]
        for name in ('generate_txt2img','generate_img2img','generate_inpaint','generate_outpaint'):
            assert inspect.signature(getattr(routes,name)).parameters[key].default.default==GENERATION_DEFAULTS[key]

def test_skipped_fbcache_indicator_never_reuses_an_unobserved_residual():
    class Add(torch.nn.Module):
        def forward(self,value):return value+1
    model=torch.nn.Module();model.layers=torch.nn.ModuleList([Add(),Add()]);model.eval()
    cache=TrajectoryCache(model,12,normalize(dict(MODES['fbcache'],fbcache_cache_branch=1),2))
    cache.role='null'
    for index in range(12):
        cache.step(index,None);value=torch.full((1,2,1),float(index))
        actual=cache.joint(0,value,1,lambda:model.layers[0](value))
        assert torch.equal(actual,value+1)
    assert cache.joint_hits==0 and all(not layer._forward_hooks for layer in model.layers)
