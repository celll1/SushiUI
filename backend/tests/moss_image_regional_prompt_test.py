"""MOSS masked CFG context append, stage routing and public edit requests."""
import pytest
import numpy as np
from PIL import Image
from api.param_defaults import INPAINT_DEFAULTS
from moss_image_generation_backend_test import manager,params


def test_regional_prompt_has_an_explicit_capability_contract():
    from api.arch_capabilities import FEATURE_PARAMS,arch_supports_feature
    assert 'regional_prompt' in FEATURE_PARAMS
    assert arch_supports_feature('moss_image','regional_prompt')


def test_regional_positive_changes_repaint_pixels_and_keeps_source(manager):
    image=Image.new('RGB',(48,32),(50,90,130));mask=Image.new('L',image.size,0);mask.paste(255,(16,0,48,32))
    values=params(INPAINT_DEFAULTS,mask_blur=0,denoising_strength=.6,steps=3)
    baseline=manager.generate_inpaint(values.copy(),image,mask)[0][0]
    values.update(region_prompt='a cat cat cat',region_prompt_strength=1.)
    actual=manager.generate_inpaint(values,image,mask)[0][0]
    assert actual.crop((0,0,16,32)).tobytes()==image.crop((0,0,16,32)).tobytes()
    assert not np.array_equal(np.asarray(actual)[:,16:],np.asarray(baseline)[:,16:])
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import torch
from api.error_handlers import ValidationError
from api.param_defaults import GENERATION_DEFAULTS as D
from core.models.moss_image.regional_prompt import settings,describe,RegionalPrompt,append,compose
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES
from moss_image_results_test import store


def packet(side='both',batch=2,feather=0.,strength=.7):
    values=dict(region_prompt='regional' if side!='negative' else '',region_negative_prompt='bad' if side!='positive' else '',
        region_prompt_strength=strength,region_mask_feather=feather)
    options=settings(values);mask=torch.ones(batch,1,2,3);mask[...,0]=0
    record=describe(options,True);region=RegionalPrompt(options,mask,record)
    rows={}
    if side!='negative':rows.update(region_positive=torch.full((batch,2,16),.6),region_positive_mask=torch.ones(batch,2,dtype=torch.bool))
    if side!='positive':rows.update(region_negative=torch.full((batch,2,16),-.4),region_negative_mask=torch.ones(batch,2,dtype=torch.bool))
    region.bind(rows)
    return region


class ContextOracle(torch.nn.Module):
    def __init__(self):super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None,None];self.calls=[]
    def forward(self,value,time,text,mask=None,**kwargs):
        if mask is None:mask=torch.ones(text.shape[:2],dtype=torch.bool)
        target=(text.float()*mask[...,None]).sum((1,2))/(mask.sum(1)*text.shape[2])
        self.calls.append((text.clone(),mask.clone(),kwargs.get('skip_layers',())))
        return SimpleNamespace(sample=(value-target[:,None,None,None])/(time/1000))


def values(sampler='euler',schedule='uniform',cfg=3.,batch=2,**extra):
    source=torch.full((batch,8,2,3),-.3);mask=torch.ones(batch,1,2,3);mask[...,0]=0
    return dict(model=ContextOracle(),scheduler=MOSSImageScheduler(),positive=torch.full((batch,2,16),.2),positive_mask=None,
        negative=torch.full((batch,2,16),-.1),negative_mask=None,height=32,width=48,steps=4,cfg=cfg,
        generator=[torch.Generator().manual_seed(14+i) for i in range(batch)],
        ancestral_generator=[torch.Generator().manual_seed(71+i) for i in range(batch)],
        uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,source=source,strength=.6,mask=mask,
        sampler=sampler,schedule_type=schedule,cancel_check=lambda:None,**extra)


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('side',['positive','negative','both'])
def test_all_solvers_match_independent_spatial_clean_oracle(sampler,schedule,side):
    regional=packet(side,feather=.5);requested=values(sampler,schedule,regional=regional)
    actual=sample_latents(**requested)
    base=-.1+3*(.2-(-.1));positive=.2 if side=='negative' else .4;negative=-.1 if side=='positive' else -.25
    target=negative+3*(positive-negative)
    expected=base+.7*regional.mask.numpy().astype('float64')*(target-base)
    expected=np.broadcast_to(expected,(2,8,2,3)).copy();expected[...,0]=-.3
    np.testing.assert_allclose(actual.numpy(),expected,atol=4e-5,rtol=0)
    assert torch.equal(actual[...,0],requested['source'][...,0])
    assert regional.record['applied'] and regional.record['evaluations']>0


@pytest.mark.parametrize('scales',[[0.,1.,3.],[1.,1.,1.],[0.,0.,0.],[3.,3.,3.]])
@pytest.mark.parametrize('slg',[False,True])
def test_guidance_composition_matches_numpy_without_batch_coupling(scales,slg):
    gen=np.random.default_rng(91);c=gen.normal(size=(3,8,2,3)).astype('float32');n=gen.normal(size=c.shape).astype('float32');s=gen.normal(size=c.shape).astype('float32') if slg else None
    gain=np.asarray(scales,dtype='float64').reshape(3,1,1,1);expected=n.astype('float64')+gain*(c.astype('float64')-n)
    if slg:expected=np.where(gain==1,s,expected)+.7*(c.astype('float64')-s)
    actual=compose(torch.tensor(c),torch.tensor(n),None if s is None else torch.tensor(s),scales,.7)
    np.testing.assert_allclose(actual.numpy(),expected,atol=8e-7,rtol=2e-6)


@pytest.mark.parametrize('sigma',[0.,.5,2.,1e100])
def test_feather_matches_independent_replicate_gaussian_and_keeps_exact_zeros(sigma):
    region=packet(feather=sigma);mask=torch.ones(2,1,2,3);mask[...,0]=0
    if sigma==0:expected=mask.numpy()
    else:
        effective=min(sigma,3);radius=max(1,int(round(effective*3)));coords=np.arange(-radius,radius+1,dtype='float64')
        kernel=np.exp(-coords**2/(2*effective**2));kernel/=kernel.sum();expected=mask.numpy().astype('float64')
        for axis in [-1,-2]:
            pad=[(0,0)]*4;pad[axis]=(radius,radius);padded=np.pad(expected,pad,mode='edge')
            expected=np.apply_along_axis(lambda row:np.convolve(row,kernel,mode='valid'),axis,padded)
        expected*=mask.numpy()
    np.testing.assert_allclose(region.mask.numpy(),expected,atol=2e-7,rtol=2e-6)
    assert torch.count_nonzero(region.mask[...,0])==0
    assert region.record['feather_capped']==(sigma>3)


def test_caption_append_respects_padding_and_profile_sources():
    region=packet(batch=2);p=torch.randn(2,3,16);n=torch.randn(2,2,16)
    pm=torch.tensor([[True,False,True],[True,True,True]])
    rm=torch.tensor([[True,False],[True,True]]);extra=torch.randn(2,2,16)
    region.bind(dict(region_positive=extra,region_positive_mask=rm))
    (actual,mask),_=region.contexts(p,pm,n,None)
    assert torch.equal(actual,torch.cat((p,extra),1)) and torch.equal(mask,torch.cat((pm,rm),1))
    assert region.contexts(p,pm,n,None)[0][0] is actual
    assert len(region.record['contexts'])==1 and region._context_sources[0] is p
    replaced=p+.2;region.contexts(replaced,pm,n,None)
    assert len(region.record['contexts'])==2 and region._context_sources[0] is replaced


@pytest.mark.parametrize('change',[dict(region_prompt=None),dict(region_negative_prompt=4),dict(region_prompt_strength=-1),
 dict(region_prompt_strength=2.1),dict(region_prompt_strength=True),dict(region_prompt_strength=float('nan')),
 dict(region_prompt_method='bad'),dict(region_mask_feather=-.1),dict(region_mask_feather=True),dict(region_mask_feather=float('inf'))])
def test_bad_options_refuse_before_codec_and_text(manager,monkeypatch,change):
    from core.models.moss_image import conditioning
    monkeypatch.setattr(conditioning,'encode_images',lambda *a,**kw:pytest.fail('codec touched'))
    monkeypatch.setattr(conditioning,'encode_prompts',lambda *a,**kw:pytest.fail('text touched'))
    with pytest.raises(ValidationError,match='region'):manager.generate_inpaint(params(INPAINT_DEFAULTS,**change),Image.new('RGB',(48,32)),Image.new('L',(48,32),255))


@pytest.mark.parametrize('side',['positive','negative','both'])
@pytest.mark.parametrize('cfg',[0.,1.,3.])
def test_single_side_reuse_and_unit_cfg_cost(side,cfg):
    region=packet(side);request=values(cfg=cfg,regional=region);model=request['model'];sample_latents(**request)
    baseline=values(cfg=cfg);sample_latents(**baseline)
    per_step=(int(side!='negative')+int(side!='positive' and cfg!=1))
    assert region.record['evaluations']==4*per_step
    assert len(model.calls)==len(baseline['model'].calls)+4*per_step
    if side=='negative' and cfg==1:assert not region.record['applied']


@pytest.mark.parametrize('change',[dict(region_prompt=' '),dict(region_prompt='cat',region_prompt_strength=0)])
def test_inactive_options_preserve_encoded_roles_and_pixels(manager,monkeypatch,change):
    from core.models.moss_image import conditioning_timeline
    encode=conditioning_timeline.encode_prompts;calls=[]
    def capture(*a,**kw):calls.append(a[2]);return encode(*a,**kw)
    monkeypatch.setattr(conditioning_timeline,'encode_prompts',capture)
    image=Image.new('RGB',(48,32),(60,90,140));mask=Image.new('L',image.size,255)
    expected=manager.generate_inpaint(params(INPAINT_DEFAULTS),image,mask)[0]
    first=len(calls);actual=manager.generate_inpaint(params(INPAINT_DEFAULTS,**change),image,mask)[0]
    assert first==len(calls)-first and [i.tobytes() for i in actual]==[i.tobytes() for i in expected]


@pytest.mark.parametrize('kind',['constant','linear','quadratic','cosine','exponential','snr_based'])
def test_region_uses_main_cfg_scales_at_each_solver_stage(kind):
    region=packet();receipt={};request=values('heun',regional=region,receipt=receipt,
        guidance=dict(cfg_schedule_type=kind,cfg_schedule_min=1.,cfg_schedule_max=4.,cfg_rescale_snr_alpha=.4))
    actual=sample_latents(**request);assert torch.isfinite(actual).all()
    assert len(receipt['guidance_trace'])==len(region.record['stages'])
    for main,local in zip(receipt['guidance_trace'],region.record['stages']):
        assert (main['step'],main['stage'],main['sigma'],main['scales'])==(local['index'],local['stage'],local['sigma'],local['scales'])


@pytest.mark.parametrize('mode',['inpaint','outpaint'])
@pytest.mark.parametrize('method',['cfg','attention'])
def test_http_png_and_db_record_request_and_effective_method(manager,store,monkeypatch,mode,method):
    from moss_image_results_test import test_real_routes_save_every_image
    from config.settings import settings
    from database.models import GeneratedImage
    warnings=[];monkeypatch.setattr('api.generation_status.add_warning',lambda message,code:warnings.append(code))
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(
        region_prompt='a cat cat',region_negative_prompt='a',region_prompt_method=method,region_mask_feather=.5))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:
            saved=json.loads(image.text['sushi_parameters']);actual=saved['moss_image_actual']['regional_prompt']
        assert saved['region_prompt_method']==method and actual['effective_method']==method and actual['applied']
        assert (actual['evaluations']>0)==(method=='cfg')
        assert row.to_dict()['parameters']['moss_image_actual']['regional_prompt']==actual
    assert 'region_prompt_method_fallback' not in warnings


@pytest.mark.parametrize('operation',['mask','out'])
@pytest.mark.parametrize('sampler',['euler','dpm2_a','pndm'])
def test_unet_control_lora_streaming_cache_nag_and_postprocessing(tmp_path,monkeypatch,operation,sampler):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'parent_hybrid',operation,False,
        guidance_override=dict(region_prompt='a cat cat',region_negative_prompt='a',region_mask_feather=.5,
            sampler=sampler,ancestral_seed=71,nag_enable=True,nag_negative_prompt='bad',vae_drift_correction=True,
            flatten_in_loop=True,inpaint_fill_mode='noise'))


@pytest.mark.parametrize('mode',['output','block','fbcache'])
def test_region_cache_roles_are_separate_and_recover_after_cancellation(mode):
    from moss_image_cache_test import MODES
    from moss_image_runtime_test import fixture,arguments
    model,p,n=fixture();region=packet(batch=1);values_=arguments(model,p,n)
    source=torch.full((1,8,2,3),-.3);mask=torch.ones(1,1,2,3);mask[...,0]=0
    values_.update(source=source,strength=.6,mask=mask,steps=12,regional=region)
    receipt={};result=sample_latents(**values_,cache_params=MODES[mode],receipt=receipt)
    assert torch.isfinite(result).all() and region.record['evaluations']>0
    def stop(*a):raise RuntimeError('injected region cancel')
    with pytest.raises(RuntimeError,match='region cancel'):
        sample_latents(**dict(values_,scheduler=MOSSImageScheduler(),progress=stop),cache_params=MODES[mode])
    assert all('forward' not in layer.__dict__ and not layer._forward_hooks for layer in model.layers)


def test_aot_compile_real_regional_contexts_and_cleanup(manager,monkeypatch):
    from moss_image_compile_test import backend
    image=Image.new('RGB',(48,32),(50,90,130));mask=Image.new('L',image.size,255)
    values_=params(INPAINT_DEFAULTS,region_prompt='a cat cat',region_negative_prompt='a',steps=2)
    expected=manager.generate_inpaint(deepcopy(values_),image,mask)[0]
    graphs,calls=backend(monkeypatch);values_['use_torch_compile']=True
    actual=manager.generate_inpaint(values_,image,mask)[0]
    assert graphs and calls and values_['moss_image_actual']['torch_compile']['applied']
    for a,b in zip(actual,expected):assert np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).max()<=1
    assert not torch.cuda.is_initialized()

@pytest.mark.parametrize('operation',['mask','out'])
@pytest.mark.parametrize('profile',['parent_hybrid','packed'])
def test_ordered_independent_styles_and_guide_keep_region_roles_and_streaming(tmp_path,monkeypatch,operation,profile):
    import moss_image_generation_offload_test as helper
    from moss_image_advanced_style_test import test_advanced_control_lora_guide_parent_or_packed_streaming
    request=helper.request;seen=[];generate=helper.generate
    def regional_request(operation,extra,**kwargs):
        return request(operation,dict(extra,region_prompt='a cat cat',region_negative_prompt='a',region_mask_feather=.5),**kwargs)
    def capture(owner,operation,values,**kwargs):
        result=generate(owner,operation,values,**kwargs);seen.append(values['moss_image_actual']);return result
    monkeypatch.setattr(helper,'request',regional_request);monkeypatch.setattr(helper,'generate',capture)
    test_advanced_control_lora_guide_parent_or_packed_streaming(tmp_path,monkeypatch,operation,profile)
    assert all(row['regional_prompt']['applied'] and row['regional_prompt']['evaluations']>0 for row in seen)
    assert all(any(s['role'].startswith('region_') for s in row['sampling']['style_transfer']['steps']) for row in seen)


@pytest.mark.parametrize('failure',['error','cancel'])
def test_regional_forward_failure_restores_next_request(manager,monkeypatch,failure):
    model=manager.moss_image_components['transformer'];forward=model.forward;before={k:v.clone() for k,v in model.state_dict().items()}
    image=Image.new('RGB',(48,32),(50,90,130));mask=Image.new('L',image.size,255)
    request=params(INPAINT_DEFAULTS,region_prompt='a cat cat',region_negative_prompt='a',steps=3)
    expected=manager.generate_inpaint(deepcopy(request),image,mask)[0]
    def inject(value,time,text,*a,**kw):
        if text.shape[1]>8:
            if failure=='error':raise RuntimeError('injected regional failure')
            manager.cancel_requested=True
        return forward(value,time,text,*a,**kw)
    monkeypatch.setattr(model,'forward',inject)
    with pytest.raises(RuntimeError):manager.generate_inpaint(deepcopy(request),image,mask)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    assert all(p.device.type=='cpu' for name in ['transformer','text_encoder','vae'] for p in manager.moss_image_components[name].parameters())
    manager.cancel_requested=False;monkeypatch.setattr(model,'forward',forward)
    actual=manager.generate_inpaint(deepcopy(request),image,mask)[0]
    assert [i.tobytes() for i in actual]==[i.tobytes() for i in expected]


def test_qwen_adapter_window_updates_regional_context_with_same_independent_encoder_oracle(tmp_path,monkeypatch):
    from moss_image_text_timeline_test import trained
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    parts,path=trained(tmp_path);model,te=parts['transformer'],parts['text_encoder']
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='tiny',source_type='test',source=str(tmp_path/'base'))
    observed=[];contexts=RegionalPrompt.contexts
    def capture(self,*args):
        result=contexts(self,*args);observed.append(result[0][0].clone());return result
    monkeypatch.setattr(RegionalPrompt,'contexts',capture)
    config=[dict(path=str(path),step_range=[500,1000])]
    request=params(INPAINT_DEFAULTS,region_prompt='a cat cat',steps=4,loras=config,denoising_strength=.6)
    manager.generate_inpaint(request,Image.new('RGB',(48,32),(50,90,130)),Image.new('L',(48,32),255))
    assert request['moss_image_actual']['text_conditioning']['profiles']==2
    assert len(request['moss_image_actual']['regional_prompt']['contexts'])==2 and len(observed)==4
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,config,model,component(model),[text_component(te)])
    try:
        for index,actual in enumerate(observed):
            session.set_step(index,4)
            base=encode_prompts(te,parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=4096)[0]
            extra=encode_prompts(te,parts['tokenizer'],['a cat cat'],device='cpu',max_sequence_length=4096)[0]
            torch.testing.assert_close(actual,torch.cat((base,extra),1),atol=2e-6,rtol=2e-6)
    finally:session.release()


@pytest.mark.parametrize('scale,dtype',[(2,torch.float32),(8,torch.bfloat16),(16,torch.float32),(16,torch.bfloat16)])
def test_swapped_codec_regional_mask_uses_actual_grid(manager,scale,dtype):
    from moss_image_codec_boundary_test import equipped,codec
    parts=dict(manager.moss_image_components);parts['transformer']=equipped(scale,old=2,new=2,text_dim=parts['transformer'].config.text_dim)
    parts['vae']=codec(scale,2).to(dtype=dtype);manager._install_moss_image(parts,model_id='swap',source_type='test',source='test')
    image=Image.new('RGB',(64,32),(50,90,130));mask=Image.new('L',image.size,0);mask.paste(255,(32,0,64,32))
    request=params(INPAINT_DEFAULTS,width=64,height=32,steps=3,denoising_strength=.5,mask_blur=0,
        region_prompt='a cat cat',region_negative_prompt='a',region_mask_feather=.75)
    actual=manager.generate_inpaint(request,image,mask)[0][0]
    assert actual.crop((0,0,32,32)).tobytes()==image.crop((0,0,32,32)).tobytes()
    receipt=request['moss_image_actual']['regional_prompt'];assert receipt['applied']
    assert receipt['mask_shape']==[1,1,32//(2*scale),64//(2*scale)]


def test_batch_prefix_seed_replay_with_adaptive_cfg_region(manager):
    image=Image.new('RGB',(48,32),(50,90,130));mask=Image.new('L',image.size,255)
    request=params(INPAINT_DEFAULTS,region_prompt='a cat cat',region_negative_prompt='a',steps=3,batch_size=2,
        seed=14,ancestral_seed=71,sampler='euler_a',cfg_schedule_type='snr_based',cfg_rescale_snr_alpha=.4)
    batch=manager.generate_inpaint(deepcopy(request),image,mask)[0]
    for index in range(2):
        single=manager.generate_inpaint(dict(request,batch_size=1,seed=14+index,ancestral_seed=71+index),image,mask)[0][0]
        assert np.abs(np.asarray(single,dtype=np.int16)-np.asarray(batch[index],dtype=np.int16)).max()<=1


def test_public_region_defaults_spec_and_unsupported_arch_warnings():
    import inspect,yaml
    from api import routes
    from api.arch_capabilities import check_arch_capabilities
    keys=['region_prompt','region_negative_prompt','region_prompt_strength','region_prompt_method','region_mask_feather']
    for fn in [routes.generate_inpaint,routes.generate_outpaint]:
        for key in keys:assert inspect.signature(fn).parameters[key].default.default==D[key]
    text=Path('openapi.yaml').read_text(encoding='utf-8');yaml.safe_load(text)
    assert text.count('moss_image_actual.regional_prompt')==2
    assert any('region' in str(w).lower() for w in check_arch_capabilities(dict(region_prompt='cat'),'anima'))
    assert not check_arch_capabilities(dict(region_prompt='cat',region_prompt_strength=0),'anima')
    assert not check_arch_capabilities(dict(region_mask_feather=1.),'anima')
