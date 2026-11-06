"""Ordered guide math, native flow history reset and real Control/API paths."""
from copy import deepcopy
import base64
import json
import numpy as np
from PIL import Image
import pytest
import torch
from api.param_defaults import REFERENCE_GUIDE_DEFAULTS as D
from core.models.moss_image.reference_guide import GuideConfig,PreparedGuide,partition_entries,prepare,blend,noise_seed
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES


def entry(**changes):
    return dict(model_path='__reference_guide__',is_reference_guide=True,image=Image.new('RGB',(24,16),(40,90,160)),**changes)


def config(strength=.4,start=0,end=1000,index=0):
    return GuideConfig(Image.new('RGB',(24,16)),strength,start,end,index)


def test_partition_defaults_override_shared_control_decoder_values():
    raw=dict(model_path='__reference_guide__',is_reference_guide=True)
    controls,configs,guides=partition_entries([raw],[entry(strength=1.,start_step=0,end_step=1000)])
    assert not controls and not configs
    assert (guides[0].strength,guides[0].start,guides[0].end)==(D['strength'],D['start_step'],D['end_step'])
    ordinary=dict(model_path='control',image=Image.new('RGB',(8,8)))
    controls,configs,guides=partition_entries([{},raw,{}],[ordinary,entry(),ordinary])
    assert controls==[ordinary,ordinary] and configs==[{},{}] and guides[0].index==0


@pytest.mark.parametrize('changes',[dict(strength=-.1),dict(strength=2.1),dict(strength=True),dict(strength=float('nan')),
    dict(start_step=20.5),dict(start_step=900,end_step=800),dict(end_step=1001),dict(prompt='other'),
    dict(layer_weights={'GLOBAL':1.}),dict(is_lllite=True),dict(enable_preprocessor=True),dict(is_reference_guide='true')])
def test_invalid_guide_refuses_before_loading(changes):
    with pytest.raises(ValueError):partition_entries(None,[{**entry(),**changes}])


def test_missing_or_mismatched_images_and_style_refuse():
    with pytest.raises(ValueError,match='decoded'):partition_entries([dict(is_reference_guide=True)],[])
    with pytest.raises(ValueError,match='changed'):partition_entries([dict(is_reference_guide=False)],[entry()])
    with pytest.raises(ValueError,match='Style Transfer'):partition_entries([dict(is_style_transfer=True)],[])
    with pytest.raises(ValueError,match='decoded'):partition_entries(None,[{**entry(),'image':None}])


@pytest.mark.parametrize('index,total',[(0,1),(0,5),(1,5),(2,5),(4,5)])
def test_ordered_blend_and_inclusive_windows_match_numpy(index,total):
    state=torch.linspace(-1,1,48).reshape(1,8,2,3);clean=state*.7
    first=PreparedGuide(torch.full_like(state,.4),torch.full_like(state,-.2),config(.3,0,500,0),(13,))
    second=PreparedGuide(torch.full_like(state,-.7),torch.full_like(state,.6),config(1.2,250,1000,1),(17,))
    sigma=.25;left=state.numpy().copy();right=clean.numpy().copy();expected=[]
    for guide in (first,second):
        p=index/max(total-1,1)*1000
        if guide.config.start<=p<=guide.config.end:
            w=guide.config.strength;reference=(1-sigma)*guide.clean.numpy()+sigma*guide.noise.numpy()
            left=(1-w)*left+w*reference;right=(1-w)*right+w*guide.clean.numpy();expected.append(guide.config.index)
    actual,preview,active=blend(state,clean,[first,second],index=index,total=total,sigma=sigma)
    np.testing.assert_allclose(actual.numpy(),left,atol=2e-7,rtol=2e-7)
    np.testing.assert_allclose(preview.numpy(),right,atol=2e-7,rtol=2e-7)
    assert active==expected


def test_prepare_actual_codec_mode_seed_domains_and_batch_prefix(tmp_path):
    from moss_image_loader_test import saved_components
    vae=saved_components(tmp_path)['vae'];cfg=config();before=torch.get_rng_state().clone()
    def run(batch):return prepare(vae,[cfg],width=48,height=32,batch=batch,seed=47,channels=8,stride=16,device=torch.device('cpu'),cancel=lambda:None)
    single,first=run(1);batch,second=run(2)
    assert torch.equal(single[0].clean,batch[0].clean[:1]) and torch.equal(single[0].noise,batch[0].noise[:1])
    assert second[0]['noise_seeds']==[noise_seed(47,0),noise_seed(48,0)]
    assert first[0]['posterior']=='mode' and first[0]['clean_sha256']==second[0]['clean_sha256']
    assert torch.equal(before,torch.get_rng_state()) and all(value!=47 for value in first[0]['noise_seeds'])
    zero,meta=prepare(vae,[config(0)],width=48,height=32,batch=1,seed=47,channels=8,stride=16,device=torch.device('cpu'),cancel=lambda:None)
    assert not zero and not meta[0]['prepared'] and torch.equal(before,torch.get_rng_state())


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('partial',[False,True])
def test_all_solvers_guided_clean_oracle_and_masks(sampler,schedule,partial):
    from moss_image_sampling_test import Oracle
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.model import MOSSImageScheduler
    shape=(2,8,2,3);guide=PreparedGuide(torch.full(shape,.6),torch.randn(shape,generator=torch.Generator().manual_seed(31)),config(),(41,42))
    source=torch.full(shape,.2) if partial else None
    mask=torch.ones((2,1,2,3)) if partial else None
    if partial:mask[...,0]=0
    receipt={};previews=[];before=torch.get_rng_state().clone()
    result=sample_latents(Oracle().eval(),MOSSImageScheduler(),torch.zeros(2,1,16),None,negative=None,negative_mask=None,
        height=32,width=48,steps=5,cfg=1.,generator=[torch.Generator().manual_seed(i) for i in (10,20)],
        ancestral_generator=[torch.Generator().manual_seed(i) for i in (50,60)],uncond_skip_layers=[],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,
        source=source,strength=.6 if partial else None,mask=mask,reference_guides=[guide],receipt=receipt,
        progress=lambda i,n,x:previews.append(x.clone()),cancel_check=lambda:None)
    target=torch.full(shape,.42)
    if partial:target[...,0]=.2
    torch.testing.assert_close(result,target,atol=3e-5,rtol=0)
    torch.testing.assert_close(previews[-1],target,atol=3e-5,rtol=0)
    record=receipt['reference_guides'];count=receipt['effective_steps']
    assert record['steps'][-1]['progress']==1000 and record['steps'][-1]['next_sigma']==0
    assert record['history_resets']==(count-1 if sampler in ('dpmpp_2m','dpmpp_sde','unipc','lms','pndm') else 0)
    assert torch.equal(before,torch.get_rng_state())


@pytest.mark.parametrize('sampler',['euler','pndm','ddpm'])
@pytest.mark.parametrize('inactive',[False,True])
def test_zero_and_inactive_guides_are_exact_native_noops(sampler,inactive):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,p,n=fixture();values=arguments(model,p,n);values.update(sampler=sampler)
    guide=PreparedGuide(torch.full((1,8,2,3),.6),torch.zeros(1,8,2,3),config(.4,333,333) if inactive else config(0),(33,))
    expected=sample_latents(**values)
    actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),reference_guides=[guide])
    assert torch.equal(actual,expected)


@pytest.mark.parametrize('mode',['output','block','fbcache'])
def test_actual_cache_revision_and_cleanup_after_active_blends(mode):
    from moss_image_runtime_test import fixture,arguments
    from moss_image_cache_test import MODES
    from core.models.moss_image.runtime import sample_latents
    model,p,n=fixture();values=arguments(model,p,n);values.update(steps=12,sampler='pndm',cache_params=MODES[mode])
    before=deepcopy(model.state_dict());guide=PreparedGuide(torch.full((1,8,2,3),.6),torch.zeros(1,8,2,3),config(.3,250,750),(33,))
    receipt={};actual=sample_latents(**values,reference_guides=[guide],receipt=receipt)
    assert torch.isfinite(actual).all() and receipt['acceleration']['invalidations']>0
    assert receipt['reference_guides']['history_resets']>0
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    from core.models.moss_image.inference_cache import _ACTIVE
    assert _ACTIVE.get() is None


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('operation',['txt','img','mask','out'])
def test_production_control_lora_parent_streaming_with_guide(tmp_path,monkeypatch,sampler,operation):
    from moss_image_generation_offload_test import install,adapters,request,generate,cpu_transfers,assert_restored
    cpu_transfers(monkeypatch);torch.manual_seed(101)
    owner=install(tmp_path,'parent_hybrid');model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model);guide=entry(strength=.3,start_step=0,end_step=800)
    extra['controlnets'].append({key:value for key,value in guide.items() if key!='image'})
    extra['controlnet_images'].append(guide);extra.update(sampler=sampler,steps=3,ancestral_seed=71)
    before=deepcopy(model.state_dict());hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    resident=generate(owner,operation,request(operation,extra,enabled=False,pinned=False))
    values=request(operation,extra,enabled=True,pinned=False);streamed=generate(owner,operation,values)
    delta=np.abs(np.asarray(resident[0],dtype=np.int16)-np.asarray(streamed[0],dtype=np.int16));assert delta.max()<=1
    actual=values['moss_image_actual'];assert len(actual['controls'])==1 and len(actual['reference_guides'])==1
    assert actual['reference_guides'][0]['prepared'] and actual['sampling']['reference_guides']['steps'][0]['applied']==[0]
    assert_restored(owner,before,hooks)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_public_guide_routes_save_png_and_default_contract(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image,png
    from config.settings import settings
    from database.models import GeneratedImage
    from pathlib import Path
    image=Image.new('RGB',(24,16),(50,100,160))
    guide=dict(model_path='__reference_guide__',is_reference_guide=True,image_base64=base64.b64encode(png(image)).decode())
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(controlnets=json.dumps([guide])))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            actual=json.loads(picture.text['sushi_parameters'])['moss_image_actual']
        record=actual['reference_guides'][0]
        assert record['strength']==D['strength'] and record['end_step']==D['end_step'] and record['prepared']
        assert actual['sampling']['reference_guides']['steps'][0]['applied']==[0]


from moss_image_results_test import store
from moss_image_generation_backend_test import manager


@pytest.mark.parametrize('failure',['encode','cancel_encode','cancel_step'])
def test_guide_failure_restores_adapters_residency_and_next_generation(tmp_path,monkeypatch,failure):
    from moss_image_generation_offload_test import install,adapters,request,generate,cpu_transfers,assert_restored
    cpu_transfers(monkeypatch);owner=install(tmp_path,'parent_hybrid');model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model);guide=entry(strength=.3)
    extra['controlnets'].append({key:value for key,value in guide.items() if key!='image'})
    extra['controlnet_images'].append(guide)
    before=deepcopy(model.state_dict());hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    expected=generate(owner,'txt',request('txt',extra,enabled=False,pinned=False))
    vae=owner.moss_image_components['vae'];original=vae.encode
    def encode(*args,**kwargs):
        if failure=='encode':raise RuntimeError('injected guide encode error')
        result=original(*args,**kwargs);owner.cancel_requested=True;return result
    if failure!='cancel_step':monkeypatch.setattr(vae,'encode',encode)
    def cancel(*args):owner.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled|injected guide encode error'):
        generate(owner,'txt',request('txt',extra,enabled=True,pinned=False),progress_callback=cancel if failure=='cancel_step' else None)
    assert_restored(owner,before,hooks)
    assert all(p.device.type=='cpu' for name in ('vae','text_encoder') for p in owner.moss_image_components[name].parameters())
    owner.cancel_requested=False;monkeypatch.setattr(vae,'encode',original)
    actual=generate(owner,'txt',request('txt',extra,enabled=True,pinned=False))
    assert np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(expected[0],dtype=np.int16)).max()<=1


@pytest.mark.parametrize('packed',[False,True])
def test_actual_swapped_codec_hybrid_summary_guides(tmp_path,packed):
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from api.param_defaults import GENERATION_DEFAULTS
    source=aligned_source(tmp_path,existing=True,packed=packed,layout='hybrid',native_summary=True)
    components=load_components(source,torch_dtype=torch.float32)
    owner=DiffusionPipelineManager();owner.device='cpu'
    owner._install_moss_image(components,model_id='aligned',source_type='checkpoint',source=str(source))
    values=params(GENERATION_DEFAULTS,width=128,height=128,batch_size=2,steps=3,sampler='pndm',
        controlnet_images=[entry(strength=.3)])
    images,_,_=owner.generate_txt2img(values)
    assert len(images)==2 and all(image.size==(128,128) for image in images)
    actual=values['moss_image_actual'];guide=actual['reference_guides'][0]
    assert actual['codec_layout']['vae_channels']==3 and guide['latent_shape']==[2,12,4,4]
    assert guide['posterior']=='mode' and len(set(guide['noise_seeds']))==2
    assert actual['sampling']['reference_guides']['history_resets']>0
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_public_missing_guide_image_refuses_without_gallery(manager,store,monkeypatch,mode):
    import asyncio
    from contextlib import asynccontextmanager
    from pathlib import Path
    import httpx
    from fastapi import FastAPI
    from api import routes
    from api.error_handlers import register_error_handlers
    from config.settings import settings
    from database.models import GeneratedImage
    from core.gpu_coordinator import gpu_coordinator
    from moss_image_results_test import png
    monkeypatch.setattr(routes,'pipeline_manager',manager)
    @asynccontextmanager
    async def slot(**kwargs):yield
    monkeypatch.setattr(gpu_coordinator,'generation_slot',slot)
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1');register_error_handlers(app)
    app.dependency_overrides[routes.get_gallery_db]=lambda:store
    data=dict(prompt='cat',width='48',height='32',steps='2',seed='14',attention_type='normal',
        moss_image_options=json.dumps(dict(uncond_skip_layers=[1])),
        controlnets=json.dumps([dict(model_path='__reference_guide__',is_reference_guide=True)]))
    files={}
    if mode!='txt2img':files['image']=('source.png',png(Image.new('RGB',(48,32))),'image/png')
    if mode=='inpaint':files['mask']=('mask.png',png(Image.new('L',(48,32),255)),'image/png')
    if mode=='outpaint':data.update(canvas_width='80',canvas_height='48',place_x='16',place_y='0')
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post(f'/api/v1/generate/{mode}',data=data,files=files)
    response=asyncio.run(run())
    assert response.status_code==422 and response.json()['code']=='condition_image_missing'
    assert store.query(GeneratedImage).count()==0 and not list(Path(settings.outputs_dir).glob('*.png'))
    assert not torch.cuda.is_initialized()
