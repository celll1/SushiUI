"""Global RoPE pairing, native joint K/V oracles and production style paths."""
from copy import deepcopy
import base64,json
import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F
from core.inference.reference_style import StyleTransferConfig,frequency_scale_vector
from core.models.moss_image.style_transfer import Frame,JointStyle,scope,_ACTIVE
from core.models.moss_image.style_generation import normalize,PreparedStyle,StyleExecutor,prepare_styles
from core.models.moss_image.reference_guide import GuideConfig,PreparedGuide
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES


def cfg(depth=2,**changes):
    return StyleTransferConfig(block_range=(0,depth-1),axes_dims=(4,)*4,rope_layout='global_rotate_half',**changes)


def prepared(shape=(1,8,2,3),**changes):
    clean=torch.full(shape,.4);noise=torch.linspace(-.8,.8,clean.numel()).reshape(shape)
    guide=PreparedGuide(clean,noise,GuideConfig(Image.new('RGB',(24,16)),1.,0,1000,0),(11,)*shape[0])
    return PreparedStyle(guide,cfg(**changes),0)


@pytest.mark.parametrize('width',[8,16,128])
@pytest.mark.parametrize('progress',[0.,.3,1.])
def test_global_frequency_matches_numpy_and_commutes_with_native_rotation(width,progress):
    from core.models.moss_image.vendor.pipeline_moss_image import _rotate,_RoPE
    high=1.04*(1-progress);low=1+.1*progress;bands=width//8
    curve=high+(low-high)*np.linspace(0,1,bands,dtype=np.float32)**2.5
    expected=np.tile(curve,8)
    actual=frequency_scale_vector(width,(width//4,)*4,high,low,2.5,torch.device('cpu'),torch.float32,rope_layout='global_rotate_half')
    np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=1e-7)
    q=torch.randn(1,9,2,width);rope=_RoPE(width,10000.)(2,3,3,'cpu')
    torch.testing.assert_close(_rotate(q*actual,rope),_rotate(q,rope)*actual,atol=5e-7,rtol=1e-6)


def adain(a,b):
    correction=0 if a.shape[1]==1 else 1
    return (a-a.mean(1,keepdim=True))/(a.std(1,keepdim=True,correction=correction)+1e-6)*(b.std(1,keepdim=True,correction=correction)+1e-6)+b.mean(1,keepdim=True)


@pytest.mark.parametrize('nag',[False,True])
@pytest.mark.parametrize('count',[1,6])
def test_image_only_injection_matches_independent_sdpa_and_masks_nag_negative(nag,count):
    from core.models.moss_image.nag import JointNAG
    torch.manual_seed(19);prefix=5;batch=2 if nag else 1
    q,k,v=[torch.randn(batch,2,count+prefix,16) for _ in range(3)]
    rq,rk,rv=[torch.randn(1,2,count+prefix,16) for _ in range(3)]
    config=cfg(ref_k_strength=.7,adain_strength=.3,value_mode='ref_raw')
    store={};capture=Frame('capture',[(store,config)],.2)
    capture.apply(0,prefix,rq,rk,rv,None)
    mask=JointNAG((3,5),2.,3.5,.25).mask(q.transpose(1,2)) if nag else None
    frame=Frame('inject',[(store,config)],.2);frame.combine_mode='stack'
    aq,ak,av,am=frame.apply(0,prefix,q,k,v,mask)
    bq,bk,bv=[x.transpose(1,2).clone() for x in (q,k,v)]
    rrq,rrk,rrv=[x.transpose(1,2)[:,:count] for x in (rq,rk,rv)]
    bq[:1,:count]=.7*bq[:1,:count]+.3*adain(bq[:1,:count],rrq)
    bk[:1,:count]=.7*bk[:1,:count]+.3*adain(bk[:1,:count],rrk)
    curve=torch.tensor(np.tile(1.04*.8+(1.02-1.04*.8)*np.linspace(0,1,2)**2.5,8),dtype=k.dtype)
    extra_k=torch.zeros(batch,count,2,16);extra_v=extra_k.clone()
    extra_k[:1]=rrk*curve*.7;extra_v[:1]=rrv
    bk=torch.cat((bk,extra_k),1);bv=torch.cat((bv,extra_v),1)
    bm=torch.ones(batch,1,1,count+prefix,dtype=torch.bool) if mask is None else mask
    ext=torch.zeros(batch,1,1,count,dtype=torch.bool);ext[:1]=True;bm=torch.cat((bm,ext),-1)
    torch.testing.assert_close(aq,bq.transpose(1,2),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(ak,bk.transpose(1,2),atol=1e-6,rtol=1e-6)
    assert torch.equal(av,bv.transpose(1,2)) and torch.equal(am,bm)
    actual=F.scaled_dot_product_attention(aq,ak,av,attn_mask=am)
    expected=F.scaled_dot_product_attention(bq.transpose(1,2),bk.transpose(1,2),bv.transpose(1,2),attn_mask=bm)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    assert torch.equal(aq[:,:,:count+prefix][:,:,count:],q[:,:,count:])
    if nag:
        original=F.scaled_dot_product_attention(q[1:],k[1:],v[1:],attn_mask=mask[1:])
        torch.testing.assert_close(actual[1:],original,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('profile',['native','gated','parent','hybrid','parent_hybrid','packed'])
@pytest.mark.parametrize('nag',[False,True])
def test_actual_capture_injection_per_grid_visit_and_unequal_caption_cleanup(tmp_path,profile,nag):
    from moss_image_generation_offload_test import install
    torch.manual_seed(29);owner=install(tmp_path,profile);model=owner.moss_image_components['transformer']
    state=deepcopy(model.state_dict());config=cfg(depth=len(model.layers));width=model.config.dim//model.config.num_heads;config.axes_dims=(width//4,)*4
    x=torch.randn(2,8,4,4);text=torch.randn(2,5,model.config.text_dim);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    extra={} if not nag else dict(nag=dict(negative=torch.randn(2,7,model.config.text_dim),mask=torch.ones(2,7,dtype=torch.bool),options=dict(scale=2.,tau=3.5,alpha=.25)))
    args=dict(timestep=torch.tensor(600.),encoder_hidden_states=text,encoder_attention_mask=mask,**extra)
    stores=[{} for _ in range(2)];capture=[Frame('capture',[(store,config)],.2) for store in stores]
    with torch.no_grad():
        baseline=model(x,**args).sample
        with scope(model,capture):model(x*.4,**args)
        injection=[Frame('inject',[(store,config)],.2) for store in stores]
        for frame in injection:frame.combine_mode='stack'
        with scope(model,injection):actual=model(x,**args).sample
        after=model(x,**args).sample
    assert all(stores) and torch.isfinite(actual).all() and not torch.equal(actual,baseline)
    assert torch.equal(after,baseline) and _ACTIVE.get() is None
    if profile in ('gated','parent','hybrid','parent_hybrid'):assert len({key[1] for key in stores[0]})>1
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('combine',['stack','common_concept'])
def test_all_sampler_stages_multi_reference_are_finite_seeded_and_effective(sampler,schedule,combine):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,p,n=fixture();values=arguments(model,p,n);values.update(sampler=sampler,schedule_type=schedule)
    styles=[prepared(),prepared(ref_k_strength=.2,adain_strength=.2)]
    styles[1].reference.clean.add_(.2);styles[1].reference.noise.neg_()
    receipt={};before=torch.get_rng_state().clone()
    actual=sample_latents(**values,styles=styles,style_combine_mode=combine,receipt=receipt)
    again=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=styles,style_combine_mode=combine)
    baseline=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)))
    assert torch.equal(actual,again) and torch.isfinite(actual).all() and not torch.equal(actual,baseline)
    assert receipt['style_transfer']['capture_evaluations']>0
    assert all(row['role'] in ('positive','slg') for row in receipt['style_transfer']['steps'])
    assert torch.equal(before,torch.get_rng_state()) and _ACTIVE.get() is None


@pytest.mark.parametrize('changes',[dict(ref_k_strength=True),dict(ref_k_strength=float('nan')),dict(adain_strength=1.2),dict(end_step=1.5),dict(start_step=900,end_step=800),dict(block_range='bad'),dict(block_range='0-99'),dict(rope_offset=2**31),dict(late_release=1.2),dict(style_guidance_scale=-1.),dict(value_mode='other')])
def test_style_options_refuse_invalid_or_unimplemented(changes):
    from moss_image_runtime_test import fixture
    model,_,_=fixture()
    with pytest.raises(ValueError):normalize([dict(image=Image.new('RGB',(16,16)),**changes)],model)


@pytest.mark.parametrize('sampler',['euler','pndm','ddpm'])
@pytest.mark.parametrize('inactive',[False,True])
def test_zero_or_inactive_style_preserves_native_output_and_global_rng(sampler,inactive):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,p,n=fixture();values=arguments(model,p,n);values.update(sampler=sampler)
    style=prepared(start_step=333,end_step=333) if inactive else prepared(ref_k_strength=0.,adain_strength=0.)
    expected=sample_latents(**values)
    actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=[style])
    assert torch.equal(expected,actual) and _ACTIVE.get() is None


@pytest.mark.parametrize('operation',['txt','img','mask','out'])
@pytest.mark.parametrize('profile',['native','parent_hybrid','packed'])
def test_production_control_lora_guide_and_style_streaming(tmp_path,monkeypatch,operation,profile):
    from moss_image_generation_offload_test import install,adapters,request,generate,cpu_transfers,assert_restored
    cpu_transfers(monkeypatch);torch.manual_seed(41);owner=install(tmp_path,profile);model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model);guide=dict(image=Image.new('RGB',(24,16),(30,100,80)),is_reference_guide=True,strength=.2)
    extra['controlnet_images'].append(guide);extra['controlnets'].append({key:value for key,value in guide.items() if key!='image'})
    extra.update(style_transfers=[dict(image=Image.new('RGB',(24,16),(100,40,150)),ref_k_strength=.3,adain_strength=.2)],sampler='pndm',steps=3)
    before=deepcopy(model.state_dict());hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    expected=generate(owner,operation,request(operation,extra,enabled=False,pinned=False))
    values=request(operation,extra,enabled=True,pinned=False);actual=generate(owner,operation,values)
    assert np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(expected[0],dtype=np.int16)).max()<=1
    receipt=values['moss_image_actual'];assert receipt['styles'][0]['prepared'] and len(receipt['controls'])==1 and receipt['reference_guides'][0]['prepared']
    assert receipt['sampling']['style_transfer']['capture_evaluations']>0
    assert_restored(owner,before,hooks);assert _ACTIVE.get() is None


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_public_style_routes_save_identity_options_and_actual_capture_counts(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image,png
    from config.settings import settings
    from database.models import GeneratedImage
    from pathlib import Path
    style=dict(model_path='__style_transfer__',is_style_transfer=True,image_base64=base64.b64encode(png(Image.new('RGB',(24,16),(120,40,160)))).decode())
    style['style_combine_mode']='common_concept'
    guide=dict(style,model_path='__reference_guide__',is_style_transfer=False,is_reference_guide=True,strength=.2)
    second=dict(style,strength=.3,image_base64=base64.b64encode(png(Image.new('RGB',(24,16),(40,130,90)))).decode())
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(controlnets=json.dumps([style,guide,second])))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:actual=json.loads(picture.text['sushi_parameters'])['moss_image_actual']
        assert actual['styles'][0]['prepared'] and actual['styles'][0]['noise_domain']=='moss-style-transfer-v1'
        assert actual['styles'][0]['config']['rope_layout']=='global_rotate_half'
        assert actual['sampling']['style_transfer']['capture_evaluations']>0
        assert len(actual['styles'])==2 and actual['reference_guides'][0]['prepared']
        assert all(record['captures']==2 for record in actual['sampling']['style_transfer']['steps'])
        assert actual['sampling']['style_transfer']['combine_mode']=='common_concept'
        assert all(len(record['blocks'])==2 for record in actual['sampling']['style_transfer']['steps'])


from moss_image_results_test import store
from moss_image_generation_backend_test import manager


@pytest.mark.parametrize('mode',['output','block','fbcache'])
@pytest.mark.parametrize('partial',[False,True])
def test_cache_bypass_keeps_active_style_exact_and_invalidates_window_transitions(mode,partial):
    from moss_image_runtime_test import fixture,arguments
    from moss_image_cache_test import MODES
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.inference_cache import _ACTIVE as cache
    model,p,n=fixture();values=arguments(model,p,n)
    values.update(steps=12,cfg=1.,sampler='pndm')
    if partial:values.update(source=torch.full((1,8,2,3),.2),strength=.7,mask=torch.ones(1,1,2,3))
    style=prepared(start_step=0,end_step=1000)
    expected=sample_latents(**values,styles=[style])
    receipt={};actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148),cache_params=MODES[mode]),styles=[style],receipt=receipt)
    assert torch.equal(actual,expected) and receipt['acceleration']['joint_cache_hits']==0 and receipt['acceleration']['output_forecasts']==0
    assert receipt['style_transfer']['cache_policy']=='bypass_active_positive_calls'
    receipt={};window=prepared(start_step=250,end_step=750)
    sample_latents(**dict(values,generator=torch.Generator().manual_seed(148),cache_params=MODES[mode]),styles=[window],receipt=receipt)
    assert receipt['acceleration']['invalidations']>=2 and cache.get() is None and _ACTIVE.get() is None


@pytest.mark.parametrize('failure',['capture','inject','cancel'])
def test_style_scope_store_cleanup_and_adapter_residency_after_failure(tmp_path,monkeypatch,failure):
    from moss_image_generation_offload_test import install,adapters,request,generate,cpu_transfers,assert_restored
    cpu_transfers(monkeypatch);owner=install(tmp_path,'parent_hybrid');model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model);extra['style_transfers']=[dict(image=Image.new('RGB',(24,16),(70,110,30)),ref_k_strength=.4,adain_strength=.3)]
    before=deepcopy(model.state_dict());hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    expected=generate(owner,'txt',request('txt',extra,enabled=False,pinned=False))
    original=Frame.apply;observed=[]
    def apply(self,*args,**kwargs):
        observed.extend(store for store,_ in self.refs)
        if self.mode==failure:raise RuntimeError('injected style failure')
        result=original(self,*args,**kwargs)
        if failure=='cancel':owner.cancel_requested=True
        return result
    monkeypatch.setattr(Frame,'apply',apply)
    with pytest.raises(RuntimeError,match='injected style failure|cancelled'):
        generate(owner,'txt',request('txt',extra,enabled=True,pinned=False))
    assert _ACTIVE.get() is None and all(not store for store in observed)
    assert_restored(owner,before,hooks)
    owner.cancel_requested=False;monkeypatch.setattr(Frame,'apply',original)
    actual=generate(owner,'txt',request('txt',extra,enabled=True,pinned=False))
    assert np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(expected[0],dtype=np.int16)).max()<=1


@pytest.mark.parametrize('packed',[False,True])
def test_active_swapped_codec_hybrid_summary_style_batch(tmp_path,packed):
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from api.param_defaults import GENERATION_DEFAULTS
    source=aligned_source(tmp_path,existing=True,packed=packed,layout='hybrid',native_summary=True)
    components=load_components(source,torch_dtype=torch.float32)
    owner=DiffusionPipelineManager();owner.device='cpu'
    owner._install_moss_image(components,model_id='aligned',source_type='checkpoint',source=str(source))
    values=params(GENERATION_DEFAULTS,width=128,height=128,batch_size=2,steps=3,sampler='heun',
        style_transfers=[dict(image=Image.new('RGB',(24,16),(80,30,140)),ref_k_strength=.4,adain_strength=.2)])
    images,_,_=owner.generate_txt2img(values)
    assert len(images)==2 and values['moss_image_actual']['styles'][0]['latent_shape']==[2,12,4,4]
    assert values['moss_image_actual']['sampling']['style_transfer']['capture_evaluations']>0
    assert _ACTIVE.get() is None and not torch.cuda.is_initialized()


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_native_style_bf16_and_query_chunking_preserve_predictions(dtype):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.attention import install_attention
    model,p,n=fixture();model.to(dtype);values=arguments(model,p,n);style=prepared()
    expected=sample_latents(**values,styles=[style])
    install_attention(model,'normal',training=False,query_chunk_tokens=2)
    actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=[style])
    torch.testing.assert_close(actual,expected,atol=.03 if dtype==torch.bfloat16 else 2e-6,rtol=.01 if dtype==torch.bfloat16 else 1e-6)
    assert torch.isfinite(actual).all() and _ACTIVE.get() is None


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('bad',['missing','offset'])
def test_public_invalid_style_refuses_without_files_or_gallery(manager,store,monkeypatch,mode,bad):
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
    style=dict(model_path='__style_transfer__',is_style_transfer=True)
    if bad=='offset':style.update(image_base64=base64.b64encode(png(Image.new('RGB',(24,16)))).decode(),style_rope_offset=1.5)
    data=dict(prompt='cat',width='48',height='32',steps='2',seed='14',attention_type='normal',
        moss_image_options=json.dumps(dict(uncond_skip_layers=[1])),controlnets=json.dumps([style]))
    files={}
    if mode!='txt2img':files['image']=('source.png',png(Image.new('RGB',(48,32))),'image/png')
    if mode=='inpaint':files['mask']=('mask.png',png(Image.new('L',(48,32),255)),'image/png')
    if mode=='outpaint':data.update(canvas_width='80',canvas_height='48',place_x='16',place_y='0')
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post(f'/api/v1/generate/{mode}',data=data,files=files)
    response=asyncio.run(run())
    assert response.status_code==(422 if bad=='missing' else 400),response.text
    assert store.query(GeneratedImage).count()==0 and not list(Path(settings.outputs_dir).glob('*.png'))
    assert _ACTIVE.get() is None and not torch.cuda.is_initialized()


@pytest.mark.parametrize('sampler',['heun','pndm'])
def test_actual_capture_uses_stage_sigma_and_positive_slg_nag_conditioning(monkeypatch,sampler):
    from moss_image_runtime_test import fixture,arguments
    from core.models.moss_image.runtime import sample_latents
    model,p,n=fixture();values=arguments(model,p,n);style=prepared()
    values.update(sampler=sampler,slg_layers=[1],slg_scale=.2,nag=dict(nag_enable=True,nag_scale=2.),nag_negative=n,nag_negative_mask=None)
    observed=[];original=StyleExecutor.predict
    def predict(self,forward,reference,**kwargs):
        def capture(state):
            sigma=kwargs['sigma'];expected=(1-sigma)*style.reference.clean+sigma*style.reference.noise
            assert torch.equal(state,expected)
            observed.append((kwargs['role'],kwargs['stage'],float(sigma)))
            return reference(state)
        return original(self,forward,capture,**kwargs)
    monkeypatch.setattr(StyleExecutor,'predict',predict)
    receipt={};sample_latents(**values,styles=[style],receipt=receipt)
    assert {role for role,_,_ in observed}=={'positive','slg'}
    assert {stage for _,stage,_ in observed}>={'predictor'} and any(stage!='predictor' for _,stage,_ in observed)
    assert receipt['style_transfer']['capture_evaluations']==len(observed) and receipt['nag']['paired_evaluations']>0
    assert _ACTIVE.get() is None


def test_style_preparation_domains_batch_replay_and_zero_encode(manager,monkeypatch):
    from core.models.moss_image.reference_guide import prepare as guide_prepare
    vae=manager.moss_image_components['vae'];model=manager.moss_image_components['transformer']
    image=Image.new('RGB',(24,16),(90,110,40));entries=normalize([dict(image=image)],model)
    values=dict(width=48,height=32,seed=17,channels=8,stride=16,device=torch.device('cpu'),cancel=lambda:None)
    rng=torch.get_rng_state().clone()
    batch,meta=prepare_styles(vae,entries,batch=2,**values)
    for index in range(2):
        one,_=prepare_styles(vae,entries,batch=1,**dict(values,seed=17+index))
        assert torch.equal(one[0].reference.clean,batch[0].reference.clean[index:index+1])
        assert torch.equal(one[0].reference.noise,batch[0].reference.noise[index:index+1])
    guide,_=guide_prepare(vae,[GuideConfig(image,1.,0,1000,0)],batch=2,**values)
    assert torch.equal(guide[0].clean,batch[0].reference.clean) and not torch.equal(guide[0].noise,batch[0].reference.noise)
    assert meta[0]['config']['ref_k_strength']==.75 and meta[0]['posterior']=='mode'
    def fail(*a,**k):raise AssertionError('zero style must not encode')
    monkeypatch.setattr(vae,'encode',fail)
    zero=normalize([dict(image=image,ref_k_strength=0.,adain_strength=0.)],model)
    skipped,meta=prepare_styles(vae,zero,batch=2,**values)
    assert not skipped and not meta[0]['prepared'] and torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('kind',['native','parent_hybrid'])
def test_style_local_refiner_uses_active_backbone_and_restores_model(kind):
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.residual_unet import restore_topology
    from core.models.moss_image.runtime import sample_latents
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.codec_artifact import native_metadata
    from moss_image_local_refiner_test import codec
    from moss_image_local_refiner_grid_test import equip,topology
    from moss_image_native_test import CONFIG
    from moss_image_runtime_test import arguments
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).eval()
    if kind!='native':restore_topology(model,topology(model,kind))
    branch=equip(model,read_vae_declaration(native_metadata(codec())));branch.eval()
    model.local_refiner_training_mode='joint'
    with torch.no_grad():branch.out.weight.normal_(std=.01)
    p=torch.randn(1,5,16);n=torch.randn(1,3,16);values=arguments(model,p,n);values.update(height=64,width=96,steps=3,sampler='heun')
    style=prepared((1,8,4,6),depth=4)
    before=deepcopy(model.state_dict());baseline=sample_latents(**values)
    actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=[style])
    assert torch.isfinite(actual).all() and not torch.equal(actual,baseline)
    assert _ACTIVE.get() is None and all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
