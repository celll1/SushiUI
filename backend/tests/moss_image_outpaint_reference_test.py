"""Known-image B3 attention oracles, phase restriction and real generation wiring."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from PIL import Image
from api.param_defaults import OUTPAINT_DEFAULTS
from core.models.moss_image.outpaint_reference import settings,describe,OutpaintReference,Frame,JointReference,Package,attend,_ACTIVE
from core.models.moss_image.model import MOSSImageTransformer
from core.block_ops.modules import SpatialOperator
from moss_image_native_test import CONFIG
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


@pytest.mark.parametrize('kind',['none','boolean','additive'])
@pytest.mark.parametrize('chunk',[0,1,3])
def test_multiple_reference_groups_match_independent_numpy(kind,chunk):
    rng=np.random.default_rng(51);b,h,qc,kc,d=2,2,7,5,4
    q,k,v=[rng.normal(size=(b,h,n,d)).astype('float32') for n in (qc,kc,kc)]
    extras=[];expected_keys=[k];expected_values=[v];biases=[]
    base=np.zeros((b,1,1,kc),'float32')
    if kind=='boolean':base[1,...,-1]=-np.inf
    if kind=='additive':base[0,...,-2:]=np.log(.4)
    biases.append(np.broadcast_to(base,(b,1,qc,kc)))
    for count in [3,2]:
        rk,rv=[rng.normal(size=(b,h,count,d)).astype('float32') for _ in range(2)]
        weight=np.array([[0,.2,1,.7,0,1.5,0],[0,0,0,0,0,0,0]],'float32')
        valid=np.ones((b,count),bool);valid[0,-1]=False
        extras.append((torch.tensor(rk),torch.tensor(rv),torch.tensor(weight),torch.tensor(valid)))
        expected_keys.append(rk);expected_values.append(rv)
        allowed=(weight[:,None,:,None]>0)&valid[:,None,None,:]
        biases.append(np.where(allowed,np.log(np.maximum(weight[:,None,:,None],1e-38)),-np.inf))
    keys=np.concatenate(expected_keys,-2);values=np.concatenate(expected_values,-2)
    score=q@keys.swapaxes(-1,-2)/np.sqrt(d)+np.concatenate(biases,-1)
    score-=score.max(-1,keepdims=True);prob=np.exp(score);prob/=prob.sum(-1,keepdims=True)
    mask=None if kind=='none' else torch.tensor(np.isfinite(base)) if kind=='boolean' else torch.tensor(base)
    actual=attend(*map(torch.tensor,(q,k,v)),extras,mask,query_chunk_tokens=chunk)
    np.testing.assert_allclose(actual.numpy(),prob@values,atol=8e-7,rtol=3e-6)


@pytest.mark.parametrize('factor',[2,3,4])
@pytest.mark.parametrize('origin',[(0,0),(1,2)])
def test_reference_phase_rows_select_only_global_matching_known_positions(factor,origin):
    h,w=5,7;positions=torch.tensor([0,2,8,16,23,30,34]);k=torch.arange(len(positions)*8).reshape(1,2,len(positions),4).float();v=-k
    mask=torch.ones(1,1,h,w);mask.view(-1)[positions]=0;seen=[]
    package=Package(k,v,positions,mask,2,(h,w,3,origin),.5,lambda:seen.append(True))
    rk,rv,weights,valid=package.phases(factor)
    for phase in range(factor*factor):
        chosen=[i for i,p in enumerate(positions.tolist()) if ((p//w+origin[0])%factor)*factor+(p%w+origin[1])%factor==phase]
        assert valid[phase].sum()==len(chosen)
        torch.testing.assert_close(rk[phase,:,:len(chosen)],k[0,:,chosen]*.5)
        torch.testing.assert_close(rv[phase,:,:len(chosen)],v[0,:,chosen])
    assert not torch.any(valid[factor*factor:]) and not torch.any(weights[factor*factor:]) and seen


@pytest.mark.parametrize('kind',['native','packed_attention','cnn_attention','phase_cnn_attention'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_same_block_keeps_caption_and_known_queries_while_capturing_only_known_image_keys(kind,dtype):
    torch.manual_seed(53);model=MOSSImageTransformer(**CONFIG).eval().to(dtype)
    h,w,prefix=4,6,3;source=torch.zeros(1,8,h,w);mask=torch.ones(1,1,h,w);mask[...,:3]=0
    options=settings(dict(outpaint_reference_strength=.6));record=describe(options);owner=OutpaintReference(options,model,source,mask,record)
    block=model.layers[1]
    if kind!='native':block.add_module('spatial_operator',SpatialOperator(32,dict(kind=kind,factor=2,rank=4)).to(dtype))
    x=torch.randn(1,h*w+prefix,32,dtype=dtype);reference=x*.7+.1;mod=torch.randn(1,6,32,dtype=dtype);rope=model.rope(h,w,prefix,'cpu').to(dtype)
    stores=[{}];capture=Frame(owner,'capture',stores,index=2,stage='test',role='positive',sigma=.5)
    inject=Frame(owner,'inject',stores,index=2,stage='test',role='positive',sigma=.5);grid=(h,w,prefix,(0,0))
    with torch.no_grad():
        block(reference,rope,mod,attention_context=JointReference(capture,0,mask,None,prefix),operator_grid=grid)
        baseline=block(x,rope,mod,operator_grid=grid)
        actual=block(x,rope,mod,attention_context=JointReference(inject,0,mask,None,prefix),operator_grid=grid)
    for key,(k,v,positions) in stores[0].items():
        assert len(positions)==12 and k.device.type==v.device.type=='cpu' and not torch.any(mask.view(-1)[positions])
        assert k.shape[-2]==12 and prefix==key[3]
    tolerance=2e-6 if dtype==torch.float32 else .03
    torch.testing.assert_close(actual[:,h*w:],baseline[:,h*w:],atol=tolerance,rtol=tolerance)
    known=mask.flatten()==0
    torch.testing.assert_close(actual[:,:h*w][:,known],baseline[:,:h*w][:,known],atol=tolerance,rtol=tolerance)
    assert not torch.equal(actual[:,:h*w][:,~known],baseline[:,:h*w][:,~known]) and record['applied']


@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','pndm'])
@pytest.mark.parametrize('nag',[False,True])
def test_real_manager_positive_only_reference_evaluation_receipts(manager,sampler,nag):
    source=Image.new('RGB',(48,32),(70,100,140))
    values=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,mask_blur=0,
        steps=6,denoising_strength=1.,sampler=sampler,ancestral_seed=71,outpaint_reference_strength=.6,
        nag_enable=nag,nag_scale=2.,nag_negative_prompt='a cat a cat a cat a cat')
    rng=torch.get_rng_state().clone();images,_,_=manager.generate_outpaint(values,source)
    actual=values['moss_image_actual'];record=actual['outpaint_reference']
    assert images and record['applied'] and record['capture_evaluations']==record['target_evaluations']>0
    assert all(step['role']=='positive' and step['block']>=1 for step in record['stages'])
    assert record['peak_captured_host_bytes']>0 and _ACTIVE.get() is None
    assert actual['sampling']['model_evaluations']>=2*record['capture_evaluations']
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('value',[-.1,1.1,True,float('nan')])
def test_invalid_strength_refuses_before_codec(manager,monkeypatch,value):
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',lambda *a,**k:pytest.fail('codec ran'))
    with pytest.raises(Exception,match='MOSS outpaint_reference_strength'):manager.generate_outpaint(params(OUTPAINT_DEFAULTS,outpaint_reference_strength=value),Image.new('RGB',(32,32)))


def test_disabled_and_passthrough_do_not_construct_reference(manager,monkeypatch):
    def forbidden(*a,**k):pytest.fail('inactive reference constructed')
    monkeypatch.setattr('core.models.moss_image.outpaint_reference.OutpaintReference',forbidden)
    source=Image.new('RGB',(32,32))
    for values in [params(OUTPAINT_DEFAULTS),params(OUTPAINT_DEFAULTS,denoising_strength=0.,outpaint_reference_strength=.5)]:
        manager.generate_outpaint(values,source)
        assert not values['moss_image_actual']['outpaint_reference']['capture_evaluations']


def test_public_http_png_db_reference_receipt(manager,store,monkeypatch):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings as app
    test_real_routes_save_every_image(manager,store,monkeypatch,'outpaint',False,
        guidance_override=dict(steps=6,outpaint_reference_strength=.5,mask_blur=0))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        record=saved['moss_image_actual']['outpaint_reference'];assert record['applied'] and record['image_index']==0
        assert row.to_dict()['parameters']['moss_image_actual']['outpaint_reference']==record


def test_openapi_defaults_and_capabilities_match():
    import yaml
    from api.arch_capabilities import arch_supports_feature
    props=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['OutpaintRequest']['allOf'][1]['properties']
    assert settings({})['outpaint_reference_strength']==props['outpaint_reference_strength']['default']==OUTPAINT_DEFAULTS['outpaint_reference_strength']
    assert arch_supports_feature('moss_image','outpaint_reference') and not arch_supports_feature('anima','outpaint_reference')


from core.models.moss_image.sampling import SAMPLERS,SCHEDULES


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_all_solvers_keep_known_pixels_and_report_exact_added_forward_count(manager,sampler,schedule):
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,mask_blur=0,
        steps=6,denoising_strength=1.,sampler=sampler,schedule_type=schedule,ancestral_seed=71,
        outpaint_paste_feather_px=0,outpaint_seam_fix=False)
    source=Image.new('RGB',(48,32),(70,100,140));calls=[];model=manager.moss_image_components['transformer']
    hook=model.register_forward_pre_hook(lambda *a:calls.append(1))
    try:
        baseline=manager.generate_outpaint(deepcopy(request),source)[0][0];count=len(calls);calls.clear()
        active=dict(request,outpaint_reference_strength=.6);result=manager.generate_outpaint(active,source)[0][0]
    finally:hook.remove()
    record=active['moss_image_actual']['outpaint_reference'];sampling=active['moss_image_actual']['sampling']
    assert len(calls)==sampling['model_evaluations']==count+record['capture_evaluations']
    assert record['applied'] and result.crop((0,0,48,32)).tobytes()==source.tobytes()
    assert result.tobytes()!=baseline.tobytes()


@pytest.mark.parametrize('profile',['native','parent_hybrid','packed'])
@pytest.mark.parametrize('kind',['packed_attention','cnn_attention','phase_cnn_attention'])
def test_real_operator_unet_convrot_nag_regional_and_repaint_compose(tmp_path,profile,kind):
    from moss_image_generation_offload_test import install
    from core.block_ops.ports import install as operators
    owner=install(tmp_path,profile);owner.device='cpu';model=owner.moss_image_components['transformer']
    specifications=[dict(block=len(model.layers)//2,kind=kind,factor=2,rank=4)]
    if profile=='packed':
        from safetensors.torch import save_file
        from core.models.moss_image.conversion import convert_shard
        from core.models.moss_image.model import load_transformer
        from core.models.moss_image.residual_unet import native_config,model_topology_metadata
        config=native_config(model);dense=MOSSImageTransformer(**config)
        operators(dense,'moss_image',specifications)
        floating=tmp_path/'operator-floating.safetensors';packed=tmp_path/'operator-packed.safetensors'
        save_file(dense.state_dict(),str(floating),metadata=dict(model_type='moss_image',moss_image_config=json.dumps(config),**model_topology_metadata(dense)))
        convert_shard(floating,packed,config,expected_keys=dense.state_dict(),provenance=dict(test=True))
        parts=dict(owner.moss_image_components);parts['transformer']=load_transformer(packed,dtype=torch.float32)
        owner._install_moss_image(parts,model_id='operator-packed',source_type='checkpoint',source=str(packed))
    else:operators(model,'moss_image',specifications)
    request=params(OUTPAINT_DEFAULTS,canvas_width=128,canvas_height=128,place_width=64,place_height=64,
        steps=6,denoising_strength=1.,mask_blur=0,outpaint_reference_strength=.6,outpaint_resample_count=2,outpaint_jump_length=1,
        nag_enable=True,nag_scale=2.,nag_negative_prompt='a cat a cat a cat a cat',region_prompt='a cat cat',region_prompt_method='attention',ancestral_seed=71)
    images,_,_=owner.generate_outpaint(request,Image.new('RGB',(64,64),(70,100,140)))
    actual=request['moss_image_actual'];reference=actual['outpaint_reference']
    assert images and reference['applied'] and actual['regional_prompt']['applied'] and actual['outpaint_resampling']['applied']
    assert reference['capture_evaluations']>0 and _ACTIVE.get() is None


@pytest.mark.parametrize('independent',[False,True])
@pytest.mark.parametrize('method',['cfg','attention'])
@pytest.mark.parametrize('nag',[False,True])
def test_style_regional_nag_capture_scopes_and_actual_evaluation_counts(manager,monkeypatch,independent,method,nag):
    import core.models.moss_image.style_transfer as style
    import core.models.moss_image.regional_attention as regional
    original=Frame.reference;seen=[]
    def reference(frame,*args,**kwargs):
        if frame.mode=='capture':assert style._ACTIVE.get() is None and regional._ACTIVE.get() is None;seen.append(1)
        return original(frame,*args,**kwargs)
    monkeypatch.setattr(Frame,'reference',reference)
    calls=[];hook=manager.moss_image_components['transformer'].register_forward_pre_hook(lambda *a:calls.append(1))
    config=dict(image=Image.new('RGB',(32,32),(120,60,150)),ref_k_strength=.3,adain_strength=.2)
    if independent:config['style_guidance_scale']=.7
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,steps=6,mask_blur=0,
        denoising_strength=1.,outpaint_reference_strength=.5,style_transfers=[config],
        region_prompt='a cat cat',region_prompt_method=method,nag_enable=nag,nag_scale=2.,nag_negative_prompt='a cat a cat a cat')
    request['moss_image_options'].update(slg_layers=[1],slg_scale=.2)
    try:images,_,_=manager.generate_outpaint(request,Image.new('RGB',(48,32),(70,100,140)))
    finally:hook.remove()
    actual=request['moss_image_actual'];assert images and seen and actual['outpaint_reference']['applied']
    assert actual['sampling']['model_evaluations']==len(calls)
    assert style._ACTIVE.get() is regional._ACTIVE.get() is _ACTIVE.get() is None
    if independent:assert 'positive_base' in {row['role'] for row in actual['outpaint_reference']['stages']}


@pytest.mark.parametrize('profile',['parent_hybrid','packed'])
@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','pndm'])
def test_streaming_lora_control_and_all_clean_corrections_with_repaint(tmp_path,monkeypatch,profile,sampler):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    from moss_image_generation_compile_test import fake_compiler
    from moss_image_boundary_relaxation_test import fake_state as bdr
    from moss_image_seam_structure_test import fake_state as ssc
    fake_compiler(monkeypatch)
    monkeypatch.setattr('core.inference.custom_sampling._bdr_precompute',bdr);monkeypatch.setattr('core.inference.custom_sampling._ssc_precompute',ssc)
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,'out',False,
        guidance_override=dict(steps=6,sampler=sampler,ancestral_seed=71,use_torch_compile=True,
            outpaint_reference_strength=.5,outpaint_resample_count=2,outpaint_jump_length=1,
            outpaint_commit_strength=.3,outpaint_commit_near=.1,outpaint_commit_far=.4,
            boundary_relax_strength=.3,seam_structure_strength=.3))


@pytest.mark.parametrize('failure',['capture','target','cancel'])
def test_failure_restores_all_contexts_and_next_request(manager,monkeypatch,failure):
    import core.models.moss_image.style_transfer as style
    import core.models.moss_image.regional_attention as regional
    import core.models.moss_image.inference_cache as caches
    model=manager.moss_image_components['transformer'];original=model.layers[1].forward
    def broken(*a,**k):
        frame=_ACTIVE.get()
        if frame is not None and frame.mode==('capture' if failure=='capture' else 'inject'):
            if failure=='cancel':manager.cancel_requested=True
            else:raise RuntimeError('reference failure')
        return original(*a,**k)
    monkeypatch.setattr(model.layers[1],'forward',broken)
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,steps=6,mask_blur=0,
        denoising_strength=1.,outpaint_reference_strength=.5,region_prompt='cat',region_prompt_method='attention')
    source=Image.new('RGB',(48,32),(70,100,140))
    with pytest.raises(RuntimeError,match='reference failure|cancelled'):manager.generate_outpaint(deepcopy(request),source)
    assert _ACTIVE.get() is style._ACTIVE.get() is regional._ACTIVE.get() is caches._ACTIVE.get() is None
    assert all(p.device.type=='cpu' for name in ('transformer','vae','text_encoder') for p in manager.moss_image_components[name].parameters())
    monkeypatch.setattr(model.layers[1],'forward',original);manager.cancel_requested=False
    assert manager.generate_outpaint(request,source)[0]


def test_noise_matched_reference_composite_is_independent_and_draws_no_rng():
    import core.models.moss_image.style_transfer as style
    import core.models.moss_image.regional_attention as regional
    import core.models.moss_image.inference_cache as cache
    model=MOSSImageTransformer(**CONFIG).eval();source=torch.linspace(-1,1,192).reshape(1,8,4,6)
    mask=torch.ones(1,1,4,6);mask[...,:2]=0;mask[...,2]=.25
    noise=torch.cos(source);value=torch.sin(source);options=settings(dict(outpaint_reference_strength=.5));owner=OutpaintReference(options,model,source,mask,describe(options));owner.prepare(noise)
    seen=[];rng=torch.get_rng_state().clone();sentinel=object();st=style._ACTIVE.set(sentinel);rt=regional._ACTIVE.set(sentinel);ct=cache._ACTIVE.set(sentinel)
    def capture(composite):
        assert style._ACTIVE.get() is regional._ACTIVE.get() is cache._ACTIVE.get() is None
        assert _ACTIVE.get().mode=='capture';seen.append(composite.clone());return composite
    try:
        with torch.no_grad():owner.predict(lambda:value,capture,value,.4,index=2,total=6,stage='test',role='positive')
        assert style._ACTIVE.get() is regional._ACTIVE.get() is cache._ACTIVE.get() is sentinel
    finally:cache._ACTIVE.reset(ct);regional._ACTIVE.reset(rt);style._ACTIVE.reset(st)
    expected=(1-mask.numpy())*(.6*source.numpy()+.4*noise.numpy())+mask.numpy()*value.numpy()
    np.testing.assert_allclose(seen[0].numpy(),expected,atol=2e-7,rtol=2e-7)
    assert torch.equal(rng,torch.get_rng_state()) and _ACTIVE.get() is None


def test_capture_excludes_fractional_generated_caption_and_nag_negative_tokens():
    model=MOSSImageTransformer(**CONFIG).eval();source=torch.zeros(1,8,2,2);mask=torch.tensor([[[[0.,.25],[1.,0.]]]])
    options=settings(dict(outpaint_reference_strength=.5));owner=OutpaintReference(options,model,source,mask,describe(options))
    q=k=v=torch.arange(2*2*7*4).reshape(2,2,7,4).float();stores=[{}]
    frame=Frame(owner,'capture',stores,index=2,stage='test',role='positive',sigma=.5)
    frame.reference(0,mask,1,q,k,v,(2,2,3,(0,0)))
    actual_k,actual_v,positions=next(iter(stores[0].values()))
    assert positions.tolist()==[0,3]
    assert torch.equal(actual_k,k[:1,:,[0,3]]) and torch.equal(actual_v,v[:1,:,[0,3]])


def test_phase_without_known_to_generated_pairs_reports_no_injection():
    h=w=2;positions=torch.tensor([0,2,3]);mask=torch.tensor([[[[0.,1.],[0.,0.]]]]);seen=[]
    key=torch.ones(1,2,3,4);package=Package(key,key,positions,mask,1,(h,w,1,(0,0)),.5,lambda:seen.append(1))
    rk,rv,weights,valid=package.phases(2)
    assert not torch.any((weights>0).any(-1) & valid.any(-1)) and not seen


@pytest.mark.parametrize('mode',['output','block','fbcache'])
def test_cache_window_boundaries_and_preview_are_replayable(manager,mode):
    from moss_image_cache_test import MODES
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,mask_blur=0,
        steps=12,denoising_strength=1.,ancestral_seed=71,outpaint_reference_strength=.5,outpaint_resample_count=2,outpaint_jump_length=2,**MODES[mode])
    source=Image.new('RGB',(48,32),(70,100,140));baseline=manager.generate_outpaint(deepcopy(request),source)[0][0]
    active=dict(request,outpaint_preview_unpinned_x0=True);frames=[]
    actual=manager.generate_outpaint(active,source,progress_callback=lambda *event:frames.append(event[2].clone()))[0][0]
    record=active['moss_image_actual']['outpaint_reference']
    assert baseline.tobytes()==actual.tobytes() and record['applied'] and record['capture_evaluations']>0
    assert len(frames)==active['moss_image_actual']['outpaint_resampling']['planned_visits']
    assert active['moss_image_actual']['sampling']['acceleration']['invalidations']>0


@pytest.mark.parametrize('scale,dtype',[(2,torch.float32),(8,torch.bfloat16),(16,torch.float32)])
def test_swapped_codec_reference_uses_active_grid_with_regional_attention(manager,scale,dtype):
    from moss_image_codec_boundary_test import equipped,codec
    parts=dict(manager.moss_image_components);parts['transformer']=equipped(scale,old=2,new=2,text_dim=parts['transformer'].config.text_dim)
    parts['vae']=codec(scale,channels=2).to(dtype=dtype);manager._install_moss_image(parts,model_id='aligned',source_type='test',source='test')
    request=params(OUTPAINT_DEFAULTS,canvas_width=128,canvas_height=128,place_width=64,place_height=64,steps=6,denoising_strength=1.,
        mask_blur=0,outpaint_reference_strength=.5,region_prompt='cat',region_prompt_method='attention')
    manager.generate_outpaint(request,Image.new('RGB',(64,64),(70,100,140)))
    actual=request['moss_image_actual'];assert actual['outpaint_reference']['applied'] and actual['regional_prompt']['applied']


def test_qwen_profiles_recaptured_after_backward_adapter_window(tmp_path):
    from moss_image_text_timeline_test import trained
    from core.pipeline import DiffusionPipelineManager
    parts,path=trained(tmp_path);owner=DiffusionPipelineManager();owner.device='cpu';owner._install_moss_image(parts,model_id='timeline',source_type='test',source=str(tmp_path/'base'))
    seen=[];phases=[]
    def capture(module,args):
        phases.append('dit');frame=_ACTIVE.get()
        if frame is not None and frame.mode=='capture':seen.append((frame.index,args[2].clone()))
    hook=parts['transformer'].register_forward_pre_hook(capture);text_hook=parts['text_encoder'].register_forward_pre_hook(lambda *a:phases.append('text'))
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,steps=8,denoising_strength=1.,cfg_scale=1.,mask_blur=0,
        outpaint_reference_strength=.5,outpaint_resample_count=2,outpaint_jump_length=3,ancestral_seed=71,loras=[dict(path=str(path),step_range=[500,1000])])
    try:owner.generate_outpaint(request,Image.new('RGB',(48,32),(70,100,140)))
    finally:hook.remove();text_hook.remove()
    first={}
    for index,value in seen:
        if index in first:assert torch.equal(first[index],value)
        first[index]=value
    assert not torch.equal(first[2],first[4]) and [index for index,_ in seen].count(2)==2
    assert phases==sorted(phases,key=lambda role:0 if role=='text' else 1) and request['moss_image_actual']['text_conditioning']['profiles']==2


@pytest.mark.parametrize('sampler',SAMPLERS)
def test_zero_reference_preserves_all_solver_pixels_calls_and_rng(manager,sampler):
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,steps=6,
        denoising_strength=1.,sampler=sampler,ancestral_seed=71,mask_blur=0)
    source=Image.new('RGB',(48,32),(70,100,140));other=dict(request,outpaint_reference_strength=0.)
    request.pop('outpaint_reference_strength',None);rng=torch.get_rng_state().clone()
    first=manager.generate_outpaint(request,source)[0][0];second=manager.generate_outpaint(other,source)[0][0]
    assert first.tobytes()==second.tobytes() and torch.equal(rng,torch.get_rng_state())
    assert request['moss_image_actual']['sampling']['model_evaluations']==other['moss_image_actual']['sampling']['model_evaluations']
    assert not other['moss_image_actual']['outpaint_reference']['capture_evaluations']


def test_real_aot_outpaint_reference_matches_eager(manager,monkeypatch):
    from moss_image_compile_test import backend
    source=Image.new('RGB',(48,32),(70,100,140))
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_width=48,place_height=32,
        steps=6,denoising_strength=1.,mask_blur=0,ancestral_seed=71,outpaint_reference_strength=.5,
        region_prompt='a cat cat',region_prompt_method='attention',nag_enable=True,nag_negative_prompt='bad')
    baseline=deepcopy(request);expected=manager.generate_outpaint(baseline,source)[0]
    graphs,calls=backend(monkeypatch);request['use_torch_compile']=True
    actual=manager.generate_outpaint(request,source)[0]
    assert graphs and calls
    for key in ['capture_evaluations','target_evaluations','attention_calls','applied']:
        assert request['moss_image_actual']['outpaint_reference'][key]==baseline['moss_image_actual']['outpaint_reference'][key]
    for a,b in zip(expected,actual):
        assert np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).max()<=1
    assert _ACTIVE.get() is None


def test_saved_mixed_batch_reference_status_is_per_image(manager,store,monkeypatch):
    import core.models.moss_image.outpaint_reference as module
    from api.moss_image_results import finish_moss_generation
    from database.models import GeneratedImage
    from config.settings import settings as app
    original=module.OutpaintReference
    def only_first(options,model,source,mask,record,**kwargs):
        geometry=mask.clone();geometry[1:]=0
        return original(options,model,source,geometry,record,**kwargs)
    monkeypatch.setattr(module,'OutpaintReference',only_first)
    source=Image.new('RGB',(48,32),(70,100,140))
    request=params(OUTPAINT_DEFAULTS,batch_size=2,canvas_width=96,canvas_height=64,place_width=48,place_height=32,
        steps=6,denoising_strength=1.,mask_blur=0,ancestral_seed=71,outpaint_reference_strength=.5)
    baseline=deepcopy(request);baseline['outpaint_reference_strength']=0
    expected=manager.generate_outpaint(baseline,source)[0]
    images,seed,ancestral=manager.generate_outpaint(request,source)
    assert images[1].tobytes()==expected[1].tobytes()
    request.update(seed=seed,ancestral_seed=ancestral)
    finish_moss_generation(images,db=store,params=request,generation_type='outpaint',generation_id=None,
        model_info=manager.current_model_info,lora_configs=[],skip_gallery=False,source_image=source)
    rows=store.query(GeneratedImage).all();assert len(rows)==2
    for row in rows:
        actual=row.to_dict()['parameters']['moss_image_actual'];record=actual['outpaint_reference']
        assert record['applied']==(actual['batch_index']==0) and record['batch_applied']
        with Image.open(Path(app.outputs_dir)/row.filename) as image:
            saved=json.loads(image.text['sushi_parameters'])['moss_image_actual']['outpaint_reference']
            assert saved==record
