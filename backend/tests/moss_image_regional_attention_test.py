"""Independent regional joint-attention oracles and native/phase integration."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from core.models.moss_image.regional_attention import attend,scope,Frame,JointRegional,_ACTIVE
from core.models.moss_image.regional_prompt import settings,describe,RegionalPrompt
from core.models.moss_image.model import MOSSImageTransformer
from moss_image_native_test import CONFIG
from moss_image_generation_backend_test import manager


def region(batch=2,h=4,w=6,*,strength=.8):
    options=settings(dict(region_prompt='a cat',region_negative_prompt='bad',region_prompt_method='attention',region_prompt_strength=strength))
    mask=torch.zeros(batch,1,h,w);mask[...,w//2:]=1
    record=describe(options,True);value=RegionalPrompt(options,mask,record)
    value.bind(dict(region_positive=torch.randn(batch,4,16),region_positive_mask=torch.tensor([[1,0,1,0]]*batch,dtype=torch.bool),
        region_negative=torch.randn(batch,3,16),region_negative_mask=torch.ones(batch,3,dtype=torch.bool)))
    return value


@pytest.mark.parametrize('kind',['none','boolean','additive'])
@pytest.mark.parametrize('chunk',[None,0,2])
def test_bounded_log_bias_matches_independent_numpy(kind,chunk):
    rng=np.random.default_rng(81);b,heads,queries,keys,extra,d=2,2,7,5,3,4
    q,k,v=[rng.normal(size=(b,heads,n,d)).astype('float32') for n in (queries,keys,keys)]
    rk,rv=[rng.normal(size=(b,heads,extra,d)).astype('float32') for _ in range(2)]
    weights=np.array([[0,.2,1,1.6,0,.7,0],[0,0,0,0,0,0,0]],dtype='float32')
    bias=np.zeros((b,1,1,keys),dtype='float32')
    if kind=='boolean':bias[1,...,-1]=-np.inf
    if kind=='additive':bias[0,...,-2:]=np.log(.4)
    score=np.concatenate((q@k.swapaxes(-1,-2)/np.sqrt(d)+bias,q@rk.swapaxes(-1,-2)/np.sqrt(d)+np.log(np.maximum(weights[:,None,:,None],1e-38))),-1)
    score[...,-extra:]=np.where(weights[:,None,:,None]>0,score[...,-extra:],-np.inf)
    score-=score.max(-1,keepdims=True);prob=np.exp(score);prob/=prob.sum(-1,keepdims=True)
    expected=prob@np.concatenate((v,rv),-2)
    mask=None if kind=='none' else torch.tensor(np.isfinite(bias)) if kind=='boolean' else torch.tensor(bias)
    actual=attend(*map(torch.tensor,(q,k,v)),(torch.tensor(rk),torch.tensor(rv)),torch.tensor(weights),mask,query_chunk_tokens=chunk)
    np.testing.assert_allclose(actual.detach().numpy(),expected,atol=7e-7,rtol=3e-6)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_native_block_captions_and_zero_queries_keep_baseline(dtype):
    torch.manual_seed(93);model=MOSSImageTransformer(**CONFIG).eval().to(dtype);r=region(batch=1)
    r.rows={key:value.to(dtype) if value.is_floating_point() else value for key,value in r.rows.items()}
    height,width,prefix=4,6,3
    x=torch.randn(1,height*width+prefix,32,dtype=dtype);mod=torch.randn(1,6,32,dtype=dtype)
    rope=model.rope(height,width,prefix,'cpu').to(dtype);block=model.layers[0]
    with torch.no_grad():
        baseline=block(x,rope,mod)
        frame=Frame(r,model,r.rows['region_positive'],r.rows['region_positive_mask'],'positive',0,'oracle',.5)
        ctx=frame.attach(0,None,prefix,height,width,None)
        actual=block(x,rope,mod,attention_context=ctx,operator_grid=(height,width,prefix,(0,0)))
    tolerance=1e-5 if dtype==torch.float32 else .025
    torch.testing.assert_close(actual[:,height*width:],baseline[:,height*width:],atol=tolerance,rtol=tolerance)
    keep=(r.mask.flatten(1)[0]==0).nonzero().flatten()
    torch.testing.assert_close(actual[:,keep],baseline[:,keep],atol=tolerance,rtol=tolerance)
    assert (actual[:,:height*width]-baseline[:,:height*width]).abs().max()>1e-4
    assert r.record['applied'] and r.record['effective_method']=='attention'


@pytest.mark.parametrize('kind',[None,'packed_attention','cnn_attention','phase_cnn_attention'])
@pytest.mark.parametrize('nag',[False,True])
def test_full_model_scopes_ragged_caption_nag_and_operators(kind,nag):
    from core.block_ops.ports import install
    torch.manual_seed(65);model=MOSSImageTransformer(**CONFIG).eval();r=region()
    if kind:install(model,'moss_image',[dict(block=0,kind=kind,factor=2,rank=4)])
    x=torch.randn(2,8,4,6);text=torch.randn(2,4,16);mask=torch.tensor([[1,0,1,0],[1,1,1,1]],dtype=torch.bool)
    kwargs={} if not nag else dict(nag=dict(negative=torch.cat((text,text[:,:1]),1),mask=torch.ones(2,5,dtype=torch.bool),options=dict(scale=2.,tau=2.5,alpha=.5)))
    with torch.no_grad():
        baseline=model(x,torch.tensor([400.,600.]),text,mask,**kwargs).sample
        with scope(r,model,'positive',index=0,stage='predictor',sigma=.5):actual=model(x,torch.tensor([400.,600.]),text,mask,**kwargs).sample
        restored=model(x,torch.tensor([400.,600.]),text,mask,**kwargs).sample
    assert r.record['applied'] and r.record['attention_calls']>0 and not torch.equal(actual,baseline)
    assert torch.equal(restored,baseline) and _ACTIVE.get() is None


def test_scope_failure_restores_and_training_refuses():
    model=MOSSImageTransformer(**CONFIG).eval();r=region()
    with torch.no_grad():
        with pytest.raises(RuntimeError):
            with scope(r,model,'negative',index=0,stage='test',sigma=.5):raise RuntimeError('cancelled')
    assert _ACTIVE.get() is None
    with pytest.raises(ValueError,match='inference mode'):
        with scope(r,model,'positive',index=0,stage='test',sigma=.5):pass


def test_nag_extra_positions_use_positive_true_length_and_phase_mass():
    from core.models.moss_image.nag import JointNAG
    model=MOSSImageTransformer(**CONFIG).eval();r=region(batch=1)
    frame=Frame(r,model,r.rows['region_positive'],r.rows['region_positive_mask'],'positive',0,'oracle',.5)
    with torch.no_grad():
        ctx=frame.attach(0,JointNAG((2,5),2.,2.5,.5),5,4,6,None)
        expected=model.rope(4,6,4,'cpu')[:,4*6+2:]
        assert torch.equal(ctx.data['rope'],expected)
        shift,scale=torch.randn(1,32),torch.randn(1,32)
        key,value=ctx.regional_kv(model.layers[0],shift,scale)
        copied=ctx.at_prefix(20);ck,cv=copied.regional_kv(model.layers[0],shift,scale)
    assert torch.equal(ck,key.repeat_interleave(4,-2)) and torch.equal(cv,value.repeat_interleave(4,-2))


def test_phase_packed_keeps_pooled_regional_caption_mass(tmp_path):
    from moss_image_phase_region_test import source
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.residual_unet import restore_topology
    from core.models.moss_image.full_text import align_cpu_storage
    from core.block_ops.ports import install
    old,phase=source(tmp_path);model=load_transformer(tmp_path/'base',dtype=torch.float32);model.eval();restore_topology(model,old);align_cpu_storage(model)
    r=region(batch=1,h=8,w=8);r.mask.fill_(1)
    # This fixture's conditioner width differs from CONFIG's in-memory model.
    r.rows['region_positive']=torch.randn(1,4,model.config.text_dim)
    x=torch.randn(1,8,8,8);text=torch.randn(1,3,model.config.text_dim);time=torch.tensor([400.])
    with torch.no_grad():
        with scope(r,model,'positive',index=0,stage='old',sigma=.4):expected=model(x,time,text).sample
        restore_topology(model,phase)
        install(model,'moss_image',[dict(block=int(i),kind='packed_attention',factor=2,rank=4) for i in model.rewiring_phase_lift.inputs])
        with scope(r,model,'positive',index=0,stage='new',sigma=.4):actual=model(x,time,text).sample
    torch.testing.assert_close(actual,expected,atol=5e-6,rtol=5e-6)


@pytest.mark.parametrize('profile',['residual','hybrid','parent'])
@pytest.mark.parametrize('kind',[None,'packed_attention','phase_cnn_attention'])
def test_physical_unet_parent_grids_receive_local_query_weights(tmp_path,profile,kind):
    from core.models.moss_image.residual_unet import restore_topology
    from moss_image_local_refiner_grid_test import topology
    from core.block_ops.ports import install
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).eval();restore_topology(model,topology(model,profile))
    if kind:install(model,'moss_image',[dict(block=1,kind=kind,factor=2,rank=4)])
    r=region(batch=1,h=8,w=8);x=torch.randn(1,8,8,8);text=torch.randn(1,3,16)
    with torch.no_grad():
        with scope(r,model,'positive',index=0,stage='test',sigma=.4):result=model(x,torch.tensor([400.]),text).sample
    assert torch.isfinite(result).all() and r.record['applied']
    assert all(step['grid'][0]>0 for step in r.record['stages'])


def test_partition_mask_uses_full_canvas_crop():
    from core.models.moss_image.partition import Coordinates
    from core.training.partition import PartitionBox
    model=MOSSImageTransformer(**CONFIG).eval();r=region(batch=1,h=4,w=6)
    frame=Frame(r,model,r.rows['region_positive'],r.rows['region_positive_mask'],'positive',0,'oracle',.5)
    with torch.no_grad():
        left=frame.attach(0,None,3,4,2,Coordinates(4,6,PartitionBox(0,0,4,2)))
        right=frame.attach(0,None,3,4,2,Coordinates(4,6,PartitionBox(0,4,4,6)))
    assert left is None and right is not None and torch.all(right.data['mask']==1)


def test_bdr_runs_after_regional_blend_and_seam():
    from moss_image_regional_prompt_test import packet,values
    from core.models.moss_image.runtime import sample_latents
    r=packet();request=values('heun',regional=r);seen=[]
    class Seam:
        shape=tuple(request['source'].shape)
        def velocity(self,value,prediction,sigma,**kw):seen.append('seam');return prediction+.01
    class BDR:
        shape=tuple(request['source'].shape)
        def prepare(self,*a):pass
        def velocity(self,value,prediction,sigma,**kw):
            assert r.record['stages'] and seen[-1]=='seam';seen.append('bdr');return prediction
        def pin_mask(self,mask,*a,**kw):return mask
    sample_latents(**request,seam=Seam(),boundary=BDR())
    assert seen and seen==['seam','bdr']*(len(seen)//2)


def numpy_attention(q,k,v,weights=None):
    score=q@k.T/np.sqrt(q.shape[-1])
    if weights is not None:score=np.where(weights>0,score+np.log(np.maximum(weights,1e-38)),-np.inf)
    score-=score.max(-1,keepdims=True);p=np.exp(score);p/=p.sum(-1,keepdims=True)
    return p@v


@pytest.mark.parametrize('factor',[2,3,4])
@pytest.mark.parametrize('origin',[(0,0),(1,2)])
@pytest.mark.parametrize('copies',[1,4])
def test_packed_regional_phases_match_independent_numpy(factor,origin,copies):
    from core.block_ops.modules import SpatialOperator
    rng=np.random.default_rng(34);h,w,prefix,heads,d=5,7,3*copies,2,4
    q,k,v=[rng.normal(size=(2,prefix+h*w,heads,d)).astype('float32') for _ in range(3)]
    rk,rv=[rng.normal(size=(2,4*copies,heads,d)).astype('float32') for _ in range(2)]
    weights=rng.uniform(0,1.5,size=(2,h*w)).astype('float32');weights[:,::3]=0
    valid=np.ones((2,prefix+h*w),bool);valid[1,2*copies:3*copies]=False
    expected=np.empty_like(q)
    for b in range(2):
        for head in range(heads):
            expected[b,:prefix,head]=numpy_attention(q[b,:prefix,head],k[b,:,head],v[b,:,head],valid[b])
            for y in range(h):
                for x in range(w):
                    selected=list(range(0,prefix,copies))+[prefix+yy*w+xx for yy in range(h) for xx in range(w) if (yy+origin[0])%factor==(y+origin[0])%factor and (xx+origin[1])%factor==(x+origin[1])%factor]
                    keys=np.concatenate((k[b,selected,head],rk[b,::copies,head]));vals=np.concatenate((v[b,selected,head],rv[b,::copies,head]))
                    mass=np.concatenate((valid[b,selected],np.full(4,weights[b,y*w+x])))
                    expected[b,prefix+y*w+x,head]=numpy_attention(q[b,prefix+y*w+x,head],keys,vals,mass)
    op=SpatialOperator(heads*d,dict(kind='packed_attention',factor=factor,rank=4))
    actual=op(*map(torch.tensor,(q,k,v)),(h,w,prefix,origin),torch.tensor(valid)[:,None,None,:],caption_copies=copies,
        regional=(torch.tensor(rk),torch.tensor(rv),torch.tensor(weights)),query_chunk_tokens=2)
    np.testing.assert_allclose(actual.detach().numpy(),expected.reshape(2,prefix+h*w,heads*d),atol=8e-7,rtol=4e-6)


@pytest.mark.parametrize('sampler',['euler','euler_a','heun','dpm2','dpm2_a','ddim','ddpm','pndm','lms','unipc','dpmpp_2m','dpmpp_sde'])
@pytest.mark.parametrize('schedule',['uniform','karras','exponential'])
def test_real_model_every_solver_keeps_call_count_and_known_pixels(sampler,schedule):
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.model import MOSSImageScheduler
    from core.models.moss_image.attention import install_attention
    torch.manual_seed(71);model=MOSSImageTransformer(**CONFIG).eval();r=region(batch=1,h=4,w=6)
    install_attention(model,'normal',training=False,query_chunk_tokens=2)
    request=dict(model=model,scheduler=MOSSImageScheduler(),positive=torch.randn(1,3,16),positive_mask=None,
        negative=torch.randn(1,2,16),negative_mask=None,height=64,width=96,steps=4,cfg=3.,generator=torch.Generator().manual_seed(14),
        ancestral_generator=torch.Generator().manual_seed(71),uncond_skip_layers=[],slg_layers=[1],slg_scale=.4,slg_start=0.,slg_stop=1.,
        sampler=sampler,schedule_type=schedule,source=torch.randn(1,8,4,6),strength=.7,mask=r.mask,receipt={})
    baseline=deepcopy(request);sample_latents(**baseline)
    result=sample_latents(**request,regional=r)
    assert request['receipt']['model_evaluations']==baseline['receipt']['model_evaluations']
    assert torch.isfinite(result).all() and r.record['applied'] and r.record['evaluations']==0
    keep=(r.mask==0).expand_as(result);assert torch.equal(result[keep],request['source'][keep])


@pytest.mark.parametrize('independent',[False,True])
@pytest.mark.parametrize('nag',[False,True])
def test_style_capture_is_disjoint_and_target_has_regional_attention(monkeypatch,independent,nag):
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.model import MOSSImageScheduler
    from moss_image_style_transfer_test import prepared
    import core.models.moss_image.style_transfer as style
    model=MOSSImageTransformer(**CONFIG).eval();r=region(batch=1,h=4,w=6);observed=[];original=style.Frame.apply
    def apply(frame,*args,**kwargs):
        observed.append((frame.mode,_ACTIVE.get() is not None))
        return original(frame,*args,**kwargs)
    monkeypatch.setattr(style.Frame,'apply',apply)
    options={} if not nag else dict(nag=dict(nag_enable=True,nag_scale=2.,nag_alpha=.5),nag_negative=torch.randn(1,5,16))
    receipt={}
    result=sample_latents(model,MOSSImageScheduler(),torch.randn(1,3,16),None,negative=torch.randn(1,2,16),negative_mask=None,
        height=64,width=96,steps=3,cfg=3.,generator=torch.Generator().manual_seed(12),uncond_skip_layers=[],slg_layers=[1],slg_scale=.4,slg_start=0.,slg_stop=1.,
        source=torch.randn(1,8,4,6),strength=.8,mask=r.mask,regional=r,styles=[prepared((1,8,4,6),ref_k_strength=.5,adain_strength=.2,style_guidance_scale=2. if independent else 0.)],receipt=receipt,**options)
    assert torch.isfinite(result).all() and r.record['applied'] and receipt['style_transfer']['capture_evaluations']>0
    assert ('capture',False) in observed and ('inject',True) in observed and ('capture',True) not in observed
    assert _ACTIVE.get() is None and style._ACTIVE.get() is None


@pytest.mark.parametrize('operation',['mask','out'])
@pytest.mark.parametrize('profile',['parent_hybrid','packed'])
def test_host_streaming_lora_control_nag_and_corrections(tmp_path,monkeypatch,operation,profile):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,operation,False,
        guidance_override=dict(region_prompt_method='attention',region_prompt='a cat cat',region_negative_prompt='a',region_mask_feather=.5,
            sampler='pndm',ancestral_seed=71,nag_enable=True,nag_negative_prompt='bad',vae_drift_correction=True,flatten_in_loop=True,inpaint_fill_mode='noise',
            boundary_relax_strength=.4,seam_structure_strength=.4))


def test_real_aot_generation_and_exception_scope_cleanup(manager,monkeypatch):
    from PIL import Image
    from moss_image_generation_backend_test import params
    from moss_image_compile_test import backend
    from api.param_defaults import INPAINT_DEFAULTS
    image=Image.new('RGB',(48,32),(30,70,120));mask=Image.new('L',image.size,0);mask.paste(255,(16,0,48,32))
    request=params(INPAINT_DEFAULTS,steps=3,region_prompt_method='attention',region_prompt='a cat cat',region_negative_prompt='bad')
    baseline=deepcopy(request)
    expected=manager.generate_inpaint(baseline,image,mask)[0]
    graphs,calls=backend(monkeypatch);request['use_torch_compile']=True
    actual=manager.generate_inpaint(request,image,mask)[0]
    assert graphs and calls and request['moss_image_actual']['regional_prompt']['applied']
    assert request['moss_image_actual']['regional_prompt']['attention_calls']==baseline['moss_image_actual']['regional_prompt']['attention_calls']
    for a,b in zip(expected,actual):assert np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16)).max()<=1
    import core.models.moss_image.regional_attention as regional
    original=regional.attend
    def fail(*a,**kw):raise ValueError('injected regional failure')
    monkeypatch.setattr(regional,'attend',fail);request['use_torch_compile']=False
    with pytest.raises(ValueError,match='regional failure'):manager.generate_inpaint(deepcopy(request),image,mask)
    assert _ACTIVE.get() is None and all('forward' not in layer.__dict__ for layer in manager.moss_image_components['transformer'].layers)
    monkeypatch.setattr(regional,'attend',original)
    assert manager.generate_inpaint(request,image,mask)[0]


@pytest.mark.parametrize('bad',[-1,True,1.5])
def test_invalid_query_chunk_refuses(bad):
    q,k,v=[torch.ones(1,2,3,4) for _ in range(3)]
    with pytest.raises(ValueError,match='query chunk'):attend(q,k,v,(k,v),torch.ones(1,3),query_chunk_tokens=bad)


def test_additive_mask_scratch_is_bounded(monkeypatch):
    import core.models.moss_image.regional_attention as regional
    import core.models.moss_image.attention as native
    monkeypatch.setattr(regional,'_BIAS_ELEMENTS',128);original=native.full_kv_attention;counts=[]
    def measured(*args,**kw):
        counts.append(kw['attn_mask'].numel());return original(*args,**kw)
    monkeypatch.setattr(native,'full_kv_attention',measured)
    q=torch.randn(2,2,17,4);k,v=[torch.randn(2,2,9,4) for _ in range(2)];rk,rv=[torch.randn(2,2,3,4) for _ in range(2)]
    attend(q,k,v,(rk,rv),torch.ones(2,17))
    assert len(counts)>1 and max(counts)<=128


@pytest.mark.parametrize('inactive',['strength','mask'])
def test_inactive_attention_is_exact_without_extra_caption_work(inactive,monkeypatch):
    model=MOSSImageTransformer(**CONFIG).eval();r=region(batch=1,strength=0. if inactive=='strength' else .8)
    if inactive=='mask':r.mask.zero_()
    x=torch.randn(1,8,4,6);text=torch.randn(1,3,16);calls=[];original=model.text_embedder.forward
    def count(*a,**k):calls.append(1);return original(*a,**k)
    monkeypatch.setattr(model.text_embedder,'forward',count)
    with torch.no_grad():
        rng=torch.get_rng_state();baseline=model(x,torch.tensor([400.]),text).sample
        with scope(r,model,'positive',index=0,stage='test',sigma=.4):actual=model(x,torch.tensor([400.]),text).sample
    assert len(calls)==2 and torch.equal(actual,baseline) and torch.equal(rng,torch.get_rng_state()) and not r.record['applied']


def test_empty_extra_caption_for_one_image_keeps_that_output_exact():
    model=MOSSImageTransformer(**CONFIG).eval();r=region();r.rows['region_positive_mask'][1]=False
    x=torch.randn(2,8,4,6);text=torch.randn(2,3,16);time=torch.tensor([400.,600.])
    with torch.no_grad():
        baseline=model(x,time,text).sample
        with scope(r,model,'positive',index=0,stage='test',sigma=.4):actual=model(x,time,text).sample
    assert torch.equal(actual[1],baseline[1]) and r.record['applied']
    assert {item['image_index'] for item in r.record['stages']}=={0}


def test_qwen_window_refreshes_read_only_regional_features(tmp_path,monkeypatch):
    from PIL import Image
    from moss_image_text_timeline_test import trained
    from moss_image_generation_backend_test import params
    from api.param_defaults import INPAINT_DEFAULTS
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    parts,path=trained(tmp_path);model,te=parts['transformer'],parts['text_encoder']
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='tiny',source_type='test',source=str(tmp_path/'base'))
    observed=[];original=Frame.attach
    def capture(frame,*a,**k):observed.append(frame.extra.clone());return original(frame,*a,**k)
    monkeypatch.setattr(Frame,'attach',capture);config=[dict(path=str(path),step_range=[500,1000])]
    request=params(INPAINT_DEFAULTS,region_prompt_method='attention',region_prompt='a cat cat',steps=4,loras=config,denoising_strength=.6)
    manager.generate_inpaint(request,Image.new('RGB',(48,32),(50,90,130)),Image.new('L',(48,32),255))
    assert request['moss_image_actual']['text_conditioning']['profiles']==2 and len(observed)==4
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,config,model,component(model),[text_component(te)])
    try:
        for index,actual in enumerate(observed):
            session.set_step(index,4)
            extra=encode_prompts(te,parts['tokenizer'],['a cat cat'],device='cpu',max_sequence_length=4096)[0]
            torch.testing.assert_close(actual,extra,atol=2e-6,rtol=2e-6)
    finally:session.release()


@pytest.mark.parametrize('scale,dtype',[(2,torch.float32),(8,torch.bfloat16),(16,torch.float32),(16,torch.bfloat16)])
def test_attention_swapped_codec_and_known_pixels(manager,monkeypatch,scale,dtype):
    import moss_image_regional_prompt_test as helper
    original=helper.params
    monkeypatch.setattr(helper,'params',lambda *a,**k:original(*a,**k,region_prompt_method='attention'))
    helper.test_swapped_codec_regional_mask_uses_actual_grid(manager,scale,dtype)


def test_attention_batch_seed_replay_with_adaptive_cfg(manager,monkeypatch):
    import moss_image_regional_prompt_test as helper
    original=helper.params
    monkeypatch.setattr(helper,'params',lambda *a,**k:original(*a,**k,region_prompt_method='attention'))
    helper.test_batch_prefix_seed_replay_with_adaptive_cfg_region(manager)


@pytest.mark.parametrize('failure',[False,True])
def test_generation_eval_is_request_scoped_and_restores_mixed_flags(manager,monkeypatch,failure):
    from PIL import Image
    from api.param_defaults import INPAINT_DEFAULTS
    from moss_image_generation_backend_test import params
    model=manager.moss_image_components['transformer'];model.train();model.layers[0].eval()
    before=[(m,m.training) for m in model.modules()];seen=[]
    def verify(module,*a):seen.append(module.training);assert not module.training
    handle=model.register_forward_pre_hook(verify)
    if failure:
        import core.models.moss_image.regional_attention as regional
        monkeypatch.setattr(regional,'attend',lambda *a,**k:(_ for _ in ()).throw(ValueError('mode failure')))
    request=params(INPAINT_DEFAULTS,region_prompt='a cat cat',region_prompt_method='attention',steps=2)
    try:
        if failure:
            with pytest.raises(ValueError,match='mode failure'):manager.generate_inpaint(request,Image.new('RGB',(48,32)),Image.new('L',(48,32),255))
        else:assert manager.generate_inpaint(request,Image.new('RGB',(48,32)),Image.new('L',(48,32),255))[0]
    finally:handle.remove()
    assert seen and all(module.training==training for module,training in before) and _ACTIVE.get() is None
