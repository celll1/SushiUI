"""Independent offset/fade/guidance oracles and advanced MOSS style composition."""
from copy import deepcopy
from dataclasses import replace
import math
import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F
from core.inference.reference_style import StyleTransferConfig
from core.models.moss_image.style_transfer import Frame,scope,offset_images,_ACTIVE
from core.models.moss_image.style_generation import release_factor,normalize,StyleExecutor
from core.models.moss_image.guidance import style_marginals
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES
from moss_image_style_transfer_test import prepared,cfg
from moss_image_runtime_test import fixture,arguments


@pytest.mark.parametrize('start',[0.,.2,.7,1.])
@pytest.mark.parametrize('index,total',[(0,1),(0,5),(1,5),(2,5),(4,5)])
def test_release_factor_inclusive_onset_and_exact_terminal(start,index,total):
    config=cfg(late_release=start);p=index/max(total-1,1)
    expected=1. if not start or p<start or total==1 else 0. if p==1 else (1-p)/(1-start)
    assert release_factor(config,index,total)==expected


@pytest.mark.parametrize('offset',[-3,2])
@pytest.mark.parametrize('nag',[False,True])
def test_offset_matches_independent_spatial_phase_before_capture_attention(offset,nag):
    from core.models.moss_image.vendor.pipeline_moss_image import _RoPE,_rotate
    torch.manual_seed(89);count=6;prefix=5;batch=2 if nag else 1
    rope=_RoPE(16,10000.);positions=[]
    for y in range(2):
        for x in range(3):positions.append([0,prefix,y-.5,x-1])
    positions.extend([[0,i,0,0] for i in range(prefix)])
    raw=[torch.randn(batch,count+prefix,2,16) for _ in range(3)]
    native=[_rotate(value,rope(2,3,prefix,'cpu')).transpose(1,2) for value in raw[:2]]+[raw[2].transpose(1,2)]
    config=cfg(rope_offset=offset);store={};capture=Frame('capture',[(store,config)],.3)
    q,k,v,_=capture.apply(0,prefix,*native,None,bands=rope.bands)
    shifted=np.array(positions,dtype=np.float64);shifted[:count,2:]+=offset
    phase=shifted[:,:,None]*rope.bands.numpy()[None,None,:]
    sine=np.concatenate([np.sin(phase).reshape(count+prefix,-1)]*2,-1)[:,None]
    cosine=np.concatenate([np.cos(phase).reshape(count+prefix,-1)]*2,-1)[:,None]
    for actual,source in ((q,raw[0]),(k,raw[1])):
        a,b=np.split(source[:1].numpy().astype(np.float64),2,-1)
        expected=source[:1].numpy()*cosine+np.concatenate((-b,a),-1)*sine
        np.testing.assert_allclose(actual[:1].transpose(1,2).numpy(),expected,atol=2e-6,rtol=2e-6)
    assert torch.equal(v,native[2]) and torch.equal(q[:,:,count:],native[0][:,:,count:])
    if nag:assert torch.equal(q[1:],native[0][1:]) and torch.equal(k[1:],native[1][1:])
    assert torch.equal(store[(0,count,prefix,0)][0],q[:1,:,:count].transpose(1,2))


def attention_oracle(q,k,v,mask):
    logits=np.matmul(q,k.swapaxes(-1,-2))/math.sqrt(q.shape[-1])+mask
    logits-=logits.max(-1,keepdims=True);weight=np.exp(logits);weight/=weight.sum(-1,keepdims=True)
    return np.matmul(weight,v)


@pytest.mark.parametrize('combine',['stack','common_concept'])
@pytest.mark.parametrize('fades',[(1.,1.),(.2,.8),(.5,.5),(1e-6,1.)])
def test_release_attention_mass_matches_independent_softmax(combine,fades):
    torch.manual_seed(97);count=2;prefix=1
    q,k,v=[torch.randn(1,1,count+prefix,16) for _ in range(3)]
    refs=[];raw=[]
    for index,fade in enumerate(fades):
        rq,rk,rv=[torch.randn(1,1,count+prefix,16) for _ in range(3)]
        config=cfg(ref_k_strength=.7-.2*index,adain_strength=0.,value_mode='ref_raw',
            high_scale_start=1.+index*.2,high_scale_end=1.+index*.2,low_scale_start=1.+index*.2,low_scale_end=1.+index*.2)
        config._moss_style_fade=fade;store={};Frame('capture',[(store,config)],.2).apply(0,prefix,rq,rk,rv,None)
        refs.append((store,config));raw.append((rk[:,:,:count].numpy(),rv[:,:,:count].numpy(),config.ref_k_strength,1.+index*.2))
    frame=Frame('inject',refs,.2);frame.combine_mode=combine
    aq,ak,av,mask=frame.apply(0,prefix,q,k,v,None)
    nk=k.numpy();nv=v.numpy();bias=np.zeros((1,1,1,count+prefix),dtype=np.float64);total=sum(fades)
    if combine=='stack':
        for fade,(rk,rv,strength,freq) in zip(fades,raw):
            nk=np.concatenate((nk,rk*freq*strength/max(1,total)),2);nv=np.concatenate((nv,rv),2)
            bias=np.concatenate((bias,np.full((1,1,1,count),math.log(fade))),-1)
    else:
        rk=sum(fade*r[0] for fade,r in zip(fades,raw))/total;rv=sum(fade*r[1] for fade,r in zip(fades,raw))/total
        strength=sum(fade*r[2] for fade,r in zip(fades,raw))/total
        left=1.;priorities=[]
        for fade in fades:priorities.append(left*fade);left*=1-fade
        freq=sum(weight*r[3] for weight,r in zip(priorities,raw))/sum(priorities)
        nk=np.concatenate((nk,rk*strength*freq),2);nv=np.concatenate((nv,rv),2)
        mass=sum(fade*fade for fade in fades)/total;bias=np.concatenate((bias,np.full((1,1,1,count),math.log(mass))),-1)
    expected=attention_oracle(q.numpy().astype(np.float64),nk.astype(np.float64),nv.astype(np.float64),bias)
    actual=F.scaled_dot_product_attention(aq,ak,av,attn_mask=mask).numpy()
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-6)


@pytest.mark.parametrize('combine',['stack','common_concept'])
def test_release_converges_to_exact_reference_removal(combine):
    torch.manual_seed(103);count=3;prefix=2;q,k,v=[torch.randn(1,2,count+prefix,16) for _ in range(3)]
    refs=[]
    for index in range(2):
        config=cfg(ref_k_strength=.5,adain_strength=.4,high_scale_start=1.+index*.2,high_scale_end=1.+index*.2)
        store={};Frame('capture',[(store,config)],.3).apply(0,prefix,*[torch.randn_like(q) for _ in range(3)],None);refs.append((store,config))
    def output(fade,omit=False):
        refs[0][1]._moss_style_fade=fade;frame=Frame('inject',refs[1:] if omit else refs,.3);frame.combine_mode=combine
        a,b,c,m=frame.apply(0,prefix,q,k,v,None);return F.scaled_dot_product_attention(a,b,c,attn_mask=m)
    expected=output(0.,True);assert torch.equal(output(0.),expected)
    errors=[float((output(fade)-expected).abs().max()) for fade in (.1,.001,.000001)]
    assert errors[2]<errors[1]<errors[0] and errors[-1]<3e-5


@pytest.mark.parametrize('slg',[0.,.2])
@pytest.mark.parametrize('scales',[(0.,1.,4.),(1.+1e-8,1.,4.)])
def test_prefix_guidance_matches_independent_per_image_cfg0_cfg1_and_slg(slg,scales):
    torch.manual_seed(109);base=torch.randn(3,8,2,3);skip=torch.randn_like(base) if slg else None
    prefixes=[base+torch.randn_like(base)*.1 for _ in range(3)];skips=[skip+torch.randn_like(base)*.1 for _ in range(3)] if slg else None
    null=torch.randn_like(base);groups=[(1,None),(2,2.5),(3,.7)]
    expected=[];native=[]
    for row,g in enumerate(scales):
        c=base[row].numpy();u=null[row].numpy();s=None if skip is None else skip[row].numpy()
        value=c if g==1 else u+g*(c-u)
        if slg:value=(s if g==1 else value)+slg*(c-s)
        native.append(value.copy());pc=c;ps=s
        for i,(_,gain) in enumerate(groups):
            cc=prefixes[i][row].numpy();ss=None if skips is None else skips[i][row].numpy()
            value=value+(g if gain is None else gain)*((ss-ps) if slg and g==1 else (cc-pc))
            if slg:value=value+slg*(1 if gain is None else gain)*((cc-ss)-(pc-ps))
            pc,ps=cc,ss
        expected.append(value)
    actual=style_marginals(torch.tensor(np.stack(native)),base,skip,prefixes,skips,groups,scales,slg)
    np.testing.assert_allclose(actual,np.stack(expected),atol=3e-6,rtol=2e-6)


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('combine',['stack','common_concept'])
def test_all_solvers_advanced_styles_seed_and_terminal_release(sampler,schedule,combine):
    model,p,n=fixture();values=arguments(model,p,n);values.update(sampler=sampler,schedule_type=schedule,steps=4,slg_layers=[1],slg_scale=.2)
    styles=[prepared(rope_offset=2,late_release=.2,style_guidance_scale=2.),prepared(rope_offset=-1,late_release=.6,style_guidance_scale=.7)]
    styles[1].reference.noise.neg_();receipt={};rng=torch.get_rng_state().clone()
    actual=sample_latents(**values,styles=styles,style_combine_mode=combine,receipt=receipt)
    again=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=styles,style_combine_mode=combine)
    assert torch.equal(actual,again) and torch.isfinite(actual).all() and torch.equal(rng,torch.get_rng_state())
    assert receipt['guidance_trace'][-1]['style_guidance']==[] and all(row['fade']==0 for row in receipt['guidance_trace'][-1]['style'])
    assert receipt['style_transfer']['target_evaluations']>0 and _ACTIVE.get() is None


def test_snr_scales_use_unstyled_positive_and_do_not_change_with_style_gain():
    model,p,n=fixture();p=p.repeat(2,1,1);n=n.repeat(2,1,1);p[1]*=.7;n[1]*=1.3
    values=arguments(model,p,n);values.update(steps=1,guidance=dict(cfg_schedule_type='snr_based',cfg_rescale_snr_alpha=.8))
    traces=[]
    for gain in (.5,3.):
        style=prepared((2,8,2,3),style_guidance_scale=gain,rope_offset=2);receipt={}
        sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=[style],receipt=receipt)
        traces.append(receipt['guidance_trace'][0])
    assert traces[0]['scales']==traces[1]['scales'] and traces[0]['snr']==traces[1]['snr']
    assert traces[0]['snr'][0]!=traces[0]['snr'][1]


@pytest.mark.parametrize('bad',[dict(rope_offset=True),dict(rope_offset=1.5),dict(rope_offset=2**31),dict(late_release=-.1),dict(late_release=1.1),dict(style_guidance_scale=float('inf'))])
def test_advanced_options_reject_invalid_values(bad):
    model,_,_=fixture()
    with pytest.raises(ValueError):normalize([dict(image=Image.new('RGB',(24,16)),**bad)],model)


@pytest.mark.parametrize('combine',['stack','common_concept'])
@pytest.mark.parametrize('nag',[False,True])
@pytest.mark.parametrize('slg',[0.,.2])
@pytest.mark.parametrize('gains',[(2.,None,4.),(2.,2.,4.)])
@pytest.mark.parametrize('scales',[(0.,1.,4.),(1.+1e-8,1.,4.)])
def test_real_euler_matches_independent_ordered_prefix_cfg_slg_oracle(monkeypatch,combine,nag,slg,gains,scales):
    from core.models.moss_image.nag import normalize_nag,pair_options
    from core.models.moss_image import guidance
    model,p,n=fixture();p=p.repeat(3,1,1);n=n.repeat(3,1,1)
    p[1]*=.7;p[2]*=1.2
    monkeypatch.setattr(guidance,'scales_at',lambda *a,**k:(scales,None))
    styles=[prepared((3,8,2,3),style_guidance_scale=gain,rope_offset=i-1,late_release=.3) for i,gain in enumerate(gains)]
    for i,style in enumerate(styles):style.reference.noise.add_(i*.2)
    options=normalize_nag(dict(nag_enable=nag,nag_scale=2.))
    extra={} if not nag else dict(nag=dict(negative=n,mask=None,options=pair_options(options)))
    x=torch.randn((3,8,2,3),generator=torch.Generator().manual_seed(148));time=torch.tensor(1000.)
    def run(skip=()):return model(x,time,p,skip_layers=skip,**extra).sample.float()
    def predictions(skip=()):
        stores=[]
        for style in styles:
            frames=[Frame('capture',[(dict(),style.config)],0.) for _ in range(3)];stores.append(frames)
            with scope(model,frames):model(style.reference.noise,time,p,skip_layers=skip,**extra)
        outputs=[]
        for end in range(1,4):
            frames=[Frame('inject',[(stores[i][row].refs[0][0],styles[i].config) for i in range(end)],0.) for row in range(3)]
            for frame in frames:frame.combine_mode=combine
            with scope(model,frames):outputs.append(run(skip))
        return outputs
    with torch.no_grad():
        c=run();u=model(x,time,n,skip_layers=[1]).sample.float();s=run([1]) if slg else None
        cs=predictions();ss=predictions([1]) if slg else None
    expected=[]
    for row,g in enumerate(scales):
        c0=c[row].double().numpy();u0=u[row].double().numpy();s0=s[row].double().numpy() if slg else None
        velocity=c0 if g==1 else u0+g*(c0-u0)
        if slg:velocity=(s0 if g==1 else velocity)+slg*(c0-s0)
        pc,ps=c0,s0
        for i,gain in enumerate(gains):
            cc=cs[i][row].double().numpy();sk=ss[i][row].double().numpy() if slg else None
            velocity+=(g if gain is None else gain)*((sk-ps) if slg and g==1 else (cc-pc))
            if slg:velocity+=slg*(1. if gain is None else gain)*((cc-sk)-(pc-ps))
            pc,ps=cc,sk
        expected.append(x[row].numpy()-velocity)
    values=arguments(model,p,n);values.update(steps=1,sampler='euler',slg_layers=[1],slg_scale=slg,nag=options,nag_negative=n,nag_negative_mask=None)
    receipt={};actual=sample_latents(**values,styles=styles,style_combine_mode=combine,receipt=receipt)
    np.testing.assert_allclose(actual,np.stack(expected),atol=8e-6,rtol=3e-6)
    groups=3 if gains[1] is None else 2;branches=2 if slg else 1
    assert receipt['model_evaluations']==(3+groups+1)*branches+1
    assert receipt['style_transfer']['capture_evaluations']==3*branches
    assert receipt['style_transfer']['target_evaluations']==groups*branches
    assert _ACTIVE.get() is None


@pytest.mark.parametrize('sampler',['euler','pndm','ddpm'])
def test_disabled_advanced_fields_are_exact_classic_fast_path(sampler):
    model,p,n=fixture();values=arguments(model,p,n);values.update(sampler=sampler)
    classic=prepared();explicit=prepared(rope_offset=0,late_release=0.,style_guidance_scale=0.)
    first={};second={};expected=sample_latents(**values,styles=[classic],receipt=first)
    actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=[explicit],receipt=second)
    assert torch.equal(actual,expected) and first['model_evaluations']==second['model_evaluations']
    assert all(not row['style_guidance'] for row in second['guidance_trace'])


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_public_advanced_style_options_and_served_defaults(manager,store,monkeypatch,mode):
    import base64,json
    from pathlib import Path
    from moss_image_results_test import test_real_routes_save_every_image,png
    from config.settings import settings
    from database.models import GeneratedImage
    from api.param_defaults import STYLE_TRANSFER_UI_DEFAULTS as defaults
    from api.schema_routes import get_generation_defaults
    import asyncio
    served=asyncio.run(get_generation_defaults())['style_transfer']
    for key in ('style_rope_offset','style_late_release','style_guidance_scale'):assert served[key]==defaults[key]
    one=dict(model_path='__style_transfer__',is_style_transfer=True,style_rope_offset=3,style_late_release=.3,style_guidance_scale=2.,
        image_base64=base64.b64encode(png(Image.new('RGB',(24,16),(50,120,80)))).decode())
    two=dict(one,style_rope_offset=-2,style_guidance_scale=.7)
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(controlnets=json.dumps([one,two])))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:actual=json.loads(picture.text['sushi_parameters'])['moss_image_actual']
        assert [style['config']['rope_offset'] for style in actual['styles']]==[3,-2]
        assert [style['config']['style_guidance_scale'] for style in actual['styles']]==[2.,.7]
        assert actual['sampling']['style_transfer']['offset_units']=='both_current_grid_spatial_axes'
        assert actual['sampling']['guidance_trace'][0]['style_guidance']


from moss_image_results_test import store
from moss_image_generation_backend_test import manager


@pytest.mark.parametrize('operation',['txt','img','mask','out'])
@pytest.mark.parametrize('profile',['parent_hybrid','packed'])
def test_advanced_control_lora_guide_parent_or_packed_streaming(tmp_path,monkeypatch,operation,profile):
    from moss_image_generation_offload_test import install,adapters,request,generate,cpu_transfers,assert_restored
    cpu_transfers(monkeypatch);torch.manual_seed(127);owner=install(tmp_path,profile);model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model);guide=dict(image=Image.new('RGB',(24,16),(40,70,130)),is_reference_guide=True,strength=.2)
    extra['controlnet_images'].append(guide);extra['controlnets'].append({key:value for key,value in guide.items() if key!='image'})
    one=dict(image=Image.new('RGB',(24,16),(90,130,30)),ref_k_strength=.3,adain_strength=.2,rope_offset=2,late_release=.3,style_guidance_scale=2.)
    two=dict(one,image=Image.new('RGB',(24,16),(30,70,110)),rope_offset=-1,style_guidance_scale=.7)
    extra.update(style_transfers=[one,two],sampler='heun',steps=3)
    before=deepcopy(model.state_dict());hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    expected=generate(owner,operation,request(operation,extra,enabled=False,pinned=False))
    values=request(operation,extra,enabled=True,pinned=False);actual=generate(owner,operation,values)
    assert np.abs(np.asarray(actual[0],dtype=np.int16)-np.asarray(expected[0],dtype=np.int16)).max()<=1
    assert values['moss_image_actual']['sampling']['style_transfer']['target_evaluations']>0
    assert_restored(owner,before,hooks);assert _ACTIVE.get() is None


@pytest.mark.parametrize('mode',['output','block','fbcache'])
def test_advanced_positive_cache_bypass_and_partial_mask_are_exact(mode):
    from moss_image_cache_test import MODES
    model,p,n=fixture();values=arguments(model,p,n);mask=torch.ones(1,1,2,3);mask[...,0]=0
    values.update(steps=8,cfg=1.,sampler='pndm',source=torch.full((1,8,2,3),.2),strength=.7,mask=mask)
    style=prepared(rope_offset=2,late_release=.2,style_guidance_scale=2.)
    expected=sample_latents(**values,styles=[style])
    receipt={};actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148),cache_params=MODES[mode]),styles=[style],receipt=receipt)
    assert torch.equal(expected,actual) and torch.equal(actual[...,0],torch.full_like(actual[...,0],.2))
    assert receipt['acceleration']['invalidations']>0 and _ACTIVE.get() is None


@pytest.mark.parametrize('failure',['target','cancel'])
def test_prefix_failure_cleans_every_reference_and_can_replay(monkeypatch,failure):
    from core.models.moss_image.inference_cache import _ACTIVE as cache
    model,p,n=fixture();values=arguments(model,p,n)
    styles=[prepared(rope_offset=2,late_release=.2,style_guidance_scale=2.),prepared(style_guidance_scale=.7)]
    before=deepcopy(model.state_dict());expected=sample_latents(**values,styles=styles)
    stores=[];original_predict=StyleExecutor.predict;original_apply=Frame.apply;cancelled=[False]
    def apply(self,*args,**kwargs):
        stores.extend(store for store,_ in self.refs);return original_apply(self,*args,**kwargs)
    def predict(self,forward,reference,**kwargs):
        count=[0]
        def target():
            count[0]+=1
            if count[0]==2 and failure=='target':raise RuntimeError('injected prefix failure')
            result=forward()
            if count[0]==2:cancelled[0]=True
            return result
        return original_predict(self,target,reference,**kwargs)
    def cancel():
        if cancelled[0]:raise RuntimeError('injected prefix cancel')
    monkeypatch.setattr(Frame,'apply',apply);monkeypatch.setattr(StyleExecutor,'predict',predict)
    with pytest.raises(RuntimeError,match='injected prefix'):
        sample_latents(**dict(values,generator=torch.Generator().manual_seed(148),cancel_check=cancel),styles=styles)
    assert stores and all(not store for store in stores) and _ACTIVE.get() is None and cache.get() is None
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    monkeypatch.setattr(Frame,'apply',original_apply);monkeypatch.setattr(StyleExecutor,'predict',original_predict)
    actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=styles)
    assert torch.equal(actual,expected)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_advanced_bf16_additive_masks_and_full_kv_query_chunks(dtype):
    from core.models.moss_image.attention import install_attention
    model,p,n=fixture();model.to(dtype);values=arguments(model,p,n);values.update(steps=4,sampler='heun')
    style=prepared(rope_offset=2,late_release=.2,style_guidance_scale=1.7)
    expected=sample_latents(**values,styles=[style])
    install_attention(model,'normal',training=False,query_chunk_tokens=2)
    actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=[style])
    torch.testing.assert_close(actual,expected,atol=.04 if dtype==torch.bfloat16 else 4e-6,rtol=.02 if dtype==torch.bfloat16 else 2e-6)
    assert torch.isfinite(actual).all() and _ACTIVE.get() is None


@pytest.mark.parametrize('packed',[False,True])
def test_advanced_swapped_codec_hybrid_summary_batch(tmp_path,packed):
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from api.param_defaults import GENERATION_DEFAULTS
    source=aligned_source(tmp_path,existing=True,packed=packed,layout='hybrid',native_summary=True)
    components=load_components(source,torch_dtype=torch.float32);owner=DiffusionPipelineManager();owner.device='cpu'
    owner._install_moss_image(components,model_id='aligned',source_type='checkpoint',source=str(source))
    values=params(GENERATION_DEFAULTS,width=128,height=128,batch_size=2,steps=3,sampler='heun',style_transfers=[dict(
        image=Image.new('RGB',(24,16),(30,90,70)),ref_k_strength=.4,adain_strength=.2,rope_offset=2,late_release=.3,style_guidance_scale=2.)])
    images,_,_=owner.generate_txt2img(values)
    assert len(images)==2 and values['moss_image_actual']['styles'][0]['latent_shape']==[2,12,4,4]
    assert values['moss_image_actual']['sampling']['guidance_trace'][0]['style_guidance'] and _ACTIVE.get() is None


@pytest.mark.parametrize('kind',['native','parent_hybrid'])
def test_advanced_local_refiner_composition(kind):
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.residual_unet import restore_topology
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.codec_artifact import native_metadata
    from moss_image_local_refiner_test import codec
    from moss_image_local_refiner_grid_test import equip,topology
    from moss_image_native_test import CONFIG
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).eval()
    if kind!='native':restore_topology(model,topology(model,kind))
    branch=equip(model,read_vae_declaration(native_metadata(codec())));branch.eval();model.local_refiner_training_mode='joint'
    with torch.no_grad():branch.out.weight.normal_(std=.01)
    p=torch.randn(1,5,16);n=torch.randn(1,3,16);values=arguments(model,p,n);values.update(height=64,width=96,steps=3,sampler='heun')
    style=prepared((1,8,4,6),depth=4,rope_offset=2,late_release=.3,style_guidance_scale=1.7)
    before=deepcopy(model.state_dict());actual=sample_latents(**values,styles=[style])
    assert torch.isfinite(actual).all() and _ACTIVE.get() is None
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())


def test_advanced_generation_batch_matches_individual_seed_replay(manager):
    from moss_image_generation_backend_test import params
    from api.param_defaults import GENERATION_DEFAULTS
    style=dict(image=Image.new('RGB',(24,16),(90,140,40)),ref_k_strength=.4,adain_strength=.3,rope_offset=2,late_release=.3,style_guidance_scale=2.)
    values=params(GENERATION_DEFAULTS,batch_size=2,steps=4,seed=17,style_transfers=[style])
    batch,_,_=manager.generate_txt2img(values)
    for index in range(2):
        one,_,_=manager.generate_txt2img(dict(values,batch_size=1,seed=17+index))
        assert np.abs(np.asarray(batch[index],dtype=np.int16)-np.asarray(one[0],dtype=np.int16)).max()<=1


@pytest.mark.parametrize('combine',['stack','common_concept'])
def test_last_independent_reference_release_keeps_unstyled_snr_continuous(monkeypatch,combine):
    import core.models.moss_image.style_generation as generation
    model,p,n=fixture();values=arguments(model,p,n)
    values.update(steps=1,sampler='euler',slg_layers=[1],slg_scale=.2,
        guidance=dict(cfg_schedule_type='snr_based',cfg_rescale_snr_alpha=.8),
        nag=dict(nag_enable=True,nag_scale=2.),nag_negative=n,nag_negative_mask=None)
    styles=[prepared(rope_offset=2,style_guidance_scale=2.),prepared(ref_k_strength=.3,adain_strength=.4)]
    styles[1].reference.noise.neg_();factor=[0.]
    monkeypatch.setattr(generation,'release_factor',lambda config,index,total:factor[0] if config.style_guidance_scale else 1.)
    baseline={};expected=sample_latents(**values,styles=styles,style_combine_mode=combine,receipt=baseline)
    errors=[]
    for fade in (.01,.0001,.000001):
        factor[0]=fade;receipt={}
        actual=sample_latents(**dict(values,generator=torch.Generator().manual_seed(148)),styles=styles,style_combine_mode=combine,receipt=receipt)
        assert receipt['guidance_trace'][0]['snr']==baseline['guidance_trace'][0]['snr']
        assert receipt['guidance_trace'][0]['scales']==baseline['guidance_trace'][0]['scales']
        assert receipt['style_transfer']['snr_reference']=='unstyled_request_opt_in'
        errors.append(float((actual-expected).abs().max()))
    assert errors[-1]<=errors[1]<errors[0] and errors[-1]<3e-5
    assert baseline['style_transfer']['independent_guidance'] and _ACTIVE.get() is None
