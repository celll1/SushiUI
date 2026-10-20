"""Independent native DPM2 trajectories, VE noise budgets and preview replay."""
from decimal import Decimal,localcontext
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from core.models.moss_image.dpm2 import plan
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import prepare_schedule,prepare_edit_schedule,SCHEDULES
from core.models.moss_image.runtime import sample_latents


@pytest.mark.parametrize('s,n',[(1.,.8),(.999999999999,.999999),(.9,.8),(.8,.2),(.2,.001),(.001,1e-12),(.8,0.),(.5000000000001,.5),(1e-200,5e-201)])
@pytest.mark.parametrize('ancestral',[False,True])
def test_plan_matches_high_precision_noise_budget(s,n,ancestral):
    result=plan(s,n,ancestral=ancestral)
    with localcontext() as ctx:
        ctx.prec=60;ds,dn=Decimal.from_float(s),Decimal.from_float(n)
        if not ancestral:down,scale,up=dn,Decimal(1),Decimal(0)
        elif dn==0:down,scale,up=Decimal(0),Decimal(1),Decimal(0)
        elif ds==1:down,scale,up=Decimal(0),1-dn,dn
        else:
            q=ds/(1-ds);qn=dn/(1-dn)
            qdown=qn*qn/q;qup=(qn*qn-qdown*qdown).sqrt()
            down=qdown/(1+qdown);scale=(1-dn)*(1+qdown);up=(1-dn)*qup
        midpoint=None if down==0 else float((ds*down).sqrt())
        for actual,expected in zip((result.down,result.scale,result.noise_sigma),(down,scale,up)):
            assert actual==pytest.approx(float(expected),rel=1e-12,abs=0.)
    if ancestral:
        assert result.scale*(1-result.down)==pytest.approx(1-n,abs=1e-15)
        assert (result.scale*result.down)**2+result.noise_sigma**2==pytest.approx(n*n,rel=1e-12,abs=1e-25)
    assert result.midpoint is None if midpoint is None else result.midpoint==pytest.approx(midpoint,rel=1e-12,abs=0.)


@pytest.mark.parametrize('s,n',[(0.,0.),(.5,.5),(.5,.6),(1.1,.5),(.5,-.1),(float('nan'),.1),(.5,float('inf'))])
def test_invalid_sigma_plan_refuses(s,n):
    with pytest.raises(ValueError,match='decreasing native sigmas'):plan(s,n,ancestral=True)


class Affine(torch.nn.Module):
    def __init__(self):
        super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None];self.inputs=[]
    def forward(self,x,time,*args,**kwargs):
        self.inputs.append((x.clone(),float(time)/1000))
        return SimpleNamespace(sample=.2*x+.3*(time/1000)-.1)


@pytest.mark.parametrize('sampler',['dpm2','dpm2_a'])
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('partial',[False,True])
@pytest.mark.parametrize('fixed',[False,True])
def test_runtime_matches_independent_vector_trajectory(sampler,schedule,partial,fixed):
    native=MOSSImageScheduler();start,_=prepare_edit_schedule(native,5,'cpu',schedule,strength=.6 if partial else None,fix_steps=fixed)
    sigmas=native.sigmas[start:].numpy().astype(np.float64)
    generator=torch.Generator().manual_seed(47);noise=torch.randn((2,8,2,3),generator=generator).numpy().astype(np.float64)
    source=torch.full((2,8,2,3),.3) if partial else None
    x=noise if source is None else (1-sigmas[0])*.3+sigmas[0]*noise
    stochastic=torch.Generator().manual_seed(71);expected_inputs=[]
    def derivative(value,sigma):
        expected_inputs.append((value.copy(),sigma));return .2*value+.3*sigma-.1
    for s,n in zip(sigmas[:-1],sigmas[1:]):
        v=derivative(x,s)
        if sampler=='dpm2' or n==0:down,scale,up=n,1.,0.
        elif s==1:down,scale,up=0.,1-n,n
        else:
            q=s/(1-s);qn=n/(1-n);qdown=qn*qn/q
            down=qdown/(1+qdown);scale=(1-n)*(1+qdown);up=(1-n)*np.sqrt(qn*qn-qdown*qdown)
        if down>0:
            m=np.exp((np.log(s)+np.log(down))/2)
            v=derivative(x+(m-s)*v,m)
        x=scale*(x+(down-s)*v)
        if up>0:x=x+up*torch.randn((2,8,2,3),generator=stochastic).numpy()
    model=Affine();receipt={};before=torch.get_rng_state().clone()
    actual=sample_latents(model,MOSSImageScheduler(),torch.zeros(2,1,1),None,negative=None,negative_mask=None,
        height=32,width=48,steps=5,cfg=1.,generator=torch.Generator().manual_seed(47),
        ancestral_generator=torch.Generator().manual_seed(71),uncond_skip_layers=[],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,
        source=source,strength=.6 if partial else None,fix_steps=fixed,receipt=receipt,cancel_check=lambda:None)
    np.testing.assert_allclose(actual.numpy(),x,atol=5e-7,rtol=3e-6)
    assert len(model.inputs)==len(expected_inputs)==receipt['model_evaluations']
    for (value,time),(expected,sigma) in zip(model.inputs,expected_inputs):
        np.testing.assert_allclose(value.numpy(),expected,atol=5e-7,rtol=3e-6)
        assert time==pytest.approx(sigma,abs=1e-7) and time>0
    assert torch.equal(before,torch.get_rng_state())
    stages=receipt['dpm2']['steps'];assert len(stages)==len(sigmas)-1
    assert stages[-1]['midpoint'] is None and stages[-1]['noise_sigma']==0
    if sampler=='dpm2_a' and not partial:assert stages[0]['midpoint'] is None and stages[0]['down']==0


@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('partial',[False,True])
@pytest.mark.parametrize('fixed',[False,True])
def test_deterministic_midpoint_improves_analytic_ode_error(schedule,partial,fixed):
    class Exponential(Affine):
        def forward(self,x,*args,**kwargs):return SimpleNamespace(sample=x)
    native=MOSSImageScheduler();start,_=prepare_edit_schedule(native,40,'cpu',schedule,strength=.5 if partial else None,fix_steps=fixed)
    sigma=float(native.sigmas[start])
    noise=torch.randn(1,8,2,3,generator=torch.Generator().manual_seed(41))
    source=torch.full_like(noise,.3) if partial else None
    initial=noise if source is None else (1-sigma)*source+sigma*noise
    expected=initial*math.exp(-sigma)
    def run(sampler):
        return sample_latents(Exponential(),MOSSImageScheduler(),torch.zeros(1,1,1),None,negative=None,negative_mask=None,
            height=32,width=48,steps=40,cfg=1.,generator=torch.Generator().manual_seed(41),uncond_skip_layers=[],slg_layers=[],
            slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,
            source=source,strength=.5 if partial else None,fix_steps=fixed,cancel_check=lambda:None)
    actual=run('dpm2');euler=run('euler')
    s=native.sigmas[start:-1].double().numpy();n=native.sigmas[start+1:].double().numpy()
    factors=1+(n-s)*(1+np.sqrt(s*n)-s);factors[-1]=1-s[-1]
    np.testing.assert_allclose(actual.numpy(),initial.numpy()*np.prod(factors),atol=5e-7,rtol=3e-6)
    # Fixed fine suffixes can be dominated by the shared terminal Euler step.
    assert (actual-expected).abs().max()<(euler-expected).abs().max()*(1. if fixed else .4)
    assert not torch.equal(actual,euler)


@pytest.mark.parametrize('sampler',['dpm2','dpm2_a'])
def test_midpoint_masks_cancellation_and_noop_rng(sampler):
    from moss_image_runtime_test import fixture,arguments
    model,positive,negative=fixture();source=torch.full((1,8,2,3),.3);mask=torch.zeros(1,1,2,3);mask[...,1:]=1
    values=arguments(model,positive,negative);values.update(sampler=sampler,source=source,strength=.6,mask=mask,
        ancestral_generator=torch.Generator().manual_seed(79))
    seen=[];original=model.forward
    def record(x,time,*args,**kwargs):
        seen.append((x.clone(),float(time)/1000));return original(x,time,*args,**kwargs)
    model.forward=record
    receipt={};value=sample_latents(**values,receipt=receipt)
    noise=torch.randn(source.shape,generator=torch.Generator().manual_seed(148))
    for x,sigma in seen:torch.testing.assert_close(x[...,0],((1-sigma)*source+sigma*noise)[...,0],atol=2e-7,rtol=2e-7)
    assert torch.equal(value[...,0],source[...,0])
    assert any(row['stage']=='midpoint' for row in receipt['guidance_trace'])
    before=values['generator'].get_state().clone();extra=values['ancestral_generator'].get_state().clone()
    assert torch.equal(sample_latents(**dict(values,strength=0.)),source)
    assert torch.equal(values['generator'].get_state(),before) and torch.equal(values['ancestral_generator'].get_state(),extra)
    class Cancelled(Exception):pass
    checks=[]
    def stop():
        checks.append(1)
        if len(checks)==3:raise Cancelled()
    with pytest.raises(Cancelled):sample_latents(**dict(values,cancel_check=stop))


@pytest.mark.parametrize('sampler',['dpm2','dpm2_a'])
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_real_previews_and_pending_continuation(tmp_path,method,schedule,sampler):
    from moss_image_lms_test import run_preview_continuation
    run_preview_continuation(tmp_path,method,schedule,sampler)


@pytest.mark.parametrize('sampler',['dpm2','dpm2_a'])
@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_dpm2_create_edit_and_yaml(tmp_path,monkeypatch,method,sampler):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        preview_guidance=dict(sample_sampler=sampler,sample_schedule_type='karras'))


def run_packed_codec_batch(tmp_path,sampler):
    from moss_image_codec_partition_test import aligned_source
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    path=aligned_source(tmp_path,existing=True,packed=True,layout='hybrid',native_summary=True)
    parts=load_components(path,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='dpm2-packed-codec',source_type='safetensors',source=str(path))
    def run():
        values=params(width=128,height=128,steps=3,cfg_scale=1.,sampler=sampler,ancestral_seed=79,batch_size=2)
        images,_,_=manager.generate_txt2img(values)
        return images,values
    first,values=run();second,_=run()
    assert len(first)==2 and all(a.tobytes()==b.tobytes() for a,b in zip(first,second))
    actual=values['moss_image_actual']
    assert actual['sampler']==sampler and actual['sampling']['dpm2' if sampler in ('dpm2','dpm2_a') else 'vp_sampling' if sampler in ('ddim','ddpm') else 'pndm']['coordinate']=='native_flow_sigma'
    assert actual['ancestral_seeds']==([79,80] if sampler in ('dpm2_a','ddpm') else [14,15])
    assert getattr(parts['transformer'],'moss_partition_global_adapter',None) is not None


@pytest.mark.parametrize('sampler',['dpm2','dpm2_a'])
def test_packed_swapped_codec_summary_batch_generation(tmp_path,sampler):
    run_packed_codec_batch(tmp_path,sampler)
