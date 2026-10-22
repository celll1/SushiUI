"""VP posterior references and independent native PRK4/variable-PLMS replay."""
from decimal import Decimal,localcontext
import math
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from core.models.moss_image.flow_noise import split
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import prepare_schedule,prepare_edit_schedule,make_solver,SCHEDULES,SAMPLERS
from core.models.moss_image.runtime import sample_latents


@pytest.mark.parametrize('s,n',[(1.,.8),(.999999999999,.999999),(.9,.8),(.8,.2),(.2,.001),(.001,1e-12),(.8,0.),(.5000000000001,.5)])
def test_ddpm_matches_independent_normalized_vp_posterior(s,n):
    state=split(s,n,ancestral=True)
    with localcontext() as context:
        context.prec=80;s=Decimal.from_float(s);n=Decimal.from_float(n)
        current=((1-s)**2+s*s).sqrt();following=((1-n)**2+n*n).sqrt()
        a=(1-s)**2/(current*current);b=(1-n)**2/(following*following);beta=1-a/b
        c0=b.sqrt()*beta/(1-a);ct=(a/b).sqrt()*(1-b)/(1-a)
        variance=following**2*(1-b)/(1-a)*beta
        assert state.noise_sigma==pytest.approx(float(variance.sqrt()),rel=1e-12,abs=0.)
        for x,v in [(.23,.7),(-.17,-1.1),(2.,.01)]:
            dx,dv=Decimal.from_float(x),Decimal.from_float(v);clean=dx-s*dv
            expected=following*(c0*clean+ct*dx/current)
            actual=state.scale*(x+(state.down-float(s))*v)
            assert actual==pytest.approx(float(expected),rel=1e-12,abs=2e-16)


@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('steps',[1,2,7])
@pytest.mark.parametrize('partial',[False,True])
@pytest.mark.parametrize('fixed',[False,True])
def test_ddim_eta_zero_is_bitwise_native_euler(schedule,steps,partial,fixed):
    from moss_image_runtime_test import fixture,arguments
    model,p,n=fixture();values=arguments(model,p,n);values.update(steps=steps,schedule_type=schedule,fix_steps=fixed,
        slg_layers=[0],slg_scale=.6,slg_start=.1,slg_stop=.9)
    if partial:values.update(source=torch.full((1,8,2,3),.3),strength=.5)
    def run(sampler):
        receipt={};value=sample_latents(**dict(values,sampler=sampler,generator=torch.Generator().manual_seed(148)),receipt=receipt)
        return value,receipt
    expected,_=run('euler');actual,receipt=run('ddim')
    assert torch.equal(actual,expected)
    assert receipt['vp_sampling']['native_euler_equivalent'] and receipt['vp_sampling']['eta']==0
    assert all(row['noise_sigma']==0 for row in receipt['vp_sampling']['steps'])


class Affine(torch.nn.Module):
    def __init__(self):
        super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None];self.inputs=[]
    def forward(self,x,time,*args,**kwargs):
        self.inputs.append((x.clone(),float(time)/1000));return SimpleNamespace(sample=.2*x+.3*(time/1000)-.1)


@pytest.mark.parametrize('sampler',['ddpm','pndm'])
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('steps',[1,2,5])
@pytest.mark.parametrize('partial',[False,True])
@pytest.mark.parametrize('fixed',[False,True])
def test_runtime_matches_vp_or_independent_prk_plms_vector_reference(sampler,schedule,steps,partial,fixed):
    native=MOSSImageScheduler();start,_=prepare_edit_schedule(native,steps,'cpu',schedule,strength=.6 if partial else None,fix_steps=fixed)
    sigmas=native.sigmas[start:].numpy().astype(np.float64)
    noise=torch.randn((2,8,2,3),generator=torch.Generator().manual_seed(47)).numpy().astype(np.float64)
    source=torch.full((2,8,2,3),.3) if partial else None
    x=noise if source is None else (1-sigmas[0])*.3+sigmas[0]*noise
    random=torch.Generator().manual_seed(71);inputs=[];history=[]
    def derivative(value,sigma):inputs.append((value.copy(),sigma));return .2*value+.3*sigma-.1
    for index,(s,n) in enumerate(zip(sigmas[:-1],sigmas[1:])):
        v=derivative(x,s)
        if sampler=='ddpm':
            current=np.hypot(1-s,s);following=np.hypot(1-n,n);a=((1-s)/current)**2;b=((1-n)/following)**2
            beta=1-a/b;clean=x-s*v
            x=following*(np.sqrt(b)*beta/(1-a)*clean+np.sqrt(a/b)*(1-b)/(1-a)*x/current)
            variance=following**2*(1-b)/(1-a)*beta
            if n>0:x=x+np.sqrt(variance)*torch.randn((2,8,2,3),generator=random).numpy()
        else:
            history.append((s,v.copy()));history=history[-4:];delta=n-s
            if index<3 and n>0:
                m=(s+n)/2;k2=derivative(x+delta*v/2,m);k3=derivative(x+delta*k2/2,m);k4=derivative(x+delta*k3,n)
                x=x+delta*(v+2*k2+2*k3+k4)/6
            else:
                integrated=np.zeros_like(x)
                for j,(knot,value) in enumerate(history):
                    basis=np.polynomial.Polynomial([1.])
                    for k,(other,_) in enumerate(history):
                        if j!=k:basis*=np.polynomial.Polynomial([-other,1.])/(knot-other)
                    primitive=basis.integ();integrated+=(primitive(n)-primitive(s))*value
                x=x+integrated
    model=Affine();receipt={};before=torch.get_rng_state().clone()
    actual=sample_latents(model,MOSSImageScheduler(),torch.zeros(2,1,1),None,negative=None,negative_mask=None,
        height=32,width=48,steps=steps,cfg=1.,generator=torch.Generator().manual_seed(47),
        ancestral_generator=torch.Generator().manual_seed(71),uncond_skip_layers=[],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,
        source=source,strength=.6 if partial else None,fix_steps=fixed,receipt=receipt,cancel_check=lambda:None)
    np.testing.assert_allclose(actual.numpy(),x,atol=2e-6,rtol=3e-6)
    assert len(model.inputs)==len(inputs)==receipt['model_evaluations']
    for (value,time),(expected,sigma) in zip(model.inputs,inputs):
        np.testing.assert_allclose(value.numpy(),expected,atol=2e-6,rtol=3e-6)
        assert time==pytest.approx(sigma,abs=1e-7) and time>0
    assert torch.equal(before,torch.get_rng_state())
    if sampler=='pndm':
        count=len(sigmas)-1;rows=receipt['pndm']['steps']
        assert receipt['model_evaluations']==count+3*min(3,count-1)
        assert rows[-1]['method']=='plms' and rows[-1]['order']==min(count,4)
        assert receipt['pndm']['variant']=='native-prk4-variable-plms'
        for row in rows:
            if row['method']=='plms':
                assert len(row['quadrature_coefficients'])==row['order']
                assert sum(row['quadrature_coefficients'])==pytest.approx(row['next_sigma']-row['sigma'],abs=1e-12)
            else:assert row['quadrature_coefficients'] is None and sum(row['rk_weights'])==pytest.approx(1.)
    else:assert receipt['vp_sampling']['variance_type']=='fixed_small'


def test_pndm_equal_grid_weights_and_history_reset():
    native=MOSSImageScheduler();native.set_timesteps(4)
    native.sigmas=torch.linspace(1,0,5);native.timesteps=native.sigmas[:-1]*1000
    solver=make_solver(native,'pndm',0)
    weights=[solver.get_lms_coefficient(4,3,j) for j in range(4)]
    np.testing.assert_allclose(weights,np.array([55,-59,37,-9])*(-.25)/24,atol=1e-13,rtol=1e-13)
    x=torch.ones(2)
    for i in range(3):x=solver.step(torch.full_like(x,.2),native.timesteps[i],x,rk_velocity=torch.full_like(x,.2),return_dict=False)[0]
    assert len(solver.derivatives)==3
    x=solver.step(torch.full_like(x,.2),native.timesteps[3],x,return_dict=False)[0]
    torch.testing.assert_close(x,torch.full_like(x,.8),atol=2e-7,rtol=0)
    solver.set_timesteps(4);assert solver.derivatives==[] and solver.step_index is None
    solver.sigmas=native.sigmas.double();solver.timesteps=native.timesteps;solver.set_begin_index(3)
    value=solver.step(torch.full_like(x,.2),native.timesteps[3],torch.ones_like(x),return_dict=False)[0]
    torch.testing.assert_close(value,torch.full_like(x,.95),atol=0,rtol=0)


@pytest.mark.parametrize('schedule',SCHEDULES)
def test_pndm_analytic_refinement_and_euler_error(schedule):
    class Exponential(Affine):
        def forward(self,x,*args,**kwargs):return SimpleNamespace(sample=x)
    noise=torch.randn((1,8,2,3),generator=torch.Generator().manual_seed(41));expected=noise*math.exp(-1)
    def run(sampler,steps=40):
        return sample_latents(Exponential(),MOSSImageScheduler(),torch.zeros(1,1,1),None,negative=None,negative_mask=None,
            height=32,width=48,steps=steps,cfg=1.,generator=torch.Generator().manual_seed(41),uncond_skip_layers=[],slg_layers=[],
            slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,cancel_check=lambda:None)
    pndm=run('pndm');coarse=run('pndm',20);euler=run('euler')
    assert (pndm-expected).abs().max()<(coarse-expected).abs().max()*.5
    assert (pndm-expected).abs().max()<(euler-expected).abs().max()*.1


def test_pndm_protects_all_prk_stage_pixels_and_cancels_between_stages():
    from moss_image_runtime_test import fixture,arguments
    model,p,n=fixture();source=torch.full((1,8,2,3),.3);mask=torch.zeros(1,1,2,3);mask[...,1:]=1
    values=arguments(model,p,n);values.update(sampler='pndm',source=source,strength=.6,mask=mask)
    seen=[];original=model.forward
    def record(x,time,*args,**kwargs):seen.append((x.clone(),float(time)/1000));return original(x,time,*args,**kwargs)
    model.forward=record;receipt={};actual=sample_latents(**values,receipt=receipt)
    noise=torch.randn(source.shape,generator=torch.Generator().manual_seed(148))
    for x,sigma in seen:torch.testing.assert_close(x[...,0],((1-sigma)*source+sigma*noise)[...,0],atol=2e-7,rtol=2e-7)
    assert torch.equal(actual[...,0],source[...,0]) and {row['stage'] for row in receipt['guidance_trace']}>={'prk2','prk3','prk4'}
    class Cancelled(Exception):pass
    checks=[]
    def stop():
        checks.append(1)
        if len(checks)==4:raise Cancelled()
    with pytest.raises(Cancelled):sample_latents(**dict(values,cancel_check=stop))


def test_public_sampler_vocabulary_matches_shared_ids():
    from core.inference.schedulers import SAMPLER_MAP
    assert set(SAMPLERS)==set(SAMPLER_MAP)


@pytest.mark.parametrize('sampler',['ddim','ddpm','pndm'])
@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_real_previews_and_pending_continuation(tmp_path,method,schedule,sampler):
    from moss_image_lms_test import run_preview_continuation
    run_preview_continuation(tmp_path,method,schedule,sampler)


@pytest.mark.parametrize('sampler',['ddim','ddpm','pndm'])
@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_create_edit_yaml(tmp_path,monkeypatch,method,sampler):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        preview_guidance=dict(sample_sampler=sampler,sample_schedule_type='karras'))


@pytest.mark.parametrize('sampler',['ddim','ddpm','pndm'])
def test_packed_codec_summary_batch_generation(tmp_path,sampler):
    from moss_image_dpm2_test import run_packed_codec_batch
    run_packed_codec_batch(tmp_path,sampler)
