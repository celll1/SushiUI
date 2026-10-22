"""Independent native-sigma LMS quadrature and real CPU preview continuation."""
import json
import shutil
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import prepare_schedule,prepare_edit_schedule,make_solver,SCHEDULES
from core.models.moss_image.runtime import sample_latents


@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('start',[0,2,5])
def test_lms_matches_independent_lagrange_integrals(schedule,start):
    native=MOSSImageScheduler();prepare_schedule(native,8,'cpu',schedule)
    solver=make_solver(native,'lms',start)
    expected=np.array([.8,-.4],dtype=np.float64);actual=torch.tensor(expected,dtype=torch.float32)
    knots=[];velocities=[];roundoff=np.zeros(2)
    for index in range(start,len(native.timesteps)):
        sigma=float(native.sigmas[index]);following=float(native.sigmas[index+1])
        velocity=np.array([1+.4*sigma+.3*sigma**2+.2*sigma**3,-.7+.5*sigma**2],dtype=np.float32).astype(np.float64)
        knots.append(sigma);velocities.append(velocity);knots=knots[-4:];velocities=velocities[-4:]
        delta=np.zeros(2);magnitude=np.zeros(2)
        for j,knot in enumerate(knots):
            basis=np.polynomial.Polynomial([1.])
            for k,other in enumerate(knots):
                if k!=j:basis*=np.polynomial.Polynomial([-other,1.])/(knot-other)
            integral=basis.integ();term=(integral(following)-integral(sigma))*velocities[j]
            delta+=term;magnitude+=np.abs(term)
        roundoff+=np.finfo(np.float32).eps*(np.abs(expected)+6*magnitude)
        expected+=delta
        result=solver.step(torch.tensor(velocity,dtype=torch.float32),native.timesteps[index],actual)
        torch.testing.assert_close(result.pred_original_sample,actual-native.sigmas[index]*torch.tensor(velocity,dtype=torch.float32))
        actual=result.prev_sample
        assert np.all(np.abs(actual.numpy()-expected)<=roundoff), (actual,expected,roundoff)
        assert len(solver.derivatives)==min(index-start+1,4)
    assert solver.config.prediction_type=='flow_prediction'
    assert solver.init_noise_sigma==1 and solver.scale_model_input(actual) is actual


@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('strength',[None,.5])
@pytest.mark.parametrize('fixed',[False,True])
def test_lms_converges_to_exponential_ode_and_improves_on_euler(schedule,strength,fixed):
    class Exponential(torch.nn.Module):
        def __init__(self):
            super().__init__();self.layers=[None];self.config=SimpleNamespace(latent_channels=8)
        def forward(self,x,*args,**kwargs):return SimpleNamespace(sample=x)
    positive=torch.zeros(1,1,1);seed=43;noise=torch.randn(1,8,2,3,generator=torch.Generator().manual_seed(seed))
    native=MOSSImageScheduler();start,_=prepare_edit_schedule(native,40,'cpu',schedule,strength=strength,fix_steps=fixed)
    sigma=float(native.sigmas[start]);source=None if strength is None else torch.full_like(noise,.3)
    initial=noise if source is None else (1-sigma)*source+sigma*noise
    expected=initial*np.exp(-sigma)
    def run(sampler):
        return sample_latents(Exponential(),MOSSImageScheduler(),positive,None,negative=None,negative_mask=None,
            height=32,width=48,steps=40,cfg=1.,generator=torch.Generator().manual_seed(seed),
            uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,
            sampler=sampler,schedule_type=schedule,source=source,strength=strength,fix_steps=fixed,cancel_check=lambda:None)
    lms=run('lms');euler=run('euler')
    assert float((lms-expected).abs().max())<float((euler-expected).abs().max())*.3
    assert not torch.equal(lms,euler)


def test_lms_uses_velocity_directly_and_reset_discards_history():
    native=MOSSImageScheduler();prepare_schedule(native,3,'cpu','uniform');solver=make_solver(native,'lms',0)
    value=torch.ones(2);velocity=torch.full_like(value,1e-9)
    solver.step(velocity,native.timesteps[0],value,return_dict=False)
    assert torch.equal(solver.derivatives[0],velocity)
    solver.set_timesteps(3);assert solver.derivatives==[] and solver.step_index is None
    solver.sigmas=native.sigmas;solver.timesteps=native.timesteps;solver.set_begin_index(2)
    expected=value+(native.sigmas[3]-native.sigmas[2])*.2
    actual=solver.step(torch.full_like(value,.2),native.timesteps[2],value,return_dict=False)[0]
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)


def test_lms_edit_mask_cancellation_and_new_trajectory_reset():
    from moss_image_runtime_test import fixture,arguments
    model,positive,negative=fixture();source=torch.full((1,8,2,3),.3);mask=torch.zeros(1,1,2,3);mask[...,1:]=1
    values=arguments(model,positive,negative);values.update(sampler='lms',source=source,strength=.5,mask=mask,fix_steps=False)
    rng=torch.get_rng_state().clone();events=[]
    first=sample_latents(**values,progress=lambda i,n,x:events.append((i,n,x.clone())))
    assert torch.equal(first[...,0],source[...,0]) and all(torch.equal(x[...,0],source[...,0]) for _,_,x in events)
    assert len(events)==2 and torch.equal(rng,torch.get_rng_state())
    values['generator']=torch.Generator().manual_seed(148)
    assert torch.equal(first,sample_latents(**values))
    class Cancelled(Exception):pass
    checks=[]
    def stop():
        checks.append(1)
        if len(checks)==3:raise Cancelled()
    with pytest.raises(Cancelled):sample_latents(**dict(values,cancel_check=stop))


def run_preview_continuation(tmp_path,method,schedule,sampler):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import dataset,train
    from api.training_media import cached_sample_params
    source(tmp_path,'parent_hybrid');data=dataset(tmp_path)
    extra=dict(sample_sampler=sampler,sample_schedule_type=schedule)
    def owner(folder,resume=None):return make_owner(tmp_path,folder,method,resume=resume,extra=extra)
    prompts=[dict(positive='a cat',**(dict(condition_image_path=data.items[0]['reference_images'][0]) if method=='controlnet' else {}))]
    options=dict(num_epochs=6,total_steps=8,multi_noise_timesteps=2,gradient_accumulation_steps=4,
        save_every_n_steps=2,sample_every_n_steps=2,sample_prompts=prompts,sample_sampler=sampler,
        sample_schedule_type=schedule,sample_width=32,sample_height=32,sample_steps=5,sample_guidance_scale=1.)
    baseline=owner(tmp_path/'baseline'/'run');train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    from core.training.checkpoint_runtime import RUNTIME_KEY
    payload=torch.load(next(folder.glob('*step_000002_optimizer.pt')),map_location='cpu',weights_only=False)
    assert payload[RUNTIME_KEY]['gradients']
    resumed=owner(folder,'latest');train(resumed,data,'latest',**options)
    for name in ['transformer','text_encoder']+(['controlnet'] if method=='controlnet' else []):
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    expected=baseline.optimizer.state_dict()['state'];restored=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==restored.keys()
    for slot,state in expected.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,restored[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==restored[slot][key]
    for trainer in (baseline,resumed):
        previews=list((trainer.output_dir/'samples').glob('*.webp'));assert previews
        for picture in previews:
            saved=cached_sample_params(picture);actual=json.loads(saved['moss_image_sampling_actual'])
            assert actual['sampler']==sampler and actual['solver']=={'lms':'MossLMSScheduler','dpm2':'MOSS DPM2','dpm2_a':'MOSS DPM2 ancestral','ddim':'MOSS DDIM','ddpm':'MOSS DDPM','pndm':'MossPNDMScheduler','euler_a':'MOSS stochastic Euler','dpmpp_sde':'DPMSolverSinglestepScheduler'}[sampler]
            assert actual['schedule_type']==schedule and actual['model_evaluations']=={'lms':5,'dpm2':9,'dpm2_a':8,'ddim':5,'ddpm':5,'pndm':14,'euler_a':5,'dpmpp_sde':5}[sampler]
            from core.models.moss_image.training_sampling import preview_ancestral_seed
            assert actual['ancestral_seed']==preview_ancestral_seed(actual['seed'],sampler)
            assert actual['ancestral_seed_policy']=='moss-preview-ancestral-v1'
            assert len(actual['sigmas'])==6 and actual['sigmas'][0]==1 and actual['sigmas'][-1]==0
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_actual_lms_previews_and_pending_training_continuation(tmp_path,method,schedule):
    run_preview_continuation(tmp_path,method,schedule,'lms')


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_lms_create_edit_and_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        preview_guidance=dict(sample_sampler='lms',sample_schedule_type='karras'))
