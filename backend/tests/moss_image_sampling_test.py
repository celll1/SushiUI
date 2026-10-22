"""Exact clean/ODE oracles, schedule identity and isolated stochastic generators."""
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES,prepare_schedule,make_solver
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler


class Oracle(torch.nn.Module):
    def __init__(self):
        super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None,None];self.calls=[]
    def forward(self,value,time,*args,**kwargs):
        self.calls.append(float(time));return SimpleNamespace(sample=(value-.3)/(time/1000))


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('steps',[1,2,5])
@pytest.mark.parametrize('strength',[None,.5])
def test_all_flow_solvers_recover_exact_clean_oracle(sampler,schedule,steps,strength,device='cpu'):
    model=Oracle();receipt={};events=[]
    positive=torch.zeros(2,3,16,device=device)
    source=None if strength is None else torch.full((2,8,2,3),.3,device=device)
    mask=None if source is None else torch.ones(2,1,2,3,device=device);before=torch.get_rng_state()
    value=sample_latents(model,MOSSImageScheduler(),positive,None,negative=None,negative_mask=None,
        height=32,width=48,steps=steps,cfg=1.,generator=[torch.Generator().manual_seed(i) for i in (10,20)],
        ancestral_generator=[torch.Generator().manual_seed(i) for i in (30,40)],
        uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,
        sampler=sampler,schedule_type=schedule,source=source,strength=strength,mask=mask,
        cancel_check=lambda:None,receipt=receipt,progress=lambda index,total,clean:events.append((index,total)))
    torch.testing.assert_close(value,torch.full_like(value,.3),atol=3e-5,rtol=0)
    assert torch.equal(before,torch.get_rng_state()) and all(time>0 for time in model.calls)
    assert receipt['model_evaluations']==len(model.calls)
    assert len(events)==receipt['effective_steps'] and events[-1]==(len(events),len(events))


@pytest.mark.parametrize('schedule',SCHEDULES)
def test_sigma_grid_is_monotone_snapped_resettable_and_native_identity(schedule):
    native=MOSSImageScheduler();prepare_schedule(native,80,'cpu',schedule)
    assert torch.all(native.sigmas[:-1]>native.sigmas[1:]) and native.sigmas[0]==1 and native.sigmas[-1]==0
    torch.testing.assert_close(native.sigmas[:-1]*1000,torch.round(native.sigmas[:-1]*1000),atol=1e-4,rtol=0)
    prepare_schedule(native,5,'cpu','uniform');reference=MOSSImageScheduler();reference.set_timesteps(5)
    assert torch.equal(native.sigmas,reference.sigmas) and torch.equal(native.timesteps,reference.timesteps)


@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','unipc','dpm2','ddim','pndm'])
def test_constant_velocity_has_analytic_flow_endpoint(sampler):
    class Constant(Oracle):
        def forward(self,value,time,*args,**kwargs):return SimpleNamespace(sample=torch.full_like(value,.7))
    positive=torch.zeros(1,3,16);generator=torch.Generator().manual_seed(99)
    expected=torch.randn((1,8,2,3),generator=torch.Generator().manual_seed(99))-.7
    value=sample_latents(Constant(),MOSSImageScheduler(),positive,None,negative=None,negative_mask=None,
        height=32,width=48,steps=5,cfg=1.,generator=generator,uncond_skip_layers=[],slg_layers=[],
        slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,cancel_check=lambda:None)
    torch.testing.assert_close(value,expected,atol=2e-6,rtol=2e-6)


@pytest.mark.parametrize('sampler',['euler_a','dpmpp_sde','dpm2_a','ddpm'])
def test_stochastic_real_model_seed_isolation_and_batch_prefix(sampler):
    from moss_image_runtime_test import fixture,arguments
    model,positive,negative=fixture();positive=positive.repeat(2,1,1);negative=negative.repeat(2,1,1)
    values=arguments(model,positive,negative);values.update(sampler=sampler)
    before=torch.get_rng_state()
    def run(seeds,batch):
        return sample_latents(**dict(values,positive=positive[:batch],negative=negative[:batch],
            generator=[torch.Generator().manual_seed(14+i) for i in range(batch)],
            ancestral_generator=[torch.Generator().manual_seed(i) for i in seeds]))
    first=run([44,45],2);second=run([44,45],2);changed=run([54,55],2);single=run([44],1)
    assert torch.equal(first,second) and not torch.equal(first,changed)
    torch.testing.assert_close(first[:1],single,atol=2e-6,rtol=2e-6)
    assert torch.equal(before,torch.get_rng_state())


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('operation',['txt','img','mask','out'])
def test_production_all_operations_with_parent_hybrid_lora_control_streaming(tmp_path,monkeypatch,sampler,schedule,operation,cuda=False):
    import numpy as np
    from moss_image_generation_offload_test import install,adapters,request,generate,assert_restored,cpu_transfers
    if not cuda:cpu_transfers(monkeypatch)
    torch.manual_seed(101)
    owner=install(tmp_path,'parent_hybrid');model=owner.moss_image_components['transformer']
    extra=adapters(tmp_path,model);extra.update(sampler=sampler,schedule_type=schedule,steps=3,ancestral_seed=44)
    before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    resident=generate(owner,operation,request(operation,extra,enabled=False,pinned=False))
    streamed_values=request(operation,extra,enabled=True,pinned=False)
    streamed=generate(owner,operation,streamed_values)
    delta=np.abs(np.asarray(resident[0],dtype=np.int16)-np.asarray(streamed[0],dtype=np.int16))
    assert int(delta.max())<=(0 if cuda else 1)
    actual=streamed_values['moss_image_actual'];recipe=actual['sampling']
    count=recipe['effective_steps']
    expected_stages=count+3*min(3,count-1) if sampler=='pndm' else 2*count-1 if sampler in ('heun','dpm2','dpm2_a') else count
    if sampler=='dpm2_a' and recipe['sigmas'][recipe['start_index']]==1:expected_stages-=1
    assert count==3 and recipe['model_evaluations']==3*expected_stages
    assert recipe['sampler']==sampler and recipe['schedule_type']==schedule
    assert actual['ancestral_seeds']==[44 if sampler in ('euler_a','dpmpp_sde','dpm2_a','ddpm') else 14]
    assert actual['block_swap']['enabled']
    assert_restored(owner,before,hooks)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA training preview integration')
@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_cuda_new_solver_previews_with_mutable_hybrid_full_resume(tmp_path,sampler,schedule):
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,'full','parent_hybrid',
        preview_sampler=sampler,preview_schedule=schedule)
