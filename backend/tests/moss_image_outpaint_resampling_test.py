"""Independent flow RePaint transitions, logical replay and persisted visit receipts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import json,math
import numpy as np
import pytest
import torch
from PIL import Image
from api.param_defaults import OUTPAINT_DEFAULTS
from core.models.moss_image.outpaint_resampling import settings,describe,plan,transition,Resampling
from core.models.moss_image.outpaint_continuity import settings as b1settings,describe as b1describe,OutpaintContinuity
from core.models.moss_image.runtime import sample_latents
from core.models.moss_image.model import MOSSImageScheduler
from core.models.moss_image.sampling import SAMPLERS,SCHEDULES,prepare_edit_schedule
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def independent_plan(count,repeats,jump):
    anchors=[j for j in range(math.ceil(.15*count),math.floor(.7*count)+1,jump) if j>=jump]
    result=[]
    for i in range(count):
        result.append((i,False))
        if i+1 in anchors:
            for _ in range(repeats-1):
                result.extend((k,k==i+1-jump) for k in range(i+1-jump,i+1))
    return result


@pytest.mark.parametrize('count',[0,1,2,5,6,10,20,31])
@pytest.mark.parametrize('repeats',[1,2,3])
@pytest.mark.parametrize('jump',[1,2,4,7])
def test_visit_plan_matches_independent_segment_enumeration(count,repeats,jump):
    visits=plan(count,settings(dict(outpaint_resample_count=repeats,outpaint_jump_length=jump)))
    expected=independent_plan(count,repeats,jump) if repeats>1 else [(i,False) for i in range(count)]
    assert visits==expected
    assert all(visits[k-1][0]+1==index+jump for k,(index,is_jump) in enumerate(visits) if is_jump)
    if visits:assert visits[-1]==(count-1,False)


@pytest.mark.parametrize('low,high',[(0,.4),(.1,.2),(.3,.8),(.75,.95),(.2,1.)])
def test_forward_transition_preserves_native_flow_mean_and_variance(low,high):
    gain,noise=transition(low,high)
    assert gain*(1-low)==pytest.approx(1-high,abs=1e-14)
    assert gain*gain*low*low+noise*noise==pytest.approx(high*high,abs=1e-14)
    value=torch.arange(48).reshape(2,2,3,4).float()/50;record=describe(settings(dict(outpaint_resample_count=2)));obj=Resampling(settings({}),record)
    rng=torch.get_rng_state().clone();generators=[torch.Generator().manual_seed(i) for i in (11,22)]
    actual=obj.jump(value,low,high,generator=generators,visit=1,from_index=2,to_index=1)
    eps=torch.cat([torch.randn((1,2,3,4),generator=torch.Generator().manual_seed(i)) for i in (11,22)])
    expected=gain*value.numpy().astype('float64')+noise*eps.numpy().astype('float64')
    np.testing.assert_allclose(actual.numpy(),expected,rtol=2e-6,atol=2e-6)
    assert torch.equal(rng,torch.get_rng_state()) and record['applied']


class Oracle(torch.nn.Module):
    def __init__(self,exact=True):
        super().__init__();self.config=SimpleNamespace(latent_channels=8);self.layers=[None,None];self.calls=[];self.inputs=[];self.exact=exact
    def forward(self,value,time,*args,**kwargs):
        self.calls.append(float(time));self.inputs.append(value.clone())
        return SimpleNamespace(sample=(value-.3)/(time/1000) if self.exact else .17*value+.25)


def run(sampler='euler',schedule='uniform',*,repeats=2,jump=1,strength=1.,fixed=False,batch=2,exact=True,before=None,conditioning=None,cache=None,preview=False,enabled=True):
    source=torch.full((batch,8,4,6),.3);mask=torch.ones(batch,1,4,6);mask[...,:2]=0
    model=Oracle(exact);model.eval();b1opt=b1settings(dict(outpaint_boundary_color_strength=0,outpaint_preview_unpinned_x0=preview))
    opt=settings(dict(outpaint_resample_count=repeats,outpaint_jump_length=jump));record=describe(opt);events=[];sampling={}
    value=sample_latents(model,MOSSImageScheduler(),torch.zeros(batch,3,16),None,negative=None,negative_mask=None,
        height=64,width=96,steps=6,cfg=1.,generator=[torch.Generator().manual_seed(10+i) for i in range(batch)],
        ancestral_generator=[torch.Generator().manual_seed(30+i) for i in range(batch)],
        uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,sampler=sampler,schedule_type=schedule,
        source=source,strength=strength,mask=mask,fix_steps=fixed,
        outpaint=OutpaintContinuity(b1opt,source,mask,b1describe(b1opt)),resampling=Resampling(opt,record) if enabled else None,
        receipt=sampling,cancel_check=lambda:None,progress=lambda i,n,c:events.append((i,n,c.clone())),
        before_step=before,conditioning_at_step=conditioning,cache_params=cache)
    return value,model,record,events,sampling


@pytest.mark.parametrize('sampler',SAMPLERS)
@pytest.mark.parametrize('schedule',SCHEDULES)
@pytest.mark.parametrize('strength,fixed',[(1.,False),(.6,False),(.6,True)])
def test_all_solvers_reset_history_and_recover_exact_clean(sampler,schedule,strength,fixed):
    rng=torch.get_rng_state().clone();value,model,record,events,sampling=run(sampler,schedule,strength=strength,fixed=fixed)
    torch.testing.assert_close(value,torch.full_like(value,.3),atol=8e-5,rtol=0)
    assert record['applied'] and record['completed_visits']==record['planned_visits']>sampling['effective_steps']
    assert [i for i,n,_ in events]==list(range(1,len(events)+1)) and all(n==len(events) for i,n,_ in events)
    assert sum(item['model_evaluations'] for item in record['visits'])==len(model.calls)==sampling['model_evaluations']
    assert torch.equal(rng,torch.get_rng_state()) and all(t>0 for t in model.calls)


@pytest.mark.parametrize('sampler',['euler','euler_a','ddim'])
@pytest.mark.parametrize('schedule',SCHEDULES)
def test_complete_trajectory_matches_independent_numpy_and_rng(sampler,schedule):
    actual,model,record,events,sampling=run(sampler,schedule,exact=False,repeats=3)
    scheduler=MOSSImageScheduler();prepare_edit_schedule(scheduler,6,'cpu',schedule,strength=1.,fix_steps=False)
    sigmas=scheduler.sigmas.numpy().astype('float64');visits=independent_plan(len(sigmas)-1,3,1)
    initial=[torch.Generator().manual_seed(i) for i in (10,11)];fresh=[torch.Generator().manual_seed(i) for i in (30,31)]
    def noise(gens):return torch.cat([torch.randn((1,8,4,6),generator=g) for g in gens]).numpy().astype('float64')
    value=noise(initial);source=np.full(value.shape,.3);mask=np.ones((2,1,4,6));mask[...,:2]=0
    for visit,(index,jump) in enumerate(visits):
        if jump:
            low=sigmas[visits[visit-1][0]+1];high=sigmas[index];gain=(1-high)/(1-low)
            value=gain*value+np.sqrt(high*high-gain*gain*low*low)*noise(fresh)
        np.testing.assert_allclose(model.inputs[visit].numpy(),value,atol=8e-6,rtol=5e-6)
        s,n=sigmas[index:index+2];clean=(1-mask)*source+mask*(value-s*(.17*value+.25))
        velocity=(value-clean)/s
        value=(1-n)*clean+n*noise(fresh) if sampler=='euler_a' else value+(n-s)*velocity
        if visit==len(visits)-1:value=mask*value+(1-mask)*source
    np.testing.assert_allclose(actual.numpy(),value,atol=8e-6,rtol=5e-6)


@pytest.mark.parametrize('sampler',SAMPLERS)
def test_count_one_keeps_rng_pixels_and_solver_calls_identical(sampler):
    first,model,record,events,sampling=run(sampler,repeats=1,exact=False)
    again,other,record2,_,_=run(sampler,repeats=1,jump=4,exact=False,enabled=False)
    assert torch.equal(first,again) and model.calls==other.calls
    assert not record['applied'] and record['reason']=='disabled' and not record['jumps']


def test_revisits_use_logical_caption_adapter_and_control_windows():
    before=[];rows=[]
    def step(i,n):before.append((i,n));return (i%2,)
    def conditioning(i,n):rows.append((i,n));return dict(positive=torch.zeros(2,3,16)+i,positive_mask=None)
    value,model,record,_,_=run(before=step,conditioning=conditioning)
    logical=[i for i,j in independent_plan(6,2,1)]
    assert before==rows==[(i,6) for i in logical]
    assert [item['index'] for item in record['visits']]==logical


@pytest.mark.parametrize('key,value',[('outpaint_resample_count',0),('outpaint_resample_count',True),('outpaint_resample_count',1.2),('outpaint_jump_length',0),('outpaint_jump_length',float('nan'))])
def test_invalid_public_options_refuse_before_codec(manager,monkeypatch,key,value):
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',lambda *a,**k:pytest.fail('codec ran'))
    with pytest.raises(Exception,match='MOSS outpaint resample'):manager.generate_outpaint(params(OUTPAINT_DEFAULTS,**{key:value}),Image.new('RGB',(32,32)))


def test_public_png_db_visit_and_seed_receipts(manager,store,monkeypatch):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings as app
    test_real_routes_save_every_image(manager,store,monkeypatch,'outpaint',False,
        guidance_override=dict(steps=6,outpaint_resample_count=2,outpaint_jump_length=1,ancestral_seed=71))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        actual=saved['moss_image_actual'];record=actual['outpaint_resampling']
        assert record['applied'] and record['completed_visits']==record['planned_visits'] and record['jumps']
        assert row.to_dict()['parameters']['moss_image_actual']['outpaint_resampling']==record
        assert actual['ancestral_seeds']==[71]


def test_schema_and_capability_follow_existing_defaults():
    import yaml
    from api.arch_capabilities import arch_supports_feature
    props=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['OutpaintRequest']['allOf'][1]['properties']
    for key,value in settings({}).items():assert props[key]['default']==OUTPAINT_DEFAULTS[key]==value
    assert arch_supports_feature('moss_image','outpaint_resampling')
    assert not arch_supports_feature('anima','outpaint_resampling')


@pytest.mark.parametrize('mode',['output','block','fbcache'])
def test_real_model_cache_banks_restart_before_each_revisit(manager,monkeypatch,mode):
    from moss_image_cache_test import MODES
    from core.models.moss_image.inference_cache import TrajectoryCache
    old_restart=TrajectoryCache.restart;old_predict=TrajectoryCache.predict;pending=[];fresh=[]
    def restart(self):
        active=old_restart(self);assert not self.banks
        if active:pending.append(self)
        return active
    def predict(self,*a,**k):
        first=self in pending
        if first:pending.remove(self)
        value,actual=old_predict(self,*a,**k)
        if first:assert actual;fresh.append(self.index)
        return value,actual
    monkeypatch.setattr(TrajectoryCache,'restart',restart);monkeypatch.setattr(TrajectoryCache,'predict',predict)
    values=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=12,denoising_strength=1.,
        outpaint_resample_count=2,outpaint_jump_length=2,**MODES[mode])
    manager.generate_outpaint(values,Image.new('RGB',(32,32),(70,100,140)))
    actual=values['moss_image_actual'];resample=actual['outpaint_resampling']
    assert len(fresh)==len(resample['jumps'])==resample['cache_resets']>0
    assert actual['sampling']['acceleration']['invalidations']>=resample['cache_resets']


@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','pndm'])
@pytest.mark.parametrize('profile',['parent_hybrid','packed'])
def test_actual_lora_control_unet_and_convrot_streaming_replay(tmp_path,monkeypatch,sampler,profile):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    from moss_image_generation_compile_test import fake_compiler
    fake_compiler(monkeypatch)
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,'out',False,
        guidance_override=dict(steps=8,sampler=sampler,outpaint_resample_count=2,outpaint_jump_length=1,
            use_torch_compile=True,ancestral_seed=71))


@pytest.mark.parametrize('paste',['exact','feather'])
def test_bdr_dose_divides_by_total_logical_visits(manager,monkeypatch,paste):
    from moss_image_boundary_relaxation_test import fake_state
    import core.inference.custom_sampling as shared
    monkeypatch.setattr(shared,'_bdr_precompute',fake_state)
    original=shared._bdr_apply;doses=[]
    def apply(*args,**kwargs):doses.append(args[9]);return original(*args,**kwargs)
    monkeypatch.setattr(shared,'_bdr_apply',apply)
    values=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=6,denoising_strength=1.,
        boundary_relax_strength=.4,boundary_relax_paste=paste,outpaint_resample_count=3,outpaint_jump_length=1)
    manager.generate_outpaint(values,Image.new('RGB',(32,32),(70,100,140)))
    record=values['moss_image_actual']['outpaint_resampling']
    assert Counter(doses)==Counter(record['visit_counts'][item['index']] for item in record['visits'])
    assert max(doses)==3


def test_no_eligible_jumps_keep_seed_pixels_and_no_random_draw(manager):
    source=Image.new('RGB',(32,32),(70,100,140))
    base=params(OUTPAINT_DEFAULTS,steps=2,ancestral_seed=71,outpaint_resample_count=1,outpaint_jump_length=4)
    expected=manager.generate_outpaint(deepcopy(base),source)[0][0]
    active=dict(base,outpaint_resample_count=3);actual,seed,ancestral=manager.generate_outpaint(active,source)
    assert actual[0].tobytes()==expected.tobytes() and seed==ancestral==base['seed']
    record=active['moss_image_actual']['outpaint_resampling'];assert not record['jumps'] and record['reason']=='no_eligible_anchors'


def test_distinct_ancestral_seed_controls_deterministic_solver_jumps(manager):
    source=Image.new('RGB',(32,32),(70,100,140))
    base=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=6,sampler='euler',
        denoising_strength=1.,outpaint_resample_count=2,outpaint_jump_length=1,ancestral_seed=71)
    first=manager.generate_outpaint(deepcopy(base),source)[0][0]
    repeat=manager.generate_outpaint(deepcopy(base),source)[0][0]
    changed=manager.generate_outpaint(dict(base,ancestral_seed=72),source)[0][0]
    assert first.tobytes()==repeat.tobytes() and first.tobytes()!=changed.tobytes()


def test_jump_cancel_releases_components_and_next_run_recovers(manager,monkeypatch):
    original=Resampling.jump
    def cancel(self,*a,**k):
        result=original(self,*a,**k);manager.cancel_requested=True;return result
    monkeypatch.setattr(Resampling,'jump',cancel)
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=6,outpaint_resample_count=2,outpaint_jump_length=1)
    source=Image.new('RGB',(32,32),(70,100,140))
    with pytest.raises(RuntimeError,match='cancelled'):manager.generate_outpaint(deepcopy(request),source)
    assert all(p.device.type=='cpu' for key in ('transformer','text_encoder','vae') for p in manager.moss_image_components[key].parameters())
    manager.cancel_requested=False;monkeypatch.setattr(Resampling,'jump',original)
    assert manager.generate_outpaint(request,source)[0]


@pytest.mark.parametrize('sampler',SAMPLERS)
def test_nonlinear_replay_restarts_each_history_and_preserves_batch_prefix(monkeypatch,sampler):
    import core.models.moss_image.sampling as runtime
    original=runtime.make_solver;created=[]
    def make(*args,**kwargs):
        solver=original(*args,**kwargs)
        if solver is not None:
            assert not getattr(solver,'derivatives',[])
            assert all(value is None for value in getattr(solver,'model_outputs',[]))
            created.append(solver)
        return solver
    monkeypatch.setattr(runtime,'make_solver',make)
    first,model,record,_,_=run(sampler,exact=False);count=len(created)
    history=sampler in ('dpmpp_2m','dpmpp_sde','unipc','lms','pndm')
    assert record['solver_resets']==(len(record['jumps']) if history else 0)
    assert count==(len(record['jumps'])+1 if history else 0)
    again,_,_,_,_=run(sampler,exact=False,batch=1)
    torch.testing.assert_close(first[:1],again,atol=2e-6,rtol=2e-6)


def test_actual_qwen_and_control_window_restore_on_backward_visits(tmp_path,monkeypatch):
    from moss_image_text_timeline_test import trained
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.control import MossImageControl,MossControlStack
    parts,path=trained(tmp_path);model=parts['transformer'];te=parts['text_encoder'];frozen=deepcopy(te.state_dict())
    owner=DiffusionPipelineManager();owner.device='cpu';owner._install_moss_image(parts,model_id='timeline',source_type='test',source=str(tmp_path/'base'))
    control=MossImageControl(model.config,rank=2,conditioning_channels=4);control_path=tmp_path/'control.safetensors';control.save(control_path)
    points=[];original=MossControlStack.set_step
    def step(self,i,n):original(self,i,n);points.append(self.position)
    monkeypatch.setattr(MossControlStack,'set_step',step)
    seen=[];phases=[]
    hook=model.register_forward_pre_hook(lambda module,args:(phases.append('dit'),seen.append(args[2].detach().clone())) and None)
    text_hook=te.register_forward_pre_hook(lambda *a:phases.append('text'))
    config=dict(model_path=str(control_path),strength=.4,start_step=0,end_step=500,is_lllite=True)
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,steps=8,denoising_strength=1.,cfg_scale=1.,
        outpaint_resample_count=2,outpaint_jump_length=3,loras=[dict(path=str(path),step_range=[500,1000])],
        controlnets=[config],controlnet_images=[dict(config,image=Image.new('RGB',(96,64),(80,110,130)))])
    try:owner.generate_outpaint(request,Image.new('RGB',(32,32),(70,100,140)))
    finally:hook.remove();text_hook.remove()
    logical=[i for i,_ in independent_plan(8,2,3)]
    assert points==[1000*i/8 for i in logical] and len(seen)==len(logical)
    assert phases==sorted(phases,key=lambda role:0 if role=='text' else 1)
    first={}
    for index,value in zip(logical,seen):
        if index in first:assert torch.equal(value,first[index])
        first[index]=value
    assert not torch.equal(first[2],first[4]) and logical[5:8]==[2,3,4]
    assert request['moss_image_actual']['text_conditioning']['profiles']==2
    assert all(torch.equal(value,te.state_dict()[key]) for key,value in frozen.items())


def test_invalid_non_outpaint_resampling_does_not_draw_rng():
    from moss_image_runtime_test import fixture,arguments
    model,p,n=fixture();values=arguments(model,p,n);rng=torch.get_rng_state().clone()
    options=settings(dict(outpaint_resample_count=2))
    with pytest.raises(ValueError,match='requires outpaint'):
        sample_latents(**values,resampling=Resampling(options,describe(options)))
    assert torch.equal(rng,torch.get_rng_state())
