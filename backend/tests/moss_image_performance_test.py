"""Real CPU generation parity and honest request-local timing contracts."""
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import json

import pytest
import torch
from PIL import Image

from core.models.moss_image import performance as p
from moss_image_generation_backend_test import manager,params
from moss_image_keep_hot_test import generate,request


def test_cpu_events_opt_in_never_touches_cuda(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('CUDA touched by CPU timer')
    monkeypatch.setattr(torch.cuda,'Event',forbidden)
    monkeypatch.setattr(torch.cuda,'synchronize',forbidden)
    profile=p.Profile('cpu',True)
    with profile.phase('cpu'):pass
    result=profile.finish('completed')
    assert not result['cuda_events'] and result['phases']['cpu']['calls']==1
    assert not torch.cuda.is_initialized()


def test_nested_wall_spans_are_inclusive_and_first_rest_are_separate(monkeypatch):
    ticks=iter([0.,1.,3.,5.,6.,9.,10.,11.])
    monkeypatch.setattr(p,'perf_counter',lambda:next(ticks))
    profile=p.Profile('cpu')
    with profile.phase('outer'):
        with profile.phase('inner'):pass
    with profile.phase('inner'):pass
    result=profile.finish('completed')['phases']
    assert result['outer']['wall_seconds']==5.
    assert result['inner']['calls']==2 and result['inner']['wall_seconds']==5.
    assert result['inner']['first_wall_seconds']==2. and result['inner']['remaining_wall_seconds']==3.


def test_fake_cuda_events_are_collected_only_at_finish(monkeypatch):
    events=[];waited=[]
    class Event:
        def __init__(self,**kwargs):events.append(self)
        def record(self):pass
        def synchronize(self):waited.append(self)
        def elapsed_time(self,end):return 3.
    monkeypatch.setattr(torch.cuda,'Event',Event)
    monkeypatch.setattr(torch.cuda,'device',lambda *args:nullcontext())
    profile=p.Profile('cuda',True)
    for _ in range(2):
        with profile.phase('dit'):pass
    assert not waited
    result=profile.finish('completed')['phases']['dit']
    assert len(waited)==2 and len(events)==4
    assert result['cuda_ms']==6. and result['first_cuda_ms']==3. and result['remaining_cuda_ms']==3.
    assert not torch.cuda.is_initialized()


def test_cuda_measurement_failure_retains_host_result(monkeypatch):
    def unavailable(**kwargs):raise RuntimeError('event unavailable')
    monkeypatch.setattr(torch.cuda,'Event',unavailable)
    monkeypatch.setattr(torch.cuda,'device',lambda *args:nullcontext())
    profile=p.Profile('cuda',True)
    with profile.phase('dit'):pass
    result=profile.finish('completed')
    assert result['warnings'] and result['phases']['dit']['calls']==1
    assert 'cuda_ms' not in result['phases']['dit']


@pytest.mark.parametrize('mode',['txt','img','mask','out'])
def test_actual_image_operations_match_uninstrumented_path(manager,mode,monkeypatch):
    def options():return request(mode,keep_models_hot=False)
    with monkeypatch.context() as patch:
        unwrapped=manager._moss_image_run.__wrapped__.__get__(manager)
        patch.setattr(manager,'_moss_image_run',unwrapped)
        baseline=generate(manager,mode,options())
    state=torch.random.get_rng_state().clone()
    values=options();actual=generate(manager,mode,values)
    assert actual.tobytes()==baseline.tobytes()
    assert torch.equal(state,torch.random.get_rng_state())
    report=values['moss_image_actual']['performance'];phases=report['phases']
    assert report['status']=='completed' and not report['cuda_events']
    assert phases['generation.total']['calls']==1 and phases['denoise']['calls']==1
    assert phases['text.forward']['calls']==2
    effective=values['moss_image_actual']['sampling']['effective_steps']
    assert phases['dit.forward.positive']['calls']==effective and phases['dit.forward.null']['calls']==effective
    assert phases['vae.decode']['calls']>=1 and phases['postprocess']['calls']==1
    assert phases['transfer.stage.text_encoder']['calls']==1
    assert not manager.moss_image_components['transformer']._forward_hooks
    assert p._ACTIVE.get() is None and not torch.cuda.is_initialized()


@pytest.mark.parametrize('changes',[dict(cfg_scale=1.),dict(sampler='heun'),dict(moss_image_options={'uncond_skip_layers':[1],'slg_layers':[0],'slg_scale':.5})])
def test_actual_forward_counts_follow_guidance_and_solver(manager,changes):
    values=params(**changes);manager.generate_txt2img(values)
    actual=values['moss_image_actual'];phases=actual['performance']['phases']
    count=sum(row['calls'] for key,row in phases.items() if key.startswith('dit.forward.'))
    assert count==actual['sampling']['model_evaluations']
    if changes.get('cfg_scale')==1.:assert 'dit.forward.null' not in phases


def test_cancel_removes_hooks_and_next_request_starts_clean(manager):
    values=params()
    def cancel(*args):raise RuntimeError('timing cancellation')
    with pytest.raises(RuntimeError,match='timing cancellation'):
        manager.generate_txt2img(values,progress_callback=cancel)
    assert values['moss_image_actual']['performance']['status']=='failed'
    assert p._ACTIVE.get() is None
    assert not manager.moss_image_components['transformer']._forward_hooks
    again=params();manager.generate_txt2img(again)
    assert again['moss_image_actual']['performance']['phases']['dit.forward.positive']['calls']==2


def test_passthrough_has_no_dit_or_text_forward(manager):
    values=params(denoising_strength=0.)
    image=Image.new('RGB',(48,32),(10,80,200))
    result=manager.generate_img2img(values,image)[0][0]
    assert result.tobytes()==image.tobytes()
    phases=values['moss_image_actual']['performance']['phases']
    assert 'denoise' not in phases and not any('forward' in key for key in phases)


def test_context_isolated_between_threads():
    @p.generation_profile
    def execute(owner,values):
        values['moss_image_actual']={}
        with p.phase(values['tag'],cuda=False):pass
    def work(tag):
        values={'tag':tag};execute(SimpleNamespace(device='cpu'),values)
        return values['moss_image_actual']['performance']['phases']
    with ThreadPoolExecutor(2) as pool:rows=list(pool.map(work,['one','two']))
    assert 'one' in rows[0] and 'two' not in rows[0]
    assert 'two' in rows[1] and 'one' not in rows[1]


def test_performance_metadata_survives_png_save(manager,tmp_path,monkeypatch):
    from utils import image_utils
    values=params();image=manager.generate_txt2img(values)[0][0]
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(image,values,model_info=manager.current_model_info,output_filename='timing.png')
    with Image.open(tmp_path/name) as saved:
        actual=json.loads(saved.info['moss_image_actual'])
    assert actual['performance']==values['moss_image_actual']['performance']


def test_reused_parameter_dict_replaces_timing_and_shared_totals(manager):
    from core.inference.generation_timing import generation_timer
    values=params()
    manager.generate_txt2img(values)
    previous=values['moss_image_actual']['performance']
    generation_timer.reset()
    manager.generate_txt2img(values)
    current=values['moss_image_actual']['performance']
    assert current is not previous and current['phases']['dit.forward.positive']['calls']==2
    shared=generation_timer.phases_dict()
    for source,target in [('text.encode','time_text_encode'),('denoise','time_denoise'),('vae.final_decode','time_vae_decode')]:
        assert shared[target]==round(current['phases'][source]['wall_seconds'],3)


def test_event_option_and_hook_role_cleanup_after_exception():
    model=torch.nn.Identity()
    @p.generation_profile
    def execute(owner,values):
        values['moss_image_actual']={}
        p.watch(model,'dit.forward')
        @p.role_argument
        def forward(role):return model(torch.ones(1))
        forward('positive')
        raise ValueError('planned failure')
    values={}
    with pytest.raises(ValueError,match='planned failure'):
        with p.cuda_event_profile(True):execute(SimpleNamespace(device='cpu'),values)
    assert values['moss_image_actual']['performance']['phases']['dit.forward.positive']['calls']==1
    assert not model._forward_hooks and not model._forward_pre_hooks
    assert p._ROLE.get() is None and p._ACTIVE.get() is None and not p._EVENTS.get()
