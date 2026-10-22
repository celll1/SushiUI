"""MOSS depth job cancellation, strict history and source-run boundary gates."""
from copy import deepcopy
import threading
import pytest
import torch
from core.pipeline import DiffusionPipelineManager
from core.models.moss_image.loader import load_components
from core.depth.conversion import construct
from core.models.moss_image.depth_conversion import validate_history
from moss_image_training_public_test import package
from depth_api_test import request
from api import depth_job,routes


def installed(tmp_path,monkeypatch):
    package(tmp_path);source=tmp_path/'base';parts=load_components(source,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='depth-boundary',source_type='directory',source=str(source))
    monkeypatch.setattr('core.pipeline.pipeline_manager',manager);monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    inventory=depth_job._inventory();monkeypatch.setattr(inventory,'ledger_path',lambda:tmp_path/'inventory.json');monkeypatch.setattr(depth_job,'_inventory',lambda:inventory)
    body=dict(model_path=str(source),output_name='candidate.safetensors',output_directory=str(tmp_path),remove=[],insert=[dict(before=4,donor=3,count=1)],
        prompts=['cat','dog'],holdout_prompts=1,width=64,height=64,teacher_steps=4,examples_per_prompt=3,local_updates=0,global_updates=0,precision='fp32')
    return manager,body


def test_incomplete_source_run_resume_is_refused_before_starting_a_worker(tmp_path,monkeypatch):
    manager,body=installed(tmp_path,monkeypatch);before=depth_job._thread
    response=request('POST','/models/depth/convert',json=dict(body,resume_state='not-opened.json'))
    assert response.status_code==422,response.text
    assert 'optimizer and training state together' in response.text
    assert depth_job._thread is before
    assert not (tmp_path/'candidate.depth').exists()


def test_observed_cpu_job_cancellation_restores_source_and_releases_gate(tmp_path,monkeypatch):
    from core.model_state_coordinator import model_state_coordinator
    manager,body=installed(tmp_path,monkeypatch)
    original=manager.moss_image_components['transformer'];weights=deepcopy(original.state_dict())
    entered=threading.Event();release=threading.Event();generate=manager.generate_txt2img
    def paused(params):
        entered.set()
        if not release.wait(10):raise AssertionError('test release not received')
        return generate(params)
    monkeypatch.setattr(manager,'generate_txt2img',paused)
    started=request('POST','/models/depth/convert',json=body)
    assert started.status_code==202,started.text
    try:
        assert entered.wait(10),'CPU worker did not enter generation'
        cancelled=request('DELETE','/models/depth/convert/'+started.json()['job_id'])
        assert cancelled.status_code==200,cancelled.text
        assert cancelled.json()['state']=='cancelling'
    finally:release.set()
    depth_job._thread.join(15);assert not depth_job._thread.is_alive()
    state=request('GET','/models/depth/convert').json();assert state['state']=='cancelled',state
    assert not model_state_coordinator.snapshot()['mutation']
    assert manager.moss_image_components['transformer'] is original
    for name,value in weights.items():torch.testing.assert_close(original.state_dict()[name],value,rtol=0,atol=0)
    assert not (tmp_path/'candidate.depth').exists()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('key',['target_count','source_count','target_config'])
def test_invalid_native_depth_history_is_rejected(tmp_path,key):
    value=package(tmp_path).eval();student,plan=construct(value,'moss_image',dict(remove=[],insert=[dict(before=4,donor=3,count=1)]))
    if key=='target_config':plan[key]=dict(plan[key],num_layers=7)
    else:plan[key]+=1
    with pytest.raises(ValueError):validate_history(student)


def test_forward_capture_preserves_primitive_skip_sets_only():
    from core.depth.examples import move
    assert move(frozenset({1,3}),'cpu')==frozenset({1,3})
    with pytest.raises(ValueError,match='primitive'):move(frozenset({object()}),'cpu')


def test_source_initialization_is_archived_without_activating_old_geometry(tmp_path):
    from core.models.moss_image.depth_conversion import export_metadata
    value=package(tmp_path).eval();student,plan=construct(value,'moss_image',dict(remove=[],insert=[dict(before=4,donor=3,count=1)]))
    source={'sushi.hybrid.initialization':'original-initialization','sushi.dit_structure_transition':'original-transition','moss_optimizer_warmstart':'original-seed'}
    result=export_metadata(student,{'moss_optimizer_warmstart':'original-seed'},source)
    assert plan['moss_source_initialization']==source
    assert not set(source).intersection(result)


def test_oversized_depth_history_never_publishes_an_unloadable_candidate(tmp_path):
    from core.depth.artifacts import describe_source,load_exact,publish
    package(tmp_path);path=tmp_path/'base';parts=load_components(path,torch_dtype=torch.float32)
    source=describe_source(path,'moss_image');teacher=load_exact(parts['transformer'],'moss_image',source)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=4,donor=3,count=1)]))
    plan['oversized_test']='x'*(4*1024*1024)
    with pytest.raises(ValueError,match='size limit'):publish(student,teacher,source,plan,'oversized.safetensors')
    assert not (tmp_path/'oversized.depth').exists()
    assert not list(tmp_path.glob('.sushi-depth-*'))
