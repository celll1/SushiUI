"""Public CPU fold jobs, selective Full-state carry and clean Parent artifacts."""
from copy import deepcopy
from pathlib import Path
import shutil
import threading
from unittest.mock import patch
import pytest
import torch
from api import depth_job,routes
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.conversion import construct
from core.depth.fitting import fit
from core.models.moss_image.loader import load_components
from core.pipeline import DiffusionPipelineManager
from depth_api_test import request
from moss_image_training_public_test import package
from moss_image_native_depth_resume_test import source,arguments,train,by_name
from moss_image_depth_linear_test import examples,settings,call


@pytest.fixture(scope='module')
def saved_source(tmp_path_factory):return source(tmp_path_factory.mktemp('linear-full-source'))


def installed(tmp_path,monkeypatch,saved=None):
    if saved is None:package(tmp_path);path=tmp_path/'base'
    else:
        original,_,_=saved;shutil.copytree(original.parent,tmp_path/'source');path=tmp_path/'source'/original.name
    parts=load_components(path,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='moss-linear-source',source_type='checkpoint' if path.is_file() else 'directory',source=str(path))
    monkeypatch.setattr('core.pipeline.pipeline_manager',manager);monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    inventory=depth_job._inventory();monkeypatch.setattr(inventory,'ledger_path',lambda:tmp_path/'inventory.json');monkeypatch.setattr(depth_job,'_inventory',lambda:inventory)
    body=dict(model_path=str(path),output_name='folded.safetensors',output_directory=str(tmp_path),remove=[1],insert=[],
        prompts=['cat','dog'],holdout_prompts=1,width=64,height=64,teacher_steps=4,examples_per_prompt=3,
        local_updates=0,global_updates=0,precision='fp32',max_relative_rms=1.,student_rollouts=False,
        compensation='linear_fold',linear_rank=16,linear_tokens_per_example=32)
    return manager,path,body


def finished(body):
    with patch('torch.optim.AdamW',side_effect=AssertionError('Analytical job must not construct an optimizer')):
        started=request('POST','/models/depth/convert',json=body)
        assert started.status_code==202,started.text
        worker=depth_job._thread;worker.join(30);assert not worker.is_alive()
    return request('GET','/models/depth/convert').json()


@pytest.mark.parametrize('reset',[True,False])
def test_public_fold_selectively_carries_full_moments_and_normal_continuation(tmp_path,monkeypatch,saved_source,reset):
    from core.training.full_parameter_trainer import FullParameterTrainer
    manager,path,body=installed(tmp_path,monkeypatch,saved_source)
    original=manager.moss_image_components['transformer'];weights=deepcopy(original.state_dict())
    payload=torch.load(path.with_name('source_step_000002_optimizer.pt'),map_location='cpu',weights_only=True);moments=by_name(payload)
    body.update(output_name='carried_step_000002.safetensors',resume_reset_fitted=reset,
        resume_optimizer=str(path.with_name('source_step_000002_optimizer.pt')),
        resume_state=str(path.with_name('source_step_000002_state.json')),resume_ema=str(path.with_name('source_step_000002_ema_state.pt')))
    state=finished(body);assert state['state']=='completed',state
    for name,value in weights.items():torch.testing.assert_close(original.state_dict()[name],value,rtol=0,atol=0)
    assert manager.moss_image_components['transformer'] is original
    output=Path(state['result']['model_path']);record=state['result']['record'];assert record['linear_folds']
    restored=load_components(output,torch_dtype=torch.float32)
    assert restored['provenance']['depth_conversion']['compensation']=='linear_fold'
    assert restored['provenance']['depth_conversion']['linear_fold_count']==len(record['linear_folds'])
    target=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments())
    load=target.load_optimizer_state;observed=[]
    def capture(step):
        result=load(step);names=target._build_ema_param_name_map()
        current={names[id(p)]:target.optimizer.state.get(p) for group in target.optimizer.param_groups for p in group['params']}
        fitted={'transformer.'+name for name in record['fitted_parameters']} if reset else set()
        for old,new in record['parameter_map'].items():
            a='transformer.'+old;b=None if new is None else 'transformer.'+new
            if b is None or a not in moments:continue
            if b in fitted:assert not current[b]
            else:
                for key,value in moments[a].items():
                    if isinstance(value,torch.Tensor):torch.testing.assert_close(current[b][key],value,rtol=0,atol=0)
        optimizer_step=target.optimizer.step
        def oracle(*args,**kwargs):
            parameter=dict(target.transformer.named_parameters())[record['fitted_parameters'][0]]
            group=next(g for g in target.optimizer.param_groups if any(p is parameter for p in g['params']))
            state=target.optimizer.state.get(parameter,{});age=int(state.get('step',0))+1;b1,b2=group['betas']
            gradient=parameter.grad.detach().double();before=parameter.detach().double()
            first=state.get('exp_avg',torch.zeros_like(parameter)).double()*b1+(1-b1)*gradient
            second=state.get('exp_avg_sq',torch.zeros_like(parameter)).double()*b2+(1-b2)*gradient.square()
            expected=before*(1-group['lr']*group['weight_decay'])-group['lr']/(1-b1**age)*first/(second.sqrt()/(1-b2**age)**.5+group['eps'])
            answer=optimizer_step(*args,**kwargs);torch.testing.assert_close(parameter.double(),expected,rtol=3e-5,atol=2e-7)
            observed.append(True);return answer
        target.optimizer.step=oracle;return result
    monkeypatch.setattr(target,'load_optimizer_state',capture)
    data=saved_source[1];train(target,data,total=6,resume='latest');assert len(observed)==2
    folder=tmp_path/'second';folder.mkdir()
    for file in output.parent.glob('carried_step_000004*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    again=FullParameterTrainer(model_path=str(output),output_dir=str(folder),run_name='carried',resume_from_checkpoint='latest',**arguments())
    train(again,data,total=6,resume='latest')
    for name,value in target.transformer.state_dict().items():torch.testing.assert_close(again.transformer.state_dict()[name],value,rtol=0,atol=0)
    assert not torch.cuda.is_initialized()


def test_cpu_cancel_during_linear_solve_restores_source_and_publishes_nothing(tmp_path,monkeypatch):
    from core.depth import linear
    from core.model_state_coordinator import model_state_coordinator
    manager,_,body=installed(tmp_path,monkeypatch);original=manager.moss_image_components['transformer'];weights=deepcopy(original.state_dict())
    entered=threading.Event();release=threading.Event();solve=linear.solve
    def paused(*args,**kwargs):
        entered.set();assert release.wait(10);return solve(*args,**kwargs)
    monkeypatch.setattr(linear,'solve',paused)
    started=request('POST','/models/depth/convert',json=body);assert started.status_code==202,started.text
    try:
        assert entered.wait(10)
        response=request('DELETE','/models/depth/convert/'+started.json()['job_id']);assert response.status_code==200
    finally:release.set()
    worker=depth_job._thread;worker.join(20);assert not worker.is_alive()
    assert request('GET','/models/depth/convert').json()['state']=='cancelled'
    assert not (tmp_path/'folded.depth').exists() and not model_state_coordinator.snapshot()['mutation']
    assert manager.moss_image_components['transformer'] is original
    for name,value in weights.items():torch.testing.assert_close(original.state_dict()[name],value,rtol=0,atol=0)


@pytest.mark.parametrize('layout',['flat','hybrid'])
def test_clean_parent_refiner_fold_restores_generation_contract(tmp_path,layout):
    from moss_image_clean_io_parent_spatial_checkpoint_test import converted
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_generation_backend_test import params
    _,path,_=converted(tmp_path,2,layout)
    owner=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'refiner'),**arguments(dict(latent_refiner='attach',latent_refiner_width=6)))
    owner.transformer.eval().zero_grad(set_to_none=True);path=owner.adapter.write_checkpoint(0,0,tmp_path/'refiner.safetensors')
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image');teacher=load_exact(parts['transformer'],'moss_image',description)
    codec=deepcopy(parts['provenance']['clean_codec_io']);refiner=deepcopy(teacher.latent_detail_refiner.state_dict())
    student,plan=construct(teacher,'moss_image',dict(remove=[1],insert=[]));training,holdout=examples(teacher,size=16)
    fit(teacher,student,plan,training,holdout,settings(),call)
    output=publish(student,teacher,description,plan,'parent-linear.safetensors')['model_path']
    restored=load_components(output,torch_dtype=torch.float32)
    assert restored['provenance']['clean_codec_io']==codec
    for name,value in refiner.items():torch.testing.assert_close(restored['transformer'].latent_detail_refiner.state_dict()[name],value,rtol=0,atol=0)
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(restored,model_id='parent-linear',source_type='checkpoint',source=output)
    parameters=params(width=128,height=128,cfg_scale=1.,steps=2);images,_,_=manager.generate_txt2img(parameters)
    assert images[0].size==(128,128) and parameters['moss_image_actual']['provenance']['depth_conversion']['compensation']=='linear_fold'
