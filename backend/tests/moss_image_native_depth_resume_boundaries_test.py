"""Reject incompatible source sidecars and exercise the public CPU migration worker."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import pytest
import torch
from core.models.moss_image.depth_resume import _owners,inspect_source,validate_receipt
from core.models.moss_image.loader import load_components
from core.depth.artifacts import describe_source,load_exact
from core.depth.conversion import construct
from core.depth.resume import sidecar_writer
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from moss_image_native_depth_resume_test import source,arguments,train


@pytest.fixture(scope='module')
def saved_source(tmp_path_factory):
    root=tmp_path_factory.mktemp('depth-source-boundaries')
    return source(root)


def installed(tmp_path,saved_source):
    original,data,config=saved_source
    folder=tmp_path/'source';shutil.copytree(original.parent,folder)
    path=folder/original.name
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    options=dict(DEPTH_CONVERSION_DEFAULTS,output_name='carried_step_000002.safetensors',
        resume_state=str(path.with_name('source_step_000002_state.json')),
        resume_optimizer=str(path.with_name('source_step_000002_optimizer.pt')),
        resume_ema=str(path.with_name('source_step_000002_ema_state.pt')))
    return path,data,config,parts,description,teacher,options


@pytest.mark.parametrize('failure',['missing-ema','wrong-step','pending-gradient','rng','ema-shape','ema-decay','schedule-free','unowned-state','missing-gas','runtime-gas-bool','empty-owners'])
def test_invalid_source_never_produces_a_writer(tmp_path,saved_source,failure):
    path,_,_,_,description,teacher,options=installed(tmp_path,saved_source)
    if failure=='missing-ema':options['resume_ema']=None
    elif failure in ('wrong-step','missing-gas'):
        state=json.loads(Path(options['resume_state']).read_text(encoding='utf-8'));state['global_step']=4
        if failure=='missing-gas':state.pop('gradient_accumulation_steps');state['global_step']=2
        Path(options['resume_state']).write_text(json.dumps(state),encoding='utf-8')
    elif failure.startswith('ema-'):
        ema=torch.load(options['resume_ema'],weights_only=True,map_location='cpu')
        if failure=='ema-shape':ema['shadow'][next(iter(ema['shadow']))]=torch.zeros(1)
        else:ema['decay']=float('nan')
        torch.save(ema,options['resume_ema'])
    else:
        payload=torch.load(options['resume_optimizer'],weights_only=True,map_location='cpu');runtime=payload['_sushi_training_runtime']
        if failure=='pending-gradient':runtime['gradients']['transformer.bad']=torch.ones(1)
        elif failure=='rng':runtime['torch_cpu']=torch.zeros(1,dtype=torch.uint8)
        elif failure=='schedule-free':runtime['recipe']['schedule_free']={}
        elif failure=='runtime-gas-bool':runtime['gradient_accumulation_steps']=True
        elif failure=='empty-owners':payload['state']={};payload['param_groups']=[];payload['_sushi_param_names']=[]
        else:payload['state'][999999]={}
        torch.save(payload,options['resume_optimizer'])
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    with pytest.raises(ValueError):sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    assert 'moss_resume' not in plan


@pytest.mark.parametrize('value',[None,[],{}, {'state':{},'param_groups':[{}],'_sushi_param_names':[[]],'_sushi_opt_class':'AdamW'},
    {'state':{},'param_groups':[{'params':[True]}],'_sushi_param_names':[['a']],'_sushi_opt_class':'AdamW'},
    {'state':{},'param_groups':[{'params':[0]}],'_sushi_param_names':['a'],'_sushi_opt_class':'AdamW'}])
def test_malformed_optimizer_ownership_fails_explicitly(value):
    with pytest.raises(ValueError):_owners(value)


def test_source_mutation_after_validation_is_rejected(tmp_path,saved_source):
    _,_,_,_,description,teacher,options=installed(tmp_path,saved_source)
    inspect_source(options,description,teacher)
    path=Path(options['resume_state']);path.write_text(path.read_text(encoding='utf-8')+' ',encoding='utf-8')
    with pytest.raises(ValueError,match='changed'):inspect_source(options,description,teacher)


def test_source_mutation_after_writer_creation_prevents_publication(tmp_path,saved_source):
    _,_,_,_,description,teacher,options=installed(tmp_path,saved_source)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    writer=sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    validate_receipt(plan)
    corrupted=deepcopy(plan);corrupted['moss_resume']['source_step']=4
    with pytest.raises(ValueError):validate_receipt(corrupted)
    path=Path(options['resume_state']);path.write_text(path.read_text(encoding='utf-8')+' ',encoding='utf-8')
    with pytest.raises(ValueError,match='changed'):writer(tmp_path)
    assert not (tmp_path/'carried_step_000002_state.json').exists()


def test_public_cpu_job_carries_source_and_result_trains(tmp_path,monkeypatch,saved_source):
    from core.pipeline import DiffusionPipelineManager
    from core.training.full_parameter_trainer import FullParameterTrainer
    from api import depth_job,routes
    from depth_api_test import request
    path,data,config,parts,_,_,options=installed(tmp_path,saved_source)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='depth-carry-source',source_type='checkpoint',source=str(path))
    monkeypatch.setattr('core.pipeline.pipeline_manager',manager)
    monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    inventory=depth_job._inventory();monkeypatch.setattr(inventory,'ledger_path',lambda:tmp_path/'inventory.json');monkeypatch.setattr(depth_job,'_inventory',lambda:inventory)
    body=dict(model_path=str(path),output_name=options['output_name'],output_directory=str(tmp_path),remove=[],insert=[dict(before=2,donor=1,count=1)],
        prompts=['cat','dog'],holdout_prompts=1,width=64,height=64,teacher_steps=4,examples_per_prompt=3,
        local_updates=0,global_updates=0,precision='fp32',student_rollouts=False,
        **{key:options[key] for key in ('resume_state','resume_optimizer','resume_ema')})
    started=request('POST','/models/depth/convert',json=body)
    assert started.status_code==202,started.text
    worker=depth_job._thread;worker.join(30)
    assert not worker.is_alive()
    state=request('GET','/models/depth/convert').json()
    assert state['state']=='completed',state
    output=Path(state['result']['model_path'])
    owner=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments(config))
    train(owner,data,total=4,resume='latest')
    assert owner._optimizer_update_step==2 and owner._ema_step_counter==2
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('failure',['marker','recipe','owner','ema-disabled','ema-missing','ema-counter','ema-options'])
def test_carried_runtime_cannot_be_adopted_with_a_different_contract(tmp_path,saved_source,failure):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.depth.artifacts import publish
    path,data,config,_,description,teacher,options=installed(tmp_path,saved_source)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    writer=sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    output=Path(publish(student,teacher,description,plan,options['output_name'],sidecars=writer)['model_path'])
    file=output.with_name('carried_step_000002_optimizer.pt');payload=torch.load(file,map_location='cpu',weights_only=True)
    if failure=='marker':payload['_sushi_training_runtime']['moss_depth_resume']['step']=4
    elif failure=='recipe':payload['_sushi_training_runtime']['recipe']['mnt_sampling']['iterations']=99
    elif failure=='owner':payload['_sushi_training_runtime']['moss_depth_resume']['target_owners']=[]
    elif failure=='ema-disabled':config=dict(config,use_ema=False)
    elif failure=='ema-options':config=dict(config,ema_decay=.8)
    else:
        ema_file=output.with_name('carried_step_000002_ema_state.pt')
        if failure=='ema-missing':ema_file.unlink()
        else:
            ema=torch.load(ema_file,map_location='cpu',weights_only=True);ema['step_counter']=999;torch.save(ema,ema_file)
    torch.save(payload,file)
    owner=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments(config))
    with pytest.raises(ValueError,match='MOSS depth'):train(owner,data,total=4,resume='latest')
    assert not (output.parent/'carried_step_000004.safetensors').exists()


def test_all_empty_named_states_still_adopt_and_initialize_on_next_update(tmp_path,saved_source,monkeypatch):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.depth.artifacts import publish
    path,data,config,_,description,teacher,options=installed(tmp_path,saved_source)
    file=Path(options['resume_optimizer']);payload=torch.load(file,map_location='cpu',weights_only=True)
    payload['state']={};torch.save(payload,file)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    writer=sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    output=Path(publish(student,teacher,description,plan,options['output_name'],sidecars=writer)['model_path'])
    owner=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments(config))
    load=owner.load_optimizer_state;observed=[]
    def capture(step):
        answer=load(step);assert answer and not owner.optimizer.state
        observed.append(True);return answer
    monkeypatch.setattr(owner,'load_optimizer_state',capture)
    train(owner,data,total=4,resume='latest')
    assert observed and owner.optimizer.state
    assert all(int(row['step'])==1 for row in owner.optimizer.state.values())
