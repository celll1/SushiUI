"""Schedule-Free source consistency, public CPU carry and pre-update continuation."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import pytest
import torch
from api import depth_job,routes
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from core.models.moss_image.loader import load_components
from core.models.moss_image import schedule_free as sf
from core.models.moss_image.schedule_free_export import KEY as SF_KEY
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.conversion import construct
from core.depth.resume import sidecar_writer
from core.pipeline import DiffusionPipelineManager
from moss_image_training_public_test import package
from moss_image_vae_swap_test import dataset
from moss_image_depth_schedule_free_test import cpu_factory,owner,options,train
from depth_api_test import request


@pytest.fixture(scope='module')
def saved(tmp_path_factory):
    root=tmp_path_factory.mktemp('depth-sf-source')
    with pytest.MonkeyPatch.context() as patch:
        cpu_factory(patch);package(root);config=options();own=owner(root/'base',root/'source',config)
        data=dataset(root);train(own,data)
    return own.output_dir/'source_step_000002.safetensors',data,config


def loaded(tmp_path,saved):
    original,_,_=saved;folder=tmp_path/'source';shutil.copytree(original.parent,folder);path=folder/original.name
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    options=dict(DEPTH_CONVERSION_DEFAULTS,resume_optimizer=str(path.with_name('source_step_000002_optimizer.pt')),
        resume_state=str(path.with_name('source_step_000002_state.json')))
    return path,parts,description,teacher,options


@pytest.mark.parametrize('damage',['counter','mode','average','z-shape','variance','state-class','policy','missing-policy','evaluation-x','missing-tag','ema'])
def test_invalid_source_cannot_construct_a_writer(tmp_path,saved,damage):
    path,_,description,teacher,options=loaded(tmp_path,saved)
    file=Path(options['resume_optimizer']);payload=torch.load(file,map_location='cpu',weights_only=True)
    if damage=='counter':payload['k']+=1
    elif damage=='mode':payload['train_mode']=False
    elif damage=='average':payload['param_groups'][0][sf.GROUP_STATE]['weight_sum']=float('nan')
    elif damage=='z-shape':next(iter(payload['state'].values()))['z']=torch.zeros(1)
    elif damage=='variance':next(iter(payload['state'].values()))['exp_avg_sq'].fill_(float('nan'))
    elif damage=='state-class':payload['_sushi_opt_class']='AdamW'
    elif damage=='policy':payload['_sushi_training_runtime']['recipe']['schedule_free'].pop('optimizer_beta1')
    elif damage=='missing-policy':payload['_sushi_training_runtime']['recipe'].pop('schedule_free')
    elif damage=='evaluation-x':
        metadata=json.loads(description['metadata'][SF_KEY]);metadata['weight_mode']='evaluation_x';description['metadata'][SF_KEY]=json.dumps(metadata)
    elif damage=='missing-tag':description['metadata'].pop(SF_KEY)
    else:
        options['resume_ema']=str(path.with_name('source_step_000002_ema_state.pt'));torch.save({},options['resume_ema'])
    torch.save(payload,file)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    with pytest.raises(ValueError):sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    assert 'moss_resume' not in plan


@pytest.mark.parametrize('damage',['counter','owner','average','z-nan'])
def test_corrupt_target_refuses_before_loading_or_updating(tmp_path,monkeypatch,saved,damage):
    cpu_factory(monkeypatch);_,_,description,teacher,settings=loaded(tmp_path,saved)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    writer=sidecar_writer(settings,plan,student,'carried_step_000002',source=description,teacher=teacher)
    output=Path(publish(student,teacher,description,plan,'carried_step_000002.safetensors',sidecars=writer)['model_path'])
    file=output.with_name('carried_step_000002_optimizer.pt');payload=torch.load(file,map_location='cpu',weights_only=True)
    if damage=='counter':payload['k']=payload['step_count']=999
    elif damage=='owner':payload['_sushi_param_names'][0][0],payload['_sushi_param_names'][1][0]=payload['_sushi_param_names'][1][0],payload['_sushi_param_names'][0][0]
    elif damage=='average':payload['param_groups'][0][sf.GROUP_STATE]['lr_max']=-1.
    else:next(iter(payload['state'].values()))['z'].fill_(float('nan'))
    torch.save(payload,file)
    target=owner(output,output.parent,saved[2],'latest','carried')
    with pytest.raises(ValueError):train(target,saved[1],total=4,resume='latest')
    assert not (output.parent/'carried_step_000004.safetensors').exists()


@pytest.mark.parametrize('loaded_dtype',[torch.float32,torch.bfloat16])
def test_public_cpu_job_carries_schedule_free_source(tmp_path,monkeypatch,saved,loaded_dtype):
    cpu_factory(monkeypatch);path,parts,_,_,settings=loaded(tmp_path,saved)
    parts=load_components(path,torch_dtype=loaded_dtype)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='sf-depth',source_type='checkpoint',source=str(path))
    monkeypatch.setattr('core.pipeline.pipeline_manager',manager);monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    inventory=depth_job._inventory();monkeypatch.setattr(inventory,'ledger_path',lambda:tmp_path/'inventory.json');monkeypatch.setattr(depth_job,'_inventory',lambda:inventory)
    body=dict(model_path=str(path),output_name='carried_step_000002.safetensors',output_directory=str(tmp_path),remove=[],insert=[dict(before=4,donor=3,count=1)],
        prompts=['cat','dog'],holdout_prompts=1,width=64,height=64,teacher_steps=4,examples_per_prompt=3,
        local_updates=0,global_updates=0,precision='fp32',student_rollouts=False,
        resume_optimizer=settings['resume_optimizer'],resume_state=settings['resume_state'])
    started=request('POST','/models/depth/convert',json=body);assert started.status_code==202,started.text
    worker=depth_job._thread;worker.join(30);assert not worker.is_alive()
    state=request('GET','/models/depth/convert').json();assert state['state']=='completed',state
    output=Path(state['result']['model_path']);target=owner(output,output.parent,saved[2],'latest','carried')
    train(target,saved[1],total=4,resume='latest');assert target.optimizer.k==target._optimizer_update_step==2
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('checkpoint',[2,4])
def test_ordinary_schedule_free_pending_or_started_resume_preserves_averages(tmp_path,monkeypatch,checkpoint):
    cpu_factory(monkeypatch);package(tmp_path);config=options();data=dataset(tmp_path)
    baseline=owner(tmp_path/'base',tmp_path/'baseline'/'run',config)
    def run(own,resume=None):
        own.train([data],num_epochs=6,total_steps=8,batch_size=1,save_every_n_steps=2,sample_every_n_steps=0,
            enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',
            optimizer_type='adamw8bit_ringbuffer',multi_noise_timesteps=2,gradient_accumulation_steps=4,
            lr_scheduler_type='constant',resume_from_checkpoint=resume,max_optimizer_saves_to_keep=4)
    run(baseline)
    folder=tmp_path/'second';folder.mkdir()
    for file in baseline.output_dir.glob(f'run_step_{checkpoint:06d}*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    target=owner(tmp_path/'base',folder,config,'latest','run');run(target,'latest')
    for name,value in baseline.transformer.state_dict().items():torch.testing.assert_close(target.transformer.state_dict()[name],value,rtol=0,atol=0)
    assert target.optimizer.k==baseline.optimizer.k==2
    assert [g[sf.GROUP_STATE] for g in target.optimizer.param_groups]==[g[sf.GROUP_STATE] for g in baseline.optimizer.param_groups]


def test_empty_moment_migration_retains_nonzero_schedule_free_clocks(tmp_path,monkeypatch,saved):
    cpu_factory(monkeypatch);_,_,description,teacher,settings=loaded(tmp_path,saved)
    file=Path(settings['resume_optimizer']);payload=torch.load(file,map_location='cpu',weights_only=True);payload['state']={};torch.save(payload,file)
    averages=deepcopy([group[sf.GROUP_STATE] for group in payload['param_groups']])
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    writer=sidecar_writer(settings,plan,student,'carried_step_000002',source=description,teacher=teacher)
    output=Path(publish(student,teacher,description,plan,'carried_step_000002.safetensors',sidecars=writer)['model_path'])
    target=owner(output,output.parent,saved[2],'latest','carried');load=target.load_optimizer_state;observed=[]
    def capture(step):
        result=load(step);assert result and not target.optimizer.state and target.optimizer.k==target.optimizer.step_count==1
        assert [group[sf.GROUP_STATE] for group in target.optimizer.param_groups]==averages
        observed.append(True);return result
    monkeypatch.setattr(target,'load_optimizer_state',capture)
    train(target,saved[1],total=4,resume='latest')
    assert observed and target.optimizer.state and target.optimizer.k==target.optimizer.step_count==2
