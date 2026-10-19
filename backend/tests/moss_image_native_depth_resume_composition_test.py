"""Depth-state carry with clean Parent codecs and CPU-emulated grouped transfer slots."""
from pathlib import Path
import shutil
import pytest
import torch
from core.training.full_parameter_trainer import FullParameterTrainer
from core.depth.artifacts import describe_source,load_exact,publish
from core.depth.conversion import construct
from core.depth.resume import sidecar_writer
from core.models.moss_image.loader import load_components
from api.param_defaults import DEPTH_CONVERSION_DEFAULTS
from moss_image_vae_swap_test import dataset
from moss_image_native_depth_resume_test import arguments,converted


def run(owner,data,total=2,gas=2,resolution=32,resume=None):
    owner.train([data],num_epochs=6,total_steps=total,batch_size=1,save_every_n_steps=2,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[resolution],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',
        multi_noise_timesteps=2,gradient_accumulation_steps=gas,lr_scheduler_type='constant',resume_from_checkpoint=resume,max_optimizer_saves_to_keep=4)


def test_clean_parent_hybrid_refiner_source_run_carries_and_continues(tmp_path):
    from moss_image_clean_io_parent_spatial_checkpoint_test import converted as clean
    _,base,_=clean(tmp_path,2,'hybrid')
    config=dict(latent_refiner='attach',latent_refiner_width=6)
    owner=FullParameterTrainer(model_path=str(base),output_dir=str(tmp_path/'source'),**arguments(config))
    data=dataset(tmp_path);run(owner,data,resolution=128)
    path=owner.output_dir/'source_step_000002.safetensors'
    output,plan=converted(tmp_path,path)
    target=FullParameterTrainer(model_path=str(output),output_dir=str(output.parent),run_name='carried',resume_from_checkpoint='latest',**arguments(config))
    run(target,data,total=6,resolution=128,resume='latest')
    folder=tmp_path/'second';folder.mkdir()
    for file in output.parent.glob('carried_step_000004*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    again=FullParameterTrainer(model_path=str(output),output_dir=str(folder),run_name='carried',resume_from_checkpoint='latest',**arguments(config))
    run(again,data,total=6,resolution=128,resume='latest')
    for name,value in target.transformer.state_dict().items():torch.testing.assert_close(again.transformer.state_dict()[name],value,rtol=0,atol=0)
    assert target.transformer.local_refiner_manifest==again.transformer.local_refiner_manifest
    assert target.arch.training_runtime_recipe(target)['prediction_contract']['training']=='sample'
    assert not torch.cuda.is_initialized()


def named_states(payload):
    return {name:chunk['state'].get(number) for chunk in payload['_sushi_fused_group_states']
        for names,group in zip(chunk['_sushi_param_names'],chunk['param_groups']) for name,number in zip(names,group['params'])}


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_grouped_source_run_repartitions_named_moments_and_continues(tmp_path,monkeypatch,algorithm):
    from moss_image_training_public_test import package
    from moss_image_frozen_swap_integration_test import cpu_setup
    cpu_setup(monkeypatch);package(tmp_path);data=dataset(tmp_path)
    config=dict(optimizer=algorithm,num_optimizer_groups=3,blocks_to_swap=3,gradient_checkpointing=True,
        gradient_accumulation_steps=1,use_ema=False)
    def owner(path,folder,resume=None):
        return FullParameterTrainer(model_path=str(path),output_dir=str(folder),run_name='carried' if resume else 'source',
            blocks_to_swap=3,num_optimizer_groups=3,resume_from_checkpoint=resume,**arguments(config))
    before=owner(tmp_path/'base',tmp_path/'source');run(before,data,gas=1)
    path=before.output_dir/'source_step_000002.safetensors'
    original=named_states(torch.load(path.with_name('source_step_000002_optimizer.pt'),map_location='cpu',weights_only=True))
    parts=load_components(path,torch_dtype=torch.float32);description=describe_source(path,'moss_image')
    teacher=load_exact(parts['transformer'],'moss_image',description)
    student,plan=construct(teacher,'moss_image',dict(remove=[],insert=[dict(before=2,donor=1,count=1)]))
    options=dict(DEPTH_CONVERSION_DEFAULTS,output_name='carried_step_000002.safetensors',
        resume_state=str(path.with_name('source_step_000002_state.json')),resume_optimizer=str(path.with_name('source_step_000002_optimizer.pt')))
    writer=sidecar_writer(options,plan,student,'carried_step_000002',source=description,teacher=teacher)
    output=Path(publish(student,teacher,description,plan,options['output_name'],sidecars=writer)['model_path'])
    target=owner(output,output.parent,'latest');load=target.load_optimizer_state;observed=[]
    def capture(step):
        answer=load(step);names=target._build_ema_param_name_map()
        current={names[id(p)]:optimizer.state.get(p) for optimizer in target.fused_optimizer_groups.optimizers for group in optimizer.param_groups for p in group['params']}
        for old,new in plan['parameter_map'].items():
            a='transformer.'+old;b=None if new is None else 'transformer.'+new
            if b is not None and original.get(a):
                for key,value in original[a].items():
                    if isinstance(value,torch.Tensor):torch.testing.assert_close(current[b][key],value,rtol=0,atol=0)
        for name in plan['fresh_parameters']:assert not current.get('transformer.'+name)
        observed.append(True);return answer
    monkeypatch.setattr(target,'load_optimizer_state',capture)
    run(target,data,total=6,gas=1,resume='latest');assert observed
    folder=tmp_path/'second';folder.mkdir()
    for file in output.parent.glob('carried_step_000004*'):
        if file.is_file():shutil.copy2(file,folder/file.name)
    again=owner(output,folder,'latest');run(again,data,total=6,gas=1,resume='latest')
    for name,value in target.transformer.state_dict().items():torch.testing.assert_close(again.transformer.state_dict()[name],value,rtol=0,atol=0)
    assert not torch.cuda.is_initialized()
