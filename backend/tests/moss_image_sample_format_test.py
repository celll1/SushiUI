"""Actual MOSS training sample pixel/metadata formats, continuation and live edits."""
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from core.training.base_trainer import BaseTrainer
from core.training import training_sample_rpc as rpc
from api.training_media import cached_sample_params
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset


def owner(tmp_path, folder, method, resume=None):
    if method=='controlnet':
        from moss_image_control_training_test import owner as control_owner
        return control_owner(tmp_path,folder,resume)
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    options=dict(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        resume_from_checkpoint=resume,train_config=dict(seed=17,weight_dtype='fp32',mixed_precision=False))
    if method=='full':return FullParameterTrainer(**options)
    if method=='relora':return ReLoRATrainer(**options,lora_rank=2,lora_alpha=2,relora_merge_every=1)
    return LoRATrainer(**options,lora_rank=2,lora_alpha=2)


def train(trainer,data,fmt,resume=None,**changes):
    values=dict(num_epochs=3,total_steps=2,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_image_format=fmt,sample_prompts=[dict(positive='a cat',
            condition_image_path=data.items[0]['reference_images'][0] if getattr(trainer,'controlnet',None) is not None else None)],sample_width=32,sample_height=32,
        sample_steps=2,sample_guidance_scale=1.,sample_seed=17,
        enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',
        text_encoding_mode='swap_onthefly',resume_from_checkpoint=resume,
        max_step_saves_to_keep=4,max_optimizer_saves_to_keep=4)
    values.update(changes);trainer.train([data],**values)


@pytest.mark.parametrize('method',['lora','full','relora','controlnet'])
@pytest.mark.parametrize('fmt',['png','webp'])
def test_actual_sample_encoding_metadata_and_resume(tmp_path,monkeypatch,method,fmt):
    saved_components(tmp_path);data=dataset(tmp_path);saved=[]
    original=BaseTrainer._save_sample_with_metadata
    def save(self,image,path,**kw):
        pixels=np.array(image);original(self,image,path,**kw)
        with Image.open(path) as encoded:
            assert encoded.format==fmt.upper() and encoded.size==image.size
            if fmt=='png':assert np.array_equal(np.array(encoded),pixels)
        metadata=cached_sample_params(path)
        assert metadata['prompt']=='a cat' and metadata['seed']==str(kw['seed'])
        assert json.loads(metadata['moss_image_sampling_actual'])['sampler']=='euler'
        saved.append(path)
    monkeypatch.setattr(BaseTrainer,'_save_sample_with_metadata',save)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method);train(baseline,data,fmt)
    assert len(saved)>=2 and all(path.suffix=='.'+fmt for path in saved)
    assert not list((baseline.output_dir/'samples').glob('*.tmp'))
    destination=tmp_path/'resume'/'run';destination.mkdir(parents=True)
    patterns=['run_step_000001*']+(['run_lllite_step_000001*'] if method=='controlnet' else [])
    for pattern in patterns:
        for path in baseline.output_dir.glob(pattern):
            if path.is_file():shutil.copy2(path,destination/path.name)
    saved.clear()
    resumed=owner(tmp_path,destination,method,'latest');train(resumed,data,fmt,'latest')
    assert saved and all(path.suffix=='.'+fmt for path in saved)


@pytest.mark.parametrize('method',['lora','full','relora','controlnet'])
def test_public_format_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,
        'full_finetune' if method=='full' else method,extra_training_options={'sample_image_format':'png'})


def test_live_format_change_and_on_demand_use_current_settings(tmp_path,monkeypatch):
    from core.training.ops import moss_image_ops
    saved_components(tmp_path);data=dataset(tmp_path);trainer=owner(tmp_path,tmp_path/'run','lora')
    original=moss_image_ops.train_step;injected=[]
    def step(current,ctx):
        result=original(current,ctx)
        if not injected:
            config=dict(sample_every=1,prompts=[dict(positive='new cat',negative='')],width=32,height=32,
                sample_steps=2,image_format='png',guidance_scale=1.,seed=17)
            rpc.write_live_config(current.output_dir,dict(run_id=current.run_id,revision=1,config=config))
            injected.append(rpc.queue_request(current.output_dir,seed=777,run_id=current.run_id))
        return result
    monkeypatch.setattr(moss_image_ops,'train_step',step)
    train(trainer,data,'webp')
    samples=trainer.output_dir/'samples'
    assert list(samples.glob('step_000000_*.webp'))
    ondemand=list(samples.glob('*ondemand*.png'));assert len(ondemand)==1
    metadata=cached_sample_params(ondemand[0]);assert metadata['seed']=='777' and metadata['sample_settings_revision']=='1'
    assert metadata['prompt']=='new cat' and list(samples.glob('step_000002_*.png'))
    assert rpc.read_live_applied(trainer.output_dir,trainer.run_id)['revision']==1
    results=rpc.list_results(trainer.output_dir,trainer.run_id)
    assert results and results[0]['ok'] and results[0]['files'][0].endswith('.png')
