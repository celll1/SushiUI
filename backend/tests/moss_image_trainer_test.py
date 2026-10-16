"""Staged actual shared trainer, image dataset and artifact lifecycle on CPU."""
from pathlib import Path
from types import SimpleNamespace
import torch
import pytest
from PIL import Image
from moss_image_loader_test import saved_components
from core.training.full_parameter_trainer import FullParameterTrainer
from core.training.lora_trainer import LoRATrainer
from api.arch_capabilities import TRAINING_UNSUPPORTED


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('latent_mode,text_mode',[('onthefly_gpu','onthefly_gpu'),('swap_onthefly','swap_onthefly'),('pre_encoded_cache','pre_encoded_cache'),('swap_onthefly','cpu_prefetch')])
def test_actual_shared_trainer_one_image_update_and_save(tmp_path,monkeypatch,method,latent_mode,text_mode):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    saved_components(tmp_path)
    monkeypatch.setitem(TRAINING_UNSUPPORTED,'moss_image',{})
    options=dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        attention_backend='native',train_config={'seed':17,'latent_encoding_mode':latent_mode,
        'text_encoding_mode':text_mode})
    owner=FullParameterTrainer(**options) if method=='full' else LoRATrainer(**options,lora_rank=2,lora_alpha=2)
    assert owner.is_moss_image and owner.arch.name=='moss_image'
    image=tmp_path/'target.png'
    Image.new('RGB',(32,32),(120,80,60)).save(image)
    second=tmp_path/'target_b.png'
    Image.new('RGB',(32,32),(80,120,60)).save(second)
    dataset=SimpleNamespace(unique_id='moss-tiny',dataset_root=tmp_path,
        items=[{'image_path':str(path),'caption':caption,'width':32,'height':32} for path,caption in ((image,'a cat'),(second,'a cat a cat a cat'))],
        reload_for_epoch=lambda **kwargs:None)
    masks=[]
    hook=owner.transformer.register_forward_pre_hook(lambda _module,args:masks.append(args[3].detach().clone()))
    initial={key:value.detach().clone() for key,value in owner.transformer.named_parameters() if value.requires_grad}
    owner.train([dataset],num_epochs=1,total_steps=1,batch_size=2,save_every_n_steps=1,
        sample_every_n_steps=0,sample_prompts=[],enable_bucketing=False,base_resolutions=[32],
        latent_encoding_mode=latent_mode,text_encoding_mode=text_mode)
    hook.remove()
    assert masks and all(mask.shape[0]==2 and (mask[0].sum()!=mask[1].sum()) for mask in masks)
    current=dict(owner.transformer.named_parameters())
    assert any(not torch.equal(value,current[key]) for key,value in initial.items())
    assert list(owner.output_dir.glob('*step_000001*.safetensors'))
    assert list(owner.output_dir.glob('*step_000001_optimizer.pt'))
    assert list(owner.output_dir.glob('*step_000001_state.json'))


@pytest.mark.parametrize('method',['full','lora'])
def test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method):
    import shutil
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    saved_components(tmp_path)
    monkeypatch.setitem(TRAINING_UNSUPPORTED,'moss_image',{})
    def owner(folder,resume=None):
        options=dict(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            attention_backend='native',resume_from_checkpoint=resume,train_config={'seed':17,
            'latent_encoding_mode':'swap_onthefly','text_encoding_mode':'swap_onthefly'})
        return FullParameterTrainer(**options) if method=='full' else LoRATrainer(**options,lora_rank=2,lora_alpha=2)
    items=[]
    for index in range(2):
        image=tmp_path/f'image{index}.png'
        Image.new('RGB',(32,32),(80+index*40,60,40)).save(image)
        items.append({'image_path':str(image),'caption':'a cat','width':32,'height':32})
    dataset=SimpleNamespace(unique_id='moss-resume',dataset_root=tmp_path,items=items,reload_for_epoch=lambda **kwargs:None)
    def train(trainer,resume=None):
        trainer.train([dataset],num_epochs=1,total_steps=2,batch_size=1,save_every_n_steps=1,
            max_step_saves_to_keep=4,max_optimizer_saves_to_keep=4,sample_every_n_steps=0,sample_prompts=[],
            enable_bucketing=False,base_resolutions=[32],latent_encoding_mode='swap_onthefly',
            text_encoding_mode='swap_onthefly',resume_from_checkpoint=resume)
    baseline=owner(tmp_path/'baseline'/'run')
    train(baseline)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000001*'):
        assert file.is_file()
        shutil.copy2(file,destination/file.name)
    resumed=owner(destination,'latest')
    loaded=[]
    original=resumed._load_one_optimizer_state
    def record(optimizer,state,name):
        result=original(optimizer,state,name)
        loaded.append((result,len(optimizer.state)))
        return result
    monkeypatch.setattr(resumed,'_load_one_optimizer_state',record)
    train(resumed,'latest')
    assert loaded and any(success and entries for success,entries in loaded)
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==2
    assert resumed.lr_scheduler.last_epoch==baseline.lr_scheduler.last_epoch
    assert list(destination.glob('*step_000002*.safetensors'))
