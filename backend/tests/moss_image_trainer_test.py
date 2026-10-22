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
    assert owner.transformer.gradient_checkpointing==owner.gradient_checkpointing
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
@pytest.mark.parametrize('mnt,gas,total,checkpoint_step',[(1,1,2,1),(2,4,8,2),(1,1,4,2)])
def test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint_step,rejection=None,parent=False,swap=False,algorithm="lora",adapter_options=None,decompose=False,crop_options=None,resolution=32,regularization_options=None,depth_options=None,refiner_options=None,numerical_tolerance=1e-6):
    import shutil
    from core.training.ops import moss_image_ops
    from core.training.checkpoint_runtime import RUNTIME_KEY
    traces=[];noises=[]
    original_step=moss_image_ops.train_step
    original_noise=moss_image_ops.training_noise_like
    def record_step(trainer,ctx):
        traces.append((ctx.latents.detach().clone(),ctx.timesteps.detach().clone()))
        return original_step(trainer,ctx)
    def record_noise(trainer,reference):
        noise=original_noise(trainer,reference)
        noises.append(noise.detach().clone())
        return noise
    monkeypatch.setattr(moss_image_ops,'train_step',record_step)
    monkeypatch.setattr(moss_image_ops,'training_noise_like',record_noise)
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    if swap:
        from moss_image_training_public_test import package
        from moss_image_vae_swap_test import target_codec
        components={'transformer':package(tmp_path)}
        target=target_codec(tmp_path,16,3)
    elif parent and method=='lora':
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=True)
        components={}
    elif parent:
        from moss_image_training_public_test import package
        components={'transformer':package(tmp_path)}
    else:components=saved_components(tmp_path)
    monkeypatch.setitem(TRAINING_UNSUPPORTED,'moss_image',{})
    def owner(folder,resume=None):
        options=dict(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            attention_backend='native',resume_from_checkpoint=resume,train_config={'seed':17,
            'latent_encoding_mode':'swap_onthefly','text_encoding_mode':'swap_onthefly'})
        if swap:
            options['train_config'].update(vae_swap_source='file:'+str(target),bundle_vae=True,
                vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128)
        if parent and method=='full':
            from core.rewiring.spec import build_spec
            from core.models.moss_image.residual_unet import native_config
            from core.models.components.parent_grid import ParentGrid
            config=native_config(components['transformer'])
            options['train_config'].update(dit_rewiring_mode='configure',dit_rewiring_spec=build_spec('moss_image',
                [dict(name='main',block_count=config['num_layers'])],[],config,parent_grid=ParentGrid(16,32).declaration()))
        options['train_config'].update(crop_options or {})
        options['train_config'].update(regularization_options or {})
        options['train_config'].update(depth_options or {})
        options['train_config'].update(refiner_options or {})
        return FullParameterTrainer(**options) if method=='full' else LoRATrainer(**options,lora_rank=2,lora_alpha=2,adapter_algorithm=algorithm,adapter_config=adapter_options or {},weight_decompose=decompose)
    items=[]
    for index in range(4 if mnt==2 else 2):
        image=tmp_path/f'image{index}.png'
        Image.new('RGB',(resolution,resolution),(80+index*40,60,40)).save(image)
        items.append({'image_path':str(image),'caption':'a cat','width':resolution,'height':resolution})
    dataset=SimpleNamespace(unique_id='moss-resume',dataset_root=tmp_path,items=items,reload_for_epoch=lambda **kwargs:None)
    def train(trainer,resume=None,accumulation=gas):
        trainer.train([dataset],num_epochs=3,total_steps=total,batch_size=1,save_every_n_steps=checkpoint_step,
            multi_noise_timesteps=mnt,gradient_accumulation_steps=accumulation,
            max_step_saves_to_keep=4,max_optimizer_saves_to_keep=4,sample_every_n_steps=0,sample_prompts=[],
            enable_bucketing=False,base_resolutions=[resolution],latent_encoding_mode='swap_onthefly',
            text_encoding_mode='swap_onthefly',resume_from_checkpoint=resume,**(crop_options or {}))
    baseline=owner(tmp_path/'baseline'/'run')
    train(baseline)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    stem=f'run_step_{checkpoint_step:06d}'
    payload=torch.load(baseline.output_dir/(stem+'_optimizer.pt'),map_location='cpu',weights_only=True)
    assert bool(payload[RUNTIME_KEY]['gradients'])==(gas>1)
    baseline_traces=traces.copy();baseline_noises=noises.copy()
    traces.clear();noises.clear()
    for file in baseline.output_dir.glob(stem+'*'):
        assert file.is_file()
        shutil.copy2(file,destination/file.name)
    if rejection is not None:
        import hashlib
        optimizer_path=destination/(stem+'_optimizer.pt')
        invalid=torch.load(optimizer_path,map_location='cpu',weights_only=True)
        if rejection=='schema':invalid[RUNTIME_KEY]['schema_version']=True
        elif rejection=='gradient':
            key=next(iter(invalid[RUNTIME_KEY]['gradients']))
            invalid[RUNTIME_KEY]['gradients'][key]=invalid[RUNTIME_KEY]['gradients'][key].flatten()[:1]
        elif rejection=='rng':invalid[RUNTIME_KEY]['torch_cpu']=torch.zeros(1)
        if rejection=='optimizer_missing':optimizer_path.unlink()
        elif rejection!='gas':torch.save(invalid,optimizer_path)
        def hashes():return {file.name:hashlib.sha256(file.read_bytes()).hexdigest() for file in destination.glob(stem+'*')}
        before=hashes()
        refused=owner(destination,'latest')
        with pytest.raises(ValueError):train(refused,'latest',accumulation=gas*2 if rejection=='gas' else gas)
        assert hashes()==before
        return
    resumed=owner(destination,'latest')
    loaded=[]
    original=resumed._load_one_optimizer_state
    def record(optimizer,state,name):
        result=original(optimizer,state,name)
        loaded.append((result,len(optimizer.state)))
        return result
    monkeypatch.setattr(resumed,'_load_one_optimizer_state',record)
    train(resumed,'latest')
    assert loaded and all(success for success,_entries in loaded)
    assert len(traces)==total-checkpoint_step
    if swap or refiner_options:
        for key,value in baseline.vae.state_dict().items():
            assert value.dtype==resumed.vae.state_dict()[key].dtype and torch.equal(value,resumed.vae.state_dict()[key]),key
    for expected,actual in zip(baseline_traces[checkpoint_step:],traces):
        for index,(a,b) in enumerate(zip(expected,actual)):
            if refiner_options and index==0:
                torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
            else:assert torch.equal(a,b),(index,float((a-b).abs().max()))
    assert all(torch.equal(a,b) for a,b in zip(baseline_noises[checkpoint_step:],noises))
    for key,value in baseline.transformer.state_dict().items():
        torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=numerical_tolerance,rtol=numerical_tolerance)
    expected_optimizer=baseline.optimizer.state_dict()['state']
    actual_optimizer=resumed.optimizer.state_dict()['state']
    assert expected_optimizer.keys()==actual_optimizer.keys()
    for index,state in expected_optimizer.items():
        assert state.keys()==actual_optimizer[index].keys()
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value.cpu(),actual_optimizer[index][key].cpu(),atol=numerical_tolerance,rtol=numerical_tolerance)
            else:assert value==actual_optimizer[index][key]
    assert resumed._optimizer_update_step==baseline._optimizer_update_step==total//gas
    assert resumed.lr_scheduler.last_epoch==baseline.lr_scheduler.last_epoch
    assert list(destination.glob(f'*step_{total:06d}*.safetensors'))


@pytest.mark.parametrize('method',['full','lora'])
@pytest.mark.parametrize('rejection',['schema','gas','gradient','rng','optimizer_missing'])
def test_rejected_runtime_does_not_overwrite_source_checkpoint(tmp_path,monkeypatch,method,rejection):
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,2,4,8,2,rejection=rejection)
