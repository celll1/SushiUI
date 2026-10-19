"""Reference RGB identities participate in shared dataset-selection ledgers."""
from copy import deepcopy
from types import SimpleNamespace
import json,shutil
import pytest
import torch
from PIL import Image
import moss_image_reference_training_test as live
from core.models.moss_image import reference_training as refs


def datasets(root):
    result=[]
    for index in range(3):
        folder=root/str(index);folder.mkdir()
        data=live.dataset(folder);data.unique_id='refs-'+str(index)
        result.append(data)
    return result


def owner(root,folder,method='lora',resume=None,**changes):
    return live.owner(root,folder,method,resume=resume,resume_dataset_change_policy='rebase_remaining',**changes)


def train(trainer,data,resume=None,**changes):
    options=dict(num_epochs=2,total_steps=4,batch_size=1,save_every_n_steps=1,max_step_saves_to_keep=8,
        max_optimizer_saves_to_keep=8,sample_every_n_steps=0,enable_bucketing=False,base_resolutions=[32],
        use_reference_images=True,text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
        resume_dataset_change_policy='rebase_remaining',resume_from_checkpoint=resume)
    options.update(changes);trainer.train(data,**options)


def copy_checkpoint(source,destination,step):
    destination.mkdir(parents=True)
    for path in source.output_dir.glob(f'*step_{step:06d}*'):shutil.copy2(path,destination/path.name)
    for path in source.output_dir.glob('*_batch_plan_*.json.gz'):shutil.copy2(path,destination/path.name)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_reference_same_selection_exact_continuation(tmp_path,method,mode):
    live.equipped(tmp_path);data=datasets(tmp_path)[:2]
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,text_encoding_mode=mode)
    train(baseline,data,text_encoding_mode=mode)
    destination=tmp_path/'resumed'/'run';copy_checkpoint(baseline,destination,2)
    if method=='full_finetune':
        checkpoint=next(destination.glob('*step_000002.safetensors'))
        resumed=live.owner(tmp_path,destination,method,resume='latest',model_path=checkpoint,resume_dataset_change_policy='rebase_remaining',text_encoding_mode=mode)
    else:resumed=owner(tmp_path,destination,method,'latest',text_encoding_mode=mode)
    train(resumed,data,'latest',text_encoding_mode=mode)
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,target).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    assert refs.recipe(resumed)['source_manifest']=='moss-native-reference-ledger-v1'


@pytest.mark.parametrize('damage',['pixels','pairing','readd','order'])
def test_retained_and_readded_references_cannot_change(tmp_path,damage):
    from core.training.resume_batch_plan import make_plan,rebase_plan
    live.equipped(tmp_path);data=datasets(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run')
    if damage=='order':data[1].items[0]['reference_images']=[data[0].items[0]['reference_images'][0],data[1].items[0]['reference_images'][0]]
    refs.configure(trainer,data[:2],True)
    def plan(selected):return make_plan([[(item,ds)] for ds in selected for item in ds.items],selected,'normal','fixed',0)
    original=plan(data[:2])
    if damage=='readd':
        refs.configure(trainer,[data[0],data[2]],True)
        original,_=rebase_plan(original,1,plan([data[0],data[2]]))
    if damage=='pairing':data[1].items[0]['reference_images']=data[0].items[0]['reference_images']
    elif damage=='order':data[1].items[0]['reference_images'].reverse()
    else:Image.new('RGB',(48,32),'blue').save(data[1].items[0]['reference_images'][0])
    refs.configure(trainer,data[:2],True)
    with pytest.raises(ValueError,match='changed internally'):rebase_plan(original,1,plan(data[:2]))


def test_epoch_reload_restores_identity_and_refuses_changes(tmp_path):
    live.equipped(tmp_path);data=datasets(tmp_path)[:1];trainer=owner(tmp_path,tmp_path/'run')
    refs.configure(trainer,data,True);expected=data[0].items[0]['_reference_conditioning_identity']
    data[0].items=[{key:value for key,value in item.items() if key!='_reference_conditioning_identity'} for item in data[0].items]
    refs.refresh(trainer,data)
    assert data[0].items[0]['_reference_conditioning_identity']==expected
    Image.new('RGB',(48,32),'blue').save(data[0].items[0]['reference_images'][0])
    with pytest.raises(ValueError,match='content'):refs.refresh(trainer,data)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_reference_dataset_selection_add_remove_keeps_ledger_prefix(tmp_path,method,mode):
    from core.training.resume_batch_plan import load_plan
    live.equipped(tmp_path);data=datasets(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,text_encoding_mode=mode)
    train(baseline,data[:2],text_encoding_mode=mode)
    state=json.loads((baseline.output_dir/'run_step_000001_state.json').read_text())
    old=load_plan(baseline.output_dir,state['resume_batch_plan']);cursor=state['batch_idx']
    destination=tmp_path/'resumed'/'run';copy_checkpoint(baseline,destination,1)
    if method=='full_finetune':
        checkpoint=next(destination.glob('*step_000001.safetensors'))
        resumed=live.owner(tmp_path,destination,method,resume='latest',model_path=checkpoint,resume_dataset_change_policy='rebase_remaining',text_encoding_mode=mode)
    else:resumed=owner(tmp_path,destination,method,'latest',text_encoding_mode=mode)
    train(resumed,[data[0],data[2]],'latest',total_steps=3,text_encoding_mode=mode)
    revised=load_plan(destination,resumed._resume_batch_plan_ref)
    assert revised['batches'][:cursor]==old['batches'][:cursor]
    suffix=[tuple(entry[:3]) for batch in revised['batches'][cursor:] for entry in batch]
    completed={tuple(entry[:3]) for batch in old['batches'][:cursor] for entry in batch}
    assert not completed.intersection(suffix)
    assert all(entry[0]!='refs-1' for entry in suffix)
    assert any(entry[0]=='refs-2' for entry in suffix)
    assert resumed._resume_plan_rebased


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
def test_public_reference_rebase_create_edit_yaml(tmp_path,monkeypatch,method):
    live.equipped(tmp_path)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    _,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,return_config=True,
        extra_training_options=dict(use_reference_images=True,text_encoding_mode='onthefly_gpu',resume_dataset_change_policy='rebase_remaining'))
    assert config['resume_dataset_change_policy']=='rebase_remaining'


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
def test_reference_rebase_pending_mnt_gas_ema(tmp_path,method):
    live.equipped(tmp_path);data=datasets(tmp_path)[:2]
    config=dict(gradient_accumulation_steps=3,multi_noise_timesteps=2,use_ema=True)
    options=dict(total_steps=6,gradient_accumulation_steps=3,multi_noise_timesteps=2)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,**config)
    train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';copy_checkpoint(baseline,destination,4)
    if method=='full_finetune':
        checkpoint=next(path for path in destination.glob('*step_000004.safetensors') if '_ema_' not in path.name)
        resumed=live.owner(tmp_path,destination,method,resume='latest',model_path=checkpoint,
            resume_dataset_change_policy='rebase_remaining',**config)
    else:resumed=owner(tmp_path,destination,method,'latest',**config)
    train(resumed,data,'latest',**options)
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,target).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('damage',['pixels','pairing'])
def test_actual_resume_rejects_changed_retained_refs_before_updates(tmp_path,damage):
    live.equipped(tmp_path);data=datasets(tmp_path)[:2]
    baseline=owner(tmp_path,tmp_path/'baseline'/'run');train(baseline,data)
    destination=tmp_path/'resumed'/'run';copy_checkpoint(baseline,destination,1)
    resumed=owner(tmp_path,destination,resume='latest');before=deepcopy(resumed.transformer.state_dict())
    if damage=='pixels':Image.new('RGB',(48,32),'blue').save(data[0].items[0]['reference_images'][0])
    else:data[0].items[0]['reference_images']=data[1].items[0]['reference_images']
    with pytest.raises(ValueError,match='changed internally|differs|content|pairing'):train(resumed,data,'latest',total_steps=3)
    assert all(torch.equal(value,resumed.transformer.state_dict()[key]) for key,value in before.items())


def test_reference_identity_is_per_run_and_ignores_png_metadata(tmp_path):
    from PIL.PngImagePlugin import PngInfo
    live.equipped(tmp_path);data=datasets(tmp_path)[:1];trainer=owner(tmp_path,tmp_path/'run')
    refs.configure(trainer,data,True);key='_reference_conditioning_identity';previous=data[0].items[0][key]
    path=data[0].items[0]['reference_images'][0]
    with Image.open(path) as image:pixels=image.copy()
    info=PngInfo();info.add_text('comment','changed container metadata');pixels.save(path,pnginfo=info)
    refs.configure(trainer,data,True)
    assert data[0].items[0][key]==previous
    refs.configure(trainer,data,True,resume_policy='strict')
    assert all(key not in item for item in data[0].items)
    refs.configure(trainer,data,True)
    refs.configure(trainer,data,False)
    assert all(key not in item for item in data[0].items)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
def test_mutable_vision_reference_ledger_exact_continuation(tmp_path,method):
    live.equipped(tmp_path);data=datasets(tmp_path)[:2]
    if method=='full_finetune':
        from moss_image_vision_training_test import owner as visual_owner
    elif method=='relora':
        from moss_image_vision_relora_test import owner as visual_owner
    else:
        from moss_image_vision_adapters_test import owner as adapter_owner
        def visual_owner(root,folder,**kwargs):return adapter_owner(root,folder,method,**kwargs)
    config=dict(resume_dataset_change_policy='rebase_remaining')
    baseline=visual_owner(tmp_path,tmp_path/'baseline'/'run',**config)
    train(baseline,data)
    destination=tmp_path/'resumed'/'run';copy_checkpoint(baseline,destination,2)
    extra={}
    if method=='full_finetune':extra['model_path']=next(destination.glob('*step_000002.safetensors'))
    resumed=visual_owner(tmp_path,destination,resume='latest',**config,**extra)
    train(resumed,data,'latest')
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,target).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
def test_actual_epoch_reload_rebinds_reference_ledger_identity(tmp_path,method):
    live.equipped(tmp_path);data=datasets(tmp_path)[:1];calls=[]
    original=deepcopy(data[0].items)
    def reload(**kwargs):calls.append(kwargs['epoch_num']);return deepcopy(original)
    data[0].reload_for_epoch=reload
    trainer=owner(tmp_path,tmp_path/'run',method)
    train(trainer,data,total_steps=4)
    assert len(set(calls))>=2
    assert all('_reference_conditioning_identity' in item for item in data[0].items)


def test_old_reference_runtime_cannot_silently_enable_rebase(tmp_path):
    live.equipped(tmp_path);data=datasets(tmp_path)[:1];trainer=owner(tmp_path,tmp_path/'run')
    refs.configure(trainer,data,True,resume_policy='strict');legacy=refs.recipe(trainer)
    refs.configure(trainer,data,True);current=refs.recipe(trainer)
    with pytest.raises(ValueError,match='reference conditioning'):
        trainer.arch.validate_training_runtime_recipe(trainer,dict(native_references=legacy),dict(native_references=current))
