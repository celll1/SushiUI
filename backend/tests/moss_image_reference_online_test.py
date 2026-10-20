"""Native static references coexist with journal-owned unpaired online targets."""
from copy import deepcopy
import shutil
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
import moss_image_reference_training_test as live
from core.models.moss_image import reference_training as refs,online_crop as online


def setup(root,monkeypatch):
    live.equipped(root);data=live.dataset(root)
    for item in data.items:
        Image.new('RGB',(128,128),(100,50,20)).save(item['image_path']);item.update(width=128,height=128)
    from moss_image_online_crop_test import fake_collector
    collectors=fake_collector(monkeypatch)
    from core.models.moss_image import control_conditions
    class Processor:
        def to(self,device):return self
        def __call__(self,image,**kwargs):return image
    monkeypatch.setattr(control_conditions,'_load_processor',lambda name:Processor())
    return data,collectors


def options(mode):
    from moss_image_crop_augmentation_test import OPTIONS
    return dict(OPTIONS,crop_augment_enable=mode=='crop',danbooru_aug_enable=True,danbooru_aug_queries='cat',
        danbooru_aug_deficiency_enable=False,danbooru_aug_injection_interval=1,danbooru_aug_injection_ratio=1.,
        gradient_accumulation_steps=3,condition_preprocessors=['canny'])


def run(trainer,data,resume=None,*,mode='ordinary',**changes):
    values=dict(total_steps=6,num_epochs=3,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[64],enable_bucketing=mode!='ordinary',latent_encoding_mode='swap_onthefly',
        text_encoding_mode='onthefly_gpu',use_reference_images=True,max_step_saves_to_keep=40,max_optimizer_saves_to_keep=40)
    values.update(changes);live.train(trainer,data,resume,**values)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
@pytest.mark.parametrize('mode',['ordinary','bucketed','crop'])
def test_online_unpaired_native_reference_updates_and_pending_resume(tmp_path,monkeypatch,method,mode,*,text_mode='onthefly_gpu',epoch_based=False,visual=False,concept=False,curriculum=False,ema=False):
    data,collectors=setup(tmp_path,monkeypatch);config=options(mode)
    config.update(text_encoding_mode=text_mode,use_ema=ema)
    if concept:
        from moss_image_concept_training_test import concept as concept_options
        config['concept_batch_order']=concept_options()
    if curriculum:config.update(res_curriculum_enable=True,res_curriculum_warmup_steps=1,res_curriculum_warmup_scale=.5)
    execution=dict(mode=mode,text_encoding_mode=text_mode)
    if concept:execution['concept_batch_order']=config['concept_batch_order']
    if epoch_based:execution.update(total_steps=None,num_epochs=2)
    def construct(folder,resume=None,**extra):
        if not visual:return live.owner(tmp_path,folder,method,resume=resume,**config,**extra)
        if method=='controlnet':
            from core.training.controlnet_trainer import ControlNetTrainer
            return ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',
                weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
                controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,
                condition_preprocessors=config['condition_preprocessors'],resume_from_checkpoint=resume,
                train_config=dict(config,use_reference_images=True,train_image_encoder=True,image_encoder_lr=.0007,lora_rank=2,lora_alpha=2,lora_dtype='fp32'))
        if method=='full_finetune':
            from moss_image_vision_training_test import owner as build
        elif method=='relora':
            from moss_image_vision_relora_test import owner as build
        else:
            from moss_image_vision_adapters_test import owner as adapter_owner
            def build(root,folder,**kwargs):return adapter_owner(root,folder,method,**kwargs)
        return build(tmp_path,folder,resume=resume,**config,**extra)
    original_items=deepcopy(data.items)
    observed=[];native=refs.checked_images
    def check(trainer,item,dataset):
        result=native(trainer,item,dataset)
        observed.append((id(trainer),bool(item.get('_moss_online')),len(result[0])))
        if item.get('_moss_online'):assert not result[0] and not refs.paths(item)
        return result
    monkeypatch.setattr(refs,'checked_images',check)
    baseline=construct(tmp_path/'baseline'/'run')
    run(baseline,data,**execution)
    if epoch_based and not concept:assert baseline._moss_online_ref['prefix_injected_batches']==4
    assert any(owner==id(baseline) and flag and size==0 for owner,flag,size in observed)
    assert any(owner==id(baseline) and not flag and size>0 for owner,flag,size in observed)
    assert baseline._moss_online_ref['injected_batches']>0 and collectors[0].stopped
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,destination/path.name)
    shutil.copytree(online.root(baseline),destination/'.moss-online')
    extra={}
    if method=='full_finetune':extra['model_path']=next(path for path in destination.glob('*step_000002.safetensors') if '_ema_' not in path.name)
    resumed=construct(destination,'latest',**extra)
    restored_data=SimpleNamespace(unique_id=data.unique_id,dataset_root=data.dataset_root,items=deepcopy(original_items),
        reload_for_epoch=lambda **kwargs:deepcopy(original_items))
    run(resumed,restored_data,'latest',**execution)
    assert collectors[1].drains==0 and collectors[1].stopped
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,target).state_dict()[key],atol=2e-6,rtol=2e-6,msg=key)
    assert refs.recipe(resumed)['online_items']=='moss-native-online-unpaired-v1'
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=2e-6,rtol=2e-6)
    if ema:
        assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
        for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=2e-6,rtol=2e-6)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
@pytest.mark.parametrize('mode',['ordinary','crop'])
@pytest.mark.parametrize('text_mode',['swap_onthefly','cpu_prefetch','pre_encoded_cache'])
def test_frozen_reference_online_encoding_modes(tmp_path,monkeypatch,method,mode,text_mode):
    test_online_unpaired_native_reference_updates_and_pending_resume(tmp_path,monkeypatch,method,mode,text_mode=text_mode)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
@pytest.mark.parametrize('mode',['ordinary','crop'])
def test_mutable_visual_online_unpaired_continuation(tmp_path,monkeypatch,method,mode):
    test_online_unpaired_native_reference_updates_and_pending_resume(tmp_path,monkeypatch,method,mode,visual=True,ema=True)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
@pytest.mark.parametrize('mode',['ordinary','crop'])
def test_reference_online_concept_exposures(tmp_path,monkeypatch,method,mode):
    test_online_unpaired_native_reference_updates_and_pending_resume(tmp_path,monkeypatch,method,mode,concept=True)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
@pytest.mark.parametrize('mode',['ordinary','bucketed','crop'])
def test_reference_online_complete_epoch_counts(tmp_path,monkeypatch,method,mode):
    test_online_unpaired_native_reference_updates_and_pending_resume(tmp_path,monkeypatch,method,mode,epoch_based=True)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
def test_reference_online_ordinary_curriculum_counts(tmp_path,monkeypatch,method):
    test_online_unpaired_native_reference_updates_and_pending_resume(tmp_path,monkeypatch,method,'ordinary',epoch_based=True,curriculum=True)


@pytest.mark.parametrize('damage',['unbound','self_reference','media','path','geometry','counts'])
def test_owned_online_reference_integrity(tmp_path,monkeypatch,damage):
    import json
    from core.models.moss_image.online_reference import item,validate_progress
    data,_=setup(tmp_path,monkeypatch);trainer=live.owner(tmp_path,tmp_path/'run',**options('ordinary'))
    run(trainer,data)
    ref=trainer._moss_online_ref;value=json.loads((online.root(trainer)/ref['file']).read_text())
    row=next(row for batch in value['batches'] for row in batch if row['kind']=='online')
    owned=item(trainer,row,0,None)
    assert refs.checked_images(trainer,owned,data.unique_id)==([],[])
    if damage=='unbound':trainer._moss_online_reference_bindings.clear()
    elif damage=='self_reference':owned['reference_images']=[owned['image_path']]
    elif damage=='media':Path(owned['image_path']).write_bytes(b'changed')
    elif damage=='path':owned['image_path']=data.items[0]['image_path']
    elif damage=='geometry':
        changed=deepcopy(row);changed['geometry'][0]+=16
        with pytest.raises(ValueError,match='geometry'):item(trainer,changed,0,None)
        return
    else:
        changed=deepcopy(value);changed['reference_progress']['base_prefix']+=1
        with pytest.raises(ValueError,match='count'):validate_progress(changed,ref,step=2,mnt=2)
        return
    with pytest.raises(ValueError,match='online|references|corrupt'):refs.checked_images(trainer,owned,data.unique_id)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full_finetune'])
def test_real_online_reference_worker_dispatch(tmp_path,monkeypatch,method):
    live.equipped(tmp_path)
    reference=tmp_path/'reference.png';Image.new('RGB',(16,16),'red').save(reference)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch
    instances=test_public_geometry_reaches_worker_dispatch(tmp_path,monkeypatch,method,True,'concept',
        reference_images=[str(reference)],return_instances=True,
        extra_options=dict(use_reference_images=True))
    assert len(instances)==1
    assert refs.recipe(instances[0])['online_items']=='moss-native-online-unpaired-v1'
    assert instances[0]._moss_online_reference_bindings
