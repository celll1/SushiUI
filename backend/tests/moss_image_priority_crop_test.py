"""Priority crop grouping and exact occurrence-count oracles."""
from types import SimpleNamespace
import pytest
from core.training.crop_planner import CropSpec
from core.models.moss_image.priority_crop import parse,counts,batches,contract


def fixture():
    dataset=SimpleNamespace(unique_id='a')
    items=[dict(image_path=f'image{i}',width=640,height=480,caption=caption,reference_images=[f'ref{i}'])
        for i,caption in enumerate(['focus A','focus B','other','other','other','other'])]
    dataset.items=items
    def spec(epoch,path,w,h):
        width=128 if path=='image5' else 64
        return CropSpec(False,(16,24,320,240),width,64,(h,w,24,16,64,width))
    owner=SimpleNamespace(crop_planner=SimpleNamespace(spec_for=spec),_get_original_size_for_item=lambda item:(640,480),_unfittable_buckets=set())
    config=parse(dict(entries=['caption:focus A','caption:focus B'],multiplier=3))
    return owner,dataset,config


def test_entry_boundaries_multiplier_partial_normal_buckets_and_metadata():
    owner,dataset,config=fixture()
    assert counts(owner,[dataset],3,config,2)==[9,9,9]
    priority,normal,p,n=batches(owner,[(item,dataset) for item in dataset.items],1,config,2)
    assert len(p)==2 and len(n)==3
    assert [batch[0][0]['image_path'] for batch in p]==['image0','image1']
    assert all(item['_crop_spec'].crop_box==(16,24,320,240) for batch in p+n for item,_ in batch)
    assert all(len({(item['width'],item['height']) for item,_ in batch})==1 for batch in p+n)
    assert priority[0][0]['reference_images']==['ref0']
    assert all('_crop_spec' not in item and item['width']==640 for item in dataset.items)
    assert contract(config)['multiplier']==3


def test_unfittable_crop_exclusion_is_identical_in_plan_and_live_batches():
    owner,dataset,config=fixture();owner._unfittable_buckets.add((64,64))
    assert counts(owner,[dataset],2,config,2)==[1,1]
    _,_,p,n=batches(owner,[(item,dataset) for item in dataset.items],0,config,2)
    assert not p and len(n)==1 and n[0][0][0]['image_path']=='image5'


@pytest.mark.parametrize('value',[dict(entries=['cat'],multiplier=0),dict(entries=['cat'],multiplier=True),dict(entries=['cat'],timing='step'),['cat']])
def test_invalid_priority_policy_fails_before_training(value):
    with pytest.raises(ValueError,match='MOSS'):parse(value)

@pytest.mark.parametrize('change',[None,'legacy'])
def test_control_priority_without_crop_retains_normal_conditions_and_resume_contract(tmp_path,monkeypatch,change):
    import shutil,torch
    from core.models.moss_image import control_conditions
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_crop_augmentation_test import dataset,PRIORITY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_learning_rates_continuation_test import compare
    from moss_image_control_training_test import train
    source(tmp_path,'native');seen=[];native=control_conditions.condition_tensor
    def observe(owner,item,w,h,epoch):
        assert item.get('reference_images'),item['image_path']
        result=native(owner,item,w,h,epoch);assert result is not None
        seen.append(item['image_path']);return result
    monkeypatch.setattr(control_conditions,'condition_tensor',observe)
    def data():
        value=dataset(tmp_path)
        def caption(items):
            for item,text in zip(items,['focus first','focus second','background']):item.update(caption=text,raw_caption=text)
            return items
        reload=value.reload_for_epoch;value.items=caption(value.items)
        value.reload_for_epoch=lambda **kwargs:caption(reload(**kwargs))
        return value
    def create(folder,resume=None):return make_owner(tmp_path,folder,'controlnet',resume=resume,extra=dict(priority_training=PRIORITY))
    args=dict(total_steps=10,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,enable_bucketing=True,base_resolutions=[64],
        priority_training=PRIORITY,text_encoding_mode='onthefly_gpu',latent_encoding_mode='onthefly_gpu')
    baseline=create(tmp_path/'baseline'/'run');train(baseline,data(),**args)
    assert [path.split('gradient')[-1] for path in seen]==['0.png','1.png','0.png','1.png','2.png']
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    if change:
        path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        del state[RUNTIME_KEY]['recipe']['control_priority'];torch.save(state,path)
    restored=create(folder,'latest');assert restored._loaded_checkpoint_path
    if change:
        with pytest.raises(ValueError,match='recipe|runtime|contract'):train(restored,data(),'latest',**args)
        assert restored._optimizer_update_step==0
    else:
        train(restored,data(),'latest',**args);compare(baseline,restored)
    assert not torch.cuda.is_initialized()


def test_public_control_priority_without_crop(tmp_path,monkeypatch):
    from moss_image_crop_augmentation_test import PRIORITY
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',extra_training_options=dict(priority_training=PRIORITY))


def priority_dataset(root):
    from moss_image_crop_augmentation_test import dataset
    value=dataset(root)
    def caption(items):
        for item,text in zip(items,['focus first','focus second','background']):item.update(caption=text,raw_caption=text)
        return items
    reload=value.reload_for_epoch;value.items=caption(value.items)
    value.reload_for_epoch=lambda **kwargs:caption(reload(**kwargs))
    return value


@pytest.mark.parametrize('method',['full','controlnet'])
@pytest.mark.parametrize('change',['multiplier','legacy'])
def test_effective_priority_change_refuses_before_update(tmp_path,method,change):
    import shutil,torch
    from moss_image_crop_augmentation_test import OPTIONS,PRIORITY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,'native');config=dict(OPTIONS,priority_training=PRIORITY)
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config)
    args=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        enable_bucketing=True,base_resolutions=[64,128],priority_training=PRIORITY,text_encoding_mode='onthefly_gpu')
    train(baseline,priority_dataset(tmp_path),**args)
    folder=tmp_path/'invalid'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    if change=='legacy':
        path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        del state[RUNTIME_KEY]['recipe']['epoch_crop']['priority'];torch.save(state,path)
    else:args['priority_training']=dict(PRIORITY,multiplier=3)
    invalid=make_owner(tmp_path,folder,method,resume='latest',extra=config)
    assert invalid._loaded_checkpoint_path
    with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,priority_dataset(tmp_path),'latest',**args)
    assert invalid._optimizer_update_step==0 and not torch.cuda.is_initialized()


def test_epoch_run_reaches_exact_priority_partial_batch_plan(tmp_path):
    from collections import Counter
    import shutil,torch
    from moss_image_crop_augmentation_test import OPTIONS,PRIORITY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    source(tmp_path,'native');base=priority_dataset(tmp_path)
    originals=[dict(item) for item in base.items]
    for i in range(3,6):
        path=tmp_path/f'gradient{i}.png';shutil.copy2(tmp_path/'gradient0.png',path)
        originals.append(dict(image_path=str(path),caption='background',raw_caption='background',width=256,height=192,reference_images=[str(path)]))
    base.items=[dict(item) for item in originals]
    base.reload_for_epoch=lambda **kwargs:[dict(item) for item in originals]
    owner=make_owner(tmp_path,tmp_path/'run','full',extra=dict(OPTIONS,priority_training=PRIORITY))
    train(owner,base,num_epochs=4,total_steps=None,batch_size=2,multi_noise_timesteps=1,gradient_accumulation_steps=1,
        enable_bucketing=True,base_resolutions=[64,128],priority_training=PRIORITY,save_every_n_steps=0,text_encoding_mode='onthefly_gpu')
    expected=[]
    for epoch in range(4):
        normal=Counter()
        for item in originals[2:]:
            spec=owner.crop_planner.spec_for(epoch,item['image_path'],item['width'],item['height'])
            normal[spec.bucket_w,spec.bucket_h]+=1
        expected.append(4+sum((count+1)//2 for count in normal.values()))
    assert owner.crop_planner._batches_per_epoch==expected
    assert owner._optimizer_update_step==sum(expected)
    assert owner._epochs_entered==4 and not torch.cuda.is_initialized()


def test_count_planning_preserves_rng_and_publishes_epoch_progress():
    import random,torch,numpy as np
    owner,dataset,config=fixture();events=[]
    a=random.getstate();b=np.random.get_state();c=torch.get_rng_state()
    assert counts(owner,[dataset],3,config,2,lambda **event:events.append(event))==[9,9,9]
    assert random.getstate()==a
    after=np.random.get_state();assert b[0]==after[0] and b[2:]==after[2:];np.testing.assert_array_equal(b[1],after[1])
    assert torch.equal(c,torch.get_rng_state())
    assert [event['step'] for event in events]==[1,2,3] and all(event['total']==3 for event in events)


def test_legacy_priority_file_is_canonical_and_run_config_stays_frozen(tmp_path):
    import json
    path=tmp_path/'priority.yaml';path.write_text(json.dumps(dict(entries=['caption:focus A'],multiplier=2)),encoding='utf-8')
    saved=parse(dict(_legacy_path=str(path)))
    path.write_text(json.dumps(dict(entries=['caption:focus B'],multiplier=3)),encoding='utf-8')
    assert contract(saved)['multiplier']==2
    assert contract(parse(dict(_legacy_path=str(path))))['multiplier']==3


def test_exact_plan_honors_stop_before_next_epoch():
    owner,dataset,config=fixture();events=[];checks=[]
    def stop():
        checks.append(True)
        if len(checks)==2:raise KeyboardInterrupt('stopped')
    owner._check_stop_requested=stop
    with pytest.raises(KeyboardInterrupt,match='stopped'):counts(owner,[dataset],3,config,2,lambda **event:events.append(event))
    assert [event['step'] for event in events]==[1]
