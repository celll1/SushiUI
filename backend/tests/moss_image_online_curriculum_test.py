"""Recorded online batches determine complete-epoch crop warmup boundaries."""
from copy import deepcopy
import json
import shutil
import pytest
from core.models.moss_image import online_crop as online
from core.models.moss_image.curriculum_crop import prepare
from core.models.moss_image.online_curriculum import begin_epoch
from core.models.moss_image.priority_crop import prepared
from moss_image_online_crop_test import owner,data,fake_collector,test_actual_online_crop_pending_resume as run_online
from moss_image_crop_augmentation_test import OPTIONS


def setup(root,requested=5,scale=.5,name='run'):
    base,datasets,items=data(root);datasets[0].items=[base[0][0][0]]
    trainer=owner(root/name,items,res_curriculum_enable=True,res_curriculum_warmup_steps=requested,res_curriculum_warmup_scale=scale)
    trainer._get_original_size_for_item=lambda item:(128,128)
    trainer._rc_current_phase=None
    prepare(trainer,datasets,4,1,2,None)
    return trainer,base,datasets


def epoch(trainer,base,datasets,index):
    begin_epoch(trainer,index)
    cropped=prepared(trainer,[pair for batch in base for pair in batch],index)
    return online.prepare_epoch(trainer,[[pair] for pair in cropped],datasets,index)


@pytest.mark.parametrize('requested,expected',[(0,['normal']*4),(5,['warmup']+['normal']*3),
    (7,['warmup']*2+['normal']*2),(9,['warmup']*3+['normal']),(100,['warmup']*4)])
def test_phase_uses_observed_online_batches_not_base_forecast(tmp_path,requested,expected):
    trainer,base,datasets=setup(tmp_path,requested)
    fingerprint=trainer.crop_planner.fingerprint('source',4);contract=deepcopy(trainer._moss_crop_curriculum)
    prior=0
    for index,phase in enumerate(expected):
        batches=epoch(trainer,base,datasets,index)
        state=trainer._moss_online_ref['curriculum']
        assert state['phase']==phase and state['prior_batches']==prior
        assert state['base_counts']==[1]*(index+1)
        assert trainer.crop_planner.fingerprint('source',4)==fingerprint and trainer._moss_crop_curriculum==contract
        assert max(batches[0][0][0]['width'],batches[0][0][0]['height'])==(64 if phase=='warmup' else 128)
        prior+=len(batches)
        assert trainer._crop_step_offsets[-1]+trainer._moss_online_ref['prefix_injected_batches']*2==(prior+3-index)*2


def test_equal_grids_skip_warmup_even_with_requested_steps(tmp_path):
    trainer,base,datasets=setup(tmp_path,100,scale=.99)
    epoch(trainer,base,datasets,0)
    assert trainer._moss_online_ref['curriculum']['phase']=='normal' and not trainer._rc_active


def test_pruned_history_replays_and_extends_unrecorded_epochs(tmp_path):
    trainer,base,datasets=setup(tmp_path)
    epoch(trainer,base,datasets,0);old=trainer._moss_online_ref['file']
    epoch(trainer,base,datasets,1);snapshot=online.snapshot(trainer,8)
    assert not (online.root(trainer)/old).exists()
    restored,_,_=setup(tmp_path,name='restored')
    shutil.copytree(online.root(trainer),online.root(restored),dirs_exist_ok=True)
    restored._loaded_checkpoint_path='run_step_000008.safetensors'
    online.queue(restored,snapshot)
    epoch(restored,base,datasets,1)
    assert restored._danbooru_collector.calls==0
    restored._danbooru_collector.items=[]
    epoch(restored,base,datasets,2)
    assert restored._moss_online_ref['curriculum']['prior_batches']==4
    assert restored._moss_online_ref['curriculum']['base_counts']==[1,1,1]
    assert restored._moss_online_ref['prefix_injected_batches']==2
    assert restored._moss_online_ref['curriculum']['phase']=='normal'


@pytest.mark.parametrize('damage',['phase','prior','history','missing'])
def test_invalid_cumulative_proof_refuses(tmp_path,damage):
    trainer,base,datasets=setup(tmp_path)
    epoch(trainer,base,datasets,0);value=online._read(trainer,trainer._moss_online_ref,0)
    if damage=='phase':value['curriculum']['phase']='normal'
    elif damage=='prior':value['curriculum']['prior_batches']=10
    elif damage=='history':value['curriculum']['base_counts']=[2]
    else:value.pop('curriculum')
    with pytest.raises(ValueError,match='curriculum'):trainer.crop_planner.validate_online_journal(value)


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_warmup_online_repa_normal_phase_resume_and_generation(tmp_path,monkeypatch,method):
    run_online(tmp_path,monkeypatch,method,'parent_hybrid',checkpoint=14,epoch_based=True,curriculum={},
        repa=True,generation=True,outpaint=method=='controlnet')


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_actual_pending_warmup_resume_then_normal_grid(tmp_path,monkeypatch,method):
    run_online(tmp_path,monkeypatch,method,'native',checkpoint=2,epoch_based=True,curriculum={})


@pytest.mark.parametrize('options',[dict(res_curriculum_warmup_steps=0),dict(res_curriculum_warmup_steps=100),dict(res_curriculum_warmup_scale=.99)])
def test_actual_degenerate_and_unreached_warmup(tmp_path,monkeypatch,options):
    run_online(tmp_path,monkeypatch,'lora','native',checkpoint=14,epoch_based=True,curriculum=options)


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_online_crop_curriculum_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    options=dict(OPTIONS,danbooru_aug_enable=True,res_curriculum_enable=True,
        res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5)
    if method=='controlnet':options['conditioning_mode']='outpaint'
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=options)


@pytest.mark.parametrize('damage',['steps','scale','mnt','epochs','proof','disabled'])
def test_actual_curriculum_checkpoint_refuses_before_update(tmp_path,monkeypatch,damage):
    import torch
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from moss_image_crop_augmentation_test import dataset
    source(tmp_path,'native');fake_collector(monkeypatch)
    config=dict(OPTIONS,danbooru_aug_enable=True,danbooru_aug_deficiency_enable=False,danbooru_aug_injection_interval=1,
        res_curriculum_enable=True,res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5,gradient_accumulation_steps=3)
    args=dict(num_epochs=2,total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        enable_bucketing=True,base_resolutions=[64,128],text_encoding_mode='onthefly_gpu',
        max_step_saves_to_keep=40,max_optimizer_saves_to_keep=40)
    if damage=='epochs':args['total_steps']=None
    baseline=make_owner(tmp_path,tmp_path/'run','lora',extra=config);train(baseline,dataset(tmp_path),**args)
    if damage=='steps':config['res_curriculum_warmup_steps']=10
    elif damage=='scale':config['res_curriculum_warmup_scale']=.25
    elif damage=='mnt':args['multi_noise_timesteps']=1
    elif damage=='epochs':args['num_epochs']=3
    elif damage=='disabled':config['res_curriculum_enable']=False
    else:
        path=baseline.output_dir/'run_step_000002_optimizer.pt';value=torch.load(path,map_location='cpu',weights_only=True)
        value[RUNTIME_KEY]['architecture_state']['epoch_plan'].pop('curriculum');torch.save(value,path)
    checkpoint=str(baseline.output_dir/'run_step_000002.safetensors')
    restored=make_owner(tmp_path,baseline.output_dir,'lora',resume=checkpoint,extra=config)
    with pytest.raises(ValueError):train(restored,dataset(tmp_path),checkpoint,**args)
    assert restored._optimizer_update_step==0 and not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_explicit_step_limit_crosses_observed_grid_switch(tmp_path,monkeypatch,method):
    run_online(tmp_path,monkeypatch,method,'native',checkpoint=14,curriculum={},total_override=18)


def test_forecast_repartitions_remaining_epochs_after_observed_switch(tmp_path):
    from types import SimpleNamespace
    from core.training.crop_planner import CropPlanner
    from moss_image_online_crop_test import image_bytes
    sources=[]
    for index,(w,h) in enumerate([(320,192),(192,320)]):
        path=tmp_path/f'source{index}.png';path.write_bytes(image_bytes(w,h))
        sources.append(dict(image_path=str(path),caption='cat',width=w,height=h))
    ds=SimpleNamespace(unique_id='partition',items=sources)
    ready=SimpleNamespace(post_id=1,image_bytes=image_bytes(320,192),tag_data=[dict(tag='cat',category='General')])
    trainer=owner(tmp_path/'run',[ready],res_curriculum_enable=True,res_curriculum_warmup_steps=3,res_curriculum_warmup_scale=.5)
    trainer.crop_planner=CropPlanner(trainer.config,[128],divisibility=64)
    trainer._get_original_size_for_item=lambda item:(item['width'],item['height'])
    trainer._arch_pixel_align=lambda:64
    prepare(trainer,[ds],3,2,2,None)
    assert trainer.crop_planner.warm_counts==[1]*3 and trainer.crop_planner.normal_counts==[2]*3
    for index in (0,1):
        begin_epoch(trainer,index);groups={}
        for pair in prepared(trainer,[(item,ds) for item in sources],index):
            item,_=pair;groups.setdefault((item['width'],item['height']),[]).append(pair)
        base=[group[i:i+2] for group in groups.values() for i in range(0,len(group),2)]
        online.prepare_epoch(trainer,base,[ds],index)
        assert trainer._crop_step_offsets==[0,2,6,10]
        assert trainer._moss_online_ref['prefix_injected_batches']==1
        assert trainer._moss_online_ref['curriculum']['phase']==('warmup' if index==0 else 'normal')


def test_recorded_future_epoch_must_match_known_previous_prefix(tmp_path):
    trainer,base,datasets=setup(tmp_path)
    epoch(trainer,base,datasets,0);previous=deepcopy(trainer._moss_online_ref)
    (trainer.output_dir/'saved_state.json').write_bytes(online.encoded(dict(moss_online_plan=previous)))
    epoch(trainer,base,datasets,1);ref=trainer._moss_online_ref;value=online._read(trainer,ref,1)
    (online.root(trainer)/ref['file']).unlink()
    value['prior_injected_batches']+=1;value['curriculum']['prior_batches']+=1
    payload=online.encoded(value);name=f'epoch-000001-{online.digest(payload)}.json';(online.root(trainer)/name).write_bytes(payload)
    trainer._moss_online_ref=previous;trainer._loaded_checkpoint_path='checkpoint'
    with pytest.raises(ValueError,match='chain'):begin_epoch(trainer,1)
