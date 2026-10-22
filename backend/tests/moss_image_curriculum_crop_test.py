"""MOSS two-grid crop curriculum counts and epoch boundary oracles."""
from types import SimpleNamespace
import pytest
from core.training.crop_planner import CropPlanner
from core.models.moss_image.curriculum_crop import settings,prepare
from core.models.moss_image.priority_crop import parse
from moss_image_crop_augmentation_test import OPTIONS

CURRICULUM=dict(res_curriculum_enable=True,res_curriculum_warmup_steps=7,res_curriculum_warmup_scale=.5)

@pytest.mark.parametrize('priority',[False,True])
@pytest.mark.parametrize('alignment',[16,32,64])
def test_switch_uses_actual_warmup_occurrences_and_physical_grids(priority,alignment):
    config=dict(OPTIONS,**CURRICULUM,crop_full_image_prob=1.,crop_max_bucket_prob=1.)
    dataset=SimpleNamespace(items=[dict(image_path=str(i),width=256,height=192,caption='focus' if i==0 else 'other') for i in range(3)])
    normal=CropPlanner(config,[128],divisibility=alignment)
    owner=SimpleNamespace(config=config,crop_planner=normal,_get_original_size_for_item=lambda item:(256,192),_unfittable_buckets=set())
    policy=parse(dict(entries=['caption:focus'],multiplier=2)) if priority else None
    planned=prepare(owner,[dataset],4,1,2,policy)
    expected=1 if priority else 2
    assert owner._rc_switch_epoch==expected and planned==[4 if priority else 3]*4
    assert owner.crop_planner.spec_for(expected-1,'0',256,192)==owner.crop_planner.warmup.spec_for(expected-1,'0',256,192)
    assert owner.crop_planner.spec_for(expected,'0',256,192)==normal.spec_for(expected,'0',256,192)
    for epoch in range(4):
        spec=owner.crop_planner.spec_for(epoch,'0',256,192)
        assert spec.bucket_w%alignment==spec.bucket_h%alignment==0
    assert owner._moss_crop_curriculum['warmup_resolutions']==[64]
    assert owner.crop_planner.fingerprint('dataset',4)!=normal.fingerprint('dataset',4)


@pytest.mark.parametrize('change',[dict(res_curriculum_enable='yes'),dict(res_curriculum_warmup_steps=True),dict(res_curriculum_warmup_steps=-1),
 dict(res_curriculum_warmup_scale=1.),dict(res_curriculum_warmup_scale=0.),dict(res_curriculum_warmup_scale=float('nan'))])
def test_invalid_active_curriculum_fails_before_training(change):
    with pytest.raises(ValueError,match='MOSS'):settings(dict(CURRICULUM,**change))


def test_inactive_curriculum_does_not_bind_or_validate_details():
    assert settings(dict(res_curriculum_enable=False,res_curriculum_warmup_scale='inactive')) is None

@pytest.mark.parametrize('steps,resolutions',[(0,[128]),(7,[64])])
def test_zero_warmup_or_unchanged_grid_keeps_normal_plan(steps,resolutions):
    config=dict(OPTIONS,**CURRICULUM);config['res_curriculum_warmup_steps']=steps
    dataset=SimpleNamespace(items=[dict(image_path='a',width=256,height=192,caption='other')])
    normal=CropPlanner(config,resolutions,divisibility=16)
    owner=SimpleNamespace(config=config,crop_planner=normal,_get_original_size_for_item=lambda item:(256,192),_unfittable_buckets=set())
    events=[];assert prepare(owner,[dataset],3,1,2,None,lambda **event:events.append(event))==[1,1,1]
    assert owner._rc_switch_epoch==0 and not owner._rc_active
    assert [event['step'] for event in events]==[1,2,3] and all(event['total']==3 for event in events)
    for epoch in range(3):assert owner.crop_planner.spec_for(epoch,'a',256,192)==normal.spec_for(epoch,'a',256,192)


def test_two_grid_planning_progress_is_monotonic_and_complete():
    config=dict(OPTIONS,**CURRICULUM)
    dataset=SimpleNamespace(items=[dict(image_path='a',width=256,height=192,caption='other')])
    owner=SimpleNamespace(config=config,crop_planner=CropPlanner(config,[128],divisibility=16),
        _get_original_size_for_item=lambda item:(256,192),_unfittable_buckets=set())
    events=[];prepare(owner,[dataset],3,1,2,None,lambda **event:events.append(event))
    assert [event['step'] for event in events]==list(range(1,7)) and all(event['total']==6 for event in events)


@pytest.mark.parametrize('method',['full','controlnet'])
@pytest.mark.parametrize('change',['steps','scale','disabled','legacy'])
def test_curriculum_schedule_change_refuses_before_optimizer_update(tmp_path,method,change):
    import shutil,torch
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_crop_augmentation_test import dataset,CROP_CURRICULUM
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    source(tmp_path,'native');config=dict(OPTIONS,**CROP_CURRICULUM)
    args=dict(total_steps=10,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20,enable_bucketing=True,base_resolutions=[64,128],text_encoding_mode='onthefly_gpu')
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config);train(baseline,dataset(tmp_path),**args)
    folder=tmp_path/'invalid'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    if change=='legacy':
        path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        del state[RUNTIME_KEY]['recipe']['epoch_crop']['curriculum'];torch.save(state,path)
    elif change=='steps':config['res_curriculum_warmup_steps']=7
    elif change=='scale':config['res_curriculum_warmup_scale']=.75
    else:config['res_curriculum_enable']=False
    invalid=make_owner(tmp_path,folder,method,resume='latest',extra=config);assert invalid._loaded_checkpoint_path
    with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,dataset(tmp_path),'latest',**args)
    assert invalid._optimizer_update_step==0 and not torch.cuda.is_initialized()
