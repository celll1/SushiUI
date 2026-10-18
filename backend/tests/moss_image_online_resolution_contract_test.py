"""Independent ordinary geometry, regrouping, journal and Control contracts."""
from io import BytesIO
import shutil
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from core.training.base_trainer import BaseTrainer
from core.training.bucketing import BucketManager
from core.training.concept_batch_order import ConceptOrderConfig,build_concept_batch_plan
from core.models.moss_image import online_crop,online_concept
from core.models.moss_image.online_resolution import OnlineConceptResolution
from core.models.moss_image.control_crop import aligned_image
from moss_image_concept_training_test import concept
from moss_image_online_crop_test import owner,Collector,image_bytes


def setup(root,curriculum=True,mode='none'):
    settings=dict(concept(),min_items_per_concept=4,batch_multiplier=1,replay_interval=0)
    trainer=owner(root/'run',[],crop_augment_enable=False,concept_batch_order=settings,
        res_curriculum_enable=curriculum,res_curriculum_warmup_steps=9,res_curriculum_warmup_scale=.5)
    trainer.crop_planner=None;trainer._rc_normal_res=[128];trainer._concept_order_seed=17
    trainer._crop_plan_fingerprint=None;trainer._grad_mnt_online=2;trainer.log_prefix='[oracle]'
    trainer._get_original_size_for_item=lambda item:(128,128)
    trainer._seed_orig_size_from_db=lambda item:None;trainer._temporal_spec=lambda:None;trainer.is_acestep=False
    trainer._fit_items_to_base_area=BaseTrainer._fit_items_to_base_area.__get__(trainer)
    trainer._danbooru_inj_interval=6;trainer._danbooru_inj_batch_size=1
    dataset=SimpleNamespace(unique_id='ds',items=[],caption_config={})
    for name in 'abc':
        for index in range(5):
            tags=[dict(tag=name,category='Character')]
            if index==4:tags.append(dict(tag='d',category='Character'))
            dataset.items.append(dict(image_path=f'base-{name}{index}.png',width=128,height=128,
                caption=name,raw_caption=name,tag_data=tags,is_tags_format=True))
    config=ConceptOrderConfig.parse(settings)
    manager=None if mode=='none' else BucketManager(base_resolutions=[128],divisibility=16,strategy='resize')
    trainer._moss_concept_resolution=OnlineConceptResolution(trainer,[dataset],2,4,2,config,manager,pixel_strategy='resize')
    return trainer,dataset,config


def epoch(trainer,dataset,config,index):
    planner=trainer._moss_concept_resolution;planner.begin_online_epoch(trainer,index)
    pairs=planner.prepared([(item,dataset) for item in dataset.items],index)
    base=build_concept_batch_plan(pairs,4,config,index,17)
    return online_concept.prepare(trainer,pairs,base,[dataset],index,4,config)


@pytest.mark.parametrize('curriculum',[False,True])
@pytest.mark.parametrize('mode',['max','none'])
def test_new_label_merges_partial_regular_batches_and_pruned_history_moves(tmp_path,curriculum,mode):
    trainer,dataset,config=setup(tmp_path,curriculum,mode);phases=[]
    for index in range(2):
        trainer._danbooru_collector=Collector([SimpleNamespace(post_id=index+1,image_bytes=image_bytes(128,128),
            tag_data=[dict(tag='d',category='Character')])])
        plan=epoch(trainer,dataset,config,index)
        phases.append(trainer._moss_online_ref['curriculum']['phase'])
        assert len(plan.batches)==4 and all(len(batch)==4 for batch in plan.batches)
        assert set(plan.labels)==set('abcd') and all('_crop_spec' not in item for batch in plan.batches for item,_ in batch)
        assert trainer._moss_online_ref['base_batches']==6 and trainer._moss_online_ref['injected_batches']==-2
        assert trainer._moss_online_ref['prefix_injected_batches']==-2*(index+1)
        assert trainer._crop_step_offsets[-1]+trainer._moss_online_ref['prefix_injected_batches']*2==20-4*index
    assert phases==(['warmup']*2 if curriculum else ['normal']*2)
    assert not list(online_crop.root(trainer).glob('epoch-000000-*.json'))
    before=online_concept.rows(plan);old_paths=[item['image_path'] for batch in plan.batches for item,_ in batch if item.get('_moss_online')]
    snapshot=online_crop.snapshot(trainer,16);copy=tmp_path/'moved'/'run'
    shutil.copytree(online_crop.root(trainer),copy/'.moss-online');trainer.output_dir=copy
    trainer._loaded_checkpoint_path='run_step_000016.safetensors';online_crop.queue(trainer,snapshot)
    trainer._danbooru_collector=Collector([]);replayed=epoch(trainer,dataset,config,1)
    assert online_concept.rows(replayed)==before and trainer._danbooru_collector.calls==0
    new_paths=[item['image_path'] for batch in replayed.batches for item,_ in batch if item.get('_moss_online')]
    assert new_paths!=old_paths


@pytest.mark.parametrize('damage',['geometry','size','proof','policy','seed'])
def test_recorded_regular_geometry_and_policy_refuse_changes(tmp_path,damage):
    trainer,dataset,config=setup(tmp_path)
    trainer._danbooru_collector=Collector([SimpleNamespace(post_id=1,image_bytes=image_bytes(128,128),tag_data=[dict(tag='d',category='Character')])])
    epoch(trainer,dataset,config,0)
    value=online_crop._read(trainer,trainer._moss_online_ref,0)
    if damage=='geometry':value['concept_sources'][0]['geometry'][0]+=16
    elif damage=='size':value['concept_sources'][0]['size'][0]+=1
    elif damage=='proof':value.pop('concept')
    elif damage=='policy':trainer.config['bucket_strategy']='crop'
    else:trainer._concept_order_seed+=1
    payload=online_crop.encoded(value);sha=online_crop.digest(payload);name=f'epoch-000000-{sha}.json'
    (online_crop.root(trainer)/name).write_bytes(payload)
    trainer._moss_online_ref=dict(trainer._moss_online_ref,file=name,sha256=sha)
    with pytest.raises(ValueError):epoch(trainer,dataset,config,0)


@pytest.mark.parametrize('map_size',[(240,160),(120,120)])
def test_center_control_map_uses_source_canvas_geometry(map_size):
    with Image.open(BytesIO(image_bytes(*map_size))) as image:
        item=dict(_moss_regular_geometry=dict(policy='ordinary-center-crop-v1',strategy='crop',source_size=[240,160]))
        expected=image.resize((96,64),Image.Resampling.LANCZOS).crop((16,0,80,64))
        actual=aligned_image(image,item,64,64)
        np.testing.assert_array_equal(actual,expected)


def test_regular_online_control_random_crop_refuses_before_loading():
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='dynamic transform'):
        preflight_training(dict(concept_batch_order=concept(),danbooru_aug_enable=True,
            bucket_strategy='random_crop',conditioning_mode='outpaint'),method='controlnet')



def test_published_control_constraints_preserve_recorded_crop_choices():
    from api.arch_capabilities import training_required_values
    values=training_required_values('moss_image','controlnet')
    assert values['bucket_strategy']['values']==['resize','crop']
    assert 'crop_augment_enable' not in values
    assert 'journaled' in values['bucket_strategy']['reason']
    assert 'bucket_strategy' not in training_required_values('moss_image','lora')
