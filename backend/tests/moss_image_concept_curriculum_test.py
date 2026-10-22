"""Actual concept occurrences drive MOSS crop curriculum and exact resume."""
from copy import deepcopy
import json
import shutil
from types import SimpleNamespace
import pytest
import torch
from core.training.concept_batch_order import ConceptOrderConfig
from core.training.crop_planner import CropPlanner
from core.models.moss_image.curriculum_crop import prepare
from moss_image_crop_augmentation_test import OPTIONS,CROP_CURRICULUM,dataset,trace_encoding
from moss_image_concept_training_test import concept


def concept_data(root):
    value=dataset(root)
    for index,item in enumerate(value.items):
        item['is_tags_format']=True
        item['tag_data']=[dict(tag='cat' if index<2 else 'dog',category='Character')]
    rows=deepcopy(value.items)
    value.reload_for_epoch=lambda **kwargs:deepcopy(rows)
    return value


def test_warmup_counts_include_concept_multiplier_and_partial_batches():
    config=dict(OPTIONS,**{**CROP_CURRICULUM,'res_curriculum_warmup_steps':17})
    ds=SimpleNamespace(unique_id='oracle',items=[])
    for i,tag in enumerate(['cat']*3+['dog']*2+['other']):
        ds.items.append(dict(image_path=str(i),caption=tag,width=256,height=256,is_tags_format=True,
            tag_data=[dict(tag=tag,category='Character' if tag!='other' else 'General')]))
    order=ConceptOrderConfig.parse(dict(concept(),focus_batches=2,background_placement='front',replay_interval=0))
    trainer=SimpleNamespace(config=config,crop_planner=CropPlanner(config,[128],divisibility=16),
        _get_original_size_for_item=lambda item:(256,256),_unfittable_buckets=set(),_concept_order_seed=17)
    events=[]
    counts=prepare(trainer,[ds],4,2,2,None,lambda **event:events.append(event),concept=order)
    # Focus batches double; the background batch is exposed once.
    assert counts==[7]*4 and trainer._rc_switch_epoch==2
    assert [e['step'] for e in events]==list(range(1,9)) and all(e['total']==8 for e in events)
    assert trainer._moss_crop_curriculum['concept']['config_hash']==order.fingerprint()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('checkpoint,seed,randomized',[(2,17,False),(26,-1,True)])
def test_actual_concept_curriculum_pending_continuation(tmp_path,monkeypatch,method,profile,checkpoint,seed,randomized,*,plain=False,conditioning=None):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    from core.training.ops import moss_image_ops as ops
    from core.training.checkpoint_runtime import parameters
    if seed<0:
        from core.training import base_trainer
        resolve=base_trainer.resolve_run_seed;draws=iter((17,91))
        def controlled_draw(configured):
            return (next(draws),True) if int(configured)<0 else resolve(configured)
        monkeypatch.setattr(base_trainer,'resolve_run_seed',controlled_draw)
    source(tmp_path,profile,packed=profile!='native');encoding=trace_encoding(monkeypatch)
    settings=dict(concept(randomized),replay_interval=2)
    if plain:settings.update(batch_multiplier=1,batch_multiplier_mode='fixed')
    constructor=dict(conditioning_mode=conditioning) if conditioning else {}
    config=dict(OPTIONS,**CROP_CURRICULUM,concept_batch_order=settings,seed=seed,gradient_accumulation_steps=3,
        full_finetune_dequantize_int8_base=profile!='native' and method in ('full','relora'))
    from core.training.concept_exposure import ConceptExposure
    exposed=[];record=ConceptExposure.record
    def observe_exposures(tracker,items,step,passes,*args,**kwargs):
        exposed.append(tuple((item['image_path'],deepcopy(item.get('_sample_occurrence',{'kind':'base'}))) for item,_ in items))
        return record(tracker,items,step,passes,*args,**kwargs)
    monkeypatch.setattr(ConceptExposure,'record',observe_exposures)
    traces={};native=ops.train_step
    def observe(owner,ctx):
        traces.setdefault(id(owner),[]).append({key:getattr(ctx,key).detach().clone() for key in ('latents','text_embeddings','attention_mask','timesteps')})
        return native(owner,ctx)
    monkeypatch.setattr(ops,'train_step',observe)
    args=dict(num_epochs=8,total_steps=32,batch_size=1,save_every_n_steps=2,max_step_saves_to_keep=30,
        max_optimizer_saves_to_keep=30,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        concept_batch_order=settings,enable_bucketing=True,base_resolutions=[64,128],
        latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu',resume_dataset_change_policy='strict')
    baseline=make_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=config,constructor_options=constructor)
    train(baseline,concept_data(tmp_path),**args)
    expected_exposures=deepcopy(exposed);exposed.clear()
    if not plain:assert any(occ['kind']=='replay' for batch in expected_exposures for _,occ in batch)
    assert baseline._rc_switch_epoch==1 and baseline._rc_current_phase=='normal'
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.iterdir():
        if file.is_file() and (f'step_{checkpoint:06d}' in file.name or 'batch_plan' in file.name):shutil.copy2(file,folder/file.name)
    restored=make_owner(tmp_path,folder,method,resume='latest',extra=config,constructor_options=constructor)
    train(restored,concept_data(tmp_path),'latest',**args)
    if seed<0:assert baseline.run_seed==restored.run_seed==17 and baseline.run_seed_drawn and restored.run_seed_drawn
    assert exposed==expected_exposures[checkpoint:]
    assert restored._concept_order_seed==baseline._concept_order_seed
    assert restored._moss_crop_curriculum==baseline._moss_crop_curriculum
    assert restored.crop_planner._batches_per_epoch==baseline.crop_planner._batches_per_epoch
    assert len(traces[id(baseline)])==32 and len(traces[id(restored)])==32-checkpoint
    for a,b in zip(traces[id(baseline)][checkpoint:],traces[id(restored)]):
        for key,value in a.items():torch.testing.assert_close(value,b[key],atol=0,rtol=0,msg=key)
    original=[r for r in encoding if r[0] is baseline];replay=[r for r in encoding if r[0] is restored]
    assert len(original)==16 and len(replay)==16-checkpoint//2
    assert len({row[2] for row in original})>1
    for a,b in zip(original[checkpoint//2:],replay):
        assert a[1:3]==b[1:3];torch.testing.assert_close(a[3],b[3],atol=0,rtol=0)
    for name in ('transformer','text_encoder','controlnet'):
        if not hasattr(baseline,name):continue
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(restored,name).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    a=baseline.optimizer.state_dict();b=restored.optimizer.state_dict();assert a['param_groups']==b['param_groups']
    assert a['state'].keys()==b['state'].keys()
    for slot,state in a['state'].items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,b['state'][slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==b['state'][slot][key]
    a=parameters(baseline);b=parameters(restored);assert a.keys()==b.keys() and any(p.grad is not None for p in a.values())
    for name,p in a.items():
        if p.grad is None:assert b[name].grad is None
        else:torch.testing.assert_close(p.grad,b[name].grad,atol=1e-6,rtol=1e-6,msg=name)
    assert baseline._concept_exposure.state()==restored._concept_exposure.state()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
def test_public_concept_crop_curriculum(tmp_path,monkeypatch,method):
    from api.param_defaults import TRAINING_DEFAULTS
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    settings=dict(deepcopy(TRAINING_DEFAULTS['concept_batch_order']),**concept(True))
    options=dict(OPTIONS,**CROP_CURRICULUM,concept_batch_order=settings,text_encoding_mode='onthefly_gpu')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=options)

@pytest.mark.parametrize('saved',[None,True,'17'])
def test_early_concept_seed_requires_integer(tmp_path,saved):
    from core.models.moss_image.concept_crop import planning_seed
    (tmp_path/'run_step_000006_state.json').write_text(json.dumps(dict(concept_batch_plan=dict(seed=saved))),encoding='utf-8')
    trainer=SimpleNamespace(output_dir=tmp_path,run_name='run',_loaded_checkpoint_path=str(tmp_path/'run_lllite_step_000006.safetensors'),_concept_order_seed=99)
    with pytest.raises(ValueError,match='integer'):planning_seed(trainer)


def test_early_concept_seed_uses_common_control_state_name(tmp_path):
    from core.models.moss_image.concept_crop import planning_seed
    (tmp_path/'run_step_000006_state.json').write_text(json.dumps(dict(concept_batch_plan=dict(seed=17))),encoding='utf-8')
    trainer=SimpleNamespace(output_dir=tmp_path,run_name='run',_loaded_checkpoint_path=str(tmp_path/'run_lllite_step_000006.safetensors'),_concept_order_seed=99)
    assert planning_seed(trainer)==17
    (tmp_path/'run_step_000006_state.json').unlink()
    with pytest.raises(ValueError,match='batch-plan state'):planning_seed(trainer)


@pytest.mark.parametrize('damage',['seed','config','legacy'])
def test_damaged_concept_curriculum_refuses_before_update(tmp_path,damage):
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_control_training_test import train
    source(tmp_path,'native');settings=concept()
    config=dict(OPTIONS,**CROP_CURRICULUM,concept_batch_order=settings,gradient_accumulation_steps=3)
    args=dict(total_steps=4,batch_size=1,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=4,
        concept_batch_order=settings,enable_bucketing=True,base_resolutions=[64,128],text_encoding_mode='onthefly_gpu')
    baseline=make_owner(tmp_path,tmp_path/'run','lora',extra=config)
    train(baseline,concept_data(tmp_path),**args)
    if damage=='seed':
        path=baseline.output_dir/'run_step_000004_state.json'
        state=json.loads(path.read_text(encoding='utf-8'));state['concept_batch_plan']['seed']=True
        path.write_text(json.dumps(state),encoding='utf-8')
    elif damage=='config':settings['batch_multiplier']=3
    else:
        path=baseline.output_dir/'run_step_000004_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        del state[RUNTIME_KEY]['recipe']['epoch_crop']['curriculum']['concept'];torch.save(state,path)
    restored=make_owner(tmp_path,baseline.output_dir,'lora',resume='latest',extra=config)
    with pytest.raises(ValueError):train(restored,concept_data(tmp_path),'latest',**args)
    assert restored._optimizer_update_step==0 and not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
def test_plain_concept_crop_curriculum_continuation(tmp_path,monkeypatch,method):
    test_actual_concept_curriculum_pending_continuation(tmp_path,monkeypatch,method,'native',2,17,False,plain=True)


def test_outpaint_concept_crop_curriculum_continuation(tmp_path,monkeypatch):
    test_actual_concept_curriculum_pending_continuation(tmp_path,monkeypatch,'controlnet','parent_hybrid',26,-1,True,conditioning='outpaint')
