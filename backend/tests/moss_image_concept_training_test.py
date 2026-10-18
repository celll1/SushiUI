"""Concept exposure plans reach native MOSS losses and exact continuation."""
from collections import Counter
from copy import deepcopy
import json,shutil
from types import SimpleNamespace
import pytest
import torch
from PIL import Image
from moss_image_loader_test import saved_components
from moss_image_control_training_test import train


def dataset(root):
    caption=dict(shuffle_tokens=True,shuffle_per_epoch=True,normalize_tags=False)
    items=[]
    for i in range(4):
        file=root/f'image{i}.png';condition=root/f'condition{i}.png'
        Image.new('RGB',(32,32),(70+i*30,60,40)).save(file)
        Image.new('RGB',(32,32),(30,50+i*30,80)).save(condition)
        items.append(dict(image_path=str(file),caption='cat, a, user, assistant',raw_caption='cat, a, user, assistant',
            width=32,height=32,is_tags_format=True,_caption_processing_config=caption,
            tag_data=[dict(tag=word,category='Character' if word=='cat' else 'General') for word in ('cat','a','user','assistant')],
            reference_images=[str(condition)]))
    return SimpleNamespace(unique_id='moss-concept',dataset_root=root,items=items,caption_config=caption,reload_for_epoch=lambda **k:None)


def concept(randomized=False):
    return dict(enabled=True,min_items_per_concept=1,focus_batches=2,local_swap_window=0,batch_multiplier=2,
        batch_multiplier_mode='uniform_int' if randomized else 'fixed',batch_multiplier_min=2,batch_multiplier_max=3)


def owner(root,folder,method,settings,mode,resume=None,text=False,dtype="fp32",config_changes=None):
    from core.training.lora_trainer import LoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(seed=17,train_adapter=True,bucket_strategy='resize',concept_batch_order=settings,
        cfg_uncond_drop_rate=.35,cfg_uncond_drop_per_mnt=False,text_encoding_mode=mode,gradient_checkpointing=True)
    config.update(config_changes or {})
    common=dict(model_path=str(root/'base'),output_dir=str(folder),device='cpu',train_text_encoder=text,
        weight_dtype=dtype,training_dtype=dtype,output_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':
        config['train_adapter']=False
        return ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    if method=='full':return FullParameterTrainer(**common,train_unet=True)
    common.update(train_unet=True,lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    return ReLoRATrainer(**common,relora_merge_every=3,restart_warmup_steps=1) if method=='relora' else LoRATrainer(**common)


@pytest.mark.parametrize('method',['lora','full','relora','controlnet'])
@pytest.mark.parametrize('mode,randomized',[('swap_onthefly',False),('cpu_prefetch',True)])
def test_real_concept_exposures_and_resume(tmp_path,monkeypatch,method,mode,randomized,*,text=False,dtype="fp32",checkpoint=2,policy="strict",config_changes=None):
    from core.training.ops import moss_image_ops as ops
    from core.training import latent_cache
    from core.training.concept_exposure import ConceptExposure
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    saved_components(tmp_path);data=dataset(tmp_path);settings=concept(randomized)
    traces=[];exposures=[];original=ops.train_step;noise=ops.training_noise_like;record=ConceptExposure.record
    def observe(trainer,ctx):
        row={key:getattr(ctx,key).detach().clone() for key in ('latents','text_embeddings','attention_mask','timesteps')}
        if ctx.condition_images is not None:row['condition']=ctx.condition_images.detach().clone()
        if ctx.loss_weight_map is not None:row['loss_weight_map']=ctx.loss_weight_map.detach().clone()
        traces.append(row)
        return original(trainer,ctx)
    def observe_noise(*a,**k):
        value=noise(*a,**k);traces[-1]['noise']=value.detach().clone();return value
    def observe_exposure(tracker,items,step,passes,*a,**k):
        exposures.append((step,tuple((item['image_path'],item['caption'],deepcopy(item['_sample_occurrence'])) for item,_ in items)))
        return record(tracker,items,step,passes,*a,**k)
    monkeypatch.setattr(ops,'train_step',observe);monkeypatch.setattr(ops,'training_noise_like',observe_noise)
    monkeypatch.setattr(ConceptExposure,'record',observe_exposure)
    mnt,gas=(1,1) if method=='relora' else (2,3)
    options=dict(num_epochs=1,total_steps=8,batch_size=2,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,
        save_every_n_steps=checkpoint,max_step_saves_to_keep=8,max_optimizer_saves_to_keep=8,
        concept_batch_order=settings,text_encoding_mode=mode,resume_dataset_change_policy=policy,
        latent_encoding_swap_interval=2,text_encoding_swap_interval=2)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,settings,mode,text=text,dtype=dtype,config_changes=config_changes)
    train(baseline,data,**options)
    expected=deepcopy(traces);expected_exposures=deepcopy(exposures)
    assert len(expected)==8 and len(expected_exposures)==8
    expected_count=sum(row['latents'].shape[0] for row in expected)
    assert sum(len(row[1]) for row in exposures)==expected_count
    assert len({caption for _,items in exposures for _,caption,_ in items})>1
    assert any(not torch.equal(traces[0]['text_embeddings'],row['text_embeddings']) for row in traces[1:])
    state=json.loads((baseline.output_dir/f'run_step_{checkpoint:06d}_state.json').read_text(encoding='utf-8'))
    assert state['concept_batch_plan']['version']==2
    assert state['concept_batch_plan']['sample_count']>=8
    assert state['concept_batch_plan']['multiplier_samples']>=4
    assert sum(baseline._concept_exposure.state()['counts'].values())==expected_count
    assert baseline._concept_exposure.state()['target_items']=={'cat':4}
    assert all(item['caption']=='cat, a, user, assistant' and '_sample_occurrence' not in item for item in data.items)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.iterdir():
        if file.is_file() and (f'step_{checkpoint:06d}' in file.name or 'batch_plan' in file.name):shutil.copy2(file,destination/file.name)
    traces.clear();exposures.clear()
    resumed=owner(tmp_path,destination,method,settings,mode,'latest',text=text,dtype=dtype,config_changes=config_changes)
    train(resumed,data,'latest',**options)
    assert exposures==expected_exposures[checkpoint:]
    assert len(traces)==8-checkpoint
    for wanted,actual in zip(expected[checkpoint:],traces):
        assert wanted.keys()==actual.keys()
        for key,value in wanted.items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6,msg=key)
    for module in ('transformer','text_encoder','controlnet'):
        if not hasattr(baseline,module):continue
        wanted=getattr(baseline,module).state_dict();actual=getattr(resumed,module).state_dict()
        for key,value in wanted.items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6,msg=key)
    assert baseline._concept_exposure.state()==resumed._concept_exposure.state()
    assert baseline.lr_scheduler.last_epoch==resumed.lr_scheduler.last_epoch
    wanted=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert wanted.keys()==actual.keys()
    for slot,state in wanted.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[slot][key]


@pytest.mark.parametrize('method',['lora','full','controlnet'])
def test_live_qwen_concept_multiplier_and_resume(tmp_path,monkeypatch,method):
    test_real_concept_exposures_and_resume(tmp_path,monkeypatch,method,'onthefly_gpu',False,text=True)


@pytest.mark.parametrize('method',['lora','full'])
def test_bf16_concept_multiplier_and_resume(tmp_path,monkeypatch,method):
    test_real_concept_exposures_and_resume(tmp_path,monkeypatch,method,'swap_onthefly',False,dtype='bf16')


@pytest.mark.parametrize('method,profile',[('lora','gated'),('full','hybrid'),('controlnet','parent')])
def test_equipped_concept_multiplier_and_resume(tmp_path,monkeypatch,method,profile):
    import sys
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from safetensors.torch import save_file
    def equipped(root):
        model=package(root);restore_topology(model,topology(model,profile))
        save_file(model.state_dict(),str(root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
            metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    monkeypatch.setattr(sys.modules[__name__],'saved_components',equipped)
    test_real_concept_exposures_and_resume(tmp_path,monkeypatch,method,'swap_onthefly',False)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_frozen_packed_concept_multiplier_and_resume(tmp_path,monkeypatch,method):
    import sys
    from moss_image_relora_materialization_test import source
    monkeypatch.setattr(sys.modules[__name__],'saved_components',source)
    test_real_concept_exposures_and_resume(tmp_path,monkeypatch,method,'swap_onthefly',False,
        checkpoint=4 if method=='relora' else 2,config_changes={'full_finetune_dequantize_int8_base':True} if method=='relora' else None)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_concept_create_edit_and_yaml(tmp_path,monkeypatch,method):
    from api.param_defaults import TRAINING_DEFAULTS
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    settings={**deepcopy(TRAINING_DEFAULTS['concept_batch_order']),**concept(True)}
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,return_config=True,
        extra_training_options=dict(concept_batch_order=settings,text_encoding_mode='swap_onthefly'))
    assert config['concept_batch_order']==settings


@pytest.mark.parametrize('change',[dict(text_encoding_mode='pre_encoded_cache'),dict(priority_training={'enabled':True}),
    dict(danbooru_aug_enable=True,latent_encoding_mode='pre_encoded_cache'),dict(res_curriculum_enable=True,res_curriculum_warmup_scale=0.)])
def test_incompatible_concept_config_refused_before_load(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(concept_batch_order=concept(),**change),method='lora')


def test_plain_concept_order_allows_frozen_pre_encoded_text(tmp_path):
    saved_components(tmp_path);data=dataset(tmp_path);settings=concept();settings['batch_multiplier']=1
    trainer=owner(tmp_path,tmp_path/'run','lora',settings,'pre_encoded_cache')
    train(trainer,data,total_steps=4,batch_size=2,concept_batch_order=settings,text_encoding_mode='pre_encoded_cache')
    state=json.loads((trainer.output_dir/'run_step_000004_state.json').read_text(encoding='utf-8'))
    assert state['concept_batch_plan']['version']==1 and 'caption_rng_version' not in state['concept_batch_plan']


@pytest.mark.parametrize('damage',['rng_scope','concept_config','classification'])
def test_resume_rejects_missing_exposure_contract_or_changed_plan(tmp_path,damage):
    from core.training.checkpoint_runtime import RUNTIME_KEY
    saved_components(tmp_path);data=dataset(tmp_path);settings=concept()
    trainer=owner(tmp_path,tmp_path/'run','lora',settings,'swap_onthefly')
    train(trainer,data,total_steps=2,batch_size=2,concept_batch_order=settings,resume_dataset_change_policy='strict')
    if damage=='rng_scope':
        path=trainer.output_dir/'run_step_000002_optimizer.pt';payload=torch.load(path,map_location='cpu',weights_only=False)
        assert payload[RUNTIME_KEY].pop('rng_scope')=='exposure-boundary-v1';torch.save(payload,path)
    elif damage=='concept_config':settings['batch_multiplier']=3
    else:data.items[0]['tag_data'][0]['tag']='other'
    resumed=owner(tmp_path,trainer.output_dir,'lora',settings,'swap_onthefly','latest')
    with pytest.raises(ValueError):
        train(resumed,data,'latest',total_steps=4,batch_size=2,concept_batch_order=settings,resume_dataset_change_policy='strict')


def test_outpaint_control_concept_multiplier_and_resume(tmp_path,monkeypatch):
    test_real_concept_exposures_and_resume(tmp_path,monkeypatch,'controlnet','swap_onthefly',False,
        config_changes={'conditioning_mode':'outpaint'})


def test_runtime_captures_outer_rng_and_generator_cleanup(monkeypatch):
    import random,numpy as np
    from core.training import checkpoint_runtime as runtime
    from core.training.sample_occurrence import occurrence_batches,exposure_outer_rng,make_occurrence
    python_state=random.getstate();numpy_state=np.random.get_state()
    monkeypatch.setattr(runtime,'parameters',lambda _: {})
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(11);np.random.seed(22);torch.manual_seed(33)
            expected_python=random.Random(11).random();expected_numpy=np.random.RandomState(22).rand()
            expected_torch=torch.rand(4,generator=torch.Generator().manual_seed(33))
            item=dict(image_path='item',caption='cat');ds=SimpleNamespace(unique_id='rng')
            exposed=make_occurrence((item,ds),epoch=0,seed=17,segment=0,index=0,kind='multiplier')
            batches=occurrence_batches([[exposed]],'cpu')
            next(batches)
            assert exposure_outer_rng() is not None
            random.random();np.random.rand();torch.rand(9)
            trainer=SimpleNamespace(device='cpu',arch=SimpleNamespace(training_runtime_contract='test'),run_seed=17,
                _latent_encoding_mode='swap_onthefly',_text_encoding_mode='swap_onthefly',_grad_accum_steps=1,
                _concept_multiplier_active=True,use_grad_scaler=False)
            saved=runtime.capture_runtime(trainer,step=1)
            assert saved['rng_scope']=='exposure-boundary-v1'
            batches.close();assert exposure_outer_rng() is None
            random.seed(99);np.random.seed(99);torch.manual_seed(99)
            trainer._pending_training_runtime=saved
            runtime.restore_runtime(trainer,optimizer_restored=True)
            assert random.random()==expected_python and np.random.rand()==expected_numpy
            assert torch.equal(torch.rand(4),expected_torch)
    finally:random.setstate(python_state);np.random.set_state(numpy_state)
