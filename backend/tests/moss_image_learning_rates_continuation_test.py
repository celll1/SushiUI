"""MOSS depth/schedule continuation with actual packed U-Net and Qwen owners."""
import shutil
import pytest
import torch
from moss_image_learning_rates_test import make_owner,trace_updates


def compare(left,right):
    for component in ('transformer','text_encoder','controlnet'):
        a=getattr(left,component,None);b=getattr(right,component,None)
        if a is None:assert b is None;continue
        for name,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[name],atol=1e-6,rtol=1e-6,msg=name)
    a=left.optimizer.state_dict();b=right.optimizer.state_dict();assert a['param_groups']==b['param_groups']
    assert a['state'].keys()==b['state'].keys()
    for slot,state in a['state'].items():
        for name,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,b['state'][slot][name],atol=1e-6,rtol=1e-6)
            else:assert value==b['state'][slot][name]


@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
def test_packed_qwen_global_summary_pending_lr_continuation(tmp_path,monkeypatch,method,profile):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import data
    from moss_image_control_training_test import train
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    traces=trace_updates(monkeypatch);source(tmp_path,profile,packed=True);items=data(tmp_path)
    options=dict(GLOBAL,full_finetune_dequantize_int8_base=method in ('full','relora'),
        lr_group_schedules=dict(unet='cosine',adapter='constant',text_encoder='linear',controlnet='wsd'))
    def create(folder,resume=None):return make_owner(tmp_path,folder,method,resume=resume,extra=options)
    args=dict(num_epochs=8,total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        text_encoding_mode='onthefly_gpu',base_resolutions=[64],lr_scheduler_type='cosine')
    baseline=create(tmp_path/'baseline'/'run');train(baseline,items,**args)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=create(folder,'latest');train(restored,items,'latest',**args);compare(baseline,restored)
    a=traces[id(baseline)];b=traces[id(restored)];assert len(a)==len(b)==2
    for left,right in zip(a,b):
        assert [(g['name'],g['component'],g['lr'],g['initial_lr']) for g in left]==[(g['name'],g['component'],g['lr'],g['initial_lr']) for g in right]
    if method=='controlnet':
        groups=[g for g in baseline.optimizer.param_groups if g['component']=='controlnet']
        assert len(groups)==4 and len({g['initial_lr'] for g in groups})==4
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',['legacy','factor'])
def test_control_old_depth_semantics_and_factor_change_refuse_before_updates(tmp_path,change):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_control_training_test import dataset,train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,'native');items=dataset(tmp_path);baseline=make_owner(tmp_path,tmp_path/'baseline'/'run','controlnet')
    args=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2,
        text_encoding_mode='onthefly_gpu',lr_scheduler_type='cosine')
    train(baseline,items,**args)
    folder=tmp_path/'invalid'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    if change=='legacy':
        path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
        del state[RUNTIME_KEY]['recipe']['control_layer_lr'];torch.save(state,path)
    invalid=make_owner(tmp_path,folder,'controlnet',resume='latest',extra=dict(lr_layer_decay=.8 if change=='factor' else .5))
    with pytest.raises(ValueError,match='recipe|runtime|contract'):train(invalid,items,'latest',**args)
    assert invalid._optimizer_update_step==0 and not torch.cuda.is_initialized()

@pytest.mark.parametrize('method',['full_finetune','lora','relora','controlnet'])
@pytest.mark.parametrize('factor',[.5,1.])
def test_public_lr_controls_create_edit_yaml(tmp_path,monkeypatch,method,factor):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=dict(
        learning_rate=.001,unet_lr=.0004,adapter_lr=None if method=='controlnet' else .0002,lr_layer_decay=factor,lr_scheduler='cosine_with_restarts',
        lr_warmup_steps=3,lr_floor_ratio=.2,lr_decay_start_ratio=.5,lr_decay_start_step=6,lr_decay_steps=6,
        lr_decay_shape='linear',lr_cycle_steps=6,lr_cycle_peak_decay=.7,
        lr_group_schedules=dict(unet='plateau_cosine_floor',adapter='constant',text_encoder='linear',controlnet='wsd')))


def test_grouped_streaming_control_keeps_depth_and_component_schedules(tmp_path,monkeypatch):
    from moss_image_optimizer_groups_test import test_actual_groups_qwen_continuation
    test_actual_groups_qwen_continuation(tmp_path,monkeypatch,'controlnet',lr_options=dict(lr_layer_decay=.8,
        lr_group_schedules=dict(controlnet='cosine',text_encoder='linear')))

@pytest.mark.parametrize('method',['full','lora','relora','controlnet'])
@pytest.mark.parametrize('zero',[False,True])
def test_base_rate_fallback_and_explicit_zero_update_boundary(tmp_path,method,zero):
    from copy import deepcopy
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from moss_image_frozen_caption_relora_test import source
    from moss_image_control_training_test import dataset,train
    source(tmp_path,'native')
    cls={'full':FullParameterTrainer,'lora':LoRATrainer,'relora':ReLoRATrainer,'controlnet':ControlNetTrainer}[method]
    owner=cls(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        learning_rate=.001,unet_lr=0. if zero else None,train_text_encoder=True,text_encoder_lr=None,
        train_config=dict(seed=17,train_adapter=method!='controlnet',adapter_lr=None,gradient_checkpointing=True,
            bucket_strategy='resize',controlnet_type='lllite'),
        **({} if method=='full' else dict(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4) if method=='controlnet'
            else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32',**(dict(relora_merge_every=100) if method=='relora' else {}))))
    module=owner.controlnet if method=='controlnet' else owner.transformer
    before=deepcopy(module.state_dict());text=deepcopy(owner.text_encoder.state_dict())
    train(owner,dataset(tmp_path),total_steps=2,text_encoding_mode='onthefly_gpu')
    for group in owner.optimizer.param_groups:
        expected=.001 if group['component']=='text_encoder' or not zero else 0.
        assert group['initial_lr']==expected
    if zero:assert all(torch.equal(value,module.state_dict()[key]) for key,value in before.items())
    else:assert any(not torch.equal(value,module.state_dict()[key]) for key,value in before.items())
    assert any(not torch.equal(value,owner.text_encoder.state_dict()[key]) for key,value in text.items())
    assert not torch.cuda.is_initialized()
