"""MOSS ReLoRA merges only cleared update windows and resumes pending gradients."""
from types import SimpleNamespace
from copy import deepcopy
import json,shutil
import pytest
import torch
from core.models.moss_image import relora_accumulation as accumulation
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train


def owner(root,folder,role='joint',*,gas=3,every=2,unit='steps',resume=None,extra=None):
    from core.training.relora_trainer import ReLoRATrainer
    dit,bridge,text={'dit':(True,False,False),'bridge':(False,True,False),'text':(False,False,True),'caption_text':(False,True,True),'joint':(True,True,True)}[role]
    config=dict(seed=17,train_adapter=bridge,gradient_checkpointing=True,gradient_accumulation_steps=gas,
        cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=True,text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    config.update(extra or {})
    return ReLoRATrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',
        train_unet=dit,train_text_encoder=text,text_encoder_lr=.0003,weight_dtype='fp32',training_dtype='fp32',
        output_dtype='fp32',lora_dtype='fp32',vae_dtype='fp32',mixed_precision=False,lora_rank=2,lora_alpha=3,
        relora_merge_every=every,relora_merge_unit=unit,restart_warmup_steps=1,resume_from_checkpoint=resume,train_config=config,
        **({"optimizer_reset_strategy":extra["optimizer_reset_strategy"]} if extra and "optimizer_reset_strategy" in extra else {}))


@pytest.mark.parametrize('gas',[2,3,4])
@pytest.mark.parametrize('every',[1,2,3,5])
def test_step_due_intervals_coalesce_at_independent_update_oracle(gas,every):
    trainer=SimpleNamespace(relora_merge_unit='steps',relora_merge_every=every,_moss_relora_last_merge_step=0)
    due=False;actual=[];expected=[]
    for step in range(1,25):
        due=due or step%every==0
        if step%gas:continue
        if due:expected.append(step);due=False
        if accumulation.should_merge(trainer,step,0):
            actual.append(step);trainer._moss_relora_last_merge_step=step
    assert actual==expected


def test_overdue_interval_survives_a_skipped_update():
    trainer=SimpleNamespace(relora_merge_unit='steps',relora_merge_every=5,_moss_relora_last_merge_step=0)
    assert accumulation.should_merge(trainer,6,0)
    assert accumulation.should_merge(trainer,9,0)
    trainer._moss_relora_last_merge_step=9
    assert not accumulation.should_merge(trainer,9,0)


@pytest.mark.parametrize('role',['dit','bridge','text','joint'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,3,1),(2,3,4),(3,2,3)])
def test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint,*,unit='steps',extra=None,every=2,skip_update=False):
    from core.training.ops import moss_image_ops as ops
    saved_components(tmp_path);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',role,gas=gas,unit=unit,every=every,extra=extra)
    traces=[];merges=[];active_noise=[];original=ops.train_step;noise=ops.training_noise_like
    def draw(*args,**kwargs):
        value=noise(*args,**kwargs);active_noise.append(value.detach().clone());return value
    def observe(trainer,ctx):
        result=original(trainer,ctx)
        traces.append((ctx.latents.detach().clone(),ctx.timesteps.detach().clone(),ctx.text_embeddings.detach().clone(),
            ctx.attention_mask.clone(),active_noise[-1],result[0].detach().clone()))
        return result
    monkeypatch.setattr(ops,'training_noise_like',draw);monkeypatch.setattr(ops,'train_step',observe)
    def track(trainer):
        if skip_update:
            norm=trainer._calculate_grad_norms
            def skipped_norm():
                values=norm()
                return (float('nan'),*values[1:]) if trainer.lr_scheduler.last_epoch==1 else values
            trainer._calculate_grad_norms=skipped_norm
        perform=trainer.perform_merge_reinit_cycle
        def merge(step,epoch):
            assert step%gas==0
            assert all(p.grad is None or p.grad.count_nonzero()==0 for group in trainer.optimizer.param_groups for p in group['params'])
            perform(step,epoch);merges.append((step,epoch))
        trainer.perform_merge_reinit_cycle=merge
    track(baseline)
    from core.adapters.full_module import FullModulePayload
    linear={name:layer for name,layer in baseline.lora_layers.items() if not isinstance(layer,FullModulePayload)}
    original_weights={name:layer.original_module.weight.detach().clone() for name,layer in linear.items()}
    options=dict(num_epochs=8,total_steps=12,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,
        text_encoding_mode=baseline.config['text_encoding_mode'],save_every_n_steps=checkpoint,max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20)
    train(baseline,data,**options)
    if unit=='steps':
        due=False;expected_steps=[]
        for step in range(1,13):
            due=due or step%every==0
            if step%gas or skip_update and step==gas*2:continue
            if due:expected_steps.append(step);due=False
        assert [step for step,epoch in merges]==expected_steps
    else:
        due=False;expected_epochs=[]
        for step in range(1,13):
            epoch=(step-1)//(2*mnt)
            if (step-1)%(2*mnt)==0 and epoch>0 and epoch%every==0:due=True
            if step%gas or skip_update and step==gas*2:continue
            if due:expected_epochs.append((step,epoch));due=False
        assert merges==expected_epochs and merges
    from safetensors.torch import load_file
    exported=load_file(str(next(baseline.output_dir.glob('*step_000012.safetensors'))))
    for name,layer in linear.items():
        cumulative=original_weights[name]+exported[name+'.lora_up.weight']@exported[name+'.lora_down.weight']
        live=layer.original_module.weight+layer.lora_up.weight@layer.lora_down.weight*layer.scale
        torch.testing.assert_close(cumulative,live,atol=3e-6,rtol=3e-6)
    expected=deepcopy(traces);expected_merges=list(merges)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    files=list(baseline.output_dir.glob(f'*step_{checkpoint:06d}*'))
    assert files
    for file in files:shutil.copy2(file,destination/file.name)
    state_path=next(destination.glob('*_state.json'));state=json.loads(state_path.read_text(encoding='utf-8'))
    if gas>1:assert state['moss_relora_accumulation']['last_merge_step']<=checkpoint
    else:assert 'moss_relora_accumulation' not in state
    assert state['global_step']==checkpoint
    traces.clear();merges.clear()
    resumed=owner(tmp_path,destination,role,gas=gas,unit=unit,every=every,resume='latest',extra=extra);track(resumed)
    train(resumed,data,'latest',**options)
    assert merges==[item for item in expected_merges if item[0]>checkpoint]
    assert len(traces)==12-checkpoint
    for wanted,actual in zip(expected[checkpoint:],traces):
        for left,right in zip(wanted,actual):torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
    for module in ('transformer','text_encoder'):
        for key,value in getattr(baseline,module).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,module).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    assert baseline.merge_count==resumed.merge_count
    assert baseline._moss_relora_last_merge_step==resumed._moss_relora_last_merge_step
    assert baseline.lr_scheduler.last_epoch==resumed.lr_scheduler.last_epoch
    assert baseline.optimizer.param_groups[0]['lr']==resumed.optimizer.param_groups[0]['lr']
    wanted=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert wanted.keys()==actual.keys()
    for slot,state in wanted.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[slot][key]


@pytest.mark.parametrize('role,mnt,checkpoint',[('joint',2,4),('dit',1,1)])
def test_epoch_cycles_reach_first_successful_update(tmp_path,monkeypatch,role,mnt,checkpoint):
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,3,checkpoint,unit='epochs')


@pytest.mark.parametrize('bad',['missing','format','gas','negative','future','pending','count'])
def test_invalid_accumulation_state_is_refused(bad):
    trainer=SimpleNamespace(is_moss_image=True,relora_merge_every=2,config={'gradient_accumulation_steps':3},merge_count=1)
    value=dict(accumulation.recipe(trainer),last_merge_step=3);state=dict(global_step=4,moss_relora_accumulation=value)
    if bad=='missing':state.pop('moss_relora_accumulation')
    elif bad=='format':value['format']='unknown'
    elif bad=='gas':value['gradient_accumulation_steps']=2
    elif bad=='negative':value['last_merge_step']=-3
    elif bad=='future':value['last_merge_step']=6
    elif bad=='pending':value['last_merge_step']=2
    else:trainer.merge_count=0
    with pytest.raises(ValueError):accumulation.restore(trainer,state)


@pytest.mark.parametrize('gas',[True,0,-1,1.5])
def test_invalid_relora_accumulation_refused_before_load(gas):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='gradient_accumulation_steps'):
        preflight_training(dict(weight_dtype='fp32',lora_dtype='fp32',training_dtype='fp32',mixed_precision=False,gradient_accumulation_steps=gas),method='relora')


def test_skipped_update_retains_overdue_merge(tmp_path,monkeypatch):
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',2,3,4,every=5,skip_update=True)


@pytest.mark.parametrize('role',['dit','text','joint'])
def test_owned_packed_weights_with_accumulation(tmp_path,monkeypatch,role):
    import sys
    from moss_image_relora_materialization_test import source
    monkeypatch.setattr(sys.modules[__name__],'saved_components',source)
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,2,3,4,
        extra={'full_finetune_dequantize_int8_base':True})


@pytest.mark.parametrize('bad',['missing','future','pending','recipe','missing_events','lost_restart'])
def test_actual_resume_rejects_damaged_accumulation_state(tmp_path,bad):
    saved_components(tmp_path);data=dataset(tmp_path)
    initial=owner(tmp_path,tmp_path/'run','dit',gas=3)
    options=dict(num_epochs=3,total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=4)
    train(initial,data,**options)
    path=next(initial.output_dir.glob('*step_000004_state.json'));state=json.loads(path.read_text(encoding='utf-8'))
    if bad=='missing':state.pop('moss_relora_accumulation')
    elif bad=='recipe':state['moss_relora_accumulation']['format']='unknown'
    elif bad=='missing_events':state.pop('lr_schedule_events')
    elif bad=='lost_restart':state['lr_schedule_events']=[event for event in state['lr_schedule_events'] if event['kind']!='restart']
    else:state['moss_relora_accumulation']['last_merge_step']=6 if bad=='future' else 2
    path.write_text(json.dumps(state),encoding='utf-8')
    with pytest.raises(ValueError,match='accumulation|merge'):
        resumed=owner(tmp_path,initial.output_dir,'dit',gas=3,resume='latest')
        train(resumed,data,'latest',**dict(options,total_steps=8))


@pytest.mark.parametrize('unit',['steps','epochs'])
def test_public_accumulation_roundtrip(tmp_path,monkeypatch,unit):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',extra_training_options=dict(
        gradient_accumulation_steps=3,multi_noise_timesteps=2,relora_merge_unit=unit,relora_merge_every=2))


@pytest.mark.parametrize('change',[{'relora_merge_every':3},{'relora_merge_unit':'epochs'},
    {'restart_warmup_steps':2},{'optimizer_reset_strategy':'random_pruning'},{'optimizer_pruning_ratio':.5}])
def test_pending_premerge_resume_rejects_changed_cycle_settings(tmp_path,change):
    saved_components(tmp_path);data=dataset(tmp_path);initial=owner(tmp_path,tmp_path/'run','dit',gas=3)
    options=dict(total_steps=1,multi_noise_timesteps=1,gradient_accumulation_steps=3,save_every_n_steps=1)
    # Complete a longer run so a real pre-update checkpoint exists.
    train(initial,data,**dict(options,total_steps=3))
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in initial.output_dir.glob('*step_000001*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,'dit',gas=3,resume='latest')
    for key,value in change.items():setattr(resumed,key,value)
    with pytest.raises(ValueError,match='recipe|accumulation'):
        train(resumed,data,'latest',**dict(options,total_steps=6))


def test_capability_allows_accumulation_but_retains_fp32_contract():
    from api.arch_capabilities import TRAINING_REQUIRED_VALUES
    values=TRAINING_REQUIRED_VALUES['moss_image']
    assert 'gradient_accumulation_steps' not in values
    for key in ('weight_dtype','training_dtype','lora_dtype'):assert values[key]['value']=='fp32'


@pytest.mark.parametrize('gas',[2,3,7])
@pytest.mark.parametrize('every',[1,2,3])
def test_epoch_due_crossings_survive_long_accumulation_windows(gas,every):
    trainer=SimpleNamespace(relora_merge_unit='epochs',relora_merge_every=every,
        _moss_relora_last_merge_step=0,_last_merge_epoch=-1)
    actual=[];expected=[];due=False
    for step in range(1,43):
        epoch=(step-1)//2
        if (step-1)%2==0 and epoch>0 and epoch%every==0:due=True
        if step%gas:continue
        if due:expected.append((step,epoch));due=False
        if accumulation.should_merge(trainer,step,epoch):
            actual.append((step,epoch));trainer._last_merge_epoch=epoch;trainer._moss_relora_last_merge_step=step
    assert actual==expected


def test_real_epoch_continuation_with_gas_longer_than_epoch(tmp_path,monkeypatch):
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',1,7,6,unit='epochs',every=2)


@pytest.mark.parametrize('role,profile',[('joint','parent'),('text','gated'),('text','hybrid')])
def test_equipped_accumulation_and_resume(tmp_path,monkeypatch,role,profile):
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
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,2,3,4)


def test_cumulative_export_keeps_unmerged_live_accumulated_update(tmp_path,monkeypatch):
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',3,2,3,every=5)


@pytest.mark.parametrize('bad',['missing','before_due','future'])
def test_actual_epoch_resume_rejects_invalid_merge_epoch(tmp_path,bad):
    saved_components(tmp_path);data=dataset(tmp_path)
    initial=owner(tmp_path,tmp_path/'run','dit',gas=3,unit='epochs',every=2)
    options=dict(num_epochs=8,total_steps=12,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=12)
    train(initial,data,**options)
    path=next(initial.output_dir.glob('*step_000012_state.json'));state=json.loads(path.read_text(encoding='utf-8'))
    assert state['merge_count']>0
    if bad=='missing':state.pop('last_merge_epoch')
    else:state['last_merge_epoch']=1 if bad=='before_due' else state['epoch']+1
    path.write_text(json.dumps(state),encoding='utf-8')
    with pytest.raises(ValueError,match='epoch'):
        resumed=owner(tmp_path,initial.output_dir,'dit',gas=3,unit='epochs',every=2,resume='latest')
        train(resumed,data,'latest',**dict(options,total_steps=15))
