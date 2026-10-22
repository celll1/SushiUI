"""Inherited FP32 adapters retain real updates across CPU-verified execution policies."""
from copy import deepcopy
from pathlib import Path
import shutil
import pytest
import torch
from core.training.lora_trainer import LoRATrainer
from moss_image_materialized_lora_test import seed,ROLES
from moss_image_control_training_test import dataset,train

CASES=[('dit_bridge','cpu','adamw'),('joint','pinned','adamw'),
    ('dit_bridge','swap','adamw'),('joint','swap','adafactor'),('text','swap','adamw'),
    ('dit_bridge','partition_swap','adafactor'),('joint','partition_swap','adamw'),
    ('dit_bridge','aot','adamw'),('joint','partition_aot','adamw'),
    ('joint','partition_swap_aot','adamw'),('dit_bridge','parent_swap','adamw'),('joint','parent_partition_swap','adafactor')]


def owner(root,folder,role,path,rank,kind,algorithm,*,resume='latest',reference=False,override=None,adapter_algorithm='lora',alpha=None,decompose=False):
    dit,bridge,text=ROLES[role]
    swapping='swap' in kind and not reference
    flags=dict(training_method='lora',seed=99,train_adapter=bridge,moss_adapter_initialization_path=str(path),
        full_finetune_dequantize_int8_base=True,gradient_checkpointing=True,moss_image_max_sequence_length=12,
        block_swap_h2d_only=swapping,block_swap_ring_size=1,optimizer=algorithm,
        use_ema=True,ema_decay=.9,ema_update_every=1,
        cpu_offload_checkpointing=(kind!='pinned' and (kind=='cpu' or 'aot' in kind or 'partition' in kind) and not reference),
        async_cpu_offload_checkpointing=kind=='pinned' and not reference,
        dit_partition_training_enabled='partition' in kind,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        torch_compile='default' if 'aot' in kind and not reference else 'off',torch_compile_dynamic=False,
        text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly',latent_encoding_mode='swap_onthefly')
    flags.update(override or {})
    return LoRATrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=3 if swapping else 0,
        weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        lora_rank=rank,lora_alpha=rank if alpha is None else alpha,adapter_algorithm=adapter_algorithm,weight_decompose=decompose,train_unet=dit,train_text_encoder=text,
        resume_from_checkpoint=resume,train_config=flags)


def compare(left,right):
    assert left._optimizer_update_step==right._optimizer_update_step==2
    for name in ('transformer','text_encoder'):
        for key,value in getattr(left,name).state_dict().items():
            torch.testing.assert_close(value,getattr(right,name).state_dict()[key],atol=2e-6,rtol=2e-6,msg=key)
    actual=right.optimizer.state_dict()['state'];expected=left.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for key,values in expected.items():
        for name,value in values.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,actual[key][name],atol=2e-6,rtol=2e-6)
            else:assert value==actual[key][name]
    assert left.ema_shadow and right.ema_shadow and left._ema_step_counter==right._ema_step_counter==2
    for key,value in left.ema_shadow.items():torch.testing.assert_close(value,right.ema_shadow[key],atol=2e-6,rtol=2e-6)


@pytest.mark.parametrize('role,kind,algorithm',CASES)
def test_execution_policies_match_resident_updates_and_resume_without_seed(tmp_path,monkeypatch,role,kind,algorithm):
    if 'swap' in kind:
        from moss_image_frozen_swap_integration_test import cpu_setup
        cpu_setup(monkeypatch)
    old,path,metadata=seed(tmp_path,role,parent=kind.startswith('parent'))
    rank=int(metadata['lora_rank']);data=dataset(tmp_path)
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,optimizer_type=algorithm,base_resolutions=[128 if kind.startswith('parent') else 32],
        text_encoding_mode='onthefly_gpu' if ROLES[role][2] else 'swap_onthefly')
    expected=owner(tmp_path,tmp_path/'expected'/'run',role,path,rank,kind,algorithm,reference=True)
    train(expected,data,**recipe)
    graphs=[]
    if 'aot' in kind:
        from moss_image_compile_test import backend
        graphs,_=backend(monkeypatch)
    from moss_image_checkpoint_offload_test import observe
    events=observe(monkeypatch)
    actual=owner(tmp_path,tmp_path/'actual'/'run',role,path,rank,kind,algorithm)
    conductor=actual.layer_offload_conductor
    masters=None if conductor is None else deepcopy(conductor._masters)
    train(actual,data,**recipe)
    compare(expected,actual)
    if kind=='pinned' or kind=='cpu' or 'aot' in kind or 'partition' in kind:
        assert any(name=='unpack' and count>0 for name,pinned,count in events)
    if conductor is not None:
        assert conductor.frozen_base_only and conductor.swappable==(1,2,3) and not conductor.engine.active
        assert conductor.engine.stats().d2h_bytes==0 and conductor.engine.stats().h2d_bytes>0
        assert not conductor.managed_tensor_ids().intersection(id(p) for p in actual.transformer.parameters() if p.requires_grad)
        for index,planes in masters.items():
            for key,value in planes.items():assert torch.equal(value,conductor._masters[index][key])
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in actual.output_dir.glob('run_step_000002*'):shutil.copy2(item,destination/item.name)
    path.unlink()
    resumed=owner(tmp_path,destination,role,path,rank,kind,algorithm)
    train(resumed,data,'latest',**recipe)
    compare(actual,resumed)
    assert resumed._moss_relora_materialization==actual._moss_relora_materialization
    if 'aot' in kind:
        assert graphs
        for trainer in (actual,resumed):
            report=trainer.transformer._moss_compile_report
            assert all(value['status']=='executed' for value in report['blocks'].values())
            assert not any('_orig_mod' in key for key in trainer.transformer.state_dict())
            if 'swap' in kind:
                assert report['recipe']['format']=='moss-block-compile-v2' and report['recipe']['cuda_graphs'] is False
                assert all(value['effective_options']['triton.cudagraphs'] is False and value['effective_options']['freezing'] is False for value in report['blocks'].values())
    for trainer in (actual,resumed):
        value=trainer.layer_offload_conductor
        if value is not None:
            assert not value.engine.active and value.engine.stats().d2h_bytes==0
            value.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',[dict(cpu_offload_checkpointing=False),dict(dit_partition_training_enabled=False)])
def test_changed_execution_recipe_refuses_resume_before_updates(tmp_path,monkeypatch,change):
    from moss_image_frozen_swap_integration_test import cpu_setup
    cpu_setup(monkeypatch)
    _,path,metadata=seed(tmp_path,'joint');rank=int(metadata['lora_rank']);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run','joint',path,rank,'partition_swap','adamw')
    baseline_conductor=baseline.layer_offload_conductor
    assert baseline_conductor is not None
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        optimizer_type='adamw',text_encoding_mode='onthefly_gpu')
    train(baseline,data,**recipe)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(item,destination/item.name)
    path.unlink()
    resumed=owner(tmp_path,destination,'joint',path,rank,'partition_swap','adamw',override=change)
    resumed_conductor=resumed.layer_offload_conductor
    assert resumed_conductor is not None
    before={name:deepcopy(getattr(resumed,name).state_dict()) for name in ('transformer','text_encoder')}
    with pytest.raises(ValueError,match='recipe|offload|partition'):
        train(resumed,data,'latest',**recipe)
    for name,state in before.items():
        for key,value in state.items():assert torch.equal(value,getattr(resumed,name).state_dict()[key]),key
    for conductor in (baseline_conductor,resumed_conductor):
        assert not conductor.engine.active
        conductor.cleanup()
    assert not torch.cuda.is_initialized()
