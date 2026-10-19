"""Fixed Qwen survives structural payload learning, CPU offload and real AOT graphs."""
from copy import deepcopy
import shutil
import pytest
import torch
from core.training.lora_trainer import LoRATrainer
from core.training.relora_trainer import ReLoRATrainer
from core.models.moss_image.conditioning import encode_prompts
from core.models.moss_image.loader import load_components
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.text_adapters import component as text_component
from core.models.moss_image.topology_adapter import load_session
from moss_image_frozen_caption_relora_test import source
from moss_image_control_training_test import train
from moss_image_unet_partition_test import data

CASES=[('gated','lora','cpu',False),('hybrid','lora','partition_swap',False),
    ('parent_hybrid','lora','partition_aot',False),('gated','relora','cpu',False),
    ('hybrid','relora','partition_swap',False),('parent_hybrid','relora','partition_aot',False),
    ('gated','lora','partition_swap',True),('parent_hybrid','lora','partition_swap',True),
    ('hybrid','lora','pinned',False),('hybrid','lora','partition_swap_aot',False),
    ('parent_hybrid','relora','partition_swap_aot',False)]


def owner(root,folder,method,path,kind,*,reference=False,text=False,override=None):
    swapped='swap' in kind and not reference
    config=dict(training_method=method,seed=99,gradient_checkpointing=True,moss_image_max_sequence_length=12,
        train_adapter=True,optimizer='adamw',gradient_accumulation_steps=3,multi_noise_timesteps=2,
        use_ema=True,ema_decay=.9,ema_update_every=1,text_encoding_mode='onthefly_gpu' if text else 'pre_encoded_cache',
        latent_encoding_mode='swap_onthefly',block_swap_h2d_only=swapped and method=='lora',block_swap_ring_size=1,
        cpu_offload_checkpointing=not reference and not text and kind!='pinned',
        async_cpu_offload_checkpointing=not reference and not text and kind=='pinned',
        dit_partition_training_enabled='partition' in kind,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        torch_compile='default' if 'aot' in kind and not reference else 'off',torch_compile_dynamic=False)
    if path is not None:config['moss_adapter_initialization_path']=str(path)
    config.update(override or {})
    cls=ReLoRATrainer if method=='relora' else LoRATrainer
    extra=dict(relora_merge_every=2,restart_warmup_steps=0) if method=='relora' else {}
    return cls(model_path=str(root/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=3 if swapped else 0,
        lora_rank=2,lora_alpha=2,lora_dtype='fp32',weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
        mixed_precision=False,train_unet=True,train_text_encoder=text,resume_from_checkpoint='latest',train_config=config,**extra)


def compare(left,right):
    assert left._optimizer_update_step==right._optimizer_update_step==2
    for name in ('transformer','text_encoder'):
        for key,value in getattr(left,name).state_dict().items():
            torch.testing.assert_close(value,getattr(right,name).state_dict()[key],atol=2e-6,rtol=2e-6,msg=key)
    expected=left.optimizer.state_dict()['state'];actual=right.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=2e-6,rtol=2e-6)
            else:assert value==actual[index][key]
    assert left.ema_shadow and left._ema_step_counter==right._ema_step_counter
    for key,value in left.ema_shadow.items():torch.testing.assert_close(value,right.ema_shadow[key],atol=2e-6,rtol=2e-6)
    assert left._text_conditioner_cache_signature==right._text_conditioner_cache_signature


def predict(model,encoder,tokenizer,resolution):
    with torch.no_grad():
        text,mask=encode_prompts(encoder,tokenizer,['a cat'],device='cpu',max_sequence_length=12)
        side=resolution//16;x=torch.linspace(-1,1,8*side*side).reshape(1,8,side,side)
        return text,model(x,torch.tensor([400.]),text,mask).sample


@pytest.mark.parametrize('profile,method,kind,packed',CASES)
def test_fixed_qwen_structural_updates_match_resident_and_resume_without_seed(tmp_path,monkeypatch,profile,method,kind,packed):
    if 'swap' in kind:
        from moss_image_frozen_swap_integration_test import cpu_setup
        cpu_setup(monkeypatch)
    source(tmp_path,profile,packed=packed)
    old=owner(tmp_path,tmp_path/'old','lora',None,'resident',reference=True,text=True)
    items=data(tmp_path);resolution=128 if profile=='parent_hybrid' else 64
    train(old,items,total_steps=1,multi_noise_timesteps=1,gradient_accumulation_steps=1,
        base_resolutions=[resolution],text_encoding_mode='onthefly_gpu')
    path=old.output_dir/'old_step_000001.safetensors'
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,base_resolutions=[resolution],text_encoding_mode='pre_encoded_cache')
    expected=owner(tmp_path,tmp_path/'expected'/'run',method,path,kind,reference=True)
    train(expected,items,**recipe)
    graphs=[]
    if 'aot' in kind:
        from moss_image_compile_test import backend
        graphs,_=backend(monkeypatch)
    from moss_image_checkpoint_offload_test import observe
    events=observe(monkeypatch)
    actual=owner(tmp_path,tmp_path/'actual'/'run',method,path,kind)
    frozen=deepcopy(actual.text_encoder.state_dict());signature=actual._text_conditioner_cache_signature
    conductor=actual.layer_offload_conductor
    masters=None if conductor is None else deepcopy(conductor._masters)
    train(actual,items,**recipe)
    compare(expected,actual)
    assert all(torch.equal(value,actual.text_encoder.state_dict()[name]) for name,value in frozen.items())
    assert any(name=='unpack' and count>0 for name,pinned,count in events)
    assert all(pinned is False for name,pinned,count in events)
    assert actual.transformer._moss_checkpoint_input_offload==('pinned' if kind=='pinned' else 'cpu')
    if conductor is not None:
        assert conductor.frozen_base_only and not conductor.engine.active
        assert conductor.engine.stats().h2d_bytes>0 and conductor.engine.stats().d2h_bytes==0
        assert not conductor.managed_tensor_ids().intersection(id(p) for p in actual.transformer.parameters() if p.requires_grad)
        if method=='lora':
            for index,planes in masters.items():
                for name,value in planes.items():assert torch.equal(value,conductor._masters[index][name])
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in actual.output_dir.glob('run_step_000004*'):shutil.copy2(file,destination/file.name)
    path.unlink()
    resumed=owner(tmp_path,destination,method,path,kind)
    train(resumed,items,resume='latest',**recipe)
    compare(actual,resumed)
    assert resumed._text_conditioner_cache_signature==signature
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[name]) for name,value in frozen.items())
    if method=='relora':
        assert resumed._moss_relora_history and resumed.merge_count==actual.merge_count
        assert all(not name.startswith('lora_unet_text_encoder__') for cycle in resumed._moss_relora_history for name in cycle)
    if 'aot' in kind:
        assert graphs
        for trainer in (actual,resumed):
            assert all(value['status']=='executed' for value in trainer.transformer._moss_compile_report['blocks'].values())
            assert not any('_orig_mod' in name for name in trainer.transformer.state_dict())
    saved=actual.output_dir/'run_step_000006.safetensors'
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for wanted,value in zip(predict(actual.transformer,actual.text_encoder,actual.tokenizer,resolution),predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'],resolution)):
            torch.testing.assert_close(value,wanted,atol=2e-5,rtol=2e-5)
    finally:session.release()
    for name,values in before.items():
        assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in values.items())
    for trainer in (actual,resumed):
        if trainer.layer_offload_conductor is not None:
            assert not trainer.layer_offload_conductor.engine.active
            trainer.layer_offload_conductor.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_structural_cpu_load_is_aligned_and_preserves_source_tensors(tmp_path,profile,packed,dtype):
    from core.models.moss_image.model import load_transformer,read_weight_state
    from core.models.moss_image.relora import file_digest
    source(tmp_path,profile,packed=packed)
    file=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    identity=file_digest(file);values,_=read_weight_state(file,dtype=dtype)
    model=load_transformer(tmp_path/'base',dtype=dtype)
    assert all(parameter.device.type=='cpu' and parameter.data_ptr()%64==0 for parameter in model.parameters())
    assert set(model.state_dict())==set(values)
    for key,value in model.state_dict().items():
        assert value.dtype==values[key].dtype and torch.equal(value,values[key]),key
    assert file_digest(file)==identity


def test_structural_relora_h2d_only_refusal_explains_merge_refresh(tmp_path):
    from core.models.moss_image.training_options import preflight_training
    source(tmp_path,'hybrid')
    config=dict(base_model_path=str(tmp_path/'base'),training_method='relora',weight_dtype='fp32',training_dtype='fp32',
        lora_dtype='fp32',mixed_precision=False,gradient_checkpointing=True,blocks_to_swap=3,block_swap_h2d_only=True)
    with pytest.raises(ValueError,match='merge-refresh.*block_swap_h2d_only'):
        preflight_training(config,method='relora')


@pytest.mark.parametrize('change',[dict(cpu_offload_checkpointing=False),dict(dit_partition_training_enabled=False),dict(torch_compile='off')])
def test_changed_structural_execution_recipe_refuses_before_body_forward(tmp_path,monkeypatch,change):
    from moss_image_compile_test import backend
    backend(monkeypatch)
    source(tmp_path,'hybrid')
    items=data(tmp_path);old=owner(tmp_path,tmp_path/'old','lora',None,'resident',reference=True,text=True)
    train(old,items,total_steps=1,multi_noise_timesteps=1,gradient_accumulation_steps=1,text_encoding_mode='onthefly_gpu',base_resolutions=[64])
    path=old.output_dir/'old_step_000001.safetensors'
    baseline=owner(tmp_path,tmp_path/'run','lora',path,'partition_aot')
    recipe=dict(total_steps=6,num_epochs=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[64],text_encoding_mode='pre_encoded_cache')
    train(baseline,items,**recipe);path.unlink()
    resumed=owner(tmp_path,baseline.output_dir,'lora',path,'partition_aot',override=change)
    before={name:deepcopy(getattr(resumed,name).state_dict()) for name in ('transformer','text_encoder')}
    def forbidden(*args,**kwargs):raise AssertionError('changed execution recipe must refuse before body forward')
    monkeypatch.setattr(resumed.transformer,'forward',forbidden)
    with pytest.raises(ValueError,match='recipe|offload|partition|compile'):
        train(resumed,items,resume='latest',**dict(recipe,total_steps=8))
    for name,state in before.items():
        assert all(torch.equal(value,getattr(resumed,name).state_dict()[key]) for key,value in state.items())
