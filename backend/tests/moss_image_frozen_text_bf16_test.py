"""BF16 fixed-Qwen LoRA preserves selected factor precision and execution-bound resume."""
from copy import deepcopy
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from core.models.moss_image.lora_frozen_text import PREFIX,validate
from core.models.moss_image.conditioning import encode_prompts
from core.models.moss_image.loader import load_components
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.text_adapters import component as text_component
from core.models.moss_image.topology_adapter import load_session
from moss_image_lora_frozen_text_test import seed
from moss_image_adapter_initialization_test import owner
from moss_image_control_training_test import dataset,train


def bf16_owner(model,folder,*,path=None,resume='latest',algorithm='lora',decompose=False,factor_dtype='fp32',options=None):
    from core.training.lora_trainer import LoRATrainer
    config=dict(seed=99,gradient_checkpointing=True,moss_image_max_sequence_length=12,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    config.update(options or {})
    if path is not None:config['moss_adapter_initialization_path']=str(path)
    return LoRATrainer(model_path=str(model),output_dir=str(folder),device='cpu',lora_rank=2,lora_alpha=2,
        lora_dtype=factor_dtype,weight_dtype='bf16',training_dtype='bf16',vae_dtype='fp32',mixed_precision=False,
        adapter_algorithm=algorithm,weight_decompose=decompose,train_unet=True,train_text_encoder=False,
        resume_from_checkpoint=resume,train_config=config)


def predict(model,encoder,tokenizer):
    with torch.no_grad():
        text,mask=encode_prompts(encoder,tokenizer,['a cat'],device='cpu',max_sequence_length=12)
        image=torch.linspace(-1,1,48,dtype=torch.bfloat16).reshape(1,8,2,3)
        return text,model(image,torch.tensor([400.]),text,mask).sample


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly','cpu_prefetch','pre_encoded_cache'])
@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
def test_bf16_frozen_inheritance_learns_and_generates_identical_conditioning(tmp_path,monkeypatch,algorithm,decompose,mode,factor_dtype):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    model,path=seed(tmp_path,algorithm,decompose)
    fresh=bf16_owner(model,tmp_path/'new',path=path,algorithm=algorithm,decompose=decompose,factor_dtype=factor_dtype)
    assert fresh.weight_dtype==fresh.training_dtype==torch.bfloat16
    assert fresh.lora_dtype=={'fp32':torch.float32,'bf16':torch.bfloat16}[factor_dtype]
    assert not any(parameter.requires_grad for parameter in fresh.text_encoder.parameters())
    before=deepcopy(fresh.text_encoder.state_dict());body=deepcopy(fresh.transformer.state_dict())
    train(fresh,dataset(tmp_path),total_steps=2,text_encoding_mode=mode)
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
    assert any(not torch.equal(value,fresh.transformer.state_dict()[key]) for key,value in body.items())
    saved=next(fresh.output_dir.glob('*step_000002.safetensors'))
    values=load_file(str(saved))
    with safe_open(str(saved),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    validate(values,metadata)
    original=load_file(str(path))
    assert all(torch.equal(value,original[key].to(value)) for key,value in values.items() if key.startswith(PREFIX))
    parts=load_components(model,torch_dtype=torch.bfloat16)
    text_before=deepcopy(parts['text_encoder'].state_dict());dit_before=deepcopy(parts['transformer'].state_dict())
    session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for actual,expected in zip(predict(parts['transformer'],parts['text_encoder'],parts['tokenizer']),predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer)):
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    finally:session.release()
    assert all(torch.equal(value,parts['text_encoder'].state_dict()[key]) for key,value in text_before.items())
    assert all(torch.equal(value,parts['transformer'].state_dict()[key]) for key,value in dit_before.items())


@pytest.mark.parametrize('optimizer',['adamw','adafactor'])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,1),(2,3,6,2)])
@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
def test_bf16_frozen_resume_restores_factors_moments_ema_and_pending_gradients(tmp_path,optimizer,mnt,gas,total,step,factor_dtype):
    model,path=seed(tmp_path)
    config=dict(optimizer=optimizer,use_ema=True,ema_decay=.9,ema_update_every=1)
    baseline=bf16_owner(model,tmp_path/'baseline'/'run',path=path,options=config,factor_dtype=factor_dtype)
    frozen=deepcopy(baseline.text_encoder.state_dict());signature=baseline._text_conditioner_cache_signature
    data=dataset(tmp_path);options=dict(total_steps=total,save_every_n_steps=step,optimizer_type=optimizer,
        multi_noise_timesteps=mnt,gradient_accumulation_steps=gas)
    train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'run_step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    path.unlink()
    resumed=bf16_owner(model,destination,path=path,options=config,factor_dtype=factor_dtype)
    train(resumed,data,resume='latest',**options)
    assert resumed._text_conditioner_cache_signature==signature
    assert baseline._optimizer_update_step==resumed._optimizer_update_step
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=0,rtol=0)
    for key,value in frozen.items():assert torch.equal(value,resumed.text_encoder.state_dict()[key])
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys() and expected
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=0,rtol=0)
            else:assert value==actual[index][key]
    assert baseline.ema_shadow and baseline._ema_step_counter==resumed._ema_step_counter
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=0,rtol=0)


def test_frozen_resume_refuses_weight_precision_change_before_new_forwards(tmp_path,monkeypatch):
    model,path=seed(tmp_path);fresh=owner(model,tmp_path/'run',path=path,dtype='bf16')
    data=dataset(tmp_path);train(fresh,data,total_steps=1)
    with pytest.raises(ValueError):
        resumed=owner(model,fresh.output_dir,dtype='fp32')
        def forbidden(*args,**kwargs):raise AssertionError('changed precision must refuse before body forward')
        monkeypatch.setattr(resumed.transformer,'forward',forbidden)
        train(resumed,data,resume='latest',total_steps=2)


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
def test_packed_qwen_bf16_inheritance_generates_and_keeps_codes_frozen(tmp_path,algorithm,factor_dtype):
    from moss_image_decoder_rebind_test import source
    from moss_image_text_training_test import pack_text
    model,_=source(tmp_path);pack_text(tmp_path)
    old=owner(model,tmp_path/'old',text=True,algorithm=algorithm)
    train(old,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(old.output_dir.glob('*step_000001.safetensors'))
    fresh=bf16_owner(model,tmp_path/'new',path=path,algorithm=algorithm,factor_dtype=factor_dtype)
    before=deepcopy(fresh.text_encoder.state_dict())
    assert any(value.dtype==torch.int8 for value in before.values())
    train(fresh,dataset(tmp_path),total_steps=2)
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())
    saved=next(fresh.output_dir.glob('*step_000002.safetensors'))
    parts=load_components(model,torch_dtype=torch.bfloat16)
    state=deepcopy(parts['text_encoder'].state_dict());session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for actual,expected in zip(predict(parts['transformer'],parts['text_encoder'],parts['tokenizer']),predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer)):
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    finally:session.release()
    assert all(torch.equal(value,parts['text_encoder'].state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
def test_public_bf16_options_create_edit_yaml_enter_fixed_text_training(tmp_path,monkeypatch,factor_dtype):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    model,path=seed(tmp_path)
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path/'api',monkeypatch,'lora',
        model_path_override=str(model),return_config=True,extra_training_options=dict(
            moss_adapter_initialization_path=str(path),weight_dtype='bf16',training_dtype='bf16',
            lora_dtype=factor_dtype,lora_rank=2,lora_alpha=2,train_text_encoder=False,mixed_precision=False))
    assert process['dtype']['weight']==process['dtype']['training']=='bf16'
    assert process['network']['lora_dtype']==factor_dtype
    fresh=bf16_owner(model,tmp_path/'public',path=path,options=config,factor_dtype=process['network']['lora_dtype'])
    frozen=deepcopy(fresh.text_encoder.state_dict())
    train(fresh,dataset(tmp_path),total_steps=1)
    assert fresh._optimizer_update_step==1 and all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in frozen.items())


@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
def test_bf16_preview_and_cancel_preserve_encoder_modes_weights_and_rng(tmp_path,factor_dtype):
    model,path=seed(tmp_path);fresh=bf16_owner(model,tmp_path/'run',path=path,factor_dtype=factor_dtype)
    train(fresh,dataset(tmp_path),total_steps=1)
    before=deepcopy(fresh.text_encoder.state_dict())
    modes=[(module,module.training) for root in (fresh.transformer,fresh.text_encoder,fresh.vae) for module in root.modules()]
    rng=torch.get_rng_state().clone()
    options=dict(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=1,seed=17)
    # Step-zero and periodic previews share this architecture dispatch.
    image=fresh._dispatch_sample(**options)
    assert image.size==(32,32) and image.mode=='RGB'
    def cancel(*args):raise RuntimeError('cancel BF16 preview')
    with pytest.raises(RuntimeError,match='cancel BF16 preview'):
        fresh._dispatch_sample(**options,step_progress_callback=cancel)
    assert torch.equal(torch.get_rng_state(),rng)
    assert all(module.training==mode for module,mode in modes)
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[key]) for key,value in before.items())


def test_frozen_resume_refuses_factor_precision_change_before_new_forward(tmp_path,monkeypatch):
    model,path=seed(tmp_path);fresh=bf16_owner(model,tmp_path/'run',path=path,factor_dtype='bf16')
    data=dataset(tmp_path);train(fresh,data,total_steps=1)
    with pytest.raises(ValueError):
        resumed=bf16_owner(model,fresh.output_dir,factor_dtype='fp32')
        def forbidden(*args,**kwargs):raise AssertionError('changed factor precision must refuse before forward')
        monkeypatch.setattr(resumed.transformer,'forward',forbidden)
        train(resumed,data,resume='latest',total_steps=2)


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('factor_dtype',['fp32','bf16'])
@pytest.mark.parametrize('packed_text',[False,True])
def test_packed_dit_bf16_fixed_qwen_updates_only_factors_and_generates_identically(tmp_path,algorithm,factor_dtype,packed_text):
    from moss_image_decoder_rebind_test import source
    from moss_image_text_training_test import pack_text
    model,_=source(tmp_path,packed=True)
    if packed_text:pack_text(tmp_path)
    old=owner(model,tmp_path/'old',text=True,algorithm=algorithm)
    train(old,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    path=next(old.output_dir.glob('*step_000001.safetensors'))
    fresh=bf16_owner(model,tmp_path/'new',path=path,algorithm=algorithm,factor_dtype=factor_dtype)
    before=deepcopy(fresh.transformer.state_dict());text_before=deepcopy(fresh.text_encoder.state_dict())
    codes={name:value for name,value in before.items() if value.dtype==torch.int8}
    assert codes and any(value.dtype==torch.int8 for value in text_before.values())==packed_text
    train(fresh,dataset(tmp_path),total_steps=2)
    assert all(torch.equal(value,fresh.transformer.state_dict()[name]) for name,value in codes.items())
    assert all(torch.equal(value,fresh.text_encoder.state_dict()[name]) for name,value in text_before.items())
    changed=[name for name,value in before.items() if not torch.equal(value,fresh.transformer.state_dict()[name])]
    assert changed and all('lora_' in name or 'hada_' in name or 'lokr_' in name for name in changed)
    saved=next(fresh.output_dir.glob('*step_000002.safetensors'))
    parts=load_components(model,torch_dtype=torch.bfloat16)
    original=deepcopy(parts['transformer'].state_dict());original_text=deepcopy(parts['text_encoder'].state_dict())
    session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(saved),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for actual,expected in zip(predict(parts['transformer'],parts['text_encoder'],parts['tokenizer']),predict(fresh.transformer,fresh.text_encoder,fresh.tokenizer)):
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    finally:session.release()
    assert all(torch.equal(value,parts['transformer'].state_dict()[name]) for name,value in original.items())
    assert all(torch.equal(value,parts['text_encoder'].state_dict()[name]) for name,value in original_text.items())
