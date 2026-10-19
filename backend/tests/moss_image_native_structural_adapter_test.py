"""Native MOSS sources accept saved structural adapters without equipped weights."""
from copy import deepcopy
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import shutil
import moss_image_frozen_text_execution_test as shared
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import restore_topology
from core.rewiring.spec import checkpoint_metadata

CASES=[('gated','cpu',False),('hybrid','partition_swap',False),
    ('hybrid','partition_aot',False),('gated','partition_swap',True),
    ('hybrid','partition_swap',True),('hybrid','partition_swap_aot',True)]


def native_source(root,profile,packed=False):
    shared.source(root,profile,packed=packed)
    model=load_transformer(root/'base',dtype=torch.float32)
    spec=deepcopy(model._residual_unet_spec)
    file=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(file),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    restore_topology(model,None)
    for key in checkpoint_metadata(spec):metadata.pop(key)
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(file),metadata=metadata)
    loaded=load_transformer(root/'base',dtype=torch.float32)
    assert getattr(loaded,'_residual_unet_spec',None) is None
    assert not any(name.startswith(('rewiring_preservation.','rewiring_modules.')) for name in loaded.state_dict())
    return spec


@pytest.mark.parametrize('profile,kind,packed',CASES)
def test_native_source_structural_learning_resume_and_generation(tmp_path,monkeypatch,profile,kind,packed):
    original_source=shared.source;original_owner=shared.owner;specs={}
    def native(root,profile,packed=False):
        with monkeypatch.context() as context:
            context.setattr(shared,'source',original_source)
            specs[root]=native_source(root,profile,packed)
    def owner(root,*args,override=None,**kwargs):
        config=dict(dit_rewiring_mode='configure',dit_rewiring_spec=specs[root])
        config.update(override or {})
        return original_owner(root,*args,override=config,**kwargs)
    monkeypatch.setattr(shared,'source',native)
    monkeypatch.setattr(shared,'owner',owner)
    shared.test_fixed_qwen_structural_updates_match_resident_and_resume_without_seed(tmp_path,monkeypatch,profile,'lora',kind,packed)


ALGEBRAS=[('lora',False),('loha',False),('lokr',False),('lora',True)]
PRECISION_CASES=[(profile,packed,algorithm,decompose,dtype,'fp32')
    for profile in ('gated','hybrid') for packed in (False,True)
    for algorithm,decompose in ALGEBRAS if not (packed and decompose)
    for dtype in ('fp32','bf16')]
PRECISION_CASES += [('hybrid',packed,algorithm,decompose,'bf16','bf16')
    for packed in (False,True) for algorithm,decompose in ALGEBRAS if not (packed and decompose)]


def owner(root,folder,spec,*,path=None,text=False,algorithm='lora',decompose=False,dtype='fp32',factor_dtype='fp32',options=None):
    from core.training.lora_trainer import LoRATrainer
    config=dict(seed=99,gradient_checkpointing=True,moss_image_max_sequence_length=12,
        dit_rewiring_mode='configure',dit_rewiring_spec=spec,train_adapter=True,
        latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu' if text else 'pre_encoded_cache')
    config.update(options or {})
    if path is not None:config['moss_adapter_initialization_path']=str(path)
    return LoRATrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',
        lora_rank=2,lora_alpha=2,lora_dtype=factor_dtype,weight_dtype=dtype,training_dtype=dtype,vae_dtype='fp32',
        mixed_precision=False,adapter_algorithm=algorithm,weight_decompose=decompose,
        train_unet=True,train_text_encoder=text,resume_from_checkpoint='latest',train_config=config)


def predict(parts):
    from core.models.moss_image.conditioning import encode_prompts
    with torch.no_grad():
        text,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=12)
        image=torch.linspace(-1,1,128,dtype=parts['transformer'].dtype).reshape(1,8,4,4)
        return text,parts['transformer'](image,torch.tensor([400.]),text,mask).sample


def assert_generation(root,trainer,path):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    parts=load_components(root/'base',torch_dtype=trainer.weight_dtype)
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    pointers={name:{key:value.data_ptr() for key,value in parts[name].state_dict().items()} for name in before}
    bare=predict(parts)
    expected=predict(dict(transformer=trainer.transformer,text_encoder=trainer.text_encoder,tokenizer=trainer.tokenizer))
    session=make_session(lambda value:value,lambda *args:None)
    try:
        load_session(session,[dict(path=str(path),strength=1.)],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for actual,wanted in zip(predict(parts),expected):
            tolerance=0 if trainer.weight_dtype==torch.bfloat16 else 2e-5
            torch.testing.assert_close(actual,wanted,atol=tolerance,rtol=tolerance)
    finally:session.release()
    assert getattr(parts['transformer'],'_residual_unet_spec',None) is None
    assert not hasattr(parts['transformer'],'rewiring_modules') and not hasattr(parts['transformer'],'rewiring_preservation')
    for name,values in before.items():
        assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in values.items())
        assert all(parts[name].state_dict()[key].data_ptr()==value for key,value in pointers[name].items())
    for actual,wanted in zip(predict(parts),bare):torch.testing.assert_close(actual,wanted,atol=0,rtol=0)


@pytest.mark.parametrize('profile,packed,algorithm,decompose,dtype,factor_dtype',PRECISION_CASES)
def test_native_structural_algebras_precision_and_pending_continuation(tmp_path,profile,packed,algorithm,decompose,dtype,factor_dtype):
    spec=native_source(tmp_path,profile,packed)
    old=owner(tmp_path,tmp_path/'old',spec,text=True,algorithm=algorithm,decompose=decompose)
    items=shared.data(tmp_path)
    shared.train(old,items,total_steps=1,base_resolutions=[64],text_encoding_mode='onthefly_gpu')
    path=old.output_dir/'old_step_000001.safetensors'
    kwargs=dict(path=path,algorithm=algorithm,decompose=decompose,dtype=dtype,factor_dtype=factor_dtype,
        options=dict(optimizer='adamw',use_ema=True,ema_decay=.9,ema_update_every=1))
    actual=owner(tmp_path,tmp_path/'actual'/'run',spec,**kwargs)
    frozen=deepcopy(actual.text_encoder.state_dict());body=deepcopy(actual.transformer.state_dict())
    recipe=dict(total_steps=4,num_epochs=4,save_every_n_steps=2,multi_noise_timesteps=2,
        gradient_accumulation_steps=3,base_resolutions=[64],text_encoding_mode='pre_encoded_cache')
    shared.train(actual,items,**recipe)
    assert actual._optimizer_update_step==1
    assert any(not torch.equal(value,actual.transformer.state_dict()[key]) for key,value in body.items()
        if key.startswith(('rewiring_modules.','rewiring_preservation.')))
    assert all(torch.equal(value,actual.transformer.state_dict()[key]) for key,value in body.items() if value.dtype==torch.int8)
    assert any(not torch.equal(value,actual.transformer.state_dict()[key]) for key,value in body.items())
    assert all(torch.equal(value,actual.text_encoder.state_dict()[key]) for key,value in frozen.items())
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in actual.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    path.unlink()
    resumed=owner(tmp_path,folder,spec,**kwargs)
    shared.train(resumed,items,resume='latest',**recipe)
    tolerance=0 if dtype=='bf16' else 2e-6
    for name in ('transformer','text_encoder'):
        for key,value in getattr(actual,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=tolerance,rtol=tolerance)
    assert actual._text_conditioner_cache_signature==resumed._text_conditioner_cache_signature
    assert all(torch.equal(value,resumed.text_encoder.state_dict()[key]) for key,value in frozen.items())
    assert actual._ema_step_counter==resumed._ema_step_counter and actual.ema_shadow
    for key,value in actual.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=tolerance,rtol=tolerance)
    expected=actual.optimizer.state_dict()['state'];restored=resumed.optimizer.state_dict()['state']
    assert expected and expected.keys()==restored.keys()
    for key,values in expected.items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,restored[key][name],atol=tolerance,rtol=tolerance)
            else:assert value==restored[key][name]
    assert_generation(tmp_path,actual,actual.output_dir/'run_step_000004.safetensors')
    assert not torch.cuda.is_initialized()
