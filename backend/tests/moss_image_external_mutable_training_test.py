"""External VE leaves participate in real losses and primary continuation."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from core.models.moss_image.external_artifact import current
from core.models.moss_image.external_vision import KEY
from core.models.moss_image.reference_contract import MUTABLE_FORMAT
from core.models.moss_image import reference_training as refs
from moss_image_external_asset_test import owned_base,strip_base,reference_params
from moss_image_reference_training_test import owner
from moss_image_control_training_test import dataset,train
from moss_image_reference_generation_test import manager_for
from core.models.moss_image.loader import load_components


def fit(trainer,data,resume=None,**changes):
    values=dict(total_steps=4,use_reference_images=True,text_encoding_mode='onthefly_gpu',
        train_vision_encoder=True,vision_encoder_lr=.002,gradient_routing_ve=trainer.config.get('gradient_routing_ve',False))
    values.update(changes)
    return train(trainer,data,resume,**values)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
@pytest.mark.parametrize('text,routing',[(False,False),(True,False),(True,True)])
def test_external_vision_updates_backbone_header_and_primary(method,text,routing,tmp_path,monkeypatch):
    _,source,file=owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',method,text=text,use_reference_images=True,
        train_vision_encoder=True,gradient_routing_ve=routing,cfg_uncond_drop_rate=0.)
    before=deepcopy(current(trainer).state_dict_for_save())
    language=deepcopy(trainer.text_encoder.state_dict())
    from core.models.moss_image.conditioning import encode_prompts
    original_features=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=128)[0].detach()
    fit(trainer,data)
    after=current(trainer).state_dict_for_save()
    assert any(not torch.equal(value,after[key]) for key,value in before.items() if key!='header_token')
    assert not torch.equal(before['header_token'],after['header_token'])
    if text and not routing:assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in language.items())
    if routing:
        actual_features=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=128)[0].detach()
        torch.testing.assert_close(original_features,actual_features,atol=1e-6,rtol=1e-6)
    groups=[group for group in trainer.optimizer.param_groups if group.get('name')=='vision_encoder']
    assert len(groups)==1 and groups[0]['initial_lr']==.002
    names=trainer._build_ema_param_name_map()
    assert all(names[id(parameter)].startswith('moss_external_parameters.') for parameter in current(trainer).parameters())
    checkpoint=next(path for path in trainer.output_dir.glob('*step_000004.safetensors') if '_ema_' not in path.name)
    with safe_open(str(checkpoint),framework='pt') as handle:
        record=json.loads(handle.metadata()[KEY]);assert refs.read(handle.metadata())['format']==MUTABLE_FORMAT
    assert record['state_sha256']!=source._moss_external_record['state_sha256']
    assert not list(trainer.output_dir.glob('*vision_encoder_step*'))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_external_vision_pending_ema_continuation(method,tmp_path,monkeypatch):
    _,_,file=owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    config=dict(use_reference_images=True,train_vision_encoder=True,use_ema=True,ema_decay=.8,
        multi_noise_timesteps=2,gradient_accumulation_steps=3)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,**config)
    fit(baseline,data,**options)
    source=next(path for path in baseline.output_dir.glob('*step_000004.safetensors') if '_ema_' not in path.name)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in baseline.output_dir.glob('*step_000004*'):shutil.copy2(item,destination/item.name)
    checkpoint=destination/source.name;strip_base(file)
    resumed=owner(tmp_path,destination,method,resume='latest',model_path=checkpoint if method=='full_finetune' else None,**config)
    fit(resumed,data,'latest',**options)
    for name in ('transformer','text_encoder','moss_external_parameters')+(('controlnet',) if method=='controlnet' else ()):
        expected=getattr(baseline,name).state_dict();actual=getattr(resumed,name).state_dict()
        assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6,msg=f'{name}.{key}')
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[index][key]
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    assert any(name.startswith('moss_external_parameters.') for name in baseline.ema_shadow)
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    final=next(path for path in resumed.output_dir.glob('*step_000006.safetensors') if '_ema_' not in path.name)
    parts=load_components(final if method=='full_finetune' else tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path);extra={}
    if method=='controlnet':
        from PIL import Image
        config=dict(model_path=str(final),strength=1.,start_step=0,end_step=1000,is_lllite=True)
        extra=dict(controlnets=[config],controlnet_images=[dict(config,image=Image.new('RGB',(48,32),'gray'))])
    elif method!='full_finetune':extra=dict(loras=[dict(path=str(final))])
    values=reference_params(**extra);assert manager.generate_txt2img(values)[0]
    with safe_open(str(final),framework='pt') as handle:record=json.loads(handle.metadata()[KEY])
    assert values['moss_image_actual']['external_references']['processor']['state_sha256']==record['state_sha256']



def test_siglip_key_bias_is_an_objective_null_direction(tmp_path,monkeypatch):
    _,vision,_=owned_base(tmp_path,monkeypatch)
    from PIL import Image
    pixels=vision.processor(images=[Image.new('RGB',(8,8),'red')],return_tensors='pt')
    model=vision.model;model.eval()
    with torch.no_grad():
        expected=model(**pixels).last_hidden_state.clone()
        for layer in model.encoder.layers:
            layer.self_attn.k_proj.bias.add_(torch.linspace(-.5,.5,32))
        actual=model(**pixels).last_hidden_state
    torch.testing.assert_close(expected,actual,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_raw_portable_ve_seed_is_not_needed_for_pending_resume(tmp_path,monkeypatch,method):
    from moss_image_loader_test import saved_components
    from vision_encoder_portable_processor_test import fixture
    saved_components(tmp_path);seed,_=fixture(tmp_path,monkeypatch);data=dataset(tmp_path)
    config=dict(use_reference_images=True,train_vision_encoder=True,vision_encoder_path=str(seed),
        multi_noise_timesteps=2,gradient_accumulation_steps=3)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,**config)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,vision_encoder_path=str(seed))
    fit(baseline,data,**options)
    checkpoint=next(path for path in baseline.output_dir.glob('*step_000004.safetensors') if '_ema_' not in path.name)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for item in baseline.output_dir.glob('*step_000004*'):shutil.copy2(item,destination/item.name)
    seed.unlink();checkpoint=destination/checkpoint.name
    resumed=owner(tmp_path,destination,method,resume='latest',model_path=checkpoint if method=='full_finetune' else None,**dict(config,vision_encoder_path=None))
    fit(resumed,data,'latest',**dict(options,vision_encoder_path=None))
    for name in ('transformer','moss_external_parameters'):
        for key,value in getattr(baseline,name).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('mode',['onthefly_gpu','pre_encoded_cache','swap_onthefly','cpu_prefetch'])
def test_raw_frozen_ve_path_uses_existing_reference_modes(tmp_path,monkeypatch,mode):
    from moss_image_loader_test import saved_components
    from vision_encoder_portable_processor_test import fixture
    saved_components(tmp_path);seed,_=fixture(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True,vision_encoder_path=str(seed),text_encoding_mode=mode)
    before=deepcopy(current(trainer).state_dict_for_save())
    train(trainer,data,total_steps=2,use_reference_images=True,vision_encoder_path=str(seed),text_encoding_mode=mode)
    for key,value in before.items():torch.testing.assert_close(value,current(trainer).state_dict_for_save()[key],atol=0,rtol=0)


def test_ve_lr_zero_preserves_backbone_and_header(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True,train_vision_encoder=True,cfg_uncond_drop_rate=0.)
    before=deepcopy(current(trainer).state_dict_for_save())
    fit(trainer,data,total_steps=2,vision_encoder_lr=0.)
    for key,value in before.items():torch.testing.assert_close(value,current(trainer).state_dict_for_save()[key],atol=0,rtol=0)


@pytest.mark.parametrize('raw',[False,True])
@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_external_vision_create_edit_yaml(tmp_path,monkeypatch,method,raw):
    extra={}
    if raw:
        from moss_image_loader_test import saved_components
        from vision_encoder_portable_processor_test import fixture
        saved_components(tmp_path);path,_=fixture(tmp_path,monkeypatch);extra['vision_encoder_path']=str(path)
    else:owned_base(tmp_path,monkeypatch)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    _,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(train_vision_encoder=True,vision_encoder_lr=.0007,
            gradient_routing_ve=True,use_reference_images=True,text_encoding_mode='onthefly_gpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,**extra),return_config=True)
    assert config['train_vision_encoder'] and config['vision_encoder_lr']==.0007 and config['gradient_routing_ve']


@pytest.mark.parametrize('method',['lora','full_finetune','relora'])
def test_external_vision_only_scope_updates_and_handles_null(tmp_path,monkeypatch,method):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    cls={'lora':LoRATrainer,'relora':ReLoRATrainer,'full_finetune':FullParameterTrainer}[method]
    options={} if method=='full_finetune' else dict(lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    if method=='relora':options.update(relora_merge_every=2,restart_warmup_steps=0)
    trainer=cls(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_unet=False,train_text_encoder=False,resume_from_checkpoint=None,
        train_config=dict(seed=17,optimizer='adamw',train_unet=False,train_adapter=False,
            train_text_encoder=False,train_vision_encoder=True,use_reference_images=True,
            text_encoding_mode='onthefly_gpu',moss_image_max_sequence_length=128,cfg_uncond_drop_rate=.4),**options)
    before=deepcopy(trainer.transformer.state_dict());vision=deepcopy(current(trainer).state_dict_for_save())
    fit(trainer,data,total_steps=6)
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
    assert any(not torch.equal(value,current(trainer).state_dict_for_save()[key]) for key,value in vision.items())
    assert [group['name'] for group in trainer.optimizer.param_groups]==['vision_encoder']
    file=next(path for path in trainer.output_dir.glob('*step_000006.safetensors') if '_ema_' not in path.name)
    parts=load_components(file if method=='full_finetune' else tmp_path/'base',torch_dtype=torch.float32)
    manager=manager_for(parts,tmp_path)
    values=reference_params(**({} if method=='full_finetune' else dict(loras=[dict(path=str(file))])))
    assert manager.generate_txt2img(values)[0]
    with safe_open(str(file),framework='pt') as handle:record=json.loads(handle.metadata()[KEY])
    assert values['moss_image_actual']['external_references']['processor']['state_sha256']==record['state_sha256']



@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_frozen_ve_language_routing_is_per_reference_item(tmp_path,monkeypatch,method):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',method,text=True,use_reference_images=True,gradient_routing_ve=True,cfg_uncond_drop_rate=0.)
    from core.models.moss_image.conditioning import encode_prompts
    expected=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=128)[0].detach()
    before=deepcopy(current(trainer).state_dict_for_save())
    train(trainer,data,total_steps=2,use_reference_images=True,gradient_routing_ve=True,text_encoding_mode='onthefly_gpu')
    actual=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=128)[0].detach()
    torch.testing.assert_close(expected,actual,atol=1e-6,rtol=1e-6)
    for key,value in before.items():torch.testing.assert_close(value,current(trainer).state_dict_for_save()[key],atol=0,rtol=0)
    refs.configure(trainer,[data],True)
    trainer.optimizer.zero_grad(set_to_none=True)
    null,_=refs.encode_item(trainer,data.items[0],data.unique_id,'a cat',requires_grad=True,cfg_null=True)
    null.square().mean().backward()
    assert any(parameter.grad is not None for parameter in trainer.text_encoder.parameters() if parameter.requires_grad)


def test_mutable_preview_reports_live_ve_state(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True,train_vision_encoder=True,cfg_uncond_drop_rate=0.)
    fit(trainer,data,total_steps=2)
    from core.models.moss_image.external_training import live_receipt
    record=live_receipt(trainer);rng=torch.get_rng_state().clone()
    image=trainer.generate_sample(prompt='a cat',width=32,height=32,num_inference_steps=2,guidance_scale=3.,seed=17,
        reference_image_path=data.items[0]['reference_images'][0])
    assert image._moss_sampling_actual['external_references']['processor']['state_sha256']==record['state_sha256']
    assert torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('dtype',['fp32','bf16'])
@pytest.mark.parametrize('packed',[False,True])
def test_mutable_ve_reaches_floating_or_convrot_dit(tmp_path,monkeypatch,dtype,packed):
    from moss_image_decoder_rebind_test import source
    from vision_encoder_portable_processor_test import fixture
    model,_=source(tmp_path,packed=packed);seed,_=fixture(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'run',model_path=model,dtype=dtype,use_reference_images=True,
        vision_encoder_path=str(seed),train_vision_encoder=True,cfg_uncond_drop_rate=0.)
    data=dataset(tmp_path);before=deepcopy(current(trainer).state_dict_for_save())
    fit(trainer,data,total_steps=2,vision_encoder_path=str(seed))
    assert all(parameter.dtype==torch.float32 for parameter in current(trainer).parameters())
    assert any(not torch.equal(value,current(trainer).state_dict_for_save()[key]) for key,value in before.items())
    if packed:
        from core.models.common.convrot_int8_linear import ConvRotInt8Linear
        assert any(isinstance(module,ConvRotInt8Linear) for module in trainer.transformer.modules())


@pytest.mark.parametrize('damage',[dict(text_encoding_mode='pre_encoded_cache'),dict(text_encoding_mode='swap_onthefly'),
    dict(text_encoding_mode='cpu_prefetch'),dict(vision_encoder_lr=-1),dict(vision_encoder_lr=float('nan')),
    dict(vision_encoder_lr=True),dict(train_image_encoder=True),dict(use_reference_images=False)])
def test_invalid_mutable_ve_options_refuse_before_load(tmp_path,monkeypatch,damage):
    owned_base(tmp_path,monkeypatch)
    from core.models.moss_image.training_options import preflight_training
    config=dict(base_model_path=str(tmp_path/'base'),train_unet=True,train_vision_encoder=True,
        use_reference_images=True,text_encoding_mode='onthefly_gpu')
    config.update(damage)
    with pytest.raises(ValueError):preflight_training(config,method='lora')


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_resume_edit_and_worker_preflight_without_raw_seed(tmp_path,monkeypatch,method):
    from moss_image_loader_test import saved_components
    from vision_encoder_portable_processor_test import fixture
    saved_components(tmp_path);seed,_=fixture(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'seed'/'run',method,use_reference_images=True,train_vision_encoder=True,
        vision_encoder_path=str(seed),gradient_routing_ve=True,cfg_uncond_drop_rate=0.)
    fit(trainer,dataset(tmp_path),total_steps=2,vision_encoder_path=str(seed))
    checkpoint=next(path for path in trainer.output_dir.glob('*step_000002.safetensors') if '_ema_' not in path.name)
    import moss_image_training_public_test as public
    import httpx
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    original=httpx.AsyncClient.request;seen=[]
    async def request(client,verb,path,**kwargs):
        if verb.upper()=='PUT' and not seen:
            folder=tmp_path/'runs'/'moss-http'
            assert folder.is_dir()
            prefix='moss-http_lllite' if method=='controlnet' else 'moss-http'
            shutil.copy2(checkpoint,folder/(prefix+'_step_000002.safetensors'))
            seed.unlink();kwargs['json']['resume_from_checkpoint']='latest';seen.append(True)
        response=await original(client,verb,path,**kwargs)
        if verb.upper()=='PUT' and response.status_code==200:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import Session
            from database.models import TrainingRun
            engine=create_engine('sqlite:///'+str(tmp_path/'test.db'))
            with Session(engine) as db:before=db.query(TrainingRun).one().config_yaml
            denied=await original(client,verb,path,json={**kwargs['json'],'resume_from_checkpoint':'missing.safetensors'})
            assert denied.status_code==422,denied.text
            with Session(engine) as db:assert db.query(TrainingRun).one().config_yaml==before
            engine.dispose()
        return response
    monkeypatch.setattr(httpx.AsyncClient,'request',request)
    public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(vision_encoder_path=str(seed),train_vision_encoder=True,vision_encoder_lr=.002,
            gradient_routing_ve=True,use_reference_images=True,text_encoding_mode='onthefly_gpu',
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False))
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from database.models import TrainingRun
    import yaml
    engine=create_engine('sqlite:///'+str(tmp_path/'test.db'))
    with Session(engine) as db:
        run=db.query(TrainingRun).one();stored=run.config_yaml
    engine.dispose()
    from core.training.train_runner import _prepare_training_process_config
    process,config,_,network=_prepare_training_process_config(yaml.safe_load(stored),str(tmp_path/'base'))
    assert network==method and config['resume_from_checkpoint']=='latest' and config['train_vision_encoder']
    assert '_moss_reference_resume_pending' not in stored and '_moss_external_reference_source' not in stored


@pytest.mark.parametrize('damage',['requires_grad','dtype','owner'])
def test_mutable_ve_owner_drift_refuses(tmp_path,monkeypatch,damage):
    owned_base(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'run',use_reference_images=True,train_vision_encoder=True,cfg_uncond_drop_rate=0.)
    fit(trainer,dataset(tmp_path),total_steps=1)
    if damage=='owner':trainer.moss_external_parameters=torch.nn.Module()
    elif damage=='dtype':current(trainer).header_token.data=current(trainer).header_token.data.half()
    else:current(trainer).header_token.requires_grad_(False)
    with pytest.raises(ValueError,match='ownership changed'):refs.stable_recipe(trainer)


@pytest.mark.parametrize('rate',[True,float('inf'),float('nan')])
def test_public_ve_lr_rejects_boolean_and_nonfinite(tmp_path,monkeypatch,rate):
    owned_base(tmp_path,monkeypatch)
    from api.routes import TrainingRunCreateRequest
    with pytest.raises(ValueError,match='vision_encoder_lr'):
        TrainingRunCreateRequest(base_model_path=str(tmp_path/'base'),training_method='lora',
            use_reference_images=True,train_vision_encoder=True,text_encoding_mode='onthefly_gpu',vision_encoder_lr=rate)


def test_full_new_run_does_not_treat_base_file_as_resume(tmp_path,monkeypatch):
    _,_,file=owned_base(tmp_path,monkeypatch)
    from core.models.moss_image.external_training import request_source
    folder=tmp_path/'fresh';folder.mkdir()
    assert request_source(model_path=str(file),method='full_finetune',requested='latest',output_dir=folder,run_name='fresh') is None


def test_trained_ve_frozen_derivative_pending_resume_without_initializer(tmp_path,monkeypatch):
    owned_base(tmp_path,monkeypatch);data=dataset(tmp_path)
    seed=owner(tmp_path,tmp_path/'seed'/'run',use_reference_images=True,train_vision_encoder=True,cfg_uncond_drop_rate=0.)
    fit(seed,data,total_steps=2)
    initializer=next(seed.output_dir.glob('*step_000002.safetensors'))
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,use_reference_images=True,text_encoding_mode='onthefly_gpu')
    config=dict(use_reference_images=True,moss_adapter_initialization_path=str(initializer),multi_noise_timesteps=2,gradient_accumulation_steps=3)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',**config)
    train(baseline,data,**options)
    checkpoint=next(baseline.output_dir.glob('*step_000004.safetensors'))
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for item in baseline.output_dir.glob('*step_000004*'):shutil.copy2(item,folder/item.name)
    initializer.unlink()
    resumed=owner(tmp_path,folder,resume='latest',**config)
    train(resumed,data,'latest',**options)
    for key,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=1e-6,rtol=1e-6)
    for key,value in current(baseline).state_dict_for_save().items():torch.testing.assert_close(value,current(resumed).state_dict_for_save()[key],atol=0,rtol=0)
    assert not any(parameter.requires_grad for parameter in current(resumed).parameters())
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_disabled_artifact_reference_recipe_does_not_constrain_provider(tmp_path,monkeypatch,method):
    owned_base(tmp_path,monkeypatch)
    trainer=owner(tmp_path,tmp_path/'run',method,use_reference_images=True,train_vision_encoder=True,cfg_uncond_drop_rate=0.)
    fit(trainer,dataset(tmp_path),total_steps=2)
    file=next(trainer.output_dir.glob('*step_000002.safetensors'))
    from safetensors.torch import load_file,save_file
    from core.models.moss_image.reference_contract import lineage_effective,KEY as REFERENCE_KEY
    with safe_open(str(file),framework='pt') as handle:metadata=handle.metadata()
    record=json.loads(metadata[KEY]);record['source_sha256']='0'*64;metadata[KEY]=json.dumps(record)
    recipe=json.loads(metadata[REFERENCE_KEY]);recipe['effective_sha256']=lineage_effective(record);metadata[REFERENCE_KEY]=json.dumps(recipe)
    alternate=tmp_path/'alternate.safetensors';save_file(load_file(str(file)),str(alternate),metadata=metadata)
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32);manager=manager_for(parts,tmp_path)
    baseline=manager.generate_txt2img(reference_params())[0][0].tobytes()
    if method=='lora':extra=dict(loras=[dict(path=str(alternate),strength=0.)])
    else:
        from PIL import Image
        config=dict(model_path=str(alternate),strength=0.,start_step=0,end_step=1000,is_lllite=True)
        extra=dict(controlnets=[config],controlnet_images=[dict(config,image=Image.new('RGB',(48,32),'gray'))])
    assert manager.generate_txt2img(reference_params(**extra))[0][0].tobytes()==baseline


def test_mutable_recipe_with_native_provider_refuses_cleanly():
    from core.models.moss_image.reference_contract import MUTABLE_FORMAT
    with pytest.raises(ValueError,match='external VE provider'):
        refs.validate_generation([dict(format=MUTABLE_FORMAT)],dict(processor_sha256='0'*64,effective_sha256='0'*64))
