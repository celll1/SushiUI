"""Native visual ReLoRA merges, cumulative inference and exact CPU continuation."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
import moss_image_reference_training_test as live


def owner(root,folder,*,body=False,language=False,packed=False,resume=None,**changes):
    from core.training.relora_trainer import ReLoRATrainer
    config=dict(seed=17,train_adapter=False,use_reference_images=True,train_image_encoder=True,image_encoder_lr=.0007,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',moss_image_max_sequence_length=128,
        gradient_checkpointing=True,cfg_uncond_drop_rate=0.,cfg_uncond_drop_per_mnt=True,
        full_finetune_dequantize_int8_base=packed and (body or language))
    config.update(changes)
    return ReLoRATrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',train_unet=body,
        train_text_encoder=language,train_image_encoder=True,image_encoder_lr=.0007,
        weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        lora_rank=2,lora_alpha=2,relora_merge_every=2,restart_warmup_steps=0,
        resume_from_checkpoint=resume,train_config=config)


def source(root,packed):
    live.equipped(root)
    if packed:
        from moss_image_text_training_test import pack_text
        from moss_image_vision_training_test import pack_dit
        pack_text(root);pack_dit(root)


def run(trainer,data,resume=None,total_steps=4,**changes):
    live.train(trainer,data,resume,total_steps=total_steps,save_every_n_steps=1,text_encoding_mode='onthefly_gpu',
        use_reference_images=True,**changes)


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('body,language',[(False,False),(True,False),(False,True),(True,True)])
def test_visual_merge_cumulative_generation_and_exact_resume(tmp_path,packed,body,language,profile=None):
    source(tmp_path,packed);data=live.dataset(tmp_path)
    structural={}
    if profile is not None:
        from core.models.moss_image.model import MOSSImageTransformer
        from moss_image_local_refiner_grid_test import topology
        from safetensors.torch import save_file
        folder=tmp_path/'base'/'transformer';config=json.loads((folder/'config.json').read_text())
        config={key:value for key,value in config.items() if not key.startswith('_')};config['num_layers']=4
        model=MOSSImageTransformer(**config)
        (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
        save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
        structural=dict(dit_rewiring_mode='configure',dit_rewiring_spec=topology(model,profile))
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',body=body,language=language,packed=packed,**structural)
    vision_before={name:deepcopy(layer.original_module.state_dict()) for name,layer in baseline.lora_layers.items() if 'text_encoder__visual__' in name}
    frozen_before={}
    if not body:frozen_before['transformer']=deepcopy(baseline.transformer.state_dict())
    if not language:frozen_before['language']=deepcopy(baseline.text_encoder.language_model.state_dict())
    assert vision_before
    run(baseline,data)
    assert baseline.merge_count==len(baseline._moss_relora_history)==2
    assert any(not torch.equal(value,baseline.lora_layers[name].original_module.state_dict()[key])
        for name,state in vision_before.items() for key,value in state.items())
    for target,state in frozen_before.items():
        module=baseline.transformer if target=='transformer' else baseline.text_encoder.language_model
        assert all(torch.equal(value,module.state_dict()[key]) for key,value in state.items())
        if packed:assert any(value.dtype==torch.int8 for value in state.values())
    assert all(any('text_encoder__visual__' in key for key in cycle) for cycle in baseline._moss_relora_history)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000003*'):shutil.copy2(path,destination/path.name)
    resumed=owner(tmp_path,destination,body=body,language=language,packed=packed,resume='latest',**structural)
    run(resumed,data,'latest')
    assert resumed.merge_count==baseline.merge_count
    for target in ('transformer','text_encoder'):
        expected=getattr(baseline,target).state_dict();actual=getattr(resumed,target).state_dict()
        assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],atol=2e-6,rtol=2e-6,msg=key)
    artifact=next(baseline.output_dir.glob('*step_000004.safetensors'))
    from core.models.moss_image.reference_training import encode_item,load_images
    baseline.text_encoder.eval()
    expected,mask=encode_item(baseline,data.items[0],data.unique_id,'a cat',requires_grad=False)
    from core.models.moss_image.loader import load_components
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    states={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    from core.models.moss_image.vision_adapters import targets
    from core.models.moss_image.lora import flatten_to_key
    from safetensors.torch import load_file
    tensors=load_file(str(artifact))
    for path,_,_,base in targets(parts['text_encoder']):
        name=flatten_to_key(path);layer=baseline.lora_layers[name]
        cumulative=base.weight+tensors[name+'.lora_up.weight']@tensors[name+'.lora_down.weight']
        live_weight=layer.original_module.weight+layer.lora_up.weight@layer.lora_down.weight*layer.scale
        torch.testing.assert_close(cumulative,live_weight,atol=3e-6,rtol=3e-6)
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.reference_processor import load
    processor,_=load(parts);images,_=load_images(data.items[0]['reference_images'])
    session=make_session(lambda path:path,lambda *args:None)
    try:
        load_session(session,[dict(path=str(artifact))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        session.set_step(0,2)
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=128,
            reference_images=[images],processor=processor)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
        assert torch.equal(actual_mask[0],mask)
        image=torch.linspace(-1,1,32).reshape(1,8,2,2);time=torch.tensor([400.])
        torch.testing.assert_close(parts['transformer'](image,time,actual,actual_mask).sample,
            baseline.transformer(image,time,expected,mask.unsqueeze(0)).sample,atol=1e-5,rtol=1e-5)
    finally:session.release()
    for name,state in states.items():assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    values=params(width=32,height=32,cfg_scale=1.,ref_images=images,loras=[dict(path=str(artifact))],
        moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]))
    assert manager_for(parts,tmp_path).generate_txt2img(values)[0]
    assert values['moss_image_actual']['visual_adapters']
    for name,state in states.items():assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('language',[False,True])
def test_visual_relora_pending_mnt_gas_ema_continuation(tmp_path,packed,language):
    source(tmp_path,packed);data=live.dataset(tmp_path)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    config=dict(gradient_accumulation_steps=3,use_ema=True,cfg_uncond_drop_rate=.4)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',language=language,packed=packed,**config)
    run(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000004*'):shutil.copy2(path,destination/path.name)
    resumed=owner(tmp_path,destination,language=language,packed=packed,resume='latest',**config)
    run(resumed,data,'latest',**options)
    assert baseline.merge_count==resumed.merge_count==2
    for target in ('transformer','text_encoder'):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,target).state_dict()[key],atol=1e-6,rtol=1e-6,msg=key)
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('method',['lora','relora','full_finetune'])
def test_visual_only_public_http_yaml(tmp_path,monkeypatch,method):
    source(tmp_path,False)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    _,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,return_config=True,
        extra_training_options=dict(train_unet=False,train_adapter=False,train_image_encoder=True,image_encoder_lr=.0007,
            use_reference_images=True,text_encoding_mode='onthefly_gpu',weight_dtype='fp32',training_dtype='fp32',
            mixed_precision=False,**({} if method=='full_finetune' else dict(lora_dtype='fp32'))))
    assert config['train_image_encoder'] and config['image_encoder_lr']==.0007


@pytest.mark.parametrize('profile',['residual','hybrid'])
def test_visual_only_relora_keeps_unet_structure_and_continues(tmp_path,profile):
    test_visual_merge_cumulative_generation_and_exact_resume(tmp_path,False,False,False,profile=profile)


@pytest.mark.parametrize('damage',['missing','keys','nan','visual_recipe'])
def test_visual_companion_failure_does_not_mutate_live_weights(tmp_path,damage):
    from safetensors.torch import load_file,save_file
    from core.models.moss_image.relora import resume_path
    source(tmp_path,False);trainer=owner(tmp_path,tmp_path/'run')
    run(trainer,live.dataset(tmp_path));artifact=next(trainer.output_dir.glob('*step_000003.safetensors'))
    companion=resume_path(artifact)
    with safe_open(str(companion),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(companion));key=next(key for key in values if 'text_encoder__visual__' in key and key.endswith('.base'))
    if damage=='missing':companion.unlink()
    else:
        if damage=='keys':values.pop(key)
        elif damage=='nan':values[key].fill_(float('nan'))
        else:
            recipe=json.loads(metadata['recipe']);recipe.pop('visual');metadata['recipe']=json.dumps(recipe,sort_keys=True)
        save_file(values,str(companion),metadata=metadata)
    before={target:deepcopy(getattr(trainer,target).state_dict()) for target in ('transformer','text_encoder')}
    with pytest.raises(ValueError,match='companion|recipe|identity|tensor'):trainer.load_checkpoint(str(artifact))
    for target,state in before.items():assert all(torch.equal(value,getattr(trainer,target).state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('setting',[dict(cfg_uncond_drop_rate=1.),dict(image_encoder_lr=0.)])
def test_visual_relora_null_or_zero_lr_preserves_base(tmp_path,setting):
    source(tmp_path,False);trainer=owner(tmp_path,tmp_path/'run',**setting)
    before={name:deepcopy(layer.original_module.state_dict()) for name,layer in trainer.lora_layers.items() if 'text_encoder__visual__' in name}
    run(trainer,live.dataset(tmp_path))
    for name,state in before.items():assert all(torch.equal(value,trainer.lora_layers[name].original_module.state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('architecture,image',[('moss_image',False),('anima',True)])
def test_visual_api_scope_does_not_enable_empty_or_foreign_ownership(tmp_path,monkeypatch,architecture,image):
    from types import SimpleNamespace
    from fastapi import HTTPException
    from api.routes import _check_adapter_params
    import core.training.training_config as configs
    monkeypatch.setattr(configs,'_detect_arch',lambda path:architecture)
    request=SimpleNamespace(base_model_path='unused',training_method='lora',train_adapter=False,adapter_lr=None,
        train_unet=False,train_text_encoder=False,train_image_encoder=image)
    with pytest.raises(HTTPException,match='adapter-only'):_check_adapter_params(request)


@pytest.mark.parametrize('change',[dict(weight_dtype='bf16'),dict(training_dtype='bf16'),dict(lora_dtype='bf16'),dict(mixed_precision=True)])
def test_visual_relora_rejects_non_fp32_contract(change):
    from core.models.moss_image.training_options import preflight_training
    config=dict(train_image_encoder=True,use_reference_images=True,text_encoding_mode='onthefly_gpu',
        train_unet=False,train_adapter=False,train_text_encoder=False,weight_dtype='fp32',training_dtype='fp32',
        lora_dtype='fp32',mixed_precision=False)
    config.update(change)
    with pytest.raises(ValueError,match='FP32|fp32'):preflight_training(config,method='relora')
