"""Full native Qwen vision ownership, artifacts, null labels and continuation."""
from copy import deepcopy
import json
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import moss_image_reference_training_test as live
from core.models.moss_image import full_text,reference_training as refs


def owner(root,folder,*,joint=False,language=False,resume=None,model_path=None,checkpointing=True,rate=.0007,dtype='fp32',mixed=False,**options):
    from core.training.full_parameter_trainer import FullParameterTrainer
    config=dict(seed=17,train_image_encoder=True,train_adapter=joint,use_reference_images=True,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',moss_image_max_sequence_length=128,
        gradient_checkpointing=checkpointing,cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=True)
    config.update(options)
    return FullParameterTrainer(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',
        train_unet=joint,train_text_encoder=language,train_image_encoder=True,image_encoder_lr=rate,text_encoder_lr=.0003,
        weight_dtype=dtype,training_dtype=dtype,output_dtype=dtype,vae_dtype='fp32',mixed_precision=mixed,
        resume_from_checkpoint=resume,train_config=config)


def run(trainer,data,resume=None,**options):
    live.train(trainer,data,resume,text_encoding_mode='onthefly_gpu',use_reference_images=True,**options)


@pytest.mark.parametrize('joint,language',[(False,False),(True,False),(False,True),(True,True)])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_full_visual_updates_only_owned_scopes_and_embeds_qwen(tmp_path,joint,language,checkpointing):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',joint=joint,language=language,checkpointing=checkpointing)
    initial=deepcopy(trainer.text_encoder.state_dict());body=deepcopy(trainer.transformer.state_dict())
    groups=trainer.adapter.arch_param_groups();vision=next(group for group in groups if group['component']=='vision_encoder')
    assert vision['lr']==.0007 and set(map(id,vision['params']))=={id(p) for p in trainer.text_encoder.visual.parameters()}
    ids=[id(p) for group in groups for p in group['params']];assert len(ids)==len(set(ids))
    components=trainer.adapter.grad_norm_components()
    assert all(components[id(p)]=='vision_encoder' for p in vision['params'])
    run(trainer,data,total_steps=2)
    changed=[name for name,value in trainer.text_encoder.state_dict().items() if not torch.equal(value,initial[name])]
    assert any(name.startswith('visual.') for name in changed)
    assert any(name.startswith('language_model.') for name in changed)==language
    assert any(not torch.equal(value,trainer.transformer.state_dict()[name]) for name,value in body.items())==joint
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));record=full_text.read_record(path)
    assert record['format']==full_text.VISION_FORMAT and record['scope']['train_image_encoder']
    for file in (tmp_path/'shared'/'text_encoder').glob('*.safetensors'):file.unlink()
    from core.models.moss_image.loader import load_components
    loaded=load_components(path,torch_dtype=torch.float32)
    for name,value in trainer.text_encoder.state_dict().items():assert torch.equal(value,loaded['text_encoder'].state_dict()[name])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('language',[False,True])
def test_visual_pending_mnt_gas_ema_continuation(tmp_path,language,packed):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    if packed:
        from moss_image_text_training_test import pack_text
        pack_text(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',language=language,use_ema=True,full_finetune_dequantize_int8_base=language and packed)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=1)
    run(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,destination/path.name)
    checkpoint=next(path for path in destination.glob('*step_000002.safetensors') if '_ema_' not in path.name)
    resumed=owner(tmp_path,destination,language=language,resume='latest',model_path=checkpoint,use_ema=True,full_finetune_dequantize_int8_base=language and packed)
    run(resumed,data,'latest',**options)
    assert baseline._optimizer_update_step==resumed._optimizer_update_step==2
    for target in ('transformer','text_encoder'):
        for name,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,target).state_dict()[name],atol=2e-6,rtol=2e-6,msg=name)
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys() and any('visual.' in key for key in baseline.ema_shadow)
    for name,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[name],atol=2e-6,rtol=2e-6)
    expected=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state'];assert expected.keys()==actual.keys()
    for index,state in expected.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[index][key],atol=2e-6,rtol=2e-6)
            else:assert value==actual[index][key]


def test_null_only_exposures_have_no_visual_gradient_or_update(tmp_path):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',cfg_uncond_drop_rate=1.,optimizer_weight_decay=.1)
    before=deepcopy(trainer.text_encoder.state_dict());calls=[]
    for parameter in trainer.text_encoder.visual.parameters():parameter.register_hook(lambda grad:calls.append(grad))
    run(trainer,data,total_steps=2)
    assert not calls and all(torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items())


def test_no_explicit_paired_reference_refuses(tmp_path):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    for item in data.items:item['reference_images']=[]
    trainer=owner(tmp_path,tmp_path/'run')
    with pytest.raises(ValueError,match='at least one explicitly paired'):run(trainer,data,total_steps=1)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_visual_adapters_refuse_before_load(method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='require Full'):
        preflight_training(dict(train_image_encoder=True,use_reference_images=True,text_encoding_mode='onthefly_gpu'),method=method)


@pytest.mark.parametrize('change',[dict(use_reference_images=False),dict(text_encoding_mode='pre_encoded_cache'),
    dict(text_encoding_mode='swap_onthefly'),dict(text_encoding_mode='cpu_prefetch'),dict(gradient_routing_ve=True),dict(image_encoder_lr=-1)])
def test_invalid_visual_contract_refuses(change):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(dict(train_image_encoder=True,use_reference_images=True,text_encoding_mode='onthefly_gpu'),**change),method='full_finetune')


def test_public_visual_create_edit_yaml(tmp_path,monkeypatch):
    live.equipped(tmp_path)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    _,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',
        extra_training_options=dict(use_reference_images=True,train_image_encoder=True,image_encoder_lr=.0007,text_encoding_mode='onthefly_gpu'),return_config=True)
    assert config['train_image_encoder'] and config['image_encoder_lr']==.0007


@pytest.mark.parametrize('packed',[False,True])
def test_visual_generation_roundtrip_and_packed_language_integrity(tmp_path,packed):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    if packed:
        from moss_image_text_training_test import pack_text
        pack_text(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',cfg_uncond_drop_rate=0.)
    initial=deepcopy(trainer.text_encoder.language_model.state_dict())
    run(trainer,data,total_steps=2)
    for key,value in initial.items():assert torch.equal(value,trainer.text_encoder.language_model.state_dict()[key])
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        if packed:
            assert full_text.EXECUTION in handle.metadata()
            assert all(handle.get_tensor(key).dtype==torch.float32 for key in handle.keys() if key.startswith('text_encoder.') and key.endswith('.weight_scale'))
    expected=trainer.generate_sample(prompt='a cat',negative_prompt='',width=32,height=32,num_inference_steps=2,
        guidance_scale=1.,seed=17,reference_image_path=data.items[0]['reference_images'][0])
    from core.models.moss_image.loader import load_components
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    loaded=load_components(path,torch_dtype=torch.float32)
    from PIL import Image
    with Image.open(data.items[0]['reference_images'][0]) as image:reference=image.convert('RGB')
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.reference_processor import load
    processor,_=load(loaded)
    actual,mask=encode_prompts(loaded['text_encoder'],loaded['tokenizer'],['a cat'],device='cpu',max_sequence_length=128,
        reference_images=[[reference]],processor=processor)
    truth,truth_mask=refs.encode_item(trainer,data.items[0],data.unique_id,'a cat',requires_grad=False)
    torch.testing.assert_close(actual,truth,atol=1e-6,rtol=1e-6);assert torch.equal(mask[0],truth_mask)
    assert expected.size==(32,32)
    manager=manager_for(loaded,tmp_path)
    values=params(width=32,height=32,cfg_scale=1.,seed=17,ref_images=[reference],
        moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]))
    generated,_,_=manager.generate_txt2img(values)
    repeated,_,_=manager.generate_txt2img(values)
    import numpy as np
    assert generated[0].size==(32,32) and np.array_equal(np.asarray(generated[0]),np.asarray(repeated[0]))


@pytest.mark.parametrize('damage',['scope','marker','execution','scale'])
def test_v2_packed_qwen_corruption_refuses(tmp_path,damage):
    live.equipped(tmp_path)
    from moss_image_text_training_test import pack_text
    pack_text(tmp_path);trainer=owner(tmp_path,tmp_path/'run',cfg_uncond_drop_rate=0.)
    run(trainer,live.dataset(tmp_path),total_steps=1)
    source=next(trainer.output_dir.glob('*step_000001.safetensors'))
    with safe_open(str(source),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(source))
    if damage=='scope':metadata['moss_full_text_scope']=json.dumps(dict(json.loads(metadata['moss_full_text_scope']),train_text_encoder=True))
    elif damage=='marker':metadata['moss_full_text']=full_text.FORMAT
    elif damage=='execution':metadata.pop(full_text.EXECUTION)
    else:values[next(key for key in values if key.startswith('text_encoder.') and key.endswith('.weight_scale'))].zero_()
    target=tmp_path/'bad.safetensors';save_file(values,str(target),metadata=metadata)
    with pytest.raises(ValueError):
        record=full_text.read_record(target)
        full_text.load_encoder(record,torch.float32)


def test_packed_joint_qwen_updates_require_materialization(tmp_path):
    live.equipped(tmp_path)
    from moss_image_text_training_test import pack_text
    pack_text(tmp_path)
    with pytest.raises(ValueError,match='floating text|materialization'):owner(tmp_path,tmp_path/'refused',language=True)
    trainer=owner(tmp_path,tmp_path/'allowed',language=True,full_finetune_dequantize_int8_base=True)
    run(trainer,live.dataset(tmp_path),total_steps=2)
    assert not full_text.packed_language(trainer.text_encoder)


def test_visual_zero_learning_rate_holds_owned_weights(tmp_path):
    live.equipped(tmp_path);trainer=owner(tmp_path,tmp_path/'run',rate=0.,cfg_uncond_drop_rate=0.)
    before=deepcopy(trainer.text_encoder.visual.state_dict())
    run(trainer,live.dataset(tmp_path),total_steps=2)
    assert all(torch.equal(value,trainer.text_encoder.visual.state_dict()[key]) for key,value in before.items())


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('language',[False,True])
def test_bf16_autocast_visual_gradients_and_generation(tmp_path,language,packed):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    if packed:
        from moss_image_text_training_test import pack_text
        pack_text(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',language=language,dtype='bf16',mixed=True,cfg_uncond_drop_rate=0.,
        full_finetune_dequantize_int8_base=language and packed)
    gradients=[];contexts=[]
    for parameter in trainer.text_encoder.visual.parameters():parameter.register_hook(lambda value:gradients.append(value.detach().clone()))
    trainer.text_encoder.visual.register_forward_hook(lambda module,args,output:contexts.append(torch.is_autocast_enabled('cpu')))
    run(trainer,data,total_steps=2)
    assert contexts and all(contexts) and gradients and all(torch.isfinite(value).all() for value in gradients)
    image=trainer.generate_sample(prompt='a cat',width=32,height=32,num_inference_steps=1,guidance_scale=1.,seed=17,
        reference_image_path=data.items[0]['reference_images'][0])
    assert image.size==(32,32)


def test_mixed_unpaired_references_and_guidance_loss(tmp_path):
    live.equipped(tmp_path);data=live.dataset(tmp_path);data.items[1]['reference_images']=[]
    trainer=owner(tmp_path,tmp_path/'run',guidance_loss_weight=.5,guidance_loss_mix_mode='blend')
    before=deepcopy(trainer.text_encoder.visual.state_dict())
    run(trainer,data,total_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=2)
    assert any(not torch.equal(value,trainer.text_encoder.visual.state_dict()[key]) for key,value in before.items())


def pack_dit(root,packed=True):
    from core.models.moss_image.model import MOSSImageTransformer,CONFIG_FIELDS
    from core.models.moss_image.conversion import convert_shard
    folder=root/'base'/'transformer';config=json.loads((folder/'config.json').read_text())
    config.update(dim=256,ffn_dim=256,num_heads=4,num_layers=4)
    model=MOSSImageTransformer(**{key:config[key] for key in CONFIG_FIELDS})
    source=folder/'diffusion_pytorch_model.safetensors';save_file(model.state_dict(),str(source))
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
    if not packed:return
    target=folder/'packed.safetensors'
    assert convert_shard(source,target,config,expected_keys=load_file(str(source)),provenance={'test':True})['layers']
    target.replace(source)


@pytest.mark.parametrize('packed_dit',[False,True])
@pytest.mark.parametrize('sharded',[False,True])
def test_visual_full_export_preserves_packed_qwen_and_visual_bytes(tmp_path,monkeypatch,packed_dit,sharded):
    live.equipped(tmp_path)
    from moss_image_text_training_test import pack_text
    pack_text(tmp_path)
    pack_dit(tmp_path,packed=packed_dit)
    trainer=owner(tmp_path,tmp_path/'run',cfg_uncond_drop_rate=0.)
    run(trainer,live.dataset(tmp_path),total_steps=1)
    if sharded:
        import core.models.common.quantized_export as writer
        monkeypatch.setattr(writer,'DEFAULT_EXPORT_SHARD_BYTES',350000)
        source=trainer.adapter.write_checkpoint(1,0,trainer.output_dir/'split')
    else:source=next(trainer.output_dir.glob('*step_000001.safetensors'))
    from core.training.moss_full_export import export_moss_full_checkpoint
    target=export_moss_full_checkpoint(source,trainer.output_dir)
    from core.models.moss_image.loader import load_components
    loaded=load_components(target,torch_dtype=torch.float32)
    for name,value in trainer.text_encoder.state_dict().items():assert torch.equal(value,loaded['text_encoder'].state_dict()[name])
    assert full_text.read_record(target)['execution'] is not None
    assert all(module._force_dequant for module in full_text.packed_language(loaded['text_encoder']).values())
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    from PIL import Image
    with Image.open(live.dataset(tmp_path).items[0]['reference_images'][0]) as image:reference=image.convert('RGB')
    assert manager_for(loaded,tmp_path).generate_txt2img(params(width=32,height=32,cfg_scale=1.,ref_images=[reference],
        moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1])))[0]


@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_visual_only_backpropagates_through_packed_dit_and_qwen(tmp_path,dtype):
    live.equipped(tmp_path);pack_dit(tmp_path)
    from moss_image_text_training_test import pack_text
    pack_text(tmp_path);trainer=owner(tmp_path,tmp_path/'run',dtype=dtype,mixed=dtype=='bf16',cfg_uncond_drop_rate=0.)
    before=deepcopy(trainer.transformer.state_dict());vision=deepcopy(trainer.text_encoder.visual.state_dict())
    assert any(value.dtype==torch.int8 for value in before.values())
    run(trainer,live.dataset(tmp_path),total_steps=2)
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in before.items())
    assert any(not torch.equal(value,trainer.text_encoder.visual.state_dict()[key]) for key,value in vision.items())
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    from core.models.moss_image.loader import load_components
    loaded=load_components(path,torch_dtype=torch.float32 if dtype=='fp32' else torch.bfloat16)
    assert full_text.read_record(path)['scope']['train_image_encoder']
    assert loaded['transformer']._moss_dit_execution


def test_frozen_language_checkpointing_is_executed(tmp_path,monkeypatch):
    live.equipped(tmp_path);trainer=owner(tmp_path,tmp_path/'run',checkpointing=True,cfg_uncond_drop_rate=0.)
    calls=[]
    assert not any(p.requires_grad for p in trainer.text_encoder.language_model.parameters())
    for layer in trainer.text_encoder.language_model.layers:
        original=layer._gradient_checkpointing_func
        def record(*args,_original=original,**kwargs):calls.append(1);return _original(*args,**kwargs)
        monkeypatch.setattr(layer,'_gradient_checkpointing_func',record)
    run(trainer,live.dataset(tmp_path),total_steps=1)
    assert calls


@pytest.mark.parametrize('method',['lora','full_finetune','controlnet'])
def test_frozen_v2_conditioner_trains_derivatives_with_reference_cache(tmp_path,method):
    live.equipped(tmp_path);data=live.dataset(tmp_path);first=owner(tmp_path,tmp_path/'first',cfg_uncond_drop_rate=0.)
    run(first,data,total_steps=1);path=next(first.output_dir.glob('*step_000001.safetensors'))
    derived=live.owner(tmp_path,tmp_path/'derived',method,model_path=path,text_encoding_mode='pre_encoded_cache')
    before=deepcopy(derived.text_encoder.state_dict())
    live.train(derived,data,total_steps=1,text_encoding_mode='pre_encoded_cache',use_reference_images=True)
    assert all(torch.equal(value,derived.text_encoder.state_dict()[key]) for key,value in before.items())
    if method=='full_finetune':
        artifact=next(derived.output_dir.glob('*step_000001.safetensors'))
        assert full_text.read_record(artifact)['scope']['train_image_encoder'] is False


def test_qwen_packed_layers_do_not_count_as_dit_export_candidates(tmp_path):
    live.equipped(tmp_path)
    from moss_image_text_training_test import pack_text
    pack_text(tmp_path);trainer=owner(tmp_path,tmp_path/'run',cfg_uncond_drop_rate=0.)
    run(trainer,live.dataset(tmp_path),total_steps=1)
    from core.training.moss_full_export import export_moss_full_checkpoint
    path=next(trainer.output_dir.glob('*step_000001.safetensors'))
    with pytest.raises(ValueError,match='no eligible ConvRot'):export_moss_full_checkpoint(path,trainer.output_dir)
