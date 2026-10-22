"""Full Qwen checkpoints retain decoded execution of their frozen packed DiT."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from moss_image_relora_materialization_test import source
from moss_image_full_text_test import owner,dataset,train
from core.models.moss_image.conditioning import encode_prompts


@pytest.mark.parametrize("checkpointing",[False,True])
def test_live_full_text_grad_and_no_grad_use_same_packed_backbone(tmp_path,checkpointing):
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run',checkpointing=checkpointing)
    text,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32,requires_grad=True)
    x=torch.ones(1,8,2,3);time=torch.tensor([400.])
    grad=trainer.transformer(x,time,text,mask).sample.detach()
    with torch.no_grad():plain=trainer.transformer(x,time,text,mask).sample
    torch.testing.assert_close(plain,grad,atol=1e-6,rtol=1e-6)

    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    dense=deepcopy(trainer.transformer)
    assert materialize_convrot_linears(dense,torch.float32)>0
    with torch.no_grad():oracle=dense(x,time,text,mask).sample
    torch.testing.assert_close(plain,oracle,atol=1e-6,rtol=1e-6)
    assert trainer.arch.training_runtime_recipe(trainer)['dit_execution']['targets']


@pytest.mark.parametrize('precision',['fp32','bf16'])
@pytest.mark.parametrize('ema',[False,True])
def test_live_and_ema_reload_keep_packed_execution(tmp_path,precision,ema):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.execution import KEY,receipt
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from safetensors import safe_open
    source(tmp_path,text_packed=False)
    trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        train_unet=False,train_text_encoder=True,text_encoder_lr=.0003,weight_dtype=precision,training_dtype=precision,
        output_dtype=precision,mixed_precision=False,vae_dtype='fp32',train_config=dict(seed=17,train_adapter=False,
            use_ema=ema,ema_decay=.7,ema_update_every=2))
    packed={name:deepcopy(layer.state_dict()) for name,layer in trainer.transformer.named_modules() if isinstance(layer,ConvRotInt8Linear)}
    train(trainer,dataset(tmp_path),total_steps=2)
    suffix='ema_step' if ema else 'step'
    path=next(trainer.output_dir.glob(f'run_{suffix}_000002.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:record=json.loads(handle.metadata()[KEY])
    assert set(record['targets'])==set(packed)
    shutil.rmtree(tmp_path/'shared'/'text_encoder')
    dtype=torch.float32 if precision=='fp32' else torch.bfloat16
    loaded=load_components(path,torch_dtype=dtype)
    assert receipt(loaded['transformer'])==receipt(trainer.transformer)
    for name,layer in loaded['transformer'].named_modules():
        if name in packed:
            assert isinstance(layer,ConvRotInt8Linear) and layer._force_dequant
            for key,value in packed[name].items():assert torch.equal(value,layer.state_dict()[key])
    if ema:
        reference=deepcopy(trainer.text_encoder)
        with torch.no_grad():
            for name,param in reference.named_parameters():
                key='text_encoder.'+name
                if key in trainer.ema_shadow:param.copy_(trainer.ema_shadow[key])
    else:reference=trainer.text_encoder
    with torch.no_grad():
        text,mask=encode_prompts(reference,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        actual,_=encode_prompts(loaded['text_encoder'],loaded['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        x=torch.ones(1,8,2,3,dtype=dtype);time=torch.tensor([400.],dtype=dtype)
        torch.testing.assert_close(actual,text,atol=0,rtol=0)
        torch.testing.assert_close(loaded['transformer'](x,time,actual,mask).sample,
            trainer.transformer(x,time,text,mask).sample,atol=0,rtol=0)


@pytest.mark.parametrize('bad',[None,{},dict(format='future',targets=['layer']),
    dict(format='convrot-decoded-weight-v1',targets=[]),
    dict(format='convrot-decoded-weight-v1',targets=[False]),
    dict(format='convrot-decoded-weight-v1',targets=['wrong']),
    dict(format='convrot-decoded-weight-v1',targets=['wrong','wrong'])])
def test_invalid_execution_declaration_is_atomic(tmp_path,bad):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.execution import KEY,restore
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    source(tmp_path,text_packed=False);model=load_components(tmp_path/'base',torch_dtype=torch.float32)['transformer']
    packed=[layer for layer in model.modules() if isinstance(layer,ConvRotInt8Linear)]
    assert packed and not any(getattr(layer,'_force_dequant',False) for layer in packed)
    with pytest.raises(ValueError,match='MOSS packed DiT execution'):restore(model,{KEY:json.dumps(bad)})
    assert not hasattr(model,'_moss_dit_execution') and not any(getattr(layer,'_force_dequant',False) for layer in packed)


def test_execution_metadata_rejects_drift_and_clears_after_materialization(tmp_path):
    from core.models.moss_image.execution import metadata_for,configure_training
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear,materialize_convrot_linears
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run')
    layer=next(layer for layer in trainer.transformer.modules() if isinstance(layer,ConvRotInt8Linear))
    layer._force_dequant=False
    with pytest.raises(ValueError,match='changed before export'):metadata_for(trainer.transformer)
    layer._force_dequant=True
    assert materialize_convrot_linears(trainer.transformer,torch.float32)
    configure_training(trainer)
    assert metadata_for(trainer.transformer)=={}


@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,4,2),(2,4,8,4)])
def test_packed_full_text_ema_exact_continuation(tmp_path,mnt,gas,total,step):
    source(tmp_path,text_packed=False)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',use_ema=True,ema_decay=.7,ema_update_every=2,checkpointing=True)
    data=dataset(tmp_path);options=dict(total_steps=total,multi_noise_timesteps=mnt,gradient_accumulation_steps=gas,save_every_n_steps=step)
    train(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'run_step_{step:06d}*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,resume='latest',use_ema=True,ema_decay=.7,ema_update_every=2,checkpointing=True)
    train(resumed,data,'latest',**options)
    for name in ('transformer','text_encoder'):
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6)
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_checkpoint_execution_survives_generation_operations(tmp_path,operation):
    from PIL import Image
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from api.param_defaults import IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run')
    path=trainer.adapter.write_checkpoint(0,0,trainer.output_dir/'packed.safetensors')
    loaded=load_components(path,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='packed-full',source_type='safetensors',source=str(path))
    request=params(steps=2,cfg_scale=1.,sampler='euler',schedule_type='uniform')
    image=Image.new('RGB',(32,32),'gray');mask=Image.new('L',(32,32),255)
    if operation=='txt2img':result=manager.generate_txt2img(request)
    elif operation=='img2img':
        request=params(IMG2IMG_DEFAULTS,denoising_strength=.8);result=manager.generate_img2img(request,image)
    elif operation=='inpaint':
        request=params(INPAINT_DEFAULTS,mask_blur=0);result=manager.generate_inpaint(request,image,mask)
    else:
        request=params(OUTPAINT_DEFAULTS,canvas_width=48,canvas_height=48,place_x=0,place_y=0,place_width=32,place_height=32,mask_blur=0)
        result=manager.generate_outpaint(request,image)
    assert result[0] and request['moss_image_actual']['checkpoint_execution']['policy']=='decoded_weight'
    assert loaded['transformer']._moss_dit_execution['targets']


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_convrot_dtype_moves_keep_original_scale_bits(dtype):
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    layer=ConvRotInt8Linear(256,256,True,torch.float32,convrot_groupsize=256,marker_numel=1)
    scale=torch.linspace(.000123,.123456,256);layer.weight_scale.copy_(scale)
    layer.to(dtype=dtype)
    assert layer.weight_scale.dtype==torch.float32 and torch.equal(layer.weight_scale,scale)
    assert layer.bias.dtype==dtype and layer.weight.dtype==torch.int8
    layer.float()
    assert torch.equal(layer.weight_scale,scale)


@pytest.mark.parametrize('sharded',[False,True])
def test_checkpoint_loader_validates_execution_record(tmp_path,monkeypatch,sharded):
    import core.models.common.quantized_export as export
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.execution import KEY
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run')
    if sharded:monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    path=trainer.adapter.write_checkpoint(0,0,trainer.output_dir/'snapshot.safetensors')
    restored=load_components(path,torch_dtype=torch.float32)
    assert restored['transformer']._moss_dit_execution==trainer.transformer._moss_dit_execution
    if sharded:
        data=json.loads(path.read_text(encoding='utf-8'));data['metadata'][KEY]='invalid'
        path.write_text(json.dumps(data),encoding='utf-8')
    else:
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        metadata[KEY]='invalid';save_file(load_file(str(path)),str(path),metadata=metadata)
    with pytest.raises(ValueError,match='execution JSON'):load_components(path,torch_dtype=torch.float32)


@pytest.mark.parametrize('method',['lora','relora','controlnet','full'])
def test_derivative_training_preserves_or_materializes_execution(tmp_path,method):
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    source(tmp_path,text_packed=False);initial=owner(tmp_path,tmp_path/'initial'/'run')
    path=initial.adapter.write_checkpoint(0,0,initial.output_dir/'snapshot.safetensors')
    shutil.rmtree(tmp_path/'shared'/'text_encoder')
    common=dict(model_path=str(path),output_dir=str(tmp_path/method/'run'),device='cpu',train_text_encoder=False,
        train_unet=True,weight_dtype='fp32',training_dtype='fp32',output_dtype='fp32',vae_dtype='fp32',
        mixed_precision=False,train_config=dict(seed=17,train_adapter=True,bucket_strategy='resize',full_finetune_dequantize_int8_base=method in ('full','relora')))
    if method=='lora':trainer=LoRATrainer(**common,lora_rank=2,lora_alpha=3,lora_dtype='fp32')
    elif method=='relora':trainer=ReLoRATrainer(**common,lora_rank=2,lora_alpha=3,lora_dtype='fp32',relora_merge_every=2,restart_warmup_steps=1)
    elif method=='full':trainer=FullParameterTrainer(**common)
    else:
        common.pop('train_unet');common['train_config'].update(train_adapter=False)
        trainer=ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    packed=[layer for layer in trainer.transformer.modules() if isinstance(layer,ConvRotInt8Linear)]
    assert all(layer._force_dequant for layer in packed)
    assert bool(packed)==(method in ('lora','controlnet'))
    recipe=trainer.arch.training_runtime_recipe(trainer)
    if method=='full':assert not hasattr(trainer.transformer,'_moss_dit_execution')
    else:assert recipe['dit_execution']==initial.transformer._moss_dit_execution
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode='pre_encoded_cache')


def test_source_without_marker_keeps_native_execution(tmp_path):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.execution import receipt,metadata_for
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    source(tmp_path,text_packed=False);model=load_components(tmp_path/'base',torch_dtype=torch.float32)['transformer']
    assert metadata_for(model)=={} and receipt(model)==dict(policy='native',targets=[])
    assert not any(layer._force_dequant for layer in model.modules() if isinstance(layer,ConvRotInt8Linear))


def test_packed_full_text_preview_preserves_live_state(tmp_path,monkeypatch):
    import moss_image_full_text_ema_test as acceptance
    monkeypatch.setattr(acceptance,'saved_components',lambda root:source(root,text_packed=False))
    acceptance.test_live_preview_does_not_apply_or_change_ema(tmp_path,False)


def test_exact_resume_rejects_missing_execution_recipe(tmp_path):
    from core.training.checkpoint_runtime import RUNTIME_KEY,queue_runtime
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=1)
    payload=torch.load(next(trainer.output_dir.glob('*optimizer.pt')),map_location='cpu',weights_only=False)
    assert payload[RUNTIME_KEY]['recipe'].pop('dit_execution')
    with pytest.raises(ValueError,match='runtime recipe differs'):queue_runtime(trainer,payload)
