"""Frozen packed Full refiners retain storage and declared decoded math."""
from copy import deepcopy
import json,shutil,hashlib
import pytest
import torch
from core.models.common.convrot_int8_linear import ConvRotInt8Linear,materialize_convrot_linears
from moss_image_frozen_caption_relora_test import source
from moss_image_frozen_swap_integration_test import cpu_setup
from moss_image_control_training_test import train
from moss_image_unet_partition_test import data
from moss_image_native_io_training_test import compare_state


def owner(root,folder,*,algorithm='adamw',qwen=True,blocks=0,partitioned=False,resume=None,extra=None,model_path=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    config=dict(training_method='full_finetune',seed=431,gradient_checkpointing=True,optimizer=algorithm,
        block_swap_h2d_only=bool(blocks),block_swap_ring_size=1,gradient_accumulation_steps=3,use_ema=True,ema_decay=.7,ema_update_every=1,
        latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,
        full_finetune_dequantize_int8_base=qwen,train_text_encoder=qwen,text_encoding_mode='onthefly_gpu' if qwen else 'swap_onthefly',
        latent_encoding_mode='swap_onthefly',dit_partition_training_enabled=partitioned,dit_partition_mode='fixed',dit_partition_fixed_count=2)
    config.update(extra or {})
    return FullParameterTrainer(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=blocks,
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=qwen,
        train_config=config,resume_from_checkpoint=resume)


def packed(model):return {name:deepcopy(layer.state_dict()) for name,layer in model.named_modules() if isinstance(layer,ConvRotInt8Linear)}


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
@pytest.mark.parametrize('profile',['native','parent','hybrid_recompute'])
@pytest.mark.parametrize('qwen',[False,True])
@pytest.mark.parametrize('streamed',[False,True])
def test_packed_refiner_dense_oracle_storage_pending_resume_and_reload(tmp_path,monkeypatch,algorithm,profile,qwen,streamed):
    from core.models.moss_image.execution import configure_training,receipt
    from core.models.moss_image.local_refiner import prepare_training
    from core.models.moss_image.loader import load_components
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from safetensors import safe_open
    cpu_setup(monkeypatch);torch.manual_seed(577);source(tmp_path,profile,packed=True)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    partitioned=streamed;options=dict(algorithm=algorithm,qwen=qwen,partitioned=partitioned)
    dense=owner(tmp_path,tmp_path/'dense'/'run',**options)
    initial=deepcopy(dense.transformer.latent_detail_refiner.state_dict())
    assert packed(dense.transformer);assert materialize_convrot_linears(dense.transformer,torch.float32)>0
    configure_training(dense);prepare_training(dense.transformer)
    items=data(tmp_path);args=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[128 if profile=='parent' else 64],optimizer_type=algorithm,text_encoding_mode=dense.config['text_encoding_mode'])
    train(dense,items,**args)
    target=owner(tmp_path,tmp_path/'packed'/'run',blocks=3 if streamed else 0,**options)
    compare_state(initial,target.transformer.latent_detail_refiner.state_dict())
    frozen=deepcopy(target.transformer.state_dict());text=deepcopy(target.text_encoder.state_dict());packed_before=packed(target.transformer)
    assert packed_before and receipt(target.transformer)['policy']=='decoded_weight'
    conductor=getattr(target,'layer_offload_conductor',None)
    train(target,items,**args)
    compare_state(dense.transformer.latent_detail_refiner.state_dict(),target.transformer.latent_detail_refiner.state_dict())
    compare_state(dense.text_encoder.state_dict(),target.text_encoder.state_dict())
    compare_state(dense.optimizer.state_dict()['state'],target.optimizer.state_dict()['state'])
    compare_state(packed_before,packed(target.transformer))
    assert all(torch.equal(v,target.transformer.state_dict()[k]) for k,v in frozen.items() if not k.startswith('latent_detail_refiner.'))
    assert any(not torch.equal(v,target.text_encoder.state_dict()[k]) for k,v in text.items())==qwen
    payload=torch.load(target.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    assert payload[RUNTIME_KEY]['gradients']
    assert payload[RUNTIME_KEY]['recipe']['dit_execution']=={k:v for k,v in receipt(target.transformer).items() if k!='policy'}
    folder=tmp_path/'resume'/'run';folder.mkdir(parents=True)
    for file in target.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    restored=owner(tmp_path,folder,blocks=3 if streamed else 0,resume='latest',**options);restored_conductor=getattr(restored,'layer_offload_conductor',None)
    train(restored,items,'latest',**args)
    for key in ('transformer','text_encoder','vae'):compare_state(getattr(target,key).state_dict(),getattr(restored,key).state_dict())
    compare_state(target.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(target.ema_shadow,restored.ema_shadow);compare_state(target._local_refiner_parked,restored._local_refiner_parked)
    compare_state(target.lr_scheduler.state_dict(),restored.lr_scheduler.state_dict())
    checkpoint=target.output_dir/'run_step_000006.safetensors';loaded=load_components(checkpoint,torch_dtype=torch.float32)
    compare_state(target.transformer.state_dict(),loaded['transformer'].state_dict());assert receipt(loaded['transformer'])==receipt(target.transformer)
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:assert json.loads(handle.metadata()['moss_dit_execution'])['targets']
    assert digest==hashlib.sha256(path.read_bytes()).hexdigest()
    assert all(not c.engine.active for c in (conductor,restored_conductor) if c is not None) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('mutation',['mode','body','execution'])
def test_packed_runtime_cannot_own_base_or_change_decoded_policy(tmp_path,mutation):
    from core.models.moss_image.local_refiner import validate_execution
    source(tmp_path,'native',packed=True);target=owner(tmp_path,tmp_path/'run',qwen=False)
    if mutation=='mode':target.transformer.local_refiner_training_mode='joint'
    elif mutation=='body':next(p for name,p in target.transformer.named_parameters() if not name.startswith('latent_detail_refiner.')).requires_grad_(True)
    else:next(layer for layer in target.transformer.modules() if isinstance(layer,ConvRotInt8Linear))._force_dequant=False
    with pytest.raises(ValueError):validate_execution(target.transformer)


@pytest.mark.parametrize('qwen',[False,True])
def test_public_packed_refiner_create_edit_yaml(tmp_path,monkeypatch,qwen):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,'native',packed=True)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',model_path_override=str(root/'base'),
        extra_training_options=dict(latent_refiner='attach',latent_refiner_width=6,latent_refiner_training_mode='refiner_only',bundle_vae=True,
            train_text_encoder=qwen,full_finetune_dequantize_int8_base=qwen,blocks_to_swap=1,block_swap_h2d_only=True))


@pytest.mark.parametrize('precision',[torch.float32,torch.bfloat16])
def test_trained_packed_refiner_cold_prediction_matches_decoded_dense(tmp_path,precision):
    from types import SimpleNamespace
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.execution import configure_training,receipt
    source(tmp_path,'native',packed=True);target=owner(tmp_path,tmp_path/'run',qwen=False)
    train(target,data(tmp_path),total_steps=4,save_every_n_steps=4,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        base_resolutions=[64],optimizer_type='adamw',text_encoding_mode='swap_onthefly')
    assert target._optimizer_update_step>=1 and target.transformer.latent_detail_refiner.out.weight.count_nonzero()
    checkpoint=target.output_dir/'run_step_000004.safetensors';loaded=load_components(checkpoint,torch_dtype=precision)
    model=loaded['transformer'];assert packed(model) and receipt(model)['policy']=='decoded_weight'
    dense=deepcopy(model);assert materialize_convrot_linears(dense,precision)>0
    dense.requires_grad_(False).eval();configure_training(SimpleNamespace(transformer=dense))
    text,mask=encode_prompts(loaded['text_encoder'],loaded['tokenizer'],['a cat'],device='cpu',max_sequence_length=12)
    x=torch.linspace(-.3,.5,model.config.latent_channels*24,dtype=precision).reshape(1,model.config.latent_channels,4,6)
    with torch.no_grad():
        result=model(x,torch.tensor([400.]),text,mask).sample
        oracle=dense(x,torch.tensor([400.]),text,mask).sample
    torch.testing.assert_close(result,oracle,atol=1e-6,rtol=1e-6)
    assert torch.isfinite(result).all() and not torch.cuda.is_initialized()
