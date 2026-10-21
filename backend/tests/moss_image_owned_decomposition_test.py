"""Decomposed MOSS adapters own floating targets inside mixed ConvRot artifacts."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from core.models.moss_image.owned_weights import artifact_owned_packed
from core.models.moss_image import lora
from core.adapters.layers import DoRALinearLayer
import moss_image_reference_training_test as live


def selection(scope):
    return dict(train_unet=scope=='span',train_adapter=scope=='caption',
        **(dict(blockskip_enable=True,blockskip_front=1,blockskip_back=1) if scope=='span' else {}))


def mixed_source(root,profile,scope):
    from moss_image_control_partial_visual_test import source
    from core.models.moss_image.model import load_transformer
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    from core.models.moss_image.residual_unet import native_config,model_topology_metadata
    source(root,profile,True)
    model=load_transformer(root/'base',dtype=torch.float32)
    modules=[model.text_embedder] if scope=='caption' else list(model.layers[1:3])
    assert sum(materialize_convrot_linears(module,torch.float32) for module in modules)>0
    path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    metadata.update(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model))
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(path),metadata=metadata)
    assert not artifact_owned_packed(root/'base',selection(scope),adapter=True)
    assert artifact_owned_packed(root/'base',dict(train_unet=True,train_adapter=True),adapter=True)
    return model


def owner(root,folder,scope,algorithm,precision,resume=None):
    from core.training.lora_trainer import LoRATrainer
    config=dict(seed=17,adapter_lr=.003,**selection(scope),gradient_checkpointing=True,text_encoding_mode='swap_onthefly',
        latent_encoding_mode='swap_onthefly',cfg_uncond_drop_rate=0.,use_ema=True,ema_decay=.9,ema_update_every=1)
    return LoRATrainer(model_path=str(root/'base'),output_dir=str(folder),device='cpu',
        train_unet=config['train_unet'],train_text_encoder=False,unet_lr=.003,lora_rank=2,lora_alpha=2,
        adapter_algorithm=algorithm,weight_decompose=True,lora_dtype='fp32',weight_dtype=precision,
        training_dtype=precision,vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config)


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('scope',['caption','span'])
@pytest.mark.parametrize('precision',['fp32','bf16'])
def test_mixed_owned_update_pending_resume_and_cold_generation(tmp_path,algorithm,profile,scope,precision):
    from moss_image_schedule_free_test import same
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.text_adapters import component as text_component
    mixed_source(tmp_path,profile,scope);data=live.dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',scope,algorithm,precision)
    trainable={name for name,p in baseline.transformer.named_parameters() if p.requires_grad}
    before={key:value.clone() for key,value in baseline.transformer.state_dict().items() if key not in trainable}
    branches={name:layer for name,layer in baseline.lora_layers.items() if isinstance(layer,DoRALinearLayer)}
    assert branches
    for name,layer in branches.items():
        prefixes=(lora.flatten_to_key('text_embedder'),) if scope=='caption' else tuple(lora.flatten_to_key('layers.'+str(i))+'_' for i in (1,2))
        assert name.startswith(prefixes),name
        assert isinstance(layer.original_module,torch.nn.Linear)
    factors={name:deepcopy(layer.branch_tensors()) for name,layer in branches.items()}
    frozen_text=deepcopy(baseline.text_encoder.state_dict())
    options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    live.train(baseline,data,**options)
    assert any(not torch.equal(value,branches[name].branch_tensors()[key]) for name,state in factors.items()
        for key,value in state.items() if key not in ('dora_scale','alpha'))
    assert any(not torch.equal(state['dora_scale'],branches[name].branch_tensors()['dora_scale']) for name,state in factors.items())
    current=baseline.transformer.state_dict()
    for key,value in before.items():assert torch.equal(value,current[key]),key
    for key,value in frozen_text.items():assert torch.equal(value,baseline.text_encoder.state_dict()[key]),key
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    resumed=owner(tmp_path,folder,scope,algorithm,precision,'latest');live.train(resumed,data,'latest',**options)
    for key,value in baseline.transformer.state_dict().items():torch.testing.assert_close(value,resumed.transformer.state_dict()[key],atol=0,rtol=0,msg=key)
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():assert torch.equal(value,resumed.ema_shadow[key]),key
    checkpoint=next(path for path in baseline.output_dir.glob('*step_000006.safetensors') if '_ema_' not in path.name)
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16 if precision=='bf16' else torch.float32)
    model=parts['transformer'];frozen=deepcopy(model.state_dict())
    dtype=torch.bfloat16 if precision=='bf16' else torch.float32
    generator=torch.Generator().manual_seed(91)
    x=torch.randn(1,model.config.latent_channels,4,4,generator=generator,dtype=dtype)
    t=torch.tensor([400.]);text=torch.randn(1,5,model.config.text_dim,generator=generator,dtype=dtype)
    baseline.transformer.eval();model.eval()
    with torch.no_grad():initial=model(x,t,text).sample.clone();expected=baseline.transformer(x,t,text).sample.clone()
    session=lora.make_session(lambda value:value,lambda *a:None)
    try:
        load_session(session,[dict(path=str(checkpoint))],model,lora.component(model),[text_component(parts['text_encoder'])])
        with torch.no_grad():actual=model(x,t,text).sample
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
        assert not torch.equal(actual,initial)
    finally:session.release()
    for key,value in frozen.items():assert torch.equal(value,model.state_dict()[key]),key
    with torch.no_grad():torch.testing.assert_close(model(x,t,text).sample,initial,atol=0,rtol=0)


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('scope',['caption','span'])
def test_mixed_public_create_edit_yaml_and_owned_refusal(tmp_path,monkeypatch,algorithm,scope):
    import moss_image_training_public_test as public
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    from core.models.moss_image import loader
    mixed_source(tmp_path,'native',scope)
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',algorithm=algorithm,
        decompose=True,extra_training_options=selection(scope))
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:pytest.fail('loaded before owned packed refusal'))
    with pytest.raises(ValidationError,match='requires a floating base'):
        TrainingRunCreateRequest(base_model_path=str(tmp_path/'base'),training_method='lora',adapter_algorithm=algorithm,
            weight_decompose=True,train_unet=True,train_adapter=True)

    from core.training.lora_trainer import LoRATrainer
    with pytest.raises(ValueError,match='requires a floating base'):
        LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'refused'),device='cpu',
            train_unet=True,adapter_algorithm=algorithm,weight_decompose=True,
            weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,train_config=dict(train_adapter=True))


@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('scope',['caption','span'])
def test_sharded_mixed_preflight_follows_owned_headers(tmp_path,algorithm,scope):
    from core.models.moss_image.training_options import preflight_training
    mixed_source(tmp_path,'native',scope)
    path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:keys=list(handle.keys())
    shard=path.with_name('part-0.safetensors');path.rename(shard)
    path.with_name(path.name+'.index.json').write_text(json.dumps(dict(weight_map={key:shard.name for key in keys},metadata={})),encoding='utf-8')
    config=dict(model_path=str(tmp_path/'base'),adapter_algorithm=algorithm,weight_decompose=True,**selection(scope))
    preflight_training(config,method='lora')
    with pytest.raises(ValueError,match='requires a floating base'):
        preflight_training(dict(config,train_unet=True,train_adapter=True),method='lora')
