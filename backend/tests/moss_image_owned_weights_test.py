"""Owned Full/LoRA targets expand while frozen packed components stay reproducible."""
from copy import deepcopy
from pathlib import Path
import json,shutil
import pytest
import torch
from safetensors.torch import save_file
from core.models.common.convrot_int8_linear import ConvRotInt8Linear,materialize_convrot_linears
from core.models.moss_image.owned_weights import artifact_owned_packed
from moss_image_relora_materialization_test import source
from moss_image_control_training_test import dataset,train

SCOPES={'caption':(False,True,False),'dit':(True,False,False),'middle':(True,True,False),
    'caption_text':(False,True,True),'all':(True,True,False),'text':(False,False,True)}


def owner(root,folder,scope='caption',*,precision='fp32',resume=None,optin=True,extra=None,model_path=None):
    from core.training.full_parameter_trainer import FullParameterTrainer
    dit,bridge,text=SCOPES[scope]
    config=dict(seed=17,train_adapter=bridge,gradient_checkpointing=True,
        full_finetune_dequantize_int8_base=optin,cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=True,
        text_encoding_mode='onthefly_gpu' if text else 'swap_onthefly')
    if scope=='middle':config.update(blockskip_enable=True,blockskip_front=1,blockskip_back=1)
    config.update(extra or {})
    return FullParameterTrainer(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',
        train_unet=dit,train_text_encoder=text,text_encoder_lr=.0003,weight_dtype=precision,training_dtype=precision,
        output_dtype=precision,vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config)


def packed(model):return {name:module for name,module in model.named_modules() if isinstance(module,ConvRotInt8Linear)}


def expected_owned(names,scope):
    dit,bridge,text=SCOPES[scope]
    return {name for name in names
        if (bridge if name.startswith('text_embedder.') else dit and (scope!='middle' or name.split('.')[0]!='layers' or 1<=int(name.split('.')[1])<3))}


@pytest.mark.parametrize('scope',['caption','dit','middle','caption_text','all'])
@pytest.mark.parametrize('precision',['fp32','bf16'])
@pytest.mark.parametrize('checkpoint',[2,4])
def test_actual_scoped_full_training_export_and_pending_resume(tmp_path,monkeypatch,scope,precision,checkpoint):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.execution import receipt
    from core.training.ops import moss_image_ops as ops
    source(tmp_path,text_packed=False)
    initial=load_components(tmp_path/'base',torch_dtype=torch.float32)
    original_names=set(packed(initial['transformer']));wanted=expected_owned(original_names,scope)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',scope,precision=precision)
    left=packed(baseline.transformer)
    assert set(left)==original_names-wanted
    if left:assert all(layer._force_dequant for layer in left.values())
    frozen={name:{key:value.clone() for key,value in layer.state_dict().items()} for name,layer in left.items()}
    initial_trainable={name:value.detach().clone() for name,value in baseline.transformer.named_parameters() if value.requires_grad}
    assert initial_trainable
    traces=[];draws=[];original=ops.train_step;noise=ops.training_noise_like
    def draw(*args,**kwargs):
        value=noise(*args,**kwargs);draws.append(value.detach().clone());return value
    def observe(trainer,ctx):
        result=original(trainer,ctx)
        traces.append((ctx.latents.detach().clone(),ctx.timesteps.detach().clone(),ctx.text_embeddings.detach().clone(),
            ctx.attention_mask.clone(),draws[-1],result[0].detach().clone()))
        return result
    monkeypatch.setattr(ops,'training_noise_like',draw);monkeypatch.setattr(ops,'train_step',observe)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,
        text_encoding_mode=baseline.config['text_encoding_mode'],save_every_n_steps=checkpoint,max_step_saves_to_keep=10,max_optimizer_saves_to_keep=10)
    data=dataset(tmp_path);train(baseline,data,**options)
    assert any(not torch.equal(value,dict(baseline.transformer.named_parameters())[name]) for name,value in initial_trainable.items())
    for name,state in frozen.items():
        assert all(torch.equal(value,packed(baseline.transformer)[name].state_dict()[key]) for key,value in state.items())
        assert all(not parameter.requires_grad for parameter in packed(baseline.transformer)[name].parameters())
    expected=deepcopy(traces)
    path=next(baseline.output_dir.glob('*step_000006.safetensors')) if 6%checkpoint==0 else next(baseline.output_dir.glob('*step_000004.safetensors'))
    loaded=load_components(path,torch_dtype=torch.float32 if precision=='fp32' else torch.bfloat16)
    assert set(packed(loaded['transformer']))==set(left)
    assert receipt(loaded['transformer'])==receipt(baseline.transformer)
    if 6%checkpoint==0:
        with torch.no_grad():
            features,mask=encode_prompts(baseline.text_encoder,baseline.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
            other,other_mask=encode_prompts(loaded['text_encoder'],loaded['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
            torch.testing.assert_close(features,other,atol=1e-6,rtol=1e-6)
            image=features.new_ones(1,8,2,3);time=torch.tensor([400.])
            torch.testing.assert_close(baseline.transformer(image,time,features,mask).sample,
                loaded['transformer'](image,time,other,other_mask).sample,atol=1e-6,rtol=1e-6)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob(f'*step_{checkpoint:06d}*'):shutil.copy2(file,destination/file.name)
    traces.clear();resumed=owner(tmp_path,destination,scope,precision=precision,resume='latest')
    train(resumed,data,'latest',**options)
    assert len(traces)==6-checkpoint
    for wanted_trace,actual in zip(expected[checkpoint:],traces):
        for before,after in zip(wanted_trace,actual):torch.testing.assert_close(before,after,atol=1e-6,rtol=1e-6)
    for component in ('transformer','text_encoder'):
        actual=getattr(resumed,component).state_dict()
        for key,value in getattr(baseline,component).state_dict().items():torch.testing.assert_close(value,actual[key],atol=1e-6,rtol=1e-6,msg=key)
    assert baseline.lr_scheduler.last_epoch==resumed.lr_scheduler.last_epoch
    wanted_state=baseline.optimizer.state_dict()['state'];actual=resumed.optimizer.state_dict()['state']
    assert wanted_state.keys()==actual.keys()
    for slot,state in wanted_state.items():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):torch.testing.assert_close(value,actual[slot][key],atol=1e-6,rtol=1e-6)
            else:assert value==actual[slot][key]


@pytest.mark.parametrize('checkpointing',[False,True])
def test_caption_gradient_matches_fully_materialized_independent_body(tmp_path,checkpointing):
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run',extra={'gradient_checkpointing':checkpointing})
    actual=trainer.transformer;reference=deepcopy(actual)
    assert materialize_convrot_linears(reference,torch.float32)>0
    reference.requires_grad_(False);reference.text_embedder.requires_grad_(True)
    image=torch.randn(2,8,2,3);time=torch.tensor([200.,600.]);features=torch.randn(2,5,256)
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    left=actual(image,time,features,mask).sample;right=reference(image,time,features,mask).sample
    torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
    with torch.no_grad():torch.testing.assert_close(actual(image,time,features,mask).sample,left,atol=1e-6,rtol=1e-6)
    left.square().mean().backward();right.square().mean().backward()
    other=dict(reference.text_embedder.named_parameters())
    for name,parameter in actual.text_embedder.named_parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad,other[name].grad,atol=1e-6,rtol=1e-5,msg=name)


def mixed_source(root,*,keep_caption_packed=False,sharded=False):
    from core.models.moss_image.loader import load_components
    source(root,text_packed=False);model=load_components(root/'base',torch_dtype=torch.float32)['transformer']
    for name,module in list(packed(model).items()):
        if name.startswith('text_embedder.')==keep_caption_packed:continue
        parent_path,slot=name.rsplit('.',1);parent=model.get_submodule(parent_path)
        holder=torch.nn.Module();holder.add_module('target',module);materialize_convrot_linears(holder,torch.float32)
        setattr(parent,slot,holder.target)
    path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors';state=model.state_dict()
    if not sharded:save_file(state,str(path))
    else:
        keys=list(state);middle=len(keys)//2;mapping={}
        for index,subset in enumerate((keys[:middle],keys[middle:])):
            name=f'part-{index}.safetensors';save_file({key:state[key] for key in subset},str(path.parent/name));mapping.update({key:name for key in subset})
        (path.parent/'diffusion_pytorch_model.safetensors.index.json').write_text(json.dumps(dict(weight_map=mapping,metadata={})),encoding='utf-8')
        path.unlink()
    return model


@pytest.mark.parametrize('method',['full','relora'])
@pytest.mark.parametrize('caption_packed',[False,True])
@pytest.mark.parametrize('sharded',[False,True])
def test_only_unowned_packed_headers_do_not_require_optin(tmp_path,monkeypatch,method,caption_packed,sharded):
    from core.models.moss_image.training_options import preflight_training
    from moss_image_relora_accumulation_test import owner as relora_owner
    model=mixed_source(tmp_path,keep_caption_packed=caption_packed,sharded=sharded)
    role='dit' if caption_packed else 'caption'
    config=dict(train_unet=caption_packed,train_adapter=not caption_packed,train_text_encoder=False,
        base_model_path=str(tmp_path/'base'),weight_dtype='fp32',lora_dtype='fp32',training_dtype='fp32',mixed_precision=False)
    assert packed(model) and not artifact_owned_packed(tmp_path/'base',config,adapter=method=='relora')
    import core.models.moss_image.model as model_module
    with monkeypatch.context() as patch:
        def forbidden(*args,**kwargs):raise AssertionError('preflight must not load weight tensors')
        patch.setattr(model_module,'read_weight_state',forbidden)
        preflight_training(config,method=method)
    if method=='full':trainer=owner(tmp_path,tmp_path/'run',role,optin=False)
    else:trainer=relora_owner(tmp_path,tmp_path/'run','dit' if caption_packed else 'bridge',gas=1,
        extra={'full_finetune_dequantize_int8_base':False})
    before={name:{key:value.clone() for key,value in module.state_dict().items()} for name,module in packed(trainer.transformer).items()}
    train(trainer,dataset(tmp_path),total_steps=3)
    for name,state in before.items():assert all(torch.equal(value,packed(trainer.transformer)[name].state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('scope',['caption','dit','middle'])
def test_owned_packed_targets_still_refuse_without_optin(tmp_path,scope):
    source(tmp_path,text_packed=False)
    with pytest.raises(ValueError,match='owned ConvRot'):
        owner(tmp_path,tmp_path/'run',scope,optin=False)


@pytest.mark.parametrize('precision',['fp32','bf16'])
@pytest.mark.parametrize('sharded',[False,True])
def test_caption_ema_and_sharded_reload_preserve_frozen_codes(tmp_path,monkeypatch,precision,sharded):
    import core.models.common.quantized_export as export
    from core.models.moss_image.loader import load_components
    source(tmp_path,text_packed=False)
    if sharded:monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',1024*1024)
    trainer=owner(tmp_path,tmp_path/'run',precision=precision,extra={'use_ema':True,'ema_decay':.7,'ema_update_every':2})
    frozen={name:{key:value.clone() for key,value in module.state_dict().items()} for name,module in packed(trainer.transformer).items()}
    train(trainer,dataset(tmp_path),total_steps=2,save_every_n_steps=2)
    paths=list(trainer.output_dir.glob('*ema_step_000002.safetensors*'))
    suffix='.index.json' if sharded else '.safetensors'
    path=next(path for path in paths if path.name.endswith(suffix))
    loaded=load_components(path,torch_dtype=torch.float32 if precision=='fp32' else torch.bfloat16)
    assert trainer._ema_param_order and all(name.startswith('transformer.text_embedder.') for name,parameter in trainer._ema_param_order)
    for name,parameter in trainer._ema_param_order:
        component,key=name.split('.',1);expected=trainer.ema_shadow[name].to(dtype=parameter.dtype)
        torch.testing.assert_close(loaded[component].state_dict()[key],expected,atol=0,rtol=0)
    for name,state in frozen.items():assert all(torch.equal(value,packed(loaded['transformer'])[name].state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('profile',['gated','parent','hybrid'])
def test_caption_full_inherits_frozen_packed_unet(tmp_path,profile):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from moss_image_local_refiner_grid_test import topology
    source(tmp_path,text_packed=False,parent=profile=='parent')
    if profile!='parent':
        model=load_components(tmp_path/'base',torch_dtype=torch.float32)['transformer']
        restore_topology(model,topology(model,profile))
        save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
            metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run')
    frozen={key:value.clone() for key,value in trainer.transformer.state_dict().items() if not key.startswith('text_embedder.')}
    assert packed(trainer.transformer)
    train(trainer,dataset(tmp_path),total_steps=2,save_every_n_steps=2)
    assert all(torch.equal(value,trainer.transformer.state_dict()[key]) for key,value in frozen.items())
    loaded=load_components(next(trainer.output_dir.glob('*step_000002.safetensors')),torch_dtype=torch.float32)
    assert packed(loaded['transformer'])
    with torch.no_grad():
        text,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
        image=torch.ones(1,8,4,4);time=torch.tensor([400.])
        torch.testing.assert_close(trainer.transformer(image,time,text,mask).sample,loaded['transformer'](image,time,text,mask).sample,atol=1e-6,rtol=1e-6)


def test_mixed_full_convrot_export_keeps_frozen_payload_and_source(tmp_path):
    from core.models.moss_image.loader import load_components
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.models.moss_image.conversion import sha256_file
    from core.models.moss_image.conditioning import encode_prompts
    source(tmp_path,text_packed=False);trainer=owner(tmp_path,tmp_path/'run')
    train(trainer,dataset(tmp_path),total_steps=2,save_every_n_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'));before=sha256_file(path)
    target=export_moss_full_checkpoint(path,trainer.output_dir)
    assert path.is_file() and sha256_file(path)==before
    loaded=load_components(target,torch_dtype=torch.float32)
    for name,module in packed(trainer.transformer).items():
        for key,value in module.state_dict().items():assert torch.equal(value,packed(loaded['transformer'])[name].state_dict()[key])
    assert len(packed(loaded['transformer']))>len(packed(trainer.transformer))
    dense=deepcopy(loaded['transformer']);assert materialize_convrot_linears(dense,torch.float32)>0
    with torch.no_grad():
        text,mask=encode_prompts(loaded['text_encoder'],loaded['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
        image=torch.ones(1,8,2,3);time=torch.tensor([400.])
        torch.testing.assert_close(loaded['transformer'](image,time,text,mask).sample,dense(image,time,text,mask).sample,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('method',['lora','full_finetune','relora'])
def test_public_caption_training_accepts_only_unowned_packed_source(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'mixed';mixed_source(root)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        model_path_override=str(root/'base'),extra_training_options=dict(train_unet=False,train_adapter=True,
            train_text_encoder=False,full_finetune_dequantize_int8_base=False))


@pytest.mark.parametrize('method',['lora','full_finetune','relora'])
@pytest.mark.parametrize('architecture',['moss_image','sdxl','anima'])
def test_runner_caption_scope_is_architecture_owned(method,architecture):
    from core.training.train_runner import _assert_training_scope_is_nonempty
    config=dict(train_unet=False,train_text_encoder=False,train_image_encoder=False,train_adapter=True)
    if architecture=='moss_image':_assert_training_scope_is_nonempty(method,config,architecture=architecture)
    else:
        with pytest.raises(ValueError,match='nothing to train'):_assert_training_scope_is_nonempty(method,config,architecture=architecture)


@pytest.mark.parametrize('method',['lora','full_finetune','relora'])
def test_moss_runner_still_refuses_empty_scope_and_normalizes_flags(method):
    from core.training.train_runner import _assert_training_scope_is_nonempty
    with pytest.raises(ValueError,match='nothing to train'):
        _assert_training_scope_is_nonempty(method,dict(train_unet=False,train_text_encoder=False,train_image_encoder=False,train_adapter=False),architecture='moss_image')
    config=dict(train_unet='0',train_text_encoder='false',train_image_encoder=0,train_adapter=True)
    _assert_training_scope_is_nonempty(method,config,architecture='moss_image')
    assert config['train_unet'] is False and config['train_text_encoder'] is False
