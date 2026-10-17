"""Actual shared adapter updates, native packed bases and generation restoration."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from core.models.moss_image.conversion import convert_shard
from core.models.moss_image.lora import iter_targets,make_session,component
from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
from moss_image_native_test import CONFIG,inputs


def base(tmp_path,packed):
    config={**CONFIG,'dim':256,'num_heads':4,'ffn_dim':256,'num_layers':2} if packed else CONFIG
    torch.manual_seed(8)
    original=MOSSImageTransformer(**config)
    source=tmp_path/'native.safetensors'
    save_file(original.state_dict(),str(source),metadata={'model_type':'moss_image','moss_image_config':json.dumps(config)})
    if not packed:return original
    converted=tmp_path/'packed.safetensors'
    convert_shard(source,converted,config,expected_keys=original.state_dict(),provenance={'test':True})
    return load_transformer(converted,dtype=torch.float32)


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_shared_adapter_update_save_generation_restore(tmp_path,packed,checkpointing,algorithm="lora",adapter_options=None,rank=4,decompose=False):
    model=base(tmp_path,packed).requires_grad_(False).train()
    frozen={key:value.clone() for key,value in model.state_dict().items()}
    reference=deepcopy(model)
    trainer=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,
        unet_lr=.01,config={},adapter_algorithm=algorithm,adapter_config=adapter_options or {},weight_decompose=decompose)
    adapter=MossImageLoRAAdapter(trainer,lora_rank=rank,lora_alpha=rank,lora_dtype=torch.float32)
    layers={}
    assert adapter.apply_lora_to_unet(layers)==23
    assert adapter.apply_lora_to_unet(layers)==0
    assert adapter.apply_lora_to_text_encoders(layers)==0
    groups=adapter.setup_trainable_parameters(layers)
    assert {group['component'] for group in groups}=={'unet','adapter'}
    params=[p for group in groups for p in group['params']]
    assert len({id(p) for p in params})==len(params)
    optimizer=torch.optim.AdamW(groups)
    if checkpointing:model.enable_gradient_checkpointing()
    x,t,text=inputs()
    with torch.no_grad():
        native_initial=reference(x,t,text).sample.detach()
        initial=model(x,t,text).sample.detach()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss=model(x,t,text).sample.float().square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        optimizer.step()
    model.eval()
    with torch.no_grad():updated=model(x,t,text).sample.detach()
    assert not torch.equal(initial,updated)
    for path,_,_,wrapped in iter_targets(model):
        current=wrapped.original_module
        for key,value in current.state_dict().items():assert torch.equal(value,frozen[f'{path}.{key}'])
    path=tmp_path/'trained.safetensors'
    adapter.save_checkpoint(layers,2,0,path)
    session=make_session(lambda value:value,lambda *args:None)
    slots=[component(reference)]
    assert session.load([{'path':str(path),'strength':1.}],slots).applied==23
    reference.eval()
    with torch.no_grad():loaded=reference(x,t,text).sample.detach()
    torch.testing.assert_close(loaded,updated,atol=2e-6,rtol=2e-6)
    session.release()
    torch.testing.assert_close(reference(x,t,text).sample,native_initial,atol=0,rtol=0)


def test_checkpointing_matches_uncheckpointed_gradients():
    torch.manual_seed(41)
    plain=MOSSImageTransformer(**CONFIG).train()
    checked=deepcopy(plain)
    checked.enable_gradient_checkpointing()
    x,t,text=inputs()
    a,b=plain(x,t,text).sample,checked(x,t,text).sample
    torch.testing.assert_close(a,b,atol=0,rtol=0)
    a.square().mean().backward();b.square().mean().backward()
    for p,q in zip(plain.parameters(),checked.parameters()):
        torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)


def test_bridge_only_adapter_selection(tmp_path):
    model=base(tmp_path,False).requires_grad_(False)
    trainer=SimpleNamespace(transformer=model,train_unet=False,train_text_encoder=False,
        unet_lr=.01,config={'train_adapter':True,'adapter_lr':.02})
    adapter=MossImageLoRAAdapter(trainer,4,4)
    layers={}
    assert adapter.apply_lora_to_unet(layers)==11
    assert len(adapter.arch_param_groups(layers))==1
    assert adapter.arch_param_groups(layers)[0]['lr']==.02


@pytest.mark.parametrize('packed',[False,True])
def test_full_update_or_explicit_packed_materialization(tmp_path,packed):
    from core.training.adapters.moss_image_adapter import MossImageFullParameterAdapter
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    model=base(tmp_path,packed)
    trainer=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,
        text_encoder=torch.nn.Linear(1,1),vae=torch.nn.Linear(1,1),unet_lr=.01,
        weight_dtype=torch.float32,gradient_checkpointing=True,config={})
    adapter=MossImageFullParameterAdapter(trainer)
    if packed:
        with pytest.raises(NotImplementedError,match='quantized'):adapter.prepare_models_for_training()
        trainer.config['full_finetune_dequantize_int8_base']=True
    adapter.prepare_models_for_training()
    assert not any(isinstance(layer,ConvRotInt8Linear) for layer in model.modules())
    assert all(p.requires_grad for p in model.parameters())
    assert all(not p.requires_grad for p in trainer.text_encoder.parameters())
    optimizer=torch.optim.AdamW(adapter.setup_trainable_parameters())
    x,t,text=inputs()
    before=model.final_linear_video.weight.detach().clone()
    loss=model(x,t,text).sample.square().mean()
    loss.backward();optimizer.step()
    assert not torch.equal(model.final_linear_video.weight,before)


@pytest.mark.parametrize('sharded',[False,True])
def test_full_checkpoint_reloads_complete_local_components(tmp_path,monkeypatch,sharded):
    if sharded:
        from core.models.common import quantized_export
        monkeypatch.setattr(quantized_export,'DEFAULT_EXPORT_SHARD_BYTES',32768)
    from moss_image_loader_test import saved_components
    from core.models.moss_image.loader import load_components
    from core.training.adapters.moss_image_adapter import MossImageFullParameterAdapter
    components=saved_components(tmp_path)
    trainer=SimpleNamespace(transformer=components['transformer'],train_unet=True,train_text_encoder=False,
        text_encoder=components['text_encoder'],vae=components['vae'],unet_lr=.01,
        weight_dtype=torch.float32,output_dtype=torch.float32,gradient_checkpointing=True,config={},
        moss_image_component_paths=components['component_paths'])
    adapter=MossImageFullParameterAdapter(trainer)
    adapter.prepare_models_for_training()
    x,t,text=inputs();text=torch.randn(1,5,trainer.transformer.config.text_dim)
    optimizer=torch.optim.AdamW(adapter.setup_trainable_parameters())
    loss=trainer.transformer(x,t,text).sample.square().mean()
    loss.backward();optimizer.step()
    written=adapter.save_checkpoint(1,0,tmp_path/'full.safetensors')
    restored=load_components(written,torch_dtype=torch.float32)
    for key,value in trainer.transformer.state_dict().items():
        assert torch.equal(value,restored['transformer'].state_dict()[key])
    with torch.no_grad():
        torch.testing.assert_close(trainer.transformer(x,t,text).sample,restored['transformer'](x,t,text).sample,atol=1e-6,rtol=1e-6)


def test_moss_adapter_header_classification_and_bad_block_weight():
    from core.extensions.lora_manager import classify_lora_keys
    from core.models.moss_image.lora import flatten_to_key,prepare_file
    from core.adapters import AdapterIncompatible
    stem=flatten_to_key('layers.2.proj.q')
    tensors={stem+'.lora_down.weight':torch.ones(2,32),stem+'.lora_up.weight':torch.ones(32,2)}
    assert classify_lora_keys(tensors,{'model_type':'moss_image'})=={'arch':'moss_image','blocks':['MMB02']}
    with pytest.raises(AdapterIncompatible,match='layer weights'):
        prepare_file(SimpleNamespace(metadata={'model_type':'moss_image'},tensors=tensors,unet_layer_weights={'foreign':.5}))
