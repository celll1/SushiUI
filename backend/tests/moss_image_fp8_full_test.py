"""FP8 frozen complements retain exact functions through Full and ReLoRA IO."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from torch import nn
from safetensors.torch import save_file
from core.models.moss_image import fp8_base as fp8
from core.models.moss_image import fp8_full as full
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from moss_image_native_test import CONFIG,inputs


def owner(kind,method='full',**changes):
    torch.manual_seed(71)
    config=dict(fp8_base_dtype=kind,training_method=method,train_unet=False,train_adapter=True)
    config.update(changes)
    own=SimpleNamespace(transformer=MOSSImageTransformer(**CONFIG),weight_dtype=torch.float32,
        config=config,train_unet=config['train_unet'])
    fp8.configure_training(own)
    return own


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['full','relora'])
def test_ownership_quantizes_only_frozen_native_paths(kind,method):
    own=owner(kind,method);value=own._moss_fp8_record
    assert value['format']==fp8.OWNED_FORMAT and value['float_targets']
    assert all(path.startswith('text_embedder.') for path in value['float_targets'])
    for path in fp8.native_paths(own.transformer):
        layer=own.transformer.get_submodule(path)
        assert isinstance(layer,fp8.FrozenFP8Linear)==(path in value['targets'])
        if path in value['float_targets']:assert type(layer) is nn.Linear and layer.weight.dtype==torch.float32
    assert fp8.read_record(fp8.metadata(own))==value
    args=inputs();args[2].requires_grad_()
    own.transformer(*args).sample.sum().backward()
    assert torch.isfinite(args[2].grad).all()


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
def test_decoded_full_serialization_recovers_exact_fp8_bits(kind,dtype):
    own=owner(kind)
    state={key:value.detach().clone() for key,value in full.state_items(own)}
    parameters=set(dict(own.transformer.named_parameters()))
    state={key:value.to(dtype) if key in parameters else value for key,value in state.items()}
    own.transformer.to(dtype=dtype)
    restored=MOSSImageTransformer(**CONFIG)
    full.restore(restored,full.metadata(own),state,dtype)
    restored.load_state_dict(state,strict=True,assign=True)
    for path in own._moss_fp8_record['targets']:
        left=own.transformer.get_submodule(path);right=restored.get_submodule(path)
        assert torch.equal(left.weight.view(torch.uint8),right.weight.view(torch.uint8))
        assert torch.equal(left.weight_scale,right.weight_scale)
    torch.testing.assert_close(restored(*inputs()).sample,own.transformer(*inputs()).sample,atol=0,rtol=0)
    assert not any(key.startswith(full.SCALES) for key in restored.state_dict())


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
def test_actual_full_file_loader_preserves_fp8_and_function(tmp_path,kind,dtype):
    own=owner(kind);target=tmp_path/'full.safetensors'
    metadata=dict(model_type='moss_image',moss_image_config=json.dumps(CONFIG),**full.metadata(own))
    save_file(dict(full.state_items(own)),str(target),metadata=metadata)
    restored=load_transformer(target,dtype=dtype)
    own.transformer.to(dtype=dtype)
    assert restored._moss_fp8_record==own._moss_fp8_record
    torch.testing.assert_close(restored(*inputs()).sample,own.transformer(*inputs()).sample,atol=0,rtol=0)


@pytest.mark.parametrize('damage',['scale_missing','scale_bad','weight','shape','bias','declaration'])
def test_bad_full_fp8_payload_refuses_before_assignment(damage):
    own=owner('fp8_e4m3fn');state=dict(full.state_items(own));metadata=full.metadata(own)
    path=next(iter(own._moss_fp8_record['targets']))
    if damage=='scale_missing':state.pop(full.SCALES+path)
    elif damage=='scale_bad':state[full.SCALES+path]=torch.zeros_like(state[full.SCALES+path])
    elif damage=='weight':state[path+'.weight']=state[path+'.weight']+.01
    elif damage=='shape':state[path+'.weight']=state[path+'.weight'][:1]
    elif damage=='bias':state[path+'.bias']=torch.zeros(state[path+'.weight'].shape[0])
    else:metadata[full.KEY]='unsupported'
    with pytest.raises(ValueError):full.restore(MOSSImageTransformer(**CONFIG),metadata,state,torch.float32)


def test_fresh_full_can_expand_serialized_fp8_owners_and_resume_cannot_change_scope():
    own=owner('fp8_e4m3fn');record=deepcopy(own._moss_fp8_record)
    own.train_unet=True;own.config.update(train_unet=True,fp8_base_dtype=None)
    rng=torch.get_rng_state().clone();before=own.transformer(*inputs()).sample.detach().clone()
    fp8.configure_training(own)
    assert torch.equal(torch.get_rng_state(),rng)
    torch.testing.assert_close(own.transformer(*inputs()).sample,before,atol=0,rtol=0)
    assert all(type(own.transformer.get_submodule(path)) is nn.Linear for path in fp8.native_paths(own.transformer))
    assert not hasattr(own,'_moss_fp8_record')
    own=owner('fp8_e4m3fn');own.resume_from_checkpoint='checkpoint';own.config['fp8_base_dtype']=None
    with pytest.raises(ValueError,match='ownership/dtype policy'):fp8.configure_training(own)


@pytest.mark.parametrize('method',['full','relora'])
@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('packed',[False,True])
def test_actual_partial_owners_train_and_resume_with_fp8_complement(tmp_path,monkeypatch,method,kind,packed):
    from moss_image_mnt_sampling_test import run_case
    import moss_image_learning_rates_test as helpers
    from moss_image_fp8_base_test import fp8_comparisons
    original=helpers.make_owner;owners=[]
    def make(*args,**kwargs):
        kwargs['extra']=dict(kwargs.get('extra') or {},fp8_base_dtype=kind,train_adapter=True,train_unet=False)
        kwargs['constructor_options']=dict(train_unet=False)
        result=original(*args,**kwargs);owners.append(result);return result
    monkeypatch.setattr(helpers,'make_owner',make);fp8_comparisons(monkeypatch)
    run_case(tmp_path,monkeypatch,method,'independent',True,profile='parent_hybrid' if packed else 'native',packed=packed)
    assert len(owners)==2
    assert owners[0]._moss_fp8_record==owners[1]._moss_fp8_record
    assert owners[0]._moss_fp8_record['float_targets']
    for path in owners[0]._moss_fp8_record['targets']:
        left=owners[0].transformer.get_submodule(path);right=owners[1].transformer.get_submodule(path)
        assert torch.equal(left.weight.view(torch.uint8),right.weight.view(torch.uint8))
        assert torch.equal(left.weight_scale,right.weight_scale)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('sharded',[False,True])
def test_fp8_full_export_streams_verified_decoded_weights_and_retains_source(tmp_path,monkeypatch,kind,sharded):
    from moss_image_relora_materialization_test import source
    from moss_image_full_text_test import owner as make_owner,dataset,train
    from moss_image_training_export_test import digest_tree
    from core.training.moss_full_export import export_moss_full_checkpoint,inventory
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    import core.models.common.quantized_export as export
    source(tmp_path,text_packed=False)
    trainer=make_owner(tmp_path,tmp_path/'run',joint=False,fp8_base_dtype=kind)
    if sharded:monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',350000)
    train(trainer,dataset(tmp_path),total_steps=1)
    path=next(p for p in trainer.output_dir.glob('run_step_000001.safetensors*') if p.name.endswith(('.safetensors','.index.json')))
    before=digest_tree(trainer.output_dir)
    target=export_moss_full_checkpoint(path,path.parent)
    assert all(digest_tree(trainer.output_dir)[key]==value for key,value in before.items())
    metadata=read_metadata(str(target));headers,_,_=inventory(target)
    assert full.KEY not in metadata and fp8.KEY not in metadata
    assert json.loads(metadata['moss_export_fp8_origin'])['encoding']==full.FORMAT
    assert not any(key.startswith(full.SCALES) for key in headers)
    loaded=load_components(target,torch_dtype=torch.float32)
    assert not hasattr(loaded['transformer'],'_moss_fp8_record')
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(loaded,model_id='fp8-full-export',source_type='safetensors',source=str(target))
    assert manager.generate_txt2img(params(steps=2,cfg_scale=1.))[0]


@pytest.mark.parametrize('damage',['scale_missing','scale_bad','weight','declaration','orphan'])
def test_fp8_full_export_refuses_invalid_payload(tmp_path,damage):
    own=owner('fp8_e4m3fn');state=dict(full.state_items(own));metadata=full.metadata(own)
    path=next(iter(own._moss_fp8_record['targets']))
    if damage=='scale_missing':state.pop(full.SCALES+path)
    elif damage=='scale_bad':state[full.SCALES+path]=torch.zeros_like(state[full.SCALES+path])
    elif damage=='weight':state[path+'.weight']=state[path+'.weight']+.01
    elif damage=='declaration':metadata.pop(full.KEY)
    else:metadata={}
    with pytest.raises((ValueError,KeyError)):
        full.prepare_export(metadata,dict.fromkeys(state),state.__getitem__,fp8.native_paths(own.transformer))


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('packed',[False,True])
def test_relora_fp8_complement_replays_cumulative_merge_and_releases_source(tmp_path,kind,packed):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_full_text_test import dataset,train
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    source(tmp_path,'parent_hybrid' if packed else 'native',packed=packed)
    trainer=make_owner(tmp_path,tmp_path/'run','relora',
        extra=dict(fp8_base_dtype=kind,train_adapter=True,full_finetune_dequantize_int8_base=packed))
    train(trainer,dataset(tmp_path),total_steps=13)
    assert trainer.merge_count==2
    path=next(trainer.output_dir.glob('*step_000013.safetensors'))
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    before={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    session=make_session(lambda value:value,lambda *a:None)
    load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
    actual,mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)
    expected,_=encode_prompts(trainer.text_encoder,trainer.tokenizer,['a cat'],device='cpu',max_sequence_length=32)
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    x=torch.randn(1,8,2,3);time=torch.tensor([400.])
    with torch.no_grad():
        torch.testing.assert_close(parts['transformer'](x,time,actual,mask).sample,trainer.transformer(x,time,expected,mask).sample,atol=1e-5,rtol=1e-5)
    session.release()
    for name,state in before.items():
        for key,value in state.items():assert torch.equal(value,parts[name].state_dict()[key])


@pytest.mark.parametrize('changes',[
    dict(train_unet=True,train_adapter=False),
    dict(train_unet=True,train_adapter=True,blockskip_enable=True,blockskip_front=1,blockskip_back=1),
    dict(train_unet=False,train_adapter=False),
])
def test_full_ownership_covers_dit_caption_blockskip_and_text_only(changes):
    from core.models.moss_image.owned_weights import owns_path
    own=owner('fp8_e4m3fn',**changes);value=own._moss_fp8_record
    for path in fp8.native_paths(own.transformer):
        assert (path in value['float_targets'])==owns_path(own.config,path,len(own.transformer.layers))
        assert isinstance(own.transformer.get_submodule(path),fp8.FrozenFP8Linear)==(path in value['targets'])


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_inherited_full_fp8_base_keeps_function_without_new_conversion(method):
    own=owner('fp8_e4m3fn');before=own.transformer(*inputs()).sample.detach().clone()
    record=deepcopy(own._moss_fp8_record)
    own.config.update(training_method=method,fp8_base_dtype=None)
    fp8.configure_training(own)
    assert own._moss_fp8_record==record
    torch.testing.assert_close(own.transformer(*inputs()).sample,before,atol=0,rtol=0)


@pytest.mark.parametrize('scope',['dit_only','middle','text_only'])
@pytest.mark.parametrize('packed',[False,True])
def test_actual_full_scopes_preserve_pending_continuation(tmp_path,monkeypatch,scope,packed):
    from moss_image_mnt_sampling_test import run_case
    import moss_image_learning_rates_test as helpers
    from moss_image_fp8_base_test import fp8_comparisons
    changes=dict(train_unet=scope!='text_only',train_adapter=scope=='middle')
    if scope=='middle':changes.update(blockskip_enable=True,blockskip_front=1,blockskip_back=1)
    original=helpers.make_owner;owners=[]
    def make(*args,**kwargs):
        kwargs['extra']=dict(kwargs.get('extra') or {},fp8_base_dtype='fp8_e4m3fn',**changes)
        kwargs['constructor_options']=dict(train_unet=changes['train_unet'])
        result=original(*args,**kwargs);owners.append(result);return result
    monkeypatch.setattr(helpers,'make_owner',make);fp8_comparisons(monkeypatch)
    run_case(tmp_path,monkeypatch,'full','independent',True,profile='parent_hybrid' if packed else 'native',packed=packed)
    assert owners[0]._moss_fp8_record==owners[1]._moss_fp8_record
    assert owners[0]._moss_fp8_record['targets']


@pytest.mark.parametrize('method',['full_finetune','relora'])
@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_public_full_relora_fp8_policy_survives_create_edit_yaml(tmp_path,monkeypatch,method,kind):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    process,config=test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,return_config=True,
        extra_training_options=dict(fp8_base_dtype=kind,train_unet=False,train_adapter=True,training_dtype='fp32',**(dict(lora_dtype='fp32') if method=='relora' else {})))
    assert config['fp8_base_dtype']==kind and config['train_unet'] is False and config['train_adapter'] is True
    assert process['train']['fp8_base_dtype']==kind


@pytest.mark.parametrize('kind',fp8.DTYPES)
def test_schedule_free_full_export_retains_frozen_fp8_and_converts_evaluation(tmp_path,monkeypatch,kind):
    from moss_image_relora_materialization_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_schedule_free_test import optimizer
    from core.training.optimizer_factory import OptimizerFactory
    from core.models.moss_image.schedule_free_export import evaluation_entry
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.model import load_transformer
    original=OptimizerFactory.create_optimizer
    def factory(**kw):
        if kw['optimizer_type']!='adamw8bit_ringbuffer':return original(**kw)
        return optimizer(monkeypatch,kw['params'],betas=kw['betas'],warmup_steps=kw['warmup_steps'],stochastic_rounding=kw['stochastic_rounding'])
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',factory)
    source(tmp_path,text_packed=False)
    own=make_owner(tmp_path,tmp_path/'run','full',extra=dict(optimizer='adamw8bit_ringbuffer',fp8_base_dtype=kind,train_unet=False,train_adapter=True,full_finetune_dequantize_int8_base=True),
        constructor_options=dict(optimizer_schedule_free=True,train_unet=False))
    own.setup_optimizer('adamw8bit_ringbuffer','constant',8)
    before={path:own.transformer.get_submodule(path).weight.view(torch.uint8).clone() for path in own._moss_fp8_record['targets']}
    for _ in range(4):
        for group in own.optimizer.param_groups:
            for parameter in group['params']:parameter.grad=torch.randn_like(parameter)
        own.optimizer.step()
    own.save_checkpoint(4,0)
    path=next(own.output_dir.glob('*step_000004.safetensors'))
    evaluation=evaluation_entry(path)
    for file in (path,evaluation):
        loaded=load_transformer(file,dtype=torch.float32)
        assert loaded._moss_fp8_record==own._moss_fp8_record
        for name,codes in before.items():assert torch.equal(loaded.get_submodule(name).weight.view(torch.uint8),codes)
    target=export_moss_full_checkpoint(path,path.parent)
    from core.models.moss_image.schedule_free_export import read_record
    assert read_record(read_metadata(str(target)))['weight_mode']=='evaluation_x'
    assert full.KEY not in read_metadata(str(target))
