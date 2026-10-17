"""Full-canvas MOSS global summaries: arithmetic, Full lifecycle and boundaries."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from safetensors.torch import save_file
from core.models.moss_image.partition_global import MossPartitionGlobalAdapter,NAME,KEY,configure_training,metadata_for,residual
from core.training.partition import PartitionBox
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from moss_image_native_test import CONFIG

OPTIONS=dict(dit_partition_training_enabled=True,dit_partition_mode='fixed',dit_partition_fixed_count=2,
    dit_partition_global_adapter_enabled=True,dit_partition_global_rank=4,dit_partition_global_tokens=3)


def adapter():
    value=MossPartitionGlobalAdapter(8,32,4,3)
    with torch.no_grad():value.out.weight.normal_(std=.1)
    return value


@pytest.mark.parametrize('shape',[(3,5),(1,5),(5,1)])
def test_full_canvas_features_output_and_every_gradient_match_independent_attention(shape):
    torch.manual_seed(37);module=adapter();other=deepcopy(module)
    x=torch.randn(2,8,*shape,requires_grad=True);y=x.detach().clone().requires_grad_()
    box=PartitionBox(0,0,shape[0],max(1,shape[1]-1))
    actual=module(x,box)
    height,width=shape
    def axis(n):return torch.linspace(-1,1,n) if n>1 else torch.zeros(1)
    grid=y.permute(0,2,3,1);coords=torch.stack(torch.meshgrid(axis(height),axis(width),indexing='ij'),-1).expand(2,-1,-1,-1)
    grid=torch.cat((grid,coords),-1);full=grid.flatten(1,2);local=grid[:,:box.bottom,:box.right].flatten(1,2)
    k,v,q=other.key(full),other.value(full),other.query(local)
    summaries=(other.summary_queries[None]@k.transpose(1,2)/2).softmax(-1)@v
    expected=other.out((q@summaries.transpose(1,2)/2).softmax(-1)@summaries)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=1e-6,rtol=1e-6)
    for a,b in zip(module.parameters(),other.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-6)
    if box.right<width:assert x.grad[...,box.right:].abs().sum()>0


def test_tile_queries_keep_whole_canvas_keys_values_and_gradients():
    torch.manual_seed(17);module=adapter();other=deepcopy(module)
    x=torch.randn(2,8,3,5,requires_grad=True);y=x.detach().clone().requires_grad_()
    actual=torch.cat((module(x,PartitionBox(0,0,3,2)).reshape(2,3,2,32),module(x,PartitionBox(0,2,3,5)).reshape(2,3,3,32)),2).flatten(1,2)
    expected=other(y);torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=1e-6,rtol=1e-6)
    for a,b in zip(module.parameters(),other.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_zero_global_output_preserves_native_forward_and_learns(dtype):
    torch.manual_seed(71);model=MOSSImageTransformer(**CONFIG).to(dtype=dtype);other=deepcopy(model)
    configure_training(SimpleNamespace(transformer=model,config=OPTIONS))
    x=torch.randn(1,8,3,5,dtype=dtype);text=torch.randn(1,5,16,dtype=dtype);time=torch.tensor([400.])
    actual=model(x,time,text).sample;expected=other(x,time,text).sample
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    actual.float().square().mean().backward()
    assert getattr(model,NAME).out.weight.grad.abs().sum()>0
    assert all(p.dtype==torch.float32 for p in getattr(model,NAME).parameters())


def test_global_master_parameters_survive_dtype_moves_and_strict_save_load(tmp_path):
    from core.models.moss_image.residual_unet import native_config
    model=MOSSImageTransformer(**CONFIG);module=adapter();model.add_module(NAME,module)
    original=deepcopy(module.state_dict());model.to(dtype=torch.bfloat16)
    for key,value in original.items():assert torch.equal(value,module.state_dict()[key])
    model.to(dtype=torch.float32)
    path=tmp_path/'full.safetensors';metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**metadata_for(model))
    save_file(model.state_dict(),str(path),metadata=metadata)
    restored=load_transformer(path,dtype=torch.bfloat16)
    for key,value in original.items():assert torch.equal(value,getattr(restored,NAME).state_dict()[key])
    x=torch.randn(1,8,3,5,dtype=torch.bfloat16);text=torch.randn(1,5,16,dtype=torch.bfloat16)
    assert torch.isfinite(restored(x,torch.tensor([400.]),text).sample).all()


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_actual_full_partition_global_weights_and_optimizer_continue(tmp_path,monkeypatch,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',mnt,gas,total,checkpoint,
        regularization_options=OPTIONS)


def test_full_public_create_edit_and_yaml(tmp_path,monkeypatch):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'full_finetune',extra_training_options=OPTIONS)


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_adapter_payload_methods_refuse_until_restoration_is_implemented(method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='global-summary'):preflight_training(OPTIONS,method=method)


@pytest.mark.parametrize('changes',[dict(dit_partition_training_enabled=False),dict(train_unet=False),dict(dit_partition_global_rank=0),dict(dit_partition_global_tokens=257)])
def test_invalid_global_options_refuse(changes):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError):preflight_training(dict(OPTIONS,**changes),method='full_finetune')


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('sharded',[False,True])
def test_full_writer_retains_summary_masters_and_roundtrips(tmp_path,monkeypatch,dtype,sharded):
    from core.training.adapters.moss_image_adapter import MossImageFullParameterAdapter
    model=MOSSImageTransformer(**CONFIG);module=adapter();model.add_module(NAME,module)
    trainer=SimpleNamespace(train_unet=True,train_text_encoder=False,config={},transformer=model,vae=None,
        bundle_vae=False,output_dtype=dtype,moss_image_component_paths={'text_encoder':str(tmp_path),'vae':str(tmp_path)})
    if sharded:
        import core.models.common.quantized_export as export
        monkeypatch.setattr(export,'DEFAULT_EXPORT_SHARD_BYTES',8192)
    path=MossImageFullParameterAdapter(trainer).write_checkpoint(2,0,tmp_path/'full.safetensors')
    before=torch.get_rng_state().clone();loaded=load_transformer(path,dtype=dtype)
    assert torch.equal(before,torch.get_rng_state())
    assert not sharded or str(path).endswith('.index.json')
    for key,value in module.state_dict().items():
        actual=getattr(loaded,NAME).state_dict()[key]
        assert actual.dtype==torch.float32 and torch.equal(value,actual)
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='global summaries'):
        preflight_training(dict(base_model_path=str(path)),method='full_finetune')
    with pytest.raises(ValueError,match='global summaries'):
        preflight_training(dict(OPTIONS,base_model_path=str(path),dit_partition_global_rank=8),method='full_finetune')


@pytest.mark.parametrize('damage',['metadata','weights','dtype','nonfinite'])
def test_global_payload_corruption_refuses(tmp_path,damage):
    from core.models.moss_image.residual_unet import native_config
    model=MOSSImageTransformer(**CONFIG);model.add_module(NAME,adapter())
    state=dict(model.state_dict());metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**metadata_for(model))
    if damage=='metadata':metadata[KEY]=json.dumps(dict(json.loads(metadata[KEY]),rank=9))
    elif damage=='weights':state.pop(NAME+'.out.weight')
    elif damage=='dtype':state[NAME+'.out.weight']=state[NAME+'.out.weight'].bfloat16()
    else:state[NAME+'.out.weight']=torch.full_like(state[NAME+'.out.weight'],float('nan'))
    path=tmp_path/'bad.safetensors';save_file(state,str(path),metadata=metadata)
    with pytest.raises((ValueError,RuntimeError)):load_transformer(path,dtype=torch.bfloat16)


@pytest.mark.parametrize('mixed',[False,True])
@pytest.mark.parametrize('packed',[False,True])
def test_bf16_full_training_owns_fp32_global_parameters(tmp_path,mixed,packed):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_control_training_test import dataset,train
    from core.training.full_parameter_trainer import FullParameterTrainer
    source(tmp_path,'native',packed=packed)
    trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='bf16',training_dtype='bf16',output_dtype='bf16',vae_dtype='fp32',mixed_precision=mixed,
        train_config=dict(OPTIONS,seed=17,full_finetune_dequantize_int8_base=packed))
    module=getattr(trainer.transformer,NAME)
    train(trainer,dataset(tmp_path),total_steps=2)
    owned={id(p) for group in trainer.optimizer.param_groups for p in group['params']}
    assert all(p.dtype==torch.float32 and id(p) in owned for p in module.parameters())
    assert module.out.weight.count_nonzero()>0
    restored=load_transformer(next(trainer.output_dir.glob('*step_000002.safetensors')),dtype=torch.bfloat16)
    for key,value in module.state_dict().items():assert torch.equal(value,getattr(restored,NAME).state_dict()[key])


def test_native_preview_and_cancel_restore_global_weights(tmp_path,monkeypatch):
    import moss_image_training_public_test as shared
    original=shared.saved_components;modules=[]
    def source(root):
        parts=original(root);model=parts['transformer']
        configure_training(SimpleNamespace(transformer=model,config=OPTIONS))
        with torch.no_grad():getattr(model,NAME).out.weight.normal_(std=.01)
        modules.append(getattr(model,NAME));return parts
    monkeypatch.setattr(shared,'saved_components',source)
    shared.test_native_preview_restores_rng_modes_devices_on_success_and_cancel(tmp_path)
    assert modules and all(torch.isfinite(p).all() for p in modules[0].parameters())


@pytest.mark.parametrize('damage',['missing','rank','disabled'])
def test_changed_full_global_runtime_refuses_before_update(tmp_path,monkeypatch,damage):
    import shutil
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_loader_test import saved_components
    from moss_image_control_training_test import dataset,train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.training.ops import moss_image_ops as ops
    saved_components(tmp_path);data=dataset(tmp_path)
    def owner(folder,options,resume=None):
        return FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(folder),device='cpu',weight_dtype='fp32',
            training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=dict(seed=17,**options))
    baseline=owner(tmp_path/'baseline'/'run',OPTIONS)
    options=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=4)
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    changes=dict(OPTIONS)
    if damage=='missing':
        path=next(folder.glob('*_optimizer.pt'));state=torch.load(path,map_location='cpu',weights_only=False)
        state[RUNTIME_KEY]['recipe'].pop('partition_global');torch.save(state,path)
    else:changes.update(dit_partition_global_rank=8) if damage=='rank' else changes.update(dit_partition_global_adapter_enabled=False)
    def forbidden(*args,**kwargs):raise AssertionError('Changed global recipe reached training')
    monkeypatch.setattr(ops,'train_step',forbidden)
    with pytest.raises((ValueError,RuntimeError)):
        restored=owner(folder,changes,'latest');train(restored,data,'latest',**options)


@pytest.mark.parametrize('count',[2,4])
def test_replay_whole_model_and_summary_gradients_match_ordinary_tile_graph(count):
    import torch.nn.functional as F
    from core.models.moss_image.partition import execute,training_plan,Coordinates
    from moss_image_partition_test import owner
    torch.manual_seed(71);model=MOSSImageTransformer(**CONFIG).train();model.add_module(NAME,adapter());other=deepcopy(model)
    trainer=owner(model,dict(OPTIONS,dit_partition_fixed_count=count))
    x=torch.randn(2,8,3,5,requires_grad=True);y=x.detach().clone().requires_grad_()
    text=torch.randn(2,5,16,requires_grad=True);reference_text=text.detach().clone().requires_grad_()
    times=torch.tensor([200.,800.]);mask=torch.ones(2,5,dtype=torch.bool)
    actual=execute(trainer,x,times,text,mask)
    assert trainer._moss_partition_last_receipt['global_summary']==getattr(model,NAME).declaration()
    assert trainer._moss_partition_last_receipt['attention_scope']=='tile_joint_caption_with_full_canvas_summaries'
    expected=torch.zeros_like(y)
    for region in training_plan(trainer,y).regions:
        b,c=region.input,region.core;local=region.core_in_input
        prediction=other(y[...,b.top:b.bottom,b.left:b.right],times,reference_text,mask,
            partition=Coordinates(3,5,b),full_canvas=y).sample
        expected=expected+F.pad(prediction[...,local.top:local.bottom,local.left:local.right],(c.left,5-c.right,c.top,3-c.bottom))
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    actual.square().mean().backward();expected.square().mean().backward()
    torch.testing.assert_close(x.grad,y.grad,atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(text.grad,reference_text.grad,atol=2e-6,rtol=2e-5)
    for (name,a),(other_name,b) in zip(model.named_parameters(),other.named_parameters()):
        assert name==other_name;torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-5,msg=name)


def test_repa_and_guidance_full_continuation(tmp_path,monkeypatch):
    from moss_image_repa_test import stub_teacher,OPTIONS as REPA
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    stub_teacher(monkeypatch)
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',2,4,8,2,
        regularization_options=dict(OPTIONS,**REPA,guidance_loss_weight=.5,guidance_loss_mix_mode='blend',qwen_full_kv_query_chunk_tokens=3))


def test_full_live_qwen_and_global_continuation(tmp_path,monkeypatch):
    import moss_image_full_text_test as shared
    original=shared.owner
    monkeypatch.setattr(shared,'owner',lambda *args,**kwargs:original(*args,**dict(OPTIONS,**kwargs)))
    shared.test_full_text_optimizer_and_weights_continue(tmp_path,True,2,4,8,4)


def test_convrot_inference_export_keeps_full_global_state(tmp_path):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_control_training_test import dataset,train
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.models.moss_image.loader import load_components
    source(tmp_path,'native',packed=True)
    trainer=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(OPTIONS,seed=17,full_finetune_dequantize_int8_base=True))
    train(trainer,dataset(tmp_path),total_steps=1)
    path=next(trainer.output_dir.glob('*step_000001.safetensors'))
    result=export_moss_full_checkpoint(path,path.parent)
    output=result['path'] if isinstance(result,dict) else result
    loaded=load_components(output,torch_dtype=torch.float32)
    for key,value in getattr(trainer.transformer,NAME).state_dict().items():
        assert torch.equal(value,getattr(loaded['transformer'],NAME).state_dict()[key])


@pytest.mark.parametrize('zero_strength',[False,True])
def test_sampling_receipt_declares_global_application(zero_strength):
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.model import MOSSImageScheduler
    model=MOSSImageTransformer(**CONFIG).eval();model.add_module(NAME,adapter())
    receipt={};text=torch.randn(1,5,16)
    kwargs=dict(negative=None,negative_mask=None,height=32,width=48,steps=2,cfg=1.,
        generator=torch.Generator().manual_seed(17),uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,receipt=receipt)
    if zero_strength:kwargs.update(source=torch.zeros(1,8,2,3),strength=0.)
    result=sample_latents(model,MOSSImageScheduler(),text,None,**kwargs)
    assert result.shape==(1,8,2,3)
    assert receipt['global_summary']['declaration']==getattr(model,NAME).declaration()
    assert receipt['global_summary']['applied'] is not zero_strength



def test_sampling_receipt_clears_a_previous_global_branch():
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.model import MOSSImageScheduler
    model=MOSSImageTransformer(**CONFIG).eval();receipt={'global_summary':{'applied':True}}
    sample_latents(model,MOSSImageScheduler(),torch.randn(1,5,16),None,negative=None,negative_mask=None,
        height=32,width=48,steps=1,cfg=1.,generator=torch.Generator().manual_seed(17),uncond_skip_layers=[],
        slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,receipt=receipt)
    assert 'global_summary' not in receipt


@pytest.mark.parametrize('conflict',[False,True])
def test_public_legacy_global_aliases_normalize_before_full_preflight(tmp_path,conflict):
    from moss_image_loader_test import saved_components
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    saved_components(tmp_path)
    options={('qwen_'+key.removeprefix('dit_') if key.startswith('dit_partition_global_') else key):value for key,value in OPTIONS.items()}
    options.update(base_model_path=str(tmp_path/'base'),training_method='full_finetune')
    if conflict:
        with pytest.raises(ValidationError,match='conflicts'):
            TrainingRunCreateRequest(**dict(options,dit_partition_global_rank=8))
    else:
        request=TrainingRunCreateRequest(**options)
        assert request.dit_partition_global_adapter_enabled and request.dit_partition_global_rank==4 and request.dit_partition_global_tokens==3
        assert request.qwen_partition_global_adapter_enabled is True
        assert request.qwen_partition_global_rank==4 and request.qwen_partition_global_tokens==3
