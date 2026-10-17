"""Ungated residual body ReLoRA updates and continuation against native oracles."""
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import moss_image_relora_accumulation_test as accumulation
import moss_image_frozen_caption_relora_test as equipped
from moss_image_control_training_test import dataset,train


def assert_body_ownership(trainer):
    from core.training.adapters.base_adapter import LORA_COMPONENT_UNET
    assert trainer.train_unet and trainer.lora_layers
    assert all(hasattr(layer,'lora_down') and hasattr(layer,'lora_up') for layer in trainer.lora_layers.values())
    assert any(component==LORA_COMPONENT_UNET for component in trainer.adapter.lora_components.values())
    assert not hasattr(trainer.transformer,'rewiring_modules')
    assert not hasattr(trainer.transformer,'rewiring_preservation')


def assert_body_learned(trainer):
    from core.training.adapters.base_adapter import LORA_COMPONENT_UNET
    names=[name for name in trainer.lora_layers if trainer.adapter.lora_components[name]==LORA_COMPONENT_UNET]
    assert any(cycle[name][1].count_nonzero()>0 for cycle in trainer._moss_relora_history for name in names)


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['dit','joint'])
@pytest.mark.parametrize('mnt,gas,checkpoint',[(1,1,1),(2,3,2),(2,3,4)])
def test_residual_body_actual_continuation(tmp_path,monkeypatch,packed,role,mnt,gas,checkpoint):
    monkeypatch.setattr(accumulation,'saved_components',lambda root:equipped.source(root,'residual',packed=packed))
    original=accumulation.owner;owners=[]
    def owner(*args,**kwargs):
        trainer=original(*args,**kwargs);assert_body_ownership(trainer);owners.append(trainer);return trainer
    monkeypatch.setattr(accumulation,'owner',owner)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,role,mnt,gas,checkpoint,
        extra={'full_finetune_dequantize_int8_base':packed})
    assert len(owners)==2
    for trainer in owners:
        assert_body_learned(trainer)
        recipe=trainer.arch.training_runtime_recipe(trainer)['residual_body_relora']
        assert recipe['format']=='residual-body-relora-v1'
        assert recipe['base_sha256']==trainer._moss_relora_base_digest
        assert recipe['scope']==dict(train_unet=True,train_adapter=role=='joint')


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('role',['dit','joint'])
def test_residual_body_original_source_generation(tmp_path,monkeypatch,packed,role):
    monkeypatch.setattr(equipped,'assert_linear_ownership',assert_body_ownership)
    monkeypatch.setattr(equipped,'assert_caption_learned',assert_body_learned)
    equipped.test_frozen_caption_cumulative_inference_and_windows(tmp_path,'residual',packed,role)


@pytest.mark.parametrize('damage',['body','tokenizer','recipe'])
@pytest.mark.parametrize('checkpoint',[1,4])
def test_residual_body_resume_refuses_changed_sources(tmp_path,monkeypatch,damage,checkpoint):
    equipped.source(tmp_path,'residual')
    trainer=accumulation.owner(tmp_path,tmp_path/'baseline'/'run','dit',gas=3,every=2)
    data=dataset(tmp_path);options=dict(total_steps=6,multi_noise_timesteps=1,gradient_accumulation_steps=3,save_every_n_steps=1,
        max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20)
    train(trainer,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    files=list(trainer.output_dir.glob(f'*step_{checkpoint:06d}*'))
    assert files and any(file.name.endswith('_optimizer.pt') for file in files)
    for file in files:shutil.copy2(file,destination/file.name)
    if damage=='body':
        path=tmp_path/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
        with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
        values=load_file(str(path));key=next(key for key,value in values.items() if key.startswith('layers.') and value.is_floating_point())
        values[key].add_(.01)
        save_file(values,str(path),metadata=metadata)
    elif damage=='tokenizer':
        path=tmp_path/'shared'/'tokenizer'/'tokenizer_config.json';value=json.loads(path.read_text(encoding='utf-8'))
        value['chat_template']='user user {{ messages[0]["content"] }} assistant';path.write_text(json.dumps(value),encoding='utf-8')
    else:
        from core.training.checkpoint_runtime import RUNTIME_KEY
        path=next(destination.glob('*_optimizer.pt'));value=torch.load(path,map_location='cpu',weights_only=False)
        value[RUNTIME_KEY]['recipe'].pop('residual_body_relora');torch.save(value,path)
    from core.training.ops import moss_image_ops
    def forbidden(*args,**kwargs):raise AssertionError('changed sources must refuse before training')
    monkeypatch.setattr(moss_image_ops,'train_step',forbidden)
    with pytest.raises(ValueError):
        resumed=accumulation.owner(tmp_path,destination,'dit',gas=3,every=2,resume='latest')
        train(resumed,data,'latest',**dict(options,total_steps=9))


@pytest.mark.parametrize('profile',['gated','hybrid','parent_hybrid'])
def test_structural_body_payloads_still_refused(tmp_path,profile):
    from core.models.moss_image.training_options import preflight_training
    equipped.source(tmp_path,profile)
    with pytest.raises(ValueError,match='ReLoRA'):
        preflight_training(dict(base_model_path=str(tmp_path/'base'),train_unet=True,
            weight_dtype='fp32',lora_dtype='fp32',mixed_precision=False),method='relora')


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('text',[False,True])
def test_public_residual_body_relora_scope(tmp_path,monkeypatch,packed,text):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'equipped';equipped.source(root,'residual',packed=packed)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'relora',model_path_override=str(root/'base'),
        extra_training_options=dict(train_unet=True,train_adapter=text,train_text_encoder=text,
            full_finetune_dequantize_int8_base=packed,gradient_accumulation_steps=3,multi_noise_timesteps=2))


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_residual_body_dense_gradient_oracle(tmp_path,packed,checkpointing):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import iter_targets,flatten_to_key
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    from core.models.moss_image.full_text import align_cpu_storage
    from core.models.moss_image.attention import install_attention
    equipped.source(tmp_path,'residual',packed=packed)
    trainer=accumulation.owner(tmp_path,tmp_path/'run','dit',gas=1,
        extra={'full_finetune_dequantize_int8_base':packed,'gradient_checkpointing':checkpointing})
    model=trainer.transformer.train();align_cpu_storage(model)
    with torch.no_grad():
        for layer in trainer.lora_layers.values():layer.lora_up.weight.normal_(std=.02)
    reference=load_components(tmp_path/'base',torch_dtype=torch.float32)['transformer']
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from torch import nn
    for path,parent,slot,current in list(iter_targets(reference)):
        if flatten_to_key(path) not in trainer.lora_layers or not isinstance(current,ConvRotInt8Linear):continue
        holder=nn.Module();holder.add_module('target',current);materialize_convrot_linears(holder,torch.float32)
        if isinstance(parent,nn.ModuleDict):parent[slot]=holder.target
        else:setattr(parent,slot,holder.target)
    align_cpu_storage(reference)
    reference.requires_grad_(False).train();install_attention(reference,'native',training=True)
    overrides={};factors={}
    for path,parent,slot,layer in iter_targets(reference):
        name=flatten_to_key(path)
        if name not in trainer.lora_layers:continue
        live=trainer.lora_layers[name]
        down=live.lora_down.weight.detach().clone().requires_grad_();up=live.lora_up.weight.detach().clone().requires_grad_()
        overrides[path+'.weight']=layer.weight.detach()+up@down*live.scale;factors[name]=(down,up)
    image=torch.randn(2,8,4,4);time=torch.tensor([200.,600.]);text=torch.randn(2,5,256)
    mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool)
    actual=model(image,time,text,mask).sample
    expected=torch.func.functional_call(reference,overrides,(image,time,text,mask)).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    actual.square().sum().backward();expected.square().sum().backward()
    assert factors
    for name,(down,up) in factors.items():
        live=trainer.lora_layers[name]
        assert live.lora_up.weight.grad is not None and live.lora_up.weight.grad.abs().sum()>0
        torch.testing.assert_close(live.lora_down.weight.grad,down.grad,atol=1e-5,rtol=1e-4,msg=name+'.down')
        torch.testing.assert_close(live.lora_up.weight.grad,up.grad,atol=1e-5,rtol=1e-4,msg=name+'.up')


@pytest.mark.parametrize('packed',[False,True])
def test_null_caption_inherits_residual_body_ownership(tmp_path,monkeypatch,packed):
    monkeypatch.setattr(accumulation,'saved_components',lambda root:equipped.source(root,'residual',packed=packed))
    original=accumulation.owner;owners=[]
    def owner(*args,**kwargs):
        trainer=original(*args,**kwargs);assert_body_ownership(trainer);owners.append(trainer);return trainer
    monkeypatch.setattr(accumulation,'owner',owner)
    accumulation.test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'dit',2,3,4,
        extra={'full_finetune_dequantize_int8_base':packed,'train_adapter':None})
    from core.training.adapters.base_adapter import LORA_COMPONENT_ADAPTER
    for trainer in owners:
        assert LORA_COMPONENT_ADAPTER in trainer.adapter.lora_components.values()
        assert trainer.arch.training_runtime_recipe(trainer)['residual_body_relora']['scope']==dict(train_unet=True,train_adapter=True)
