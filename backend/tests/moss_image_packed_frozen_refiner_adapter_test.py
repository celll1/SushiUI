"""Decoded ConvRot adapters retain frozen refiners and exact continuation."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from core.models.moss_image import frozen_refiner as policy
from core.models.moss_image.model import MOSSImageTransformer,load_transformer
from core.models.moss_image.execution import KEY,FORMAT
from core.models.common.convrot_int8_linear import materialize_convrot_linears
from core.models.moss_image.convrot_training import packed


def source(root,profile='native',dtype=torch.float32):
    from moss_image_reference_generation_test import equipped
    from moss_image_frozen_refiner_adapter_test import source as floating
    from core.models.moss_image.conversion import convert_shard
    parts=equipped(root)[0]
    config=dict(parts['transformer'].config);config={k:v for k,v in config.items() if not k.startswith('_')}
    config.update(dim=256,ffn_dim=256,num_heads=4,num_layers=4)
    folder=root/'base'/'transformer';path=folder/'diffusion_pytorch_model.safetensors'
    save_file(MOSSImageTransformer(**config).state_dict(),str(path))
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
    model=floating(root,profile,equipped=lambda root:(parts,))
    from core.models.moss_image.residual_unet import native_config
    config=native_config(model)
    with safe_open(str(path),framework='pt',device='cpu') as h:source_metadata=h.metadata()
    values=load_file(str(path));vae={k:v for k,v in values.items() if k.startswith('vae.')}
    save_file({k:v for k,v in values.items() if not k.startswith('vae.')},str(path),metadata=source_metadata)
    target=folder/'packed.safetensors'
    result=convert_shard(path,target,config,expected_keys=load_file(str(path)),provenance={'test':True})
    with safe_open(str(target),framework='pt',device='cpu') as h:metadata=h.metadata()
    metadata[KEY]=json.dumps(dict(format=FORMAT,targets=sorted(item['name'] for item in result['layers'])))
    save_file({**load_file(str(target)),**vae},str(path),metadata=metadata)
    return load_transformer(root/'base',dtype=dtype)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('controlled',[False,True])
def test_packed_frozen_refiner_independent_decoded_gradient_oracle(tmp_path,profile,dtype,algorithm,controlled):
    from moss_image_refiner_conditioning_test import lora_file,session,control_model,manual_refined
    actual=source(tmp_path,profile,dtype)
    reference=deepcopy(actual)
    from core.models.common.convrot_int8_linear import _DTYPE_CODES
    decoded={name:torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(layer.weight,layer.weight_scale.reshape(-1,1),layer.convrot_groupsize,_DTYPE_CODES[dtype]) for name,layer in packed(actual).items()}
    assert materialize_convrot_linears(reference,dtype)>0
    for name,weight in decoded.items():reference.get_submodule(name).weight.data.copy_(weight)
    del reference._moss_dit_execution
    path=lora_file(tmp_path,actual,algorithm);sessions=[]
    before={key:deepcopy(layer.state_dict()) for key,layer in packed(actual).items()}
    try:
        for model in (actual,reference):
            model.requires_grad_(False)
            policy.configure(SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit',latent_refiner_training_mode='base_only')))
            owner,part=session(model,path);sessions.append((owner,part))
            for owned in owner.state('transformer').owned:
                for parameter in owned.composite().get_branch(owned.branch_name).trainable_parameters():parameter.requires_grad_(True)
            model.train()
        actual.gradient_checkpointing=True
        control=control_model(actual) if controlled else None;other=deepcopy(control)
        x=torch.randn(2,8,4,6,dtype=dtype,requires_grad=True);t=torch.tensor([320.,760.],requires_grad=True)
        text=torch.randn(2,5,256,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
        values=[v.detach().clone().requires_grad_() for v in (x,t,text)]
        pixels=torch.rand(2,3,64,96) if controlled else None
        out=actual(x,t,text,mask,control=control,control_images=pixels).sample
        expected=manual_refined(reference,*values,mask,other,pixels)
        tol=2e-6 if dtype==torch.float32 else .012
        torch.testing.assert_close(out,expected,atol=tol,rtol=tol)
        out.float().square().mean().backward();expected.float().square().mean().backward()
        for a,b in zip((x,t,text),values):
            assert a.grad is not None and a.grad.abs().sum()>0
            torch.testing.assert_close(a.grad,b.grad,atol=tol,rtol=tol)
        grads={k:v.grad for k,v in reference.named_parameters() if v.requires_grad}
        for key,value in actual.named_parameters():
            if not value.requires_grad:continue
            if value.grad is None:assert grads[key] is None
            else:torch.testing.assert_close(value.grad,grads[key],atol=tol,rtol=tol,msg=key)
        if controlled:
            for a,b in zip(control.parameters(),other.parameters()):
                if a.grad is None:assert b.grad is None
                else:torch.testing.assert_close(a.grad,b.grad,atol=tol,rtol=tol)
        for name,layer in packed(actual).items():
            for key,value in before[name].items():assert torch.equal(value,layer.state_dict()[key])
        assert all(not p.requires_grad and p.grad is None for p in actual.latent_detail_refiner.parameters())
        policy.metadata(SimpleNamespace(transformer=actual))
    finally:
        for owner,part in sessions:owner.unload([part])


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('text',[False,True])
def test_actual_packed_frozen_refiner_reference_ema_pending_continuation(tmp_path,monkeypatch,method,profile,text,*,mode='auto'):
    import moss_image_reference_training_test as helper
    original_owner=helper.owner;seen=[]
    monkeypatch.setattr(helper,'equipped',lambda root:source(root,profile))
    def owner(*args,**kwargs):
        kwargs.update(latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit',
            full_finetune_dequantize_int8_base=method=='relora',qwen_convrot_training_forward=mode)
        trainer=original_owner(*args,**kwargs)
        seen.append((trainer,{key:deepcopy(layer.state_dict()) for key,layer in packed(trainer.transformer).items()},deepcopy(trainer.transformer.latent_detail_refiner.state_dict())))
        return trainer
    monkeypatch.setattr(helper,'owner',owner)
    helper.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,text,ema=True)
    for trainer,storage,branch in seen:
        assert storage or method=='relora'
        for name,layer in packed(trainer.transformer).items():
            for key,value in storage[name].items():assert torch.equal(value,layer.state_dict()[key])
        for key,value in branch.items():assert torch.equal(value,trainer.transformer.latent_detail_refiner.state_dict()[key])
        assert policy.metadata(trainer)
        frozen={id(p) for p in trainer.transformer.latent_detail_refiner.parameters()}
        assert frozen.isdisjoint(id(p) for group in trainer.optimizer.param_groups for p in group['params'])
        assert not any('latent_detail_refiner' in k for k in trainer.ema_shadow)

    if not text:
        from core.models.moss_image.lora import make_session,component
        from core.models.moss_image.topology_adapter import load_session
        from core.models.moss_image.control import MossImageControl
        from core.models.moss_image.control_global import bind
        from core.models.moss_image.vae_alignment import codec_contract
        trainer=seen[0][0];loaded=load_transformer(tmp_path/'base',dtype=torch.float32).eval()
        original={name:deepcopy(layer.state_dict()) for name,layer in packed(loaded).items()}
        trainer.transformer.eval()
        path=next(p for p in trainer.output_dir.glob('*step_000006.safetensors') if '_ema_' not in p.name)
        x=torch.randn(2,8,4,4);times=torch.tensor([230.,670.]);context=torch.randn(2,5,256)
        mask=torch.ones(2,5,dtype=torch.bool);pixels=torch.rand(2,3,64,64)
        session=None;part=component(loaded)
        if method=='controlnet':
            control=MossImageControl.load(path,loaded.config,topology=getattr(loaded,'_residual_unet_spec',None),codec_geometry=codec_contract(loaded));bind(control,loaded)
        else:
            session=make_session(lambda value:value,lambda *a:None)
            load_session(session,[dict(path=str(path),strength=1.)],loaded,part)
        try:
            with torch.no_grad():
                expected=trainer.transformer(x,times,context,mask,**(dict(control=trainer.controlnet,control_images=pixels) if method=='controlnet' else {})).sample
                actual=loaded(x,times,context,mask,**(dict(control=control,control_images=pixels) if method=='controlnet' else {})).sample
            torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
        finally:
            if session is not None:session.unload([part])
        assert set(packed(loaded))==set(original)
        for name,layer in packed(loaded).items():
            for key,value in original[name].items():assert torch.equal(value,layer.state_dict()[key])


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_explicit_dequant_packed_refiner_training_and_generation(tmp_path,monkeypatch,profile):
    test_actual_packed_frozen_refiner_reference_ema_pending_continuation(tmp_path,monkeypatch,'lora',profile,False,mode='dequant')


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_public_packed_frozen_refiner_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        extra_training_options=dict(latent_refiner='inherit',full_finetune_dequantize_int8_base=method=='relora'))


@pytest.mark.parametrize('damage',['missing','targets','force','storage','ownership'])
def test_packed_refiner_runtime_drift_refuses(tmp_path,damage):
    model=source(tmp_path);model.requires_grad_(False)
    policy.configure(SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit')))
    if damage=='missing':del model._moss_dit_execution
    elif damage=='targets':model._moss_dit_execution['targets'].pop()
    elif damage=='force':next(iter(packed(model).values()))._force_dequant=False
    elif damage=='storage':next(iter(packed(model).values())).weight_scale.requires_grad_(True)
    else:model.latent_detail_refiner.out.weight.requires_grad_(True)
    with pytest.raises(ValueError):policy.permitted(model)


@pytest.mark.parametrize('mode',['transient_bf16','cached_bf16','prefetch_bf16'])
def test_refiner_optimized_convrot_requires_explicit_bf16(mode):
    with pytest.raises(ValueError,match='BF16'):
        policy.validate_options(dict(latent_refiner='inherit',qwen_convrot_training_forward=mode,weight_dtype='fp32',training_dtype='fp32'))
