"""MOSS additive adapter training, real inference loaders, continuation and transfer."""
from pathlib import Path
import pytest
import torch
from moss_image_adapter_test import test_shared_adapter_update_save_generation_restore as roundtrip
from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation as continuation
from moss_image_generation_offload_test import (
    test_production_streaming_matches_resident_with_lora_control_and_cfg as streamed,
    test_streaming_cancellation_and_forward_error_restore_next_generation as cleanup)


@pytest.mark.parametrize("algorithm", ["loha", "lokr"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_real_adapter_training_and_inference_roundtrip(tmp_path, algorithm, packed, checkpointing):
    roundtrip(tmp_path, packed, checkpointing, algorithm=algorithm)


@pytest.mark.parametrize("algorithm", ["loha", "lokr"])
@pytest.mark.parametrize("parent", [False, True])
@pytest.mark.parametrize("mnt,gas,total,step", [(1,1,2,1), (2,4,8,2)])
def test_shared_trainer_resume_optimizer_rng_and_accumulated_gradients(tmp_path, monkeypatch, algorithm, parent, mnt, gas, total, step):
    continuation(tmp_path, monkeypatch, 'lora', mnt, gas, total, step, parent=parent, algorithm=algorithm)


@pytest.mark.parametrize("algorithm", ["loha", "lokr"])
@pytest.mark.parametrize("profile", ["native", "packed", "gated", "parent_hybrid"])
@pytest.mark.parametrize("operation", ["txt", "img", "mask", "out"])
def test_production_extended_adapters_streamed_operations(tmp_path, monkeypatch, algorithm, profile, operation, cuda=False):
    streamed(tmp_path, monkeypatch, profile, operation, False, cuda=cuda, algorithm=algorithm)


@pytest.mark.parametrize("algorithm", ["loha", "lokr"])
@pytest.mark.parametrize("failure", ["cancel", "forward"])
def test_extended_adapter_failure_restores_next_run(tmp_path, monkeypatch, algorithm, failure, cuda=False):
    cleanup(tmp_path, monkeypatch, failure, cuda=cuda, algorithm=algorithm)


@pytest.mark.parametrize("algorithm", ["loha", "lokr"])
@pytest.mark.parametrize("profile", ["native", "packed", "parent_hybrid"])
def test_cuda_extended_shared_mutable_training_preview_and_resume(tmp_path, algorithm, profile):
    if not torch.cuda.is_available():pytest.skip('actual CUDA required')
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,'lora',profile,algorithm=algorithm)


def test_capability_tables_are_the_training_preflight_authority(tmp_path):
    from core.adapters.capability import supported_pairs,trainable_pairs,block_swap_strands_branches
    from core.models.moss_image.training_options import preflight_training
    expected={('lora',False),('loha',False),('lokr',False),('lora',True),('loha',True),('lokr',True)}
    assert supported_pairs('moss_image')==trainable_pairs('moss_image')==expected
    assert not block_swap_strands_branches('moss_image')
    for algorithm in ('loha','lokr'):
        preflight_training({'adapter_algorithm':algorithm},method='lora')
        with pytest.raises(ValueError,match='require LoRA training'):
            preflight_training({'adapter_algorithm':algorithm},method='controlnet')
    for algorithm in ('loha','lokr'):
        preflight_training({'adapter_algorithm':algorithm,'weight_decompose':True},method='lora')
        with pytest.raises(ValueError,match='require LoRA training'):
            preflight_training({'adapter_algorithm':algorithm,'weight_decompose':True},method='controlnet')


@pytest.mark.parametrize("algorithm", ["loha", "lokr"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_low_precision_adapter_update_and_reload(tmp_path, algorithm, packed, dtype,decompose=False):
    if not torch.cuda.is_available():pytest.skip('actual CUDA required')
    from copy import deepcopy
    from types import SimpleNamespace
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.lora import make_session,component
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    from moss_image_adapter_test import base
    from moss_image_native_test import inputs
    base(tmp_path,packed)
    model=load_transformer(tmp_path/('packed.safetensors' if packed else 'native.safetensors'),dtype=dtype,device='cuda')
    model.requires_grad_(False).train()
    reference=deepcopy(model).eval()
    trainer=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,
        unet_lr=.3,config={},adapter_algorithm=algorithm,weight_decompose=decompose)
    adapter=MossImageLoRAAdapter(trainer,4,4,lora_dtype=torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    groups=adapter.setup_trainable_parameters(layers)
    optimizer=torch.optim.SGD(groups)
    # Nonzero factors expose low-precision direction errors above the rounding floor.
    with torch.no_grad():
        for layer in layers.values():
            for parameter in layer.trainable_parameters():parameter.normal_(std=.2)
    x,t,text=inputs();x=x.to('cuda',dtype);t=t.to('cuda');text=text.to('cuda',dtype)
    initial=reference(x,t,text).sample.detach()
    before=model(x,t,text).sample.detach()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss=model(x,t,text).sample.float().square().mean()
        loss.backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for group in groups for parameter in group['params'])
        optimizer.step()
    model.eval();updated=model(x,t,text).sample.detach()
    assert not torch.equal(updated,before)
    path=tmp_path/'trained.safetensors';adapter.save_checkpoint(layers,2,0,path)
    session=make_session(lambda value:value,lambda *args:None)
    slots=[component(reference)]
    assert session.load([{'path':str(path),'strength':1.}],slots).applied==len(layers)
    loaded=reference(x,t,text).sample.detach()
    for target in reference.modules():
        if hasattr(target,'get_branch'):
            for name in target.branch_names:
                assert all(value.dtype==torch.float32 for value in target.get_branch(name).branch_tensors().values())
    error=(loaded.float()-updated.float()).norm()/updated.float().norm().clamp_min(1e-8)
    assert error<.02, float(error)
    session.release()
    assert torch.equal(reference(x,t,text).sample,initial)


@pytest.mark.parametrize("algorithm,options", [("loha",{}),("lokr",{"factor":4,"decompose_both":True})])
@pytest.mark.parametrize("blocks", [0,3])
def test_public_training_http_and_yaml_preserve_algebra(tmp_path,monkeypatch,algorithm,options,blocks):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',unet=bool(blocks),parent=bool(blocks),
        swapped_blocks=blocks,algorithm=algorithm,adapter_options=options)


def test_unsupported_scalar_option_is_refused_before_loading():
    from core.models.moss_image.training_options import preflight_training
    for algorithm in ('loha','lokr'):
        with pytest.raises(ValueError,match='use_scalar'):
            preflight_training({'adapter_algorithm':algorithm,'adapter_config':{'use_scalar':True}},method='lora')


@pytest.mark.parametrize("algorithm", ["loha", "lokr"])
def test_legacy_swap_refusal_is_preserved(algorithm):
    from core.training.adapters.base_adapter import TrainingAdapterSpec,refuse_untrainable_algebra
    from core.adapters.capability import training_block_swap_moves_bare_parameters
    from core.training.arch.moss_image import MossImageArchHandler
    spec=TrainingAdapterSpec(algorithm=algorithm)
    assert not training_block_swap_moves_bare_parameters("krea2")
    assert training_block_swap_moves_bare_parameters("moss_image")
    with pytest.raises(ValueError,match='bare parameter'):
        refuse_untrainable_algebra(spec,MossImageArchHandler.adapter_capability,3)
    refuse_untrainable_algebra(spec,MossImageArchHandler.adapter_capability,3,
        architecture="moss_image")


@pytest.mark.parametrize("packed", [False,True])
@pytest.mark.parametrize("factor,decompose_both", [(-1,False),(-1,True),(4,False),(4,True)])
def test_lokr_factor_geometry_training_and_generation(tmp_path,packed,factor,decompose_both):
    roundtrip(tmp_path,packed,True,algorithm='lokr',rank=2,
        adapter_options={'factor':factor,'decompose_both':decompose_both})


@pytest.mark.parametrize("parent", [False,True])
def test_lokr_custom_factors_resume_with_pending_gradients(tmp_path,monkeypatch,parent):
    continuation(tmp_path,monkeypatch,'lora',2,4,8,2,parent=parent,algorithm='lokr',
        adapter_options={'factor':4,'decompose_both':True})


def test_served_capability_and_openapi_include_mutable_adapter_support():
    import asyncio,httpx,yaml
    from fastapi import FastAPI
    from api import routes
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    async def get():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            response=await client.get('/api/v1/schema/arch-capabilities')
            assert response.status_code==200,response.text
            return response.json()['adapter_families']
    families=asyncio.run(get())
    assert families['moss_image']['training_block_swap_bare_parameters'] is True
    assert set(families['moss_image']['trainable'])=={'lora','loha','lokr','dora','doha','dokr'}
    assert families['moss_image']['block_swap']['effect']=='offloaded'
    assert all(value['training_block_swap_bare_parameters'] is False for key,value in families.items() if key!='moss_image')
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8-sig'))
    schemas=spec['components']['schemas']
    assert any('training_block_swap_bare_parameters' in value.get('properties',{}) for value in schemas.values())



@pytest.mark.parametrize("algorithm", ["loha","lokr"])
@pytest.mark.parametrize("hybrid", [False,True])
def test_structural_payload_preview_reload_and_resume(tmp_path,monkeypatch,algorithm,hybrid):
    if hybrid:
        from moss_image_hybrid_test import test_shared_hybrid_training_preview_save_reload_resume
        test_shared_hybrid_training_preview_save_reload_resume(tmp_path,monkeypatch,'lora',algorithm=algorithm)
    else:
        from moss_image_training_public_test import test_shared_unet_updates_samples_and_reload
        test_shared_unet_updates_samples_and_reload(tmp_path,'lora',algorithm=algorithm)


@pytest.mark.parametrize("algorithm", ["loha","lokr"])
@pytest.mark.parametrize("packed", [False,True])
@pytest.mark.parametrize("factor_dtype", [torch.float32,torch.bfloat16])
def test_file_factor_precision_survives_lower_precision_base(tmp_path,algorithm,packed,factor_dtype):
    from types import SimpleNamespace
    from core.models.moss_image.model import load_transformer
    from core.models.moss_image.lora import make_session,component,flatten_to_key
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    from moss_image_adapter_test import base
    base(tmp_path,packed)
    model=load_transformer(tmp_path/('packed.safetensors' if packed else 'native.safetensors'),dtype=torch.bfloat16)
    model.requires_grad_(False)
    trainer=SimpleNamespace(transformer=model,adapter_algorithm=algorithm,train_unet=True,train_text_encoder=False,config={})
    adapter=MossImageLoRAAdapter(trainer,4,4,lora_dtype=factor_dtype)
    original=model.layers[0].proj['q'];stem=flatten_to_key('layers.0.proj.q')
    branch=adapter.build_branch(original,stem)
    with torch.no_grad():
        for name,parameter in branch.named_parameters():
            if not name.startswith('original_module.'):parameter.normal_(std=.2)
    values=torch.randn(2,3,original.in_features,dtype=torch.bfloat16)
    expected=branch.forward_delta(values).detach()
    path=tmp_path/'precision.safetensors';adapter.save_checkpoint({stem:branch},1,0,path)
    session=make_session(lambda value:value,lambda *args:None)
    assert session.load([{'path':str(path),'strength':1.}],[component(model)]).applied==1
    wrapped=model.layers[0].proj['q']
    actual=wrapped.get_branch(wrapped.branch_names[0])
    assert all(value.dtype==factor_dtype for key,value in actual.branch_tensors().items() if key!='alpha')
    torch.testing.assert_close(actual.forward_delta(values),expected,atol=0,rtol=0)
    session.release();assert model.layers[0].proj['q'] is original


@pytest.mark.parametrize("algorithm", ["loha","lokr"])
def test_catalog_preserves_extended_family_architecture_and_blocks(tmp_path,algorithm,decompose=False):
    from types import SimpleNamespace
    from core.extensions.lora_manager import LoRAManager
    from core.models.moss_image.model import MOSSImageTransformer
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    from moss_image_native_test import CONFIG
    model=MOSSImageTransformer(**CONFIG).requires_grad_(False)
    trainer=SimpleNamespace(transformer=model,adapter_algorithm=algorithm,train_unet=True,train_text_encoder=False,config={},weight_decompose=decompose)
    adapter=MossImageLoRAAdapter(trainer,4,4)
    layers={};adapter.apply_lora_to_unet(layers)
    path=tmp_path/'catalog.safetensors';adapter.save_checkpoint(layers,1,0,path)
    manager=LoRAManager(lora_dir=str(tmp_path));manager.seeded_dirs=[]
    entries=manager.get_available_loras(force_rescan=True)
    entry=next(item for item in entries if item['name']=='catalog.safetensors')
    from core.adapters.spec import FAMILY_NAMES
    assert entry['arch']=='moss_image' and entry['adapter_type']==FAMILY_NAMES[(algorithm,decompose)]
    assert entry['adapter_state']=='ok'
    blocks=manager.get_lora_layers(entry['path'])
    assert {'MMB00','MMB01','BASE'}<=set(blocks)


@pytest.mark.parametrize("packed", [False,True])
def test_mixed_family_stack_strength_steps_and_unload(tmp_path,packed,decompose=False,families_override=None):
    from types import SimpleNamespace
    from core.models.moss_image.lora import make_session,component,flatten_to_key
    from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
    from moss_image_adapter_test import base
    model=base(tmp_path,packed).requires_grad_(False)
    original=model.layers[0].proj['q'];stem=flatten_to_key('layers.0.proj.q')
    values=torch.randn(2,3,original.in_features)
    frozen={key:value.clone() for key,value in model.state_dict().items()}
    branches=[];configs=[]
    families=(('dora',.8),('loha',.7),('lokr',-.4),('lora',.2)) if decompose else (('loha',.7),('lokr',-.4),('lora',.2))
    if families_override is not None:families=families_override
    from core.adapters.spec import FAMILY_NAMES
    for index,(algorithm,strength) in enumerate(families):
        pair=next(pair for pair,name in FAMILY_NAMES.items() if name==algorithm)
        trainer=SimpleNamespace(transformer=model,adapter_algorithm=pair[0],weight_decompose=pair[1],train_unet=True,train_text_encoder=False,config={})
        adapter=MossImageLoRAAdapter(trainer,4,4)
        branch=adapter.build_branch(original,stem)
        with torch.no_grad():
            for parameter in branch.trainable_parameters():parameter.normal_(std=.2)
        branches.append((branch,strength))
        path=tmp_path/f'stack{index}.safetensors';adapter.save_checkpoint({stem:branch},1,0,path)
        configs.append(dict(path=str(path),strength=strength,step_range=[0,500] if index==0 else [0,1000]))
    session=make_session(lambda value:value,lambda *args:None)
    assert session.load(configs,[component(model)]).applied==len(configs)
    for index,selected in ((0,branches),(3,branches[1:])):
        session.set_step(index,4)
        delta=None
        for branch,strength in selected:
            item=branch.forward_delta(values)*strength
            delta=item if delta is None else delta+item
        torch.testing.assert_close(model.layers[0].proj['q'](values),original(values)+delta,atol=2e-6,rtol=2e-6)
    session.release()
    assert model.layers[0].proj['q'] is original
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in frozen.items())


@pytest.mark.parametrize("options", [dict(factor=value) for value in (0,-2,1.5,True,'4',None)]
    +[dict(decompose_both=value) for value in (1,'false',None,0)])
def test_invalid_lokr_options_refused_before_model_lookup(options):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='factor|decompose_both'):
        preflight_training(dict(adapter_algorithm='lokr',adapter_config=options,model_path='missing-base'),method='lora')
