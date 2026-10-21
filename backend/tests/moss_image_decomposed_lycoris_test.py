"""MOSS dense DoHa/DoKr use the common algebra, codec and training gates."""
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from core.adapters import capability
from core.adapters.reference import adapter_delta_weight,dora_effective_delta_weight
from core.models.moss_image.model import MOSSImageTransformer
from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
from moss_image_native_test import CONFIG


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('checkpointing',[False,True])
def test_dense_decomposed_real_update_save_generation_and_restore(tmp_path,algorithm,checkpointing):
    from moss_image_adapter_test import test_shared_adapter_update_save_generation_restore
    test_shared_adapter_update_save_generation_restore(tmp_path,False,checkpointing,algorithm=algorithm,decompose=True)


@pytest.mark.parametrize('algorithm,options',[('loha',{}),('lokr',{}),('lokr',dict(factor=2,decompose_both=True))])
@pytest.mark.parametrize('strength',[0.,.3,1.,-.6])
def test_dense_decomposed_layers_match_independent_oracle(algorithm,options,strength):
    torch.manual_seed(912)
    model=MOSSImageTransformer(**CONFIG).requires_grad_(False)
    owner=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,unet_lr=.001,config={},
        adapter_algorithm=algorithm,adapter_config=options,weight_decompose=True)
    adapter=MossImageLoRAAdapter(owner,2,3,lora_dtype=torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    for layer in layers.values():
        with torch.no_grad():
            for p in layer.trainable_parameters():p.normal_(std=.07)
        tensors=layer.branch_tensors();x=torch.randn(2,layer.original_module.in_features)
        delta=adapter_delta_weight(algorithm,tensors,rank=layer.rank,alpha=layer.alpha)
        dense=dora_effective_delta_weight(layer.original_module.weight,delta,tensors['dora_scale'],strength=strength)
        layer.strength=strength;actual=layer.forward_delta(x);expected=F.linear(x,dense)
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
        if strength:
            parameters=list(layer.trainable_parameters())
            a=torch.autograd.grad(actual.square().mean(),parameters,retain_graph=True)
            b=torch.autograd.grad(expected.square().mean(),parameters)
            for left,right in zip(a,b):torch.testing.assert_close(left,right,atol=3e-6,rtol=3e-6)


@pytest.mark.parametrize('axis',[capability.AXIS_GENERATION,capability.AXIS_TRAINING])
def test_moss_exposes_all_six_pairs_without_opening_other_architectures(axis):
    assert capability.declared_pairs('moss_image',axis=axis)==frozenset(capability.ADAPTER_PAIRS)
    for name in ('zimage','lens','anima','sdxl'):
        assert ('loha',True) not in capability.declared_pairs(name,axis=axis)
        assert ('lokr',True) not in capability.declared_pairs(name,axis=axis)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,2,1),(2,4,8,2)])
def test_decomposed_real_optimizer_and_pending_continuation(tmp_path,monkeypatch,algorithm,parent,mnt,gas,total,step):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',mnt,gas,total,step,parent=parent,algorithm=algorithm,decompose=True)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('profile',['gated','hybrid'])
@pytest.mark.parametrize('dtype',['fp32','bf16'])
def test_decomposed_native_structural_initialization_ema_and_reload(tmp_path,algorithm,profile,dtype):
    from moss_image_native_structural_adapter_test import test_native_structural_algebras_precision_and_pending_continuation
    test_native_structural_algebras_precision_and_pending_continuation(tmp_path,profile,False,algorithm,True,dtype,'fp32')


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('wanted',[('caption',),('qwen_language',),('qwen_visual',),('caption','qwen_language'),('caption','qwen_visual'),('qwen_language','qwen_visual')])
def test_decomposed_control_bf16_partial_three_component_ownership(tmp_path,algorithm,profile,wanted):
    from moss_image_control_partial_visual_test import test_visual_partial_bf16_cold_prediction_and_ownership
    test_visual_partial_bf16_cold_prediction_and_ownership(tmp_path,profile,False,wanted,algorithm,decompose=True)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('precision',['fp32','bf16'])
def test_decomposed_visual_targets_keep_packed_complement_frozen(tmp_path,algorithm,packed,precision):
    from moss_image_vision_adapters_test import test_visual_generation_matches_training_and_restores_base
    test_visual_generation_matches_training_and_restores_base(tmp_path,algorithm,True,packed,precision)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('method',['lora','controlnet'])
def test_decomposed_public_api_create_edit_and_yaml(tmp_path,monkeypatch,algorithm,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,algorithm=algorithm,decompose=True,
        extra_training_options=dict(train_adapter=True) if method=='controlnet' else None)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('failure',['ordinary','missing_magnitude','wrong_shape','nan_magnitude','inf_magnitude','nan_factor','overflow_magnitude'])
def test_decomposed_malformed_resume_does_not_mutate_owners(tmp_path,algorithm,failure):
    from moss_image_dora_test import test_dora_resume_refuses_scope_or_magnitude_changes_atomically
    test_dora_resume_refuses_scope_or_magnitude_changes_atomically(tmp_path,failure,algorithm=algorithm)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('limit',[0,2])
def test_decomposed_mutable_cpu_transfers_preserve_updates(monkeypatch,algorithm,profile,limit):
    import moss_image_block_offload_test as shared
    original=shared.actual_model
    def model(kind):
        result=original(kind).requires_grad_(False)
        owner=SimpleNamespace(transformer=result,train_unet=True,train_text_encoder=False,unet_lr=.001,config={},
            adapter_algorithm=algorithm,weight_decompose=True)
        adapter=MossImageLoRAAdapter(owner,2,2,lora_dtype=torch.float32)
        layers={};adapter.apply_lora_to_unet(layers)
        return result
    monkeypatch.setattr(shared,'actual_model',model)
    shared.test_mutable_native_backward_matches_resident_and_preserves_masters(monkeypatch,profile,limit)


@pytest.mark.parametrize('family',['doha','dokr'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('operation',['txt','img','mask','out'])
def test_decomposed_streamed_generation_operations(tmp_path,monkeypatch,family,profile,operation):
    from moss_image_generation_offload_test import test_production_streaming_matches_resident_with_lora_control_and_cfg
    test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,profile,operation,False,algorithm=family)


@pytest.mark.parametrize('family',['doha','dokr'])
@pytest.mark.parametrize('failure',['cancel','forward'])
def test_decomposed_streamed_failure_restores_next_generation(tmp_path,monkeypatch,family,failure):
    from moss_image_generation_offload_test import test_streaming_cancellation_and_forward_error_restore_next_generation
    test_streaming_cancellation_and_forward_error_restore_next_generation(tmp_path,monkeypatch,failure,algorithm=family)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
def test_decomposed_packed_body_refuses_before_weights_load(tmp_path,monkeypatch,algorithm):
    from moss_image_adapter_test import base
    from core.models.moss_image import loader
    from core.training.lora_trainer import LoRATrainer
    from api.routes import TrainingRunCreateRequest
    from pydantic import ValidationError
    base(tmp_path,True)
    monkeypatch.setattr(loader,'load_components',lambda *a,**k:pytest.fail('Loaded packed weights before refusal'))
    with pytest.raises(ValidationError,match='requires a floating base'):
        TrainingRunCreateRequest(base_model_path=str(tmp_path/'packed.safetensors'),training_method='lora',adapter_algorithm=algorithm,weight_decompose=True)
    with pytest.raises(ValueError,match='requires a floating base'):
        LoRATrainer(model_path=str(tmp_path/'packed.safetensors'),output_dir=str(tmp_path/'run'),device='cpu',
            adapter_algorithm=algorithm,weight_decompose=True,weight_dtype='fp32',training_dtype='fp32',mixed_precision=False)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
@pytest.mark.parametrize('method',['relora','full_finetune','controlnet'])
def test_decomposed_wrong_method_refuses_before_lookup(algorithm,method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='require LoRA training'):
        preflight_training(dict(adapter_algorithm=algorithm,weight_decompose=True,model_path='missing-base'),method=method)


def test_decomposed_families_reach_public_schema():
    import asyncio,httpx
    from fastapi import FastAPI
    from api.schema_routes import router
    app=FastAPI();app.include_router(router,prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            response=await client.get('/api/v1/schema/arch-capabilities');assert response.status_code==200
            return response.json()
    entry=asyncio.run(request())['adapter_families']['moss_image']
    assert set(entry['supported'])==set(entry['trainable'])=={'lora','loha','lokr','dora','doha','dokr'}
    assert not entry['unsupported'] and not entry['untrainable'] and entry['training_block_swap_bare_parameters']


@pytest.mark.parametrize('algorithm',['loha','lokr'])
def test_decomposed_catalog_preserves_family_and_blocks(tmp_path,algorithm):
    from moss_image_lycoris_test import test_catalog_preserves_extended_family_architecture_and_blocks
    test_catalog_preserves_extended_family_architecture_and_blocks(tmp_path,algorithm,decompose=True)


@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('both',[False,True])
def test_dokr_factorization_options_train_save_and_reload(tmp_path,checkpointing,both):
    from moss_image_adapter_test import test_shared_adapter_update_save_generation_restore
    test_shared_adapter_update_save_generation_restore(tmp_path,False,checkpointing,algorithm='lokr',
        adapter_options=dict(factor=4,decompose_both=both),rank=1,decompose=True)


def test_all_six_families_stack_with_strength_windows_and_unload(tmp_path):
    from moss_image_lycoris_test import test_mixed_family_stack_strength_steps_and_unload
    test_mixed_family_stack_strength_steps_and_unload(tmp_path,False,
        families_override=(('doha',.8),('dokr',-.3),('dora',.5),('loha',.7),('lokr',-.4),('lora',.2)))


@pytest.mark.parametrize('algorithm,options',[('loha',{}),('lokr',{}),('lokr',dict(factor=4,decompose_both=False)),('lokr',dict(factor=4,decompose_both=True))])
def test_decomposed_fresh_training_updates_factors_and_magnitudes(algorithm,options):
    from moss_image_native_test import inputs
    torch.manual_seed(912)
    model=MOSSImageTransformer(**CONFIG).requires_grad_(False).train()
    owner=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,unet_lr=.01,config={},
        adapter_algorithm=algorithm,adapter_config=options,weight_decompose=True)
    adapter=MossImageLoRAAdapter(owner,1,1,lora_dtype=torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    before={name:{key:value.detach().clone() for key,value in layer.branch_tensors().items()} for name,layer in layers.items()}
    optimizer=torch.optim.AdamW(adapter.setup_trainable_parameters(layers))
    x,t,text=inputs()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True);model(x,t,text).sample.square().mean().backward();optimizer.step()
    assert any(not torch.equal(value,layers[name].branch_tensors()[key]) for name,tensors in before.items()
        for key,value in tensors.items() if key not in ('alpha','dora_scale'))
    assert any(not torch.equal(tensors['dora_scale'],layers[name].branch_tensors()['dora_scale']) for name,tensors in before.items())


@pytest.mark.parametrize('algorithm',['loha','lokr'])
def test_decomposed_packed_qwen_owned_targets_refuse(tmp_path,algorithm):
    from moss_image_loader_test import saved_components
    from moss_image_text_training_test import pack_text,owner
    saved_components(tmp_path);pack_text(tmp_path)
    with pytest.raises(ValueError,match='floating Qwen'):
        owner(tmp_path,tmp_path/'run',algorithm=algorithm,decompose=True)


@pytest.mark.parametrize('algorithm',['loha','lokr'])
def test_decomposed_quantized_generation_target_refuses_before_prompt(tmp_path,monkeypatch,algorithm):
    from safetensors.torch import save_file
    from core.adapters.spec import AdapterSpec
    from moss_image_generation_offload_test import install,request,generate,assert_restored
    from core.models.moss_image.lora import flatten_to_key
    manager=install(tmp_path,'packed');model=manager.moss_image_components['transformer']
    target=model.layers[2].proj['q'];stem=flatten_to_key('layers.2.proj.q')
    shadow=torch.nn.Linear(target.in_features,target.out_features,bias=False)
    owner=SimpleNamespace(transformer=model,adapter_algorithm=algorithm,weight_decompose=True,config={})
    adapter=MossImageLoRAAdapter(owner,2,2)
    branch=adapter.build_branch(shadow,stem)
    tensors={stem+'.'+key:value for key,value in branch.export_tensors().items()};tensors[stem+'.alpha']=torch.tensor(2.)
    path=tmp_path/'invalid-quantized.safetensors'
    save_file(tensors,str(path),metadata=dict(model_type='moss_image',**AdapterSpec(algorithm=algorithm,weight_decompose=True,rank=2,alpha=2).to_metadata()))
    manager.device='cpu';before={key:value.clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    monkeypatch.setattr(manager.moss_image_components['text_encoder'],'forward',lambda *a,**k:pytest.fail('Encoded before quantized decomposition refusal'))
    with pytest.raises(Exception,match='weight-decomposed adapter|quantized base'):
        generate(manager,'txt',request('txt',dict(loras=[dict(path=str(path),strength=1.)]),enabled=False,pinned=False))
    assert_restored(manager,before,hooks)


@pytest.mark.parametrize('algorithm,options',[('loha',{}),('lokr',{}),('lokr',dict(factor=4,decompose_both=True))])
def test_decomposed_checkpoint_metadata_records_pair_and_geometry(tmp_path,algorithm,options):
    from safetensors import safe_open
    from core.adapters.spec import AdapterSpec
    model=MOSSImageTransformer(**CONFIG).requires_grad_(False)
    owner=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,config={},
        adapter_algorithm=algorithm,adapter_config=options,weight_decompose=True)
    adapter=MossImageLoRAAdapter(owner,1,3,lora_dtype=torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    path=tmp_path/'metadata.safetensors';adapter.save_checkpoint(layers,2,0,path)
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        metadata=handle.metadata();keys=handle.keys()
    spec=AdapterSpec.from_metadata(metadata)
    assert spec.algorithm==algorithm and spec.weight_decompose and spec.rank==1 and spec.alpha==3
    assert spec.family==('doha' if algorithm=='loha' else 'dokr')
    assert metadata['sushi.adapter.weight_decompose']=='true' and metadata['sushi.adapter.schema_version']=='1'
    assert sum(key.endswith('.dora_scale') for key in keys)==len(layers)
    assert not any(key.endswith('.scalar') or '.original_module.' in key for key in keys)
    for key,value in options.items():assert spec.options[key]==value
