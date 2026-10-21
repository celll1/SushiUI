"""MOSS floating-base DoRA, magnitude persistence and packed-base boundaries."""
from pathlib import Path
from moss_image_vae_swap_test import trained_swap
import pytest
import torch
from moss_image_adapter_test import test_shared_adapter_update_save_generation_restore as roundtrip
from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation as continuation
from moss_image_generation_offload_test import (
    test_production_streaming_matches_resident_with_lora_control_and_cfg as streamed,
    test_streaming_cancellation_and_forward_error_restore_next_generation as cleanup)


@pytest.mark.parametrize('checkpointing',[False,True])
def test_dora_real_training_save_inference_and_unload(tmp_path,checkpointing):
    roundtrip(tmp_path,False,checkpointing,decompose=True)


@pytest.mark.parametrize('parent',[False,True])
@pytest.mark.parametrize('mnt,gas,total,step',[(1,1,2,1),(2,4,8,2)])
def test_dora_shared_resume_magnitude_optimizer_and_pending_gradients(tmp_path,monkeypatch,parent,mnt,gas,total,step):
    continuation(tmp_path,monkeypatch,'lora',mnt,gas,total,step,parent=parent,decompose=True)


@pytest.mark.parametrize('profile',['native','gated','parent','parent_hybrid'])
@pytest.mark.parametrize('operation',['txt','img','mask','out'])
def test_dora_control_and_streamed_production_operations(tmp_path,monkeypatch,profile,operation,cuda=False):
    streamed(tmp_path,monkeypatch,profile,operation,False,cuda=cuda,algorithm='dora')


@pytest.mark.parametrize('failure',['cancel','forward'])
def test_dora_failure_restores_following_run(tmp_path,monkeypatch,failure,cuda=False):
    cleanup(tmp_path,monkeypatch,failure,cuda=cuda,algorithm='dora')


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_cuda_dora_mutable_training_preview_and_resume(tmp_path,profile):
    if not torch.cuda.is_available():pytest.skip('actual CUDA required')
    from moss_image_block_offload_test import test_cuda_shared_training_preview_save_and_resume
    test_cuda_shared_training_preview_save_and_resume(tmp_path,'lora',profile,decompose=True)


@pytest.mark.parametrize('blocks',[0,3])
def test_public_dora_http_edit_and_yaml(tmp_path,monkeypatch,blocks):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',unet=bool(blocks),
        parent=bool(blocks),swapped_blocks=blocks,decompose=True)


@pytest.mark.parametrize('hybrid',[False,True])
def test_dora_structural_payloads_preview_reload_and_resume(tmp_path,monkeypatch,hybrid):
    if hybrid:
        from moss_image_hybrid_test import test_shared_hybrid_training_preview_save_reload_resume
        test_shared_hybrid_training_preview_save_reload_resume(tmp_path,monkeypatch,'lora',decompose=True)
    else:
        from moss_image_training_public_test import test_shared_unet_updates_samples_and_reload
        test_shared_unet_updates_samples_and_reload(tmp_path,'lora',decompose=True)


def test_packed_dora_refused_before_component_load(tmp_path,monkeypatch):
    from moss_image_adapter_test import base
    from core.models.moss_image import loader
    from core.training.lora_trainer import LoRATrainer
    base(tmp_path,True)
    def forbidden(*args,**kwargs):raise AssertionError('loaded weights before DoRA refusal')
    monkeypatch.setattr(loader,'load_components',forbidden)
    from api import routes
    from pydantic import ValidationError as RequestValidationError
    with pytest.raises(RequestValidationError,match='DoRA requires a floating base'):
        routes.TrainingRunCreateRequest(base_model_path=str(tmp_path/'packed.safetensors'),
            training_method='lora',weight_decompose=True)
    with pytest.raises(ValueError,match='DoRA requires a floating base'):
        LoRATrainer(model_path=str(tmp_path/'packed.safetensors'),output_dir=str(tmp_path/'run'),
            device='cpu',weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,
            weight_decompose=True,lora_rank=4,lora_alpha=4)


@pytest.mark.parametrize('method',['relora','full_finetune','controlnet'])
def test_dora_requires_lora_method_before_model_lookup(method):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='require LoRA training'):
        preflight_training(dict(weight_decompose=True,model_path='missing-base'),method=method)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_cuda_dora_low_precision_update_reload(tmp_path,dtype):
    from moss_image_lycoris_test import test_cuda_low_precision_adapter_update_and_reload
    test_cuda_low_precision_adapter_update_and_reload(tmp_path,'lora',False,dtype,decompose=True)


def test_packed_generation_dora_target_refused_before_prompt_encoding(tmp_path,monkeypatch):
    from safetensors.torch import save_file
    from moss_image_generation_offload_test import install,request,generate,assert_restored
    from core.models.moss_image.lora import flatten_to_key
    owner=install(tmp_path,'packed');model=owner.moss_image_components['transformer']
    target=model.layers[2].proj['q'];stem=flatten_to_key('layers.2.proj.q')
    path=tmp_path/'invalid-quantized-dora.safetensors'
    save_file({stem+'.lora_down.weight':torch.randn(2,target.in_features),
        stem+'.lora_up.weight':torch.randn(target.out_features,2),
        stem+'.dora_scale':torch.ones(target.out_features)},str(path),metadata={'model_type':'moss_image'})
    owner.device='cpu'
    before={key:value.clone() for key,value in model.state_dict().items()}
    hooks=[(len(layer._forward_pre_hooks),len(layer._forward_hooks)) for layer in model.layers]
    def forbidden(*args,**kwargs):raise AssertionError('encoded prompt before packed DoRA refusal')
    monkeypatch.setattr(owner.moss_image_components['text_encoder'],'forward',forbidden)
    with pytest.raises(Exception,match='weight-decomposed adapter|quantized base'):
        generate(owner,'txt',request('txt',dict(loras=[dict(path=str(path),strength=1.)]),enabled=False,pinned=False))
    assert_restored(owner,before,hooks)


def test_dora_catalog_and_mixed_stack(tmp_path):
    from moss_image_lycoris_test import (
        test_catalog_preserves_extended_family_architecture_and_blocks,
        test_mixed_family_stack_strength_steps_and_unload)
    first=tmp_path/'catalog';first.mkdir()
    test_catalog_preserves_extended_family_architecture_and_blocks(first,'lora',decompose=True)
    second=tmp_path/'stack';second.mkdir()
    test_mixed_family_stack_strength_steps_and_unload(second,False,decompose=True)



@pytest.mark.parametrize('failure',['ordinary','missing_magnitude','wrong_shape','nan_magnitude','inf_magnitude','nan_factor','overflow_magnitude'])
def test_dora_resume_refuses_scope_or_magnitude_changes_atomically(tmp_path,failure,algorithm="lora"):
    from safetensors import safe_open
    from safetensors.torch import save_file,load_file
    from moss_image_loader_test import saved_components
    from core.training.lora_trainer import LoRATrainer
    saved_components(tmp_path)
    options=dict(model_path=str(tmp_path/'base'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',mixed_precision=False,attention_backend='native',lora_rank=2,lora_alpha=2,adapter_algorithm=algorithm)
    owner=LoRATrainer(**options,output_dir=str(tmp_path/'source'),weight_decompose=True)
    path=tmp_path/'source.safetensors';owner.adapter.save_checkpoint(owner.lora_layers,1,0,path)
    values=load_file(str(path))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    key=next(key for key in values if key.endswith('.dora_scale'))
    if failure=='missing_magnitude':values.pop(key)
    elif failure=='wrong_shape':values[key]=torch.zeros(values[key].numel()+1)
    elif failure=='nan_magnitude':values[key].fill_(float('nan'))
    elif failure=='inf_magnitude':values[key].fill_(float('inf'))
    elif failure=='nan_factor':values[next(key for key in values if not key.endswith(('.alpha','.dora_scale')))].fill_(float('nan'))
    elif failure=='overflow_magnitude':values[key].fill_(torch.finfo(torch.float32).max)
    if failure!='ordinary':save_file(values,str(path),metadata=metadata)
    target=LoRATrainer(**options,output_dir=str(tmp_path/'target'),weight_decompose=failure!='ordinary',lora_dtype=torch.float16 if failure=='overflow_magnitude' else torch.float32)
    before={name:{key:value.clone() for key,value in layer.branch_tensors().items()} for name,layer in target.lora_layers.items()}
    with pytest.raises(ValueError,match='scope|shape|non-finite|cannot be prepared'):
        target.load_checkpoint(str(path))
    assert all(torch.equal(value,target.lora_layers[name].branch_tensors()[key])
        for name,tensors in before.items() for key,value in tensors.items())


def test_dora_inherits_floating_swapped_codec_for_training_and_generation(trained_swap,tmp_path):
    from moss_image_vae_swap_test import test_inherited_codec_adapter_training_and_generation
    test_inherited_codec_adapter_training_and_generation(trained_swap,tmp_path,'lora',decompose=True)

