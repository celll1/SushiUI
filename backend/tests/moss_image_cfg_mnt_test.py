"""MOSS per-MNT labels match independently encoded empty and positive captions."""
from copy import deepcopy
import shutil,json
import pytest
import torch
from core.models.moss_image.cfg_null import select_empty_condition
from moss_image_loader_test import saved_components
from moss_image_control_training_test import dataset,train
from moss_image_concept_training_test import owner


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('labels',[[False,False],[True,False],[False,True],[True,True]])
def test_selection_has_independent_row_and_gradient_oracle(dtype,labels):
    positive=torch.arange(24,dtype=dtype).reshape(2,3,4).requires_grad_()
    mask=torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool)
    empty=torch.full((1,5,4),7,dtype=dtype,requires_grad=True);empty_mask=torch.tensor([[1,1,1,1,0]],dtype=torch.bool)
    actual,actual_mask=select_empty_condition(positive,mask,torch.tensor(labels),(empty,empty_mask))
    expected_length=5 if any(labels) else 3
    assert actual.shape==(2,expected_length,4)
    for index,dropped in enumerate(labels):
        expected=empty[0] if dropped else positive[index]
        expected_mask=empty_mask[0] if dropped else mask[index]
        assert torch.equal(actual[index,:len(expected)],expected)
        assert torch.equal(actual_mask[index,:len(expected_mask)],expected_mask)
        assert not actual_mask[index,len(expected_mask):].any()
    actual.float().sum().backward()
    for index,dropped in enumerate(labels):assert torch.equal(positive.grad[index],torch.full_like(positive[index],0 if dropped else 1))
    assert empty.grad is None


@pytest.mark.parametrize('method,text,mode',[(method,text,mode)
    for method,text in [(method,text) for method in ('lora','full','relora','controlnet') for text in (False,True)]
    for mode in ['swap_onthefly','cpu_prefetch','pre_encoded_cache','onthefly_gpu'] if not text or mode=='onthefly_gpu'])
def test_actual_per_mnt_conditioning_and_resume(tmp_path,monkeypatch,method,text,mode,dtype='fp32',config_changes=None):
    from core.training.ops import moss_image_ops as ops
    from core.models.moss_image.conditioning import encode_prompts
    saved_components(tmp_path);data=dataset(tmp_path)
    config=dict(cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=True,**(config_changes or {}))
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,None,mode,text=text,dtype=dtype,config_changes=config)
    observed=[];labels=[];original=ops.train_step
    def record_mask(trainer):
        choose=trainer.cfg_drop_mask_for_mnt
        def mask(*args):
            result=choose(*args);labels.append(result.clone());return result
        trainer.cfg_drop_mask_for_mnt=mask
    record_mask(baseline)
    def observe(trainer,ctx):
        selected=labels[-1]
        with torch.enable_grad() if text else torch.no_grad():
            expected,mask=encode_prompts(trainer.text_encoder,trainer.tokenizer,
                ['' if dropped else 'a cat' for dropped in selected.tolist()],device='cpu',max_sequence_length=4096,requires_grad=text)
        length=expected.shape[1]
        assert torch.equal(mask,ctx.attention_mask[:,:length]) and not ctx.attention_mask[:,length:].any()
        torch.testing.assert_close(ctx.text_embeddings[:,:length],expected,atol=1e-6,rtol=1e-6)
        assert ctx.text_embeddings[:,length:].count_nonzero()==0
        observed.append((ctx.latents.detach().clone(),ctx.timesteps.detach().clone(),ctx.text_embeddings.detach().clone(),ctx.attention_mask.clone()))
        return original(trainer,ctx)
    monkeypatch.setattr(ops,'train_step',observe)
    options=dict(total_steps=6,batch_size=2,multi_noise_timesteps=3,gradient_accumulation_steps=1 if method=='relora' else 2,
        save_every_n_steps=3,text_encoding_mode=mode)
    train(baseline,data,**options)
    assert len(observed)==len(labels)==6
    assert len({tuple(value.tolist()) for value in labels})>1
    assert baseline.arch.training_runtime_recipe(baseline)['caption_null_per_mnt']['format']=='empty-caption-v1'
    expected=deepcopy(observed);expected_labels=deepcopy(labels)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.iterdir():
        if file.is_file() and 'step_000003' in file.name:shutil.copy2(file,destination/file.name)
    observed.clear();labels.clear()
    resumed=owner(tmp_path,destination,method,None,mode,'latest',text=text,dtype=dtype,config_changes=config);record_mask(resumed)
    train(resumed,data,'latest',**options)
    assert len(observed)==3
    for wanted,actual in zip(expected_labels[3:],labels):assert torch.equal(wanted,actual)
    for wanted,actual in zip(expected[3:],observed):
        for left,right in zip(wanted,actual):torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-6)
    for name in ('transformer','text_encoder','controlnet'):
        if not hasattr(baseline,name):continue
        for key,value in getattr(baseline,name).state_dict().items():torch.testing.assert_close(value,getattr(resumed,name).state_dict()[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('method,text',[('lora',False),('full',True),('controlnet',False)])
def test_bf16_per_mnt_conditioning(tmp_path,monkeypatch,method,text):
    test_actual_per_mnt_conditioning_and_resume(tmp_path,monkeypatch,method,text,'onthefly_gpu' if text else 'pre_encoded_cache',dtype='bf16')


@pytest.mark.parametrize('method,profile',[('lora','gated'),('full','hybrid'),('controlnet','parent')])
def test_equipped_per_mnt_conditioning(tmp_path,monkeypatch,method,profile):
    import sys
    from moss_image_training_public_test import package
    from moss_image_local_refiner_grid_test import topology
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from safetensors.torch import save_file
    def equipped(root):
        model=package(root);restore_topology(model,topology(model,profile))
        save_file(model.state_dict(),str(root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'),
            metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    monkeypatch.setattr(sys.modules[__name__],'saved_components',equipped)
    test_actual_per_mnt_conditioning_and_resume(tmp_path,monkeypatch,method,False,'swap_onthefly')


@pytest.mark.parametrize('method,text',[('lora',False),('relora',False),('controlnet',True)])
def test_packed_per_mnt_conditioning(tmp_path,monkeypatch,method,text):
    import sys
    from moss_image_relora_materialization_test import source
    monkeypatch.setattr(sys.modules[__name__],'saved_components',source)
    test_actual_per_mnt_conditioning_and_resume(tmp_path,monkeypatch,method,text,'onthefly_gpu' if text else 'pre_encoded_cache',
        config_changes={'full_finetune_dequantize_int8_base':True} if method=='relora' else None)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.int8,torch.int64,torch.bool])
def test_streaming_tensor_hash_keeps_legacy_bytes(dtype):
    import hashlib
    from core.models.moss_image.relora import tensor_digest
    value=torch.arange(24).reshape(4,6).to(dtype).T
    expected=hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    assert tensor_digest(value)==expected


def test_external_conditioner_cache_identity_tracks_actual_inputs(tmp_path):
    from core.models.moss_image.full_text import bind_frozen_conditioner
    saved_components(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run','lora',None,'pre_encoded_cache')
    first=trainer._text_conditioner_cache_signature
    assert first.startswith('moss-frozen-text:') and not hasattr(trainer,'_moss_frozen_text_recipe')
    key=trainer._text_cache_key('a cat')
    with torch.no_grad():next(trainer.text_encoder.parameters()).add_(.01)
    bind_frozen_conditioner(trainer);assert trainer._text_conditioner_cache_signature!=first
    assert trainer._text_cache_key('a cat')!=key
    second=trainer._text_conditioner_cache_signature
    trainer.text_encoder.config.text_config.rms_norm_eps*=2
    bind_frozen_conditioner(trainer);assert trainer._text_conditioner_cache_signature!=second
    second=trainer._text_conditioner_cache_signature
    file=tmp_path/'shared'/'tokenizer'/'tokenizer_config.json';value=json.loads(file.read_text(encoding='utf-8'))
    value['chat_template']='user user {{ messages[0]["content"] }} assistant';file.write_text(json.dumps(value),encoding='utf-8')
    bind_frozen_conditioner(trainer);assert trainer._text_conditioner_cache_signature!=second


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_per_mnt_flag_roundtrip(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=True,multi_noise_timesteps=3))


@pytest.mark.parametrize('bad',['labels','positive_mask','empty_mask','empty_width'])
def test_invalid_mnt_condition_shapes_refused(bad):
    values=torch.ones(2,3,4);mask=torch.ones(2,3,dtype=torch.bool);labels=torch.tensor([True,False])
    empty=torch.ones(1,2,4);empty_mask=torch.ones(2,dtype=torch.bool)
    if bad=='labels':labels=torch.ones(2)
    elif bad=='positive_mask':mask=mask.long()
    elif bad=='empty_mask':empty_mask.zero_()
    else:empty=torch.ones(1,2,5)
    with pytest.raises(ValueError):select_empty_condition(values,mask,labels,(empty,empty_mask))


@pytest.mark.parametrize('change',[dict(cfg_uncond_drop_per_mnt=False),dict(cfg_uncond_drop_rate=.2)])
def test_mnt_resume_rejects_changed_null_recipe(tmp_path,change):
    saved_components(tmp_path);data=dataset(tmp_path);settings=dict(cfg_uncond_drop_rate=.5,cfg_uncond_drop_per_mnt=True)
    initial=owner(tmp_path,tmp_path/'run','lora',None,'swap_onthefly',config_changes=settings)
    train(initial,data,total_steps=3,multi_noise_timesteps=3,save_every_n_steps=3)
    resumed=owner(tmp_path,initial.output_dir,'lora',None,'swap_onthefly','latest',config_changes={**settings,**change})
    with pytest.raises(ValueError):train(resumed,data,'latest',total_steps=6,multi_noise_timesteps=3,save_every_n_steps=3)



def test_outpaint_keeps_control_with_per_mnt_text_null(tmp_path,monkeypatch):
    test_actual_per_mnt_conditioning_and_resume(tmp_path,monkeypatch,'controlnet',False,'swap_onthefly',
        config_changes={'conditioning_mode':'outpaint'})


@pytest.mark.parametrize('method,text',[('lora',False),('full',True)])
def test_concept_exposures_with_per_mnt_null(tmp_path,monkeypatch,method,text):
    from moss_image_concept_training_test import test_real_concept_exposures_and_resume
    test_real_concept_exposures_and_resume(tmp_path,monkeypatch,method,'onthefly_gpu' if text else 'cpu_prefetch',True,
        text=text,config_changes={'cfg_uncond_drop_per_mnt':True})
