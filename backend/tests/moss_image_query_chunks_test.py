"""MOSS full-context query chunks against dense attention and trainer oracles."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.attention import full_kv_attention,install_attention,validate_query_chunk,query_chunk_recipe
from core.models.moss_image.model import MOSSImageTransformer
from moss_image_native_test import CONFIG

OPTIONS=dict(qwen_full_kv_query_chunk_tokens=3)


@pytest.mark.parametrize('chunk',[1,3,8,100])
@pytest.mark.parametrize('mask_kind',['none','padding','padding2d','matrix','additive'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_dense_qkv_outputs_and_all_gradients(chunk,mask_kind,dtype):
    from core.attention import dispatch_attention,AttentionMode
    torch.manual_seed(71)
    data=[torch.randn(2,2,count,16,dtype=dtype,requires_grad=True) for count in (7,9,9)]
    reference=[value.detach().clone().requires_grad_() for value in data]
    mask=None
    if mask_kind=='padding':mask=torch.tensor([True]*7+[False]*2)[None,None,None,:]
    if mask_kind=='padding2d':mask=torch.tensor([[True]*7+[False]*2,[True]*5+[False]*4])
    if mask_kind=='matrix':
        mask=torch.rand(1,1,7,9)>.25;mask[...,0]=True
    if mask_kind=='additive':mask=torch.randn(2,1,7,9)*.2
    actual=full_kv_attention(*data,query_chunk_tokens=chunk,attn_mask=mask,backend='native',mode=AttentionMode.TRAINING)
    expected=dispatch_attention(*reference,layout='BHSD',attn_mask=mask,backend='native',mode=AttentionMode.TRAINING)
    tolerance=.02 if dtype==torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
    actual.float().square().mean().backward();expected.float().square().mean().backward()
    for a,b in zip(data,reference):torch.testing.assert_close(a.grad,b.grad,atol=2e-5 if dtype==torch.bfloat16 else 2e-7,rtol=.03 if dtype==torch.bfloat16 else 2e-5)


@pytest.mark.parametrize('checkpointing',[False,True])
@pytest.mark.parametrize('chunk',[1,4,100])
def test_native_variable_length_rope_outputs_inputs_and_every_parameter(checkpointing,chunk):
    torch.manual_seed(43);model=MOSSImageTransformer(**CONFIG).train();reference=deepcopy(model)
    if checkpointing:model.enable_gradient_checkpointing();reference.enable_gradient_checkpointing()
    install_attention(model,'native',training=True,query_chunk_tokens=chunk)
    install_attention(reference,'native',training=True)
    tensors=[torch.randn(2,8,4,6,requires_grad=True),torch.tensor([200.,800.]),torch.randn(2,7,16,requires_grad=True)]
    other=[value.detach().clone().requires_grad_(value.requires_grad) for value in tensors]
    mask=torch.tensor([[True,False,True,False,True,False,False],[True]*7])
    result=model(*tensors,mask).sample;expected=reference(*other,mask).sample
    torch.testing.assert_close(result,expected,atol=2e-6,rtol=2e-5)
    result.square().mean().backward();expected.square().mean().backward()
    for a,b in zip(tensors,other):torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-5)
    for a,b in zip(model.parameters(),reference.parameters()):torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-5)


@pytest.mark.parametrize('profile',['native','residual','gated','hybrid','parent_hybrid'])
def test_equipped_model_exact_full_context_outputs_and_gradients(tmp_path,profile):
    from moss_image_frozen_caption_relora_test import source
    from core.models.moss_image.model import load_transformer
    source(tmp_path,profile)
    model=load_transformer(tmp_path/'base',dtype=torch.float32).train()
    reference=load_transformer(tmp_path/'base',dtype=torch.float32).train()
    install_attention(model,'native',training=True,query_chunk_tokens=3);install_attention(reference,'native',training=True)
    image=torch.randn(1,8,4,6);time=torch.tensor([400.]);text=torch.randn(1,5,256);mask=torch.ones(1,5,dtype=torch.bool)
    actual=model(image,time,text,mask).sample;expected=reference(image,time,text,mask).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
    actual.square().mean().backward();expected.square().mean().backward()
    for (name,a),(other,b) in zip(model.named_parameters(),reference.named_parameters()):
        assert name==other;torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=4e-5,msg=name)


@pytest.mark.parametrize('chunk',[1,3])
def test_nag_applies_global_guidance_after_chunk_stitching(chunk):
    torch.manual_seed(81);model=MOSSImageTransformer(**CONFIG).eval();reference=deepcopy(model)
    install_attention(model,'native',training=False,query_chunk_tokens=chunk);install_attention(reference,'native',training=False)
    image=torch.randn(2,8,2,3);time=torch.tensor([400.,700.]);positive=torch.randn(2,5,16);negative=torch.randn(2,7,16)
    posmask=torch.tensor([[True]*3+[False]*2,[True]*5]);negmask=torch.tensor([[True]*7,[True]*2+[False]*5])
    nag=dict(negative=negative,mask=negmask,options=dict(scale=5.,tau=3.5,alpha=.25))
    with torch.no_grad():
        actual=model(image,time,positive,posmask,nag=nag).sample;expected=reference(image,time,positive,posmask,nag=nag).sample
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)


@pytest.mark.parametrize('value',[True,-1,1.5,'3'])
def test_invalid_query_count_refuses_before_weights(value):
    from core.models.moss_image.training_options import preflight_training
    with pytest.raises(ValueError,match='query chunk'):preflight_training(dict(qwen_full_kv_query_chunk_tokens=value),method='lora')


@pytest.mark.parametrize('method',['lora','full'])
@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,3,1),(2,4,8,2)])
def test_actual_native_trainer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,method,mnt,gas,total,checkpoint,
        regularization_options=OPTIONS)


@pytest.mark.parametrize('method',['lora','full'])
def test_actual_partition_continuation(tmp_path,monkeypatch,method):
    import moss_image_partition_test as shared
    original=shared.OPTIONS;monkeypatch.setattr(shared,'OPTIONS',dict(original,**OPTIONS))
    shared.test_partition_shared_trainer_continuation(tmp_path,monkeypatch,method,2,4,8,2)


def test_paired_control_continuation(tmp_path,monkeypatch):
    from moss_image_control_training_test import test_control_shared_dataset_and_continuation
    test_control_shared_dataset_and_continuation(tmp_path,monkeypatch,2,4,8,2,regularization_options=OPTIONS)


@pytest.mark.parametrize('mnt',[1,2])
def test_live_qwen_sigma_and_partition_labels(tmp_path,monkeypatch,mnt):
    import moss_image_sigma_null_test as shared
    monkeypatch.setattr(shared,'OPTIONS',dict(shared.OPTIONS,**OPTIONS))
    shared.test_actual_shared_draw_labels_and_conditioning(tmp_path,monkeypatch,'lora_live',mnt,True)


@pytest.mark.parametrize('checkpoint',[2,4])
def test_actual_relora_pending_and_postmerge_continuation(tmp_path,monkeypatch,checkpoint):
    from moss_image_relora_accumulation_test import test_actual_pending_and_postmerge_continuation
    test_actual_pending_and_postmerge_continuation(tmp_path,monkeypatch,'joint',2,3,checkpoint,extra=OPTIONS)


@pytest.mark.parametrize('method',['lora','full_finetune','relora','controlnet'])
def test_public_query_count_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,extra_training_options=OPTIONS)


def test_query_count_recipe_and_install_reset():
    from core.training.arch.moss_image import MossImageArchHandler
    from core.models.moss_image.relora import resume_recipe
    import json
    trainer=SimpleNamespace(config=OPTIONS,train_unet=True,transformer=SimpleNamespace(),relora_merge_every=2,
        relora_merge_unit='steps',restart_warmup_steps=1,optimizer_reset_strategy='full',optimizer_pruning_ratio=.5)
    assert MossImageArchHandler().training_runtime_recipe(trainer)['full_kv_query_chunks']==query_chunk_recipe(OPTIONS)
    assert json.loads(resume_recipe(trainer))['full_kv_query_chunks']==query_chunk_recipe(OPTIONS)
    assert query_chunk_recipe({}) is None
    model=MOSSImageTransformer(**CONFIG);install_attention(model,'native',training=True,query_chunk_tokens=3)
    assert all(layer._attention_query_chunk_tokens==3 for layer in model.layers)
    state=set(model.state_dict());install_attention(model,'native',training=False)
    assert all(layer._attention_query_chunk_tokens==0 for layer in model.layers) and set(model.state_dict())==state


@pytest.mark.parametrize('method',['lora','full'])
def test_partition_repa_projector_continuation(tmp_path,monkeypatch,method):
    import moss_image_partition_test as shared
    monkeypatch.setattr(shared,'OPTIONS',dict(shared.OPTIONS,**OPTIONS))
    shared.test_partition_real_repa_projector_continuation(tmp_path,monkeypatch,method)


@pytest.mark.parametrize('bad',[dict(is_causal=True),dict(dropout_p=.1),dict(attn_mask=torch.ones(1,1,3,9,dtype=torch.bool))])
def test_query_split_refuses_unsupported_attention_contract(bad):
    q=torch.randn(1,2,7,16);k=torch.randn(1,2,9,16)
    with pytest.raises(ValueError):full_kv_attention(q,k,k,query_chunk_tokens=2,backend='native',**bad)



def test_dispatch_slices_queries_and_preserves_all_caption_and_image_keys(monkeypatch):
    import core.attention as conduit
    original=conduit.dispatch_attention;calls=[]
    def record(q,k,v,**kwargs):
        calls.append((q.shape[-2],k.shape[-2],v.shape[-2]));return original(q,k,v,**kwargs)
    monkeypatch.setattr(conduit,'dispatch_attention',record)
    model=MOSSImageTransformer(**CONFIG).eval();install_attention(model,'native',training=False,query_chunk_tokens=3)
    with torch.no_grad():model(torch.randn(1,8,4,6),torch.tensor([400.]),torch.randn(1,5,16)).sample
    assert calls and all(q<=3 and k==v for q,k,v in calls)
    assert {k for q,k,v in calls}=={5,29}


@pytest.mark.parametrize('nag',[None,dict(nag_enable=True,nag_scale=5.,nag_tau=3.5,nag_alpha=.25)])
def test_preview_restores_modes_rng_and_cancellation(tmp_path,monkeypatch,nag):
    import moss_image_training_public_test as shared
    original=shared.saved_components
    def source(root):
        parts=original(root);install_attention(parts['transformer'],'native',training=True,query_chunk_tokens=3)
        return parts
    monkeypatch.setattr(shared,'saved_components',source)
    shared.test_native_preview_restores_rng_modes_devices_on_success_and_cancel(tmp_path,nag)


@pytest.mark.parametrize('checkpoint',[1,3])
@pytest.mark.parametrize('damage',['count','disabled','missing'])
def test_changed_query_recipe_refuses_before_step(tmp_path,monkeypatch,checkpoint,damage):
    import shutil
    from moss_image_control_training_test import dataset,train
    from moss_image_loader_test import saved_components
    from moss_image_relora_accumulation_test import owner
    from core.training.checkpoint_runtime import RUNTIME_KEY
    from core.training.ops import moss_image_ops as ops
    saved_components(tmp_path);data=dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run','joint',gas=3,every=2,extra=OPTIONS)
    options=dict(total_steps=6,num_epochs=6,multi_noise_timesteps=1,gradient_accumulation_steps=3,
        save_every_n_steps=1,text_encoding_mode='onthefly_gpu',max_step_saves_to_keep=20,max_optimizer_saves_to_keep=20)
    train(baseline,data,**options)
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in baseline.output_dir.glob(f'*step_{checkpoint:06d}*'):shutil.copy2(path,folder/path.name)
    changes=dict(OPTIONS)
    if damage=='missing':
        path=next(folder.glob('*_optimizer.pt'));state=torch.load(path,map_location='cpu',weights_only=False)
        state[RUNTIME_KEY]['recipe'].pop('full_kv_query_chunks');torch.save(state,path)
    else:changes['qwen_full_kv_query_chunk_tokens']=0 if damage=='disabled' else 5
    def forbidden(*args,**kwargs):raise AssertionError('Changed query-chunk recipe reached training')
    monkeypatch.setattr(ops,'train_step',forbidden)
    with pytest.raises(ValueError):
        restored=owner(tmp_path,folder,'joint',gas=3,every=2,extra=changes,resume='latest')
        train(restored,data,'latest',**options)


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('live',[False,True])
@pytest.mark.parametrize('mixed',[False,True])
def test_packed_bf16_sigma_partition_training(tmp_path,monkeypatch,packed,live,mixed):
    import moss_image_sigma_null_test as shared
    monkeypatch.setattr(shared,'OPTIONS',dict(shared.OPTIONS,**OPTIONS))
    shared.test_bf16_and_packed_sigma_conditioning(tmp_path,monkeypatch,packed,live,mixed)


@pytest.mark.parametrize('mnt,gas,total,checkpoint',[(1,1,4,2),(2,4,8,4)])
def test_full_qwen_language_continuation(tmp_path,monkeypatch,mnt,gas,total,checkpoint):
    import moss_image_full_text_test as shared
    original=shared.owner
    monkeypatch.setattr(shared,'owner',lambda *args,**kwargs:original(*args,**dict(OPTIONS,**kwargs)))
    shared.test_full_text_optimizer_and_weights_continue(tmp_path,True,mnt,gas,total,checkpoint)


@pytest.mark.parametrize('mode',['joint','refiner_only'])
def test_refiner_full_continuation(tmp_path,monkeypatch,mode):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    from moss_image_local_refiner_training_test import OPTIONS as REFINER
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',2,4,8,2,
        refiner_options=dict(REFINER,latent_refiner_training_mode=mode),regularization_options=OPTIONS)


def test_vae_swap_full_continuation(tmp_path,monkeypatch):
    from moss_image_trainer_test import test_shared_checkpoint_weight_and_optimizer_continuation
    test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'full',2,4,8,2,
        swap=True,regularization_options=OPTIONS)



def test_public_config_reaches_actual_training_attention(tmp_path,monkeypatch):
    import core.models.moss_image.attention as attention
    from moss_image_loader_test import saved_components
    from moss_image_control_training_test import dataset,train
    from core.training.lora_trainer import LoRATrainer
    saved_components(tmp_path)
    trainer=LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cpu',
        lora_rank=2,lora_alpha=2,weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',
        mixed_precision=False,attention_backend='native',train_config=dict(seed=17,**OPTIONS))
    original=attention.full_kv_attention;calls=[]
    def record(q,k,v,**kwargs):
        calls.append((kwargs['query_chunk_tokens'],q.shape[-2],k.shape[-2]))
        return original(q,k,v,**kwargs)
    monkeypatch.setattr(attention,'full_kv_attention',record)
    train(trainer,dataset(tmp_path),total_steps=1)
    assert calls and all(count==3 for count,q,k in calls) and any(k>3 for count,q,k in calls)
