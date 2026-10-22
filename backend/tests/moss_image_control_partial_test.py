"""A Control initializer can retain one conditioning component frozen."""
from copy import deepcopy
import json,shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from moss_image_frozen_caption_relora_test import source
from moss_image_control_training_test import dataset,train,owner as control_owner
from moss_image_control_bridge_test import owner as bridge_owner
from core.models.moss_image import control_conditioning as policy


def owner(root,folder,path,role,*,resume=None,algorithm='lora',decompose=False,extra=None,**constructor):
    config=dict(train_adapter=role=='caption',train_text_encoder=role=='qwen',adapter_lr=.0007,
        text_encoder_lr=.0003,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
        adapter_algorithm=algorithm,weight_decompose=decompose,gradient_checkpointing=True)
    config.update(extra or {})
    return control_owner(root,folder,resume,controlnet_pretrained_path=str(path),train_config=config,**constructor)


def seed(root,profile,algorithm='lora',decompose=False):
    source(root,profile);trainer=bridge_owner(root,root/'seed',qwen=True,algorithm=algorithm,decompose=decompose)
    train(trainer,dataset(root),total_steps=2)
    return next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('role',['caption','qwen'])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_partial_initializer_freezes_preserves_and_generates(tmp_path,profile,role,algorithm,decompose):
    from core.models.moss_image.control_text import export,KEY,BRIDGE_FORMAT,UPDATE,split
    path=seed(tmp_path,profile,algorithm,decompose)
    trainer=owner(tmp_path,tmp_path/'run',path,role,algorithm=algorithm,decompose=decompose)
    states=trainer.adapter.conditioning_components
    assert states==dict(caption='trainable' if role=='caption' else 'frozen',qwen_language='trainable' if role=='qwen' else 'frozen')
    layers=trainer.adapter.text_layers
    groups=trainer.setup_trainable_parameters();ids={id(p) for group in groups for p in group['params']}
    frozen_names=[name for name in layers if states[policy.component(name)]=='frozen']
    assert frozen_names
    for name in frozen_names:
        assert all(not p.requires_grad and id(p) not in ids for p in layers[name].trainable_parameters())
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(layers))
    train(trainer,dataset(tmp_path),total_steps=2)
    after=trainer.adapter.text_adapter.export_state_dict(layers)
    assert any(not torch.equal(value,after[key]) for key,value in before.items() if states[policy.component(key)]=='trainable')
    for key,value in before.items():
        if states[policy.component(key)]=='frozen':assert torch.equal(value,after[key]),key
    checkpoint=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    body=load_file(str(checkpoint));_,tensors=split(body,metadata)
    record=policy.read(metadata,tensors)
    assert metadata[KEY]==BRIDGE_FORMAT and metadata[UPDATE]=='mixed' and record['components']==states
    original=load_file(str(path))
    for key,value in tensors.items():
        if states[policy.component(key)]=='frozen':assert torch.equal(value,original[key]) and value.dtype==original[key].dtype
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from PIL import Image
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='partial',source_type='diffusers',source=str(tmp_path/'base'))
    def generate(explicit=None):
        request=params(width=64,height=64,steps=2,cfg_scale=1.,controlnet_images=[dict(model_path=str(checkpoint),image=Image.new('RGB',(64,64),(80,100,120)))],controlnets=[{}],loras=explicit or [])
        trace=[];manager.generate_txt2img(request,step_callback=lambda i,t,v:trace.append(v.clone()))
        return trace
    automatic=generate();manual=generate([dict(path=str(checkpoint),apply_to_unet=True)])
    assert all(torch.equal(a,b) for a,b in zip(automatic,manual))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('role',['caption','qwen'])
def test_partial_pending_ema_continues_without_seed(tmp_path,profile,role):
    from moss_image_schedule_free_test import same
    path=seed(tmp_path,profile);data=dataset(tmp_path)
    def make(folder,resume=None):return owner(tmp_path,folder,path,role,resume=resume,extra=dict(use_ema=True,ema_decay=.9,ema_update_every=1))
    baseline=make(tmp_path/'baseline'/'run');options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    train(baseline,data,**options);folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for item in baseline.output_dir.glob('*step_000002*'):shutil.copy2(item,folder/item.name)
    path.unlink();resumed=make(folder,'latest');train(resumed,data,'latest',**options)
    for left,right in ((baseline.transformer,resumed.transformer),(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet)):
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    assert not any('text_encoder.' in key for key in baseline.ema_shadow) if role=='caption' else not any('text_embedder.' in key for key in baseline.ema_shadow)
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=1e-6,rtol=1e-6)


@pytest.mark.parametrize('wanted',[('caption',),('qwen_language',),('qwen_visual',),('caption','qwen_language'),('caption','qwen_visual'),('qwen_language','qwen_visual')])
def test_visual_component_subsets_preserve_all_frozen_branches(tmp_path,wanted):
    import moss_image_reference_training_test as live
    from moss_image_vision_adapters_test import owner as visual_owner,run
    from core.models.moss_image.control_text import split,generation_configs
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    original=visual_owner(tmp_path,tmp_path/'seed','controlnet',language=True,train_adapter=True,adapter_lr=.0007,cfg_uncond_drop_rate=0.)
    run(original,data,total_steps=2);path=next(original.output_dir.glob('*step_000002.safetensors'))
    trainer=owner(tmp_path,tmp_path/'partial',path,'caption',extra=dict(train_adapter='caption' in wanted,
        train_text_encoder='qwen_language' in wanted,train_image_encoder='qwen_visual' in wanted,
        image_encoder_lr=.0007,use_reference_images=True,text_encoding_mode='onthefly_gpu',moss_image_max_sequence_length=128,cfg_uncond_drop_rate=0.))
    states=trainer.adapter.conditioning_components
    assert set(states)==set(policy.COMPONENTS)
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers))
    run(trainer,data,total_steps=2)
    after=trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers)
    assert any(not torch.equal(value,after[key]) for key,value in before.items() if policy.component(key) in wanted)
    for key,value in before.items():
        if policy.component(key) not in wanted:assert torch.equal(value,after[key]),key
    checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    _,tensors=split(load_file(str(checkpoint)),metadata);assert policy.read(metadata,tensors)['components']==states
    _,receipts=generation_configs([dict(model_path=str(checkpoint),strength=1.)],[],lambda value:value)
    assert receipts[0]['component_updates']==states


@pytest.mark.parametrize('mode',['swap_onthefly','onthefly_gpu','cpu_prefetch','pre_encoded_cache'])
def test_frozen_qwen_partial_uses_separate_stable_cache(tmp_path,monkeypatch,mode):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache,'get_cache_base_dir',lambda:str(tmp_path/'cache'))
    path=seed(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run',path,'caption')
    key=trainer._text_cache_key('a cat')
    train(trainer,dataset(tmp_path),total_steps=2,text_encoding_mode=mode)
    assert trainer._text_cache_key('a cat')==key
    assert not trainer.text_encoder.training
    if mode=='pre_encoded_cache':assert any((tmp_path/'cache').rglob(key+'*.pt'))


@pytest.mark.parametrize('damage',['frozen_tensor','missing_record','swapped_owner','wrong_mode','runtime_mutation'])
def test_partial_payload_or_resume_owner_cannot_silently_change(tmp_path,damage):
    from safetensors.torch import save_file
    from core.models.moss_image.control import MossImageControl
    path=seed(tmp_path,'native');trainer=owner(tmp_path,tmp_path/'run',path,'caption');train(trainer,dataset(tmp_path),total_steps=1)
    checkpoint=next(trainer.output_dir.glob('*lllite_step_000001.safetensors'))
    if damage=='swapped_owner':
        with pytest.raises(ValueError,match='ownership'):owner(tmp_path,tmp_path/'run',path,'qwen',resume='latest')
        return
    if damage=='runtime_mutation':
        layer=next(layer for name,layer in trainer.adapter.text_layers.items() if policy.component(name)=='qwen_language')
        with torch.no_grad():next(layer.trainable_parameters()).add_(.1)
        with pytest.raises(ValueError,match='runtime weights changed'):
            trainer.adapter.save_checkpoint(trainer.controlnet,2,0,tmp_path/'mutated.safetensors')
        assert not (tmp_path/'mutated.safetensors').exists()
        return
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    values=load_file(str(checkpoint))
    if damage=='frozen_tensor':
        key=next(key for key in values if key.startswith('lora_unet_text_encoder__') and not key.endswith('.alpha'));values[key].add_(.1)
    elif damage=='missing_record':metadata.pop(policy.KEY)
    else:metadata['moss_control_text_update']='trainable'
    broken=tmp_path/'broken.safetensors';save_file(values,str(broken),metadata=metadata)
    with pytest.raises(ValueError,match='ownership|payload|missing'):
        MossImageControl.load(broken,trainer.transformer.config)


@pytest.mark.parametrize('role',['caption','qwen'])
def test_mixed_initializer_can_start_fully_frozen_or_fully_trainable_new_run(tmp_path,role):
    path=seed(tmp_path,'native');partial=owner(tmp_path,tmp_path/'partial',path,role);train(partial,dataset(tmp_path),total_steps=1)
    checkpoint=next(partial.output_dir.glob('*lllite_step_000001.safetensors'))
    frozen=control_owner(tmp_path,tmp_path/'frozen',controlnet_pretrained_path=str(checkpoint),train_config=dict(train_adapter=False,train_text_encoder=False))
    assert frozen.adapter.frozen_text is not None and frozen.adapter.text_adapter is None
    train(frozen,dataset(tmp_path),total_steps=1)
    full=bridge_owner(tmp_path,tmp_path/'full',qwen=True,extra=dict(controlnet_pretrained_path=str(checkpoint)),controlnet_pretrained_path=str(checkpoint))
    assert full.adapter.conditioning_components is None
    train(full,dataset(tmp_path),total_steps=1)


@pytest.mark.parametrize('role',['caption','qwen'])
def test_partial_runtime_token_budget_cannot_change_on_resume(tmp_path,role):
    path=seed(tmp_path,'native');baseline=owner(tmp_path,tmp_path/'run',path,role);data=dataset(tmp_path)
    train(baseline,data,total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3)
    checkpoint=next(baseline.output_dir.glob('*lllite_step_000002.safetensors'))
    resumed=owner(tmp_path,tmp_path/'run',path,role,resume=str(checkpoint),extra=dict(moss_image_max_sequence_length=128))
    with pytest.raises(ValueError,match='conditioning ownership or settings'):
        train(resumed,data,str(checkpoint),total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3)


@pytest.mark.parametrize('role',['caption','qwen'])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_partial_public_api_yaml_and_runner(tmp_path,monkeypatch,role,algorithm,decompose):
    import moss_image_training_public_test as public
    path=seed(tmp_path,'native',algorithm,decompose);monkeypatch.setattr(public,'saved_components',lambda root:None)
    process,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'controlnet',algorithm=algorithm,decompose=decompose,
        extra_training_options=dict(controlnet_pretrained_path=str(path),lllite_rank=2,lllite_conditioning_channels=4,train_adapter=role=='caption',
            adapter_lr=.0007,train_text_encoder=role=='qwen',text_encoder_lr=.0003,lora_rank=2,lora_alpha=2,lora_dtype='fp32'),return_config=True)
    from core.training.train_runner import _control_conditioning_config
    from core.training.controlnet_trainer import ControlNetTrainer
    options=_control_conditioning_config(process['network'],config,process['model']['name_or_path']);control=process['network']['controlnet']
    trainer=ControlNetTrainer(model_path=process['model']['name_or_path'],output_dir=str(tmp_path/'api_cpu'),device='cpu',
        controlnet_type=control['type'],lllite_rank=control['lllite_rank'],lllite_conditioning_channels=control['lllite_conditioning_channels'],
        controlnet_pretrained_path=control['pretrained_path'],weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        text_encoder_lr=options['text_encoder_lr'],train_config=options)
    assert 'frozen' in trainer.adapter.conditioning_components.values()
    assert trainer.adapter.text_adapter.lora_rank==trainer.adapter.text_adapter.lora_alpha==2
    train(trainer,dataset(tmp_path),total_steps=1)


@pytest.mark.parametrize('role',['caption','qwen'])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
def test_frozen_factor_precision_is_independent_of_mutable_dtype(tmp_path,role,algorithm,decompose):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    path=seed(tmp_path,'native',algorithm,decompose)
    trainer=owner(tmp_path,tmp_path/'run',path,role,algorithm=algorithm,decompose=decompose,extra=dict(lora_dtype='bf16'))
    for name,layer in trainer.adapter.text_layers.items():
        if trainer.adapter.conditioning_components[policy.component(name)]=='frozen':
            assert all(p.dtype==torch.float32 for p in layer.trainable_parameters())
    train(trainer,dataset(tmp_path),total_steps=2)
    checkpoint=next(trainer.output_dir.glob('*lllite_step_000002.safetensors'))
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    def predict(model,text_encoder,tokenizer,control):
        model.eval();text_encoder.eval();control.eval()
        with torch.no_grad():
            text,mask=encode_prompts(text_encoder,tokenizer,['a cat'],device='cpu',max_sequence_length=128)
            return model(torch.linspace(-1,1,128).reshape(1,8,4,4),torch.tensor([400.]),text,encoder_attention_mask=mask,
                control=control,control_images=torch.zeros(1,3,64,64)).sample.detach()
    expected=predict(trainer.transformer,trainer.text_encoder,trainer.tokenizer,trainer.controlnet)
    session=make_session(lambda value:value,lambda *a:None)
    try:
        load_session(session,[dict(path=str(checkpoint))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        actual=predict(parts['transformer'],parts['text_encoder'],parts['tokenizer'],MossImageControl.load(checkpoint,parts['transformer'].config))
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    finally:session.release()


@pytest.mark.parametrize('role',['caption','qwen'])
def test_missing_mutable_component_starts_fresh_while_other_is_frozen(tmp_path,role):
    source(tmp_path,'native')
    original=bridge_owner(tmp_path,tmp_path/'seed',qwen=role=='caption',extra=dict(train_adapter=role!='caption'))
    train(original,dataset(tmp_path),total_steps=2);path=next(original.output_dir.glob('*lllite_step_000002.safetensors'))
    trainer=owner(tmp_path,tmp_path/'partial',path,role)
    before=deepcopy(trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers))
    train(trainer,dataset(tmp_path),total_steps=2)
    after=trainer.adapter.text_adapter.export_state_dict(trainer.adapter.text_layers)
    assert any(not torch.equal(value,after[key]) for key,value in before.items() if trainer.adapter.conditioning_components[policy.component(key)]=='trainable')


@pytest.mark.parametrize('role',['caption','qwen'])
def test_partial_schedule_free_keeps_frozen_payload_in_y_and_x(tmp_path,monkeypatch,role):
    from core.training.optimizer_factory import OptimizerFactory
    from moss_image_schedule_free_test import optimizer,same
    from core.models.moss_image.control_text import split
    from core.models.moss_image.schedule_free_export import evaluation_entry
    path=seed(tmp_path,'parent_hybrid');data=dataset(tmp_path)
    original=OptimizerFactory.create_optimizer
    def factory(**kw):
        if kw['optimizer_type']!='adamw8bit_ringbuffer':return original(**kw)
        return optimizer(monkeypatch,kw['params'],betas=kw['betas'],warmup_steps=kw['warmup_steps'],stochastic_rounding=kw['stochastic_rounding'])
    monkeypatch.setattr(OptimizerFactory,'create_optimizer',factory)
    def make(folder,resume=None):return owner(tmp_path,folder,path,role,resume=resume,optimizer_schedule_free=True,
        extra=dict(optimizer='adamw8bit_ringbuffer',optimizer_schedule_free=True))
    baseline=make(tmp_path/'baseline'/'run');options=dict(total_steps=6,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,optimizer_type='adamw8bit_ringbuffer')
    train(baseline,data,**options);folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for item in baseline.output_dir.glob('*step_000002*'):shutil.copy2(item,folder/item.name)
    path.unlink();resumed=make(folder,'latest');train(resumed,data,'latest',**options)
    same(baseline.optimizer.state_dict(),resumed.optimizer.state_dict())
    for left,right in ((baseline.transformer,resumed.transformer),(baseline.text_encoder,resumed.text_encoder),(baseline.controlnet,resumed.controlnet)):
        for key,value in left.state_dict().items():torch.testing.assert_close(value,right.state_dict()[key],atol=1e-6,rtol=1e-6)
    checkpoint=next(resumed.output_dir.glob('*lllite_step_000006.safetensors'));x=evaluation_entry(checkpoint)
    a,b=load_file(str(checkpoint)),load_file(str(x));states=resumed.adapter.conditioning_components
    with safe_open(str(x),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    _,payload=split(b,metadata);policy.read(metadata,payload)
    for key in payload:
        if states[policy.component(key)]=='frozen':assert torch.equal(a[key],b[key])


def test_decoder_rebind_keeps_partial_factors_and_latent_trajectory(tmp_path):
    from core.training.controlnet_trainer import ControlNetTrainer
    from moss_image_decoder_rebind_test import source as full_source,trained
    from core.models.moss_image.decoder_rebind import export_checkpoint
    from core.models.moss_image.decoder_adapter_rebind import export_adapter
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from PIL import Image
    checkpoint,_=full_source(tmp_path);vae,_=trained(tmp_path,checkpoint);target,_=export_checkpoint(checkpoint,vae,tmp_path/'target')
    def make(folder,initializer=None,qwen=True):
        return ControlNetTrainer(model_path=str(checkpoint),output_dir=str(folder),device='cpu',controlnet_type='lllite',
            lllite_rank=2,lllite_conditioning_channels=4,controlnet_pretrained_path=str(initializer) if initializer else None,
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            train_config=dict(seed=17,train_adapter=True,train_text_encoder=qwen,lora_rank=2,lora_alpha=2,lora_dtype='fp32',bucket_strategy='resize'))
    original=make(tmp_path/'seed');train(original,dataset(tmp_path),total_steps=2);seed_path=next(original.output_dir.glob('*lllite_step_000002.safetensors'))
    partial=make(tmp_path/'partial',seed_path,qwen=False);train(partial,dataset(tmp_path),total_steps=2)
    adapter=next(partial.output_dir.glob('*lllite_step_000002.safetensors'));rebound,_=export_adapter(checkpoint,target,adapter,tmp_path/'rebound')
    a,b=load_file(str(adapter)),load_file(str(rebound))
    assert a.keys()==b.keys() and all(torch.equal(value,b[key]) and value.dtype==b[key].dtype for key,value in a.items())
    def generate(model_path,path):
        manager=DiffusionPipelineManager();manager.device='cpu'
        manager._install_moss_image(load_components(model_path,torch_dtype=torch.float32),model_id='partial-rebind',source_type='safetensors',source=str(model_path))
        request=params(width=32,height=32,steps=2,cfg_scale=1.,controlnet_images=[dict(model_path=str(path),image=Image.new('RGB',(32,32),(80,100,120)))],controlnets=[{}])
        trace=[];manager.generate_txt2img(request,step_callback=lambda i,t,v:trace.append(v.clone()))
        assert 'component_updates' in request['moss_image_actual']['control_text_adapters'][0]
        return trace
    for a,b in zip(generate(checkpoint,adapter),generate(target,rebound)):torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
