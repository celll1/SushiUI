"""Native visual Linear adapters share algebra, optimizer ownership and sessions."""
from copy import deepcopy
import shutil
import pytest
import torch
from safetensors import safe_open
import moss_image_reference_training_test as live
from core.models.moss_image import vision_adapters as visual


def owner(root,folder,method='lora',*,language=False,body=False,precision='fp32',resume=None,algorithm='lora',decompose=False,**options):
    config=dict(seed=17,train_image_encoder=True,train_adapter=False,use_reference_images=True,
        text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',moss_image_max_sequence_length=128,
        gradient_checkpointing=True,cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=True,
        image_encoder_lr=.0007,lora_rank=2,lora_alpha=2,lora_dtype='fp32',adapter_algorithm=algorithm,weight_decompose=decompose)
    config.update(options)
    common=dict(model_path=str(root/'base'),output_dir=str(folder),device='cpu',weight_dtype=precision,training_dtype=precision,
        vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':
        from core.training.controlnet_trainer import ControlNetTrainer
        return ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,train_text_encoder=language)
    from core.training.lora_trainer import LoRATrainer
    return LoRATrainer(**common,train_unet=body,train_text_encoder=language,train_image_encoder=True,
        image_encoder_lr=.0007,lora_rank=2,lora_alpha=2,lora_dtype='fp32',adapter_algorithm=algorithm,weight_decompose=decompose)


def run(trainer,data,resume=None,**options):
    live.train(trainer,data,resume,text_encoding_mode='onthefly_gpu',use_reference_images=True,**options)


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('language',[False,True])
def test_visual_algorithms_update_only_owned_factors_and_reload(tmp_path,method,algorithm,decompose,language):
    live.equipped(tmp_path);trainer=owner(tmp_path,tmp_path/'run',method,language=language,algorithm=algorithm,decompose=decompose,cfg_uncond_drop_rate=0.)
    layers=trainer.lora_layers if method=='lora' else trainer.adapter.text_layers
    groups=trainer.adapter.arch_param_groups(layers) if method=='lora' else trainer.adapter.text_adapter.arch_param_groups(layers)
    assert next(group for group in groups if group['component']=='vision_encoder')['lr']==.0007
    owned={id(p) for group in groups for p in group['params']}
    frozen={name:p.detach().clone() for name,p in trainer.text_encoder.named_parameters() if id(p) not in owned}
    before={name:p.detach().clone() for name,p in trainer.text_encoder.named_parameters() if id(p) in owned}
    run(trainer,live.dataset(tmp_path),total_steps=2)
    assert any(not torch.equal(value,dict(trainer.text_encoder.named_parameters())[key]) for key,value in before.items() if key.startswith('visual.'))
    assert all(torch.equal(value,dict(trainer.text_encoder.named_parameters())[key]) for key,value in frozen.items())
    checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(checkpoint),framework='pt',device='cpu') as handle:
        record=visual.read(handle.metadata(),{key:handle.get_tensor(key) for key in handle.keys()})
    assert record and record['language']==language
    assert all(name.startswith('text_encoder.visual.') for name in record['targets'])


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('language',[False,True])
def test_visual_pending_continuation_and_ema(tmp_path,method,language):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    baseline=owner(tmp_path,tmp_path/'baseline'/'run',method,language=language,use_ema=True)
    options=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=1)
    run(baseline,data,**options)
    destination=tmp_path/'resumed'/'run';destination.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,destination/file.name)
    resumed=owner(tmp_path,destination,method,language=language,resume='latest',use_ema=True)
    run(resumed,data,'latest',**options)
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        for key,value in getattr(baseline,target).state_dict().items():
            torch.testing.assert_close(value,getattr(resumed,target).state_dict()[key],atol=2e-6,rtol=2e-6,msg=key)
    assert baseline.ema_shadow.keys()==resumed.ema_shadow.keys()
    for key,value in baseline.ema_shadow.items():torch.testing.assert_close(value,resumed.ema_shadow[key],atol=2e-6,rtol=2e-6)


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_visual_public_create_edit_yaml(tmp_path,monkeypatch,method):
    live.equipped(tmp_path)
    import moss_image_training_public_test as public
    monkeypatch.setattr(public,'saved_components',lambda root:None)
    _,config=public.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,
        extra_training_options=dict(use_reference_images=True,train_image_encoder=True,image_encoder_lr=.0007,text_encoding_mode='onthefly_gpu'),return_config=True)
    assert config['train_image_encoder'] and config['image_encoder_lr']==.0007


@pytest.mark.parametrize('algorithm,decompose',[('lora',False),('loha',False),('lokr',False),('lora',True)])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('precision',['fp32','bf16'])
def test_visual_generation_matches_training_and_restores_base(tmp_path,algorithm,decompose,packed,precision):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    if packed:
        from moss_image_text_training_test import pack_text
        pack_text(tmp_path)
        from moss_image_vision_training_test import pack_dit
        pack_dit(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',algorithm=algorithm,decompose=decompose,precision=precision,cfg_uncond_drop_rate=0.)
    run(trainer,data,total_steps=2)
    trainer.text_encoder.eval()
    from core.models.moss_image.reference_training import encode_item
    expected,mask=encode_item(trainer,data.items[0],data.unique_id,'a cat',requires_grad=False)
    checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
    from core.models.moss_image.loader import load_components
    parts=load_components(tmp_path/'base',torch_dtype=torch.bfloat16 if precision=='bf16' else torch.float32)
    before={target:deepcopy(parts[target].state_dict()) for target in ('transformer','text_encoder')}
    pointers={target:{name:p.data_ptr() for name,p in parts[target].named_parameters()} for target in before}
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.reference_processor import load
    from core.models.moss_image.reference_training import load_images
    processor,_=load(parts);images,_=load_images(data.items[0]['reference_images'])
    session=make_session(lambda path:path,lambda *args:None)
    try:
        load_session(session,[dict(path=str(checkpoint))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        session.set_step(0,2)
        actual,actual_mask=encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=128,
            reference_images=[images],processor=processor)
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
        assert torch.equal(actual_mask[0],mask)
    finally:session.release()
    for target,state in before.items():
        assert all(torch.equal(value,parts[target].state_dict()[key]) for key,value in state.items())
        assert pointers[target]=={name:p.data_ptr() for name,p in parts[target].named_parameters()}


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_visual_pipeline_generation_control_auto_text_and_cleanup(tmp_path,method):
    live.equipped(tmp_path);data=live.dataset(tmp_path);trainer=owner(tmp_path,tmp_path/'run',method,cfg_uncond_drop_rate=0.)
    run(trainer,data,total_steps=2);checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
    from core.models.moss_image.loader import load_components
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    from core.models.moss_image.reference_training import load_images
    images,_=load_images(data.items[0]['reference_images'])
    from PIL import Image
    with Image.open(data.items[0]['reference_images'][0]) as image:condition=image.convert('RGB')
    values=params(width=32,height=32,cfg_scale=1.,ref_images=images,moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]),
        **(dict(loras=[dict(path=str(checkpoint))]) if method=='lora' else dict(controlnets=[dict(model_path=str(checkpoint),strength=1.)])))
    if method=='controlnet':values['controlnet_images']=[dict(model_path=str(checkpoint),strength=1.,image=condition)]
    before={target:deepcopy(parts[target].state_dict()) for target in ('transformer','text_encoder')}
    result=manager_for(parts,tmp_path).generate_txt2img(values)
    assert result[0] and values['moss_image_actual']['visual_adapters']
    for target,state in before.items():assert all(torch.equal(value,parts[target].state_dict()[key]) for key,value in state.items())


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_visual_payload_null_dropout_leaves_factors_without_gradients(tmp_path,method):
    live.equipped(tmp_path);trainer=owner(tmp_path,tmp_path/'run',method,cfg_uncond_drop_rate=1.)
    layers=trainer.lora_layers if method=='lora' else trainer.adapter.text_layers
    before={name:deepcopy(layer.state_dict()) for name,layer in layers.items()}
    run(trainer,live.dataset(tmp_path),total_steps=2)
    for name,layer in layers.items():
        for key,value in before[name].items():assert torch.equal(value,layer.state_dict()[key])


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_frozen_visual_initialization_preserves_and_reexports_qwen(tmp_path,method,return_owner=False):
    live.equipped(tmp_path);data=live.dataset(tmp_path)
    source=owner(tmp_path,tmp_path/'source','lora',body=True,cfg_uncond_drop_rate=0.)
    run(source,data,total_steps=2);seed=next(source.output_dir.glob('*step_000002.safetensors'))
    if method=='lora':
        from core.training.lora_trainer import LoRATrainer
        derived=LoRATrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'derived'),device='cpu',
            train_unet=True,train_text_encoder=False,train_image_encoder=False,lora_rank=2,lora_alpha=2,
            weight_dtype='fp32',training_dtype='fp32',lora_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            train_config=dict(seed=17,train_adapter=False,use_reference_images=True,text_encoding_mode='onthefly_gpu',moss_image_max_sequence_length=128,
                moss_adapter_initialization_path=str(seed),gradient_checkpointing=True))
    else:
        # Control's native initializer carries Qwen payloads in its own archive.
        controlled=owner(tmp_path,tmp_path/'controlled','controlnet',cfg_uncond_drop_rate=0.)
        run(controlled,data,total_steps=2);seed=next(controlled.output_dir.glob('*step_000002.safetensors'))
        from core.training.controlnet_trainer import ControlNetTrainer
        derived=ControlNetTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'derived'),device='cpu',
            controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,controlnet_pretrained_path=str(seed),
            weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
            train_config=dict(seed=17,train_text_encoder=False,train_image_encoder=False,use_reference_images=True,
                text_encoding_mode='pre_encoded_cache',moss_image_max_sequence_length=128,gradient_checkpointing=True))
    before=deepcopy(derived.text_encoder.state_dict())
    live.train(derived,data,total_steps=4,text_encoding_mode='onthefly_gpu' if method=='lora' else 'pre_encoded_cache',use_reference_images=True)
    assert all(torch.equal(value,derived.text_encoder.state_dict()[key]) for key,value in before.items())
    artifact=next(derived.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(artifact),framework='pt',device='cpu') as handle:
        assert visual.read(handle.metadata(),{key:handle.get_tensor(key) for key in handle.keys()}) is not None
    if return_owner:return derived,data,seed


@pytest.mark.parametrize('damage',['marker','targets','shape','execution','cancel'])
def test_visual_generation_failure_unwinds_base(tmp_path,damage):
    from safetensors.torch import load_file,save_file
    import json
    live.equipped(tmp_path);trainer=owner(tmp_path,tmp_path/'run',cfg_uncond_drop_rate=0.)
    run(trainer,live.dataset(tmp_path),total_steps=2);path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    tensors=load_file(str(path))
    if damage=='marker':metadata.pop(visual.KEY)
    elif damage=='targets':
        record=json.loads(metadata[visual.KEY]);record['targets'].pop();metadata[visual.KEY]=json.dumps(record)
    elif damage=='shape':tensors[next(key for key in tensors if key.endswith('lora_down.weight'))]=torch.zeros(1,1)
    elif damage=='execution':
        record=json.loads(metadata[visual.KEY]);record['execution_targets']=['layers.99.proj.img_qkv'];metadata[visual.KEY]=json.dumps(record)
    if damage!='cancel':path=tmp_path/'bad.safetensors';save_file(tensors,str(path),metadata=metadata)
    from core.models.moss_image.loader import load_components
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    from moss_image_reference_generation_test import manager_for,images
    from moss_image_generation_backend_test import params
    states={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    pointers={name:{key:p.data_ptr() for key,p in parts[name].named_parameters()} for name in states}
    values=params(ref_images=images(),loras=[dict(path=str(path))],moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]))
    def cancel(*args):raise RuntimeError('late cancellation')
    with pytest.raises(Exception):manager_for(parts,tmp_path).generate_txt2img(values,progress_callback=cancel if damage=='cancel' else None)
    for name,state in states.items():
        assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())
        assert pointers[name]=={key:p.data_ptr() for key,p in parts[name].named_parameters()}


@pytest.mark.parametrize('scope',['both','body','vision','zero','disabled'])
def test_visual_packed_execution_respects_component_windows_and_release(tmp_path,scope):
    live.equipped(tmp_path)
    from moss_image_text_training_test import pack_text
    from moss_image_vision_training_test import pack_dit
    pack_text(tmp_path);pack_dit(tmp_path)
    trainer=owner(tmp_path,tmp_path/'run',body=True,cfg_uncond_drop_rate=0.)
    run(trainer,live.dataset(tmp_path),total_steps=2)
    path=next(trainer.output_dir.glob('*step_000002.safetensors'))
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.topology_adapter import load_session
    from core.adapters.composite import CompositeAdapterLayer
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    states={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder')}
    pointers={key:{name:p.data_ptr() for name,p in parts[key].named_parameters()} for key in states}
    original_parameters=[(parameter,parameter.data_ptr()) for name in states for parameter in parts[name].parameters()]
    session=make_session(lambda path:path,lambda *args:None)
    enabled=scope not in ('zero','disabled')
    config=dict(path=str(path),apply_to_unet=scope not in ('vision','disabled'),
        apply_to_text_encoder=scope not in ('body','disabled'),strength=0. if scope=='zero' else 1.,step_range=[500,1000])
    try:
        load_session(session,[config],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
        for step,active in [(0,False),(3,True)]:
            session.set_step(step,4)
            for name in states:
                requests=[request for module in parts[name].modules() if isinstance(module,CompositeAdapterLayer)
                    for key,request in module._base_execution_requests.items() if key.startswith('moss-vision:')]
                expected=enabled and active and (name=='transformer' or scope!='body')
                assert any(request[1]() for request in requests)==expected,(scope,name,step)
        if not enabled:
            assert not session._moss_visual_receipts
            assert all(parameter.data_ptr()==pointer for parameter,pointer in original_parameters)
    finally:session.release()
    for name,state in states.items():
        assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())
        assert pointers[name]=={key:p.data_ptr() for key,p in parts[name].named_parameters()}


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_frozen_visual_resume_does_not_need_initialization_artifact(tmp_path,method):
    baseline,data,seed=test_frozen_visual_initialization_preserves_and_reexports_qwen(tmp_path,method,return_owner=True)
    destination=tmp_path/'resumed'/'derived';destination.mkdir(parents=True)
    for path in baseline.output_dir.glob('*step_000002*'):shutil.copy2(path,destination/path.name)
    seed.unlink()
    config=dict(baseline.config);config.pop('moss_adapter_initialization_path',None)
    common=dict(model_path=str(tmp_path/'base'),output_dir=str(destination),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint='latest',train_config=config)
    if method=='lora':
        from core.training.lora_trainer import LoRATrainer
        resumed=LoRATrainer(**common,train_unet=True,train_text_encoder=False,train_image_encoder=False,
            lora_rank=2,lora_alpha=2,lora_dtype='fp32')
    else:
        from core.training.controlnet_trainer import ControlNetTrainer
        resumed=ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    live.train(resumed,data,'latest',total_steps=4,use_reference_images=True,
        text_encoding_mode='onthefly_gpu' if method=='lora' else 'pre_encoded_cache')
    for target in ('transformer','text_encoder')+(('controlnet',) if method=='controlnet' else ()):
        expected=getattr(baseline,target).state_dict();actual=getattr(resumed,target).state_dict()
        assert expected.keys()==actual.keys()
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],atol=2e-6,rtol=2e-6,msg=key)


@pytest.mark.parametrize('method',['lora','controlnet'])
@pytest.mark.parametrize('profile',['residual','hybrid'])
def test_native_visual_adapters_compose_with_unet_and_generate(tmp_path,method,profile):
    import json
    from safetensors.torch import save_file
    parts,*_=live.equipped(tmp_path)
    from core.models.moss_image.model import MOSSImageTransformer
    config={key:value for key,value in parts['transformer'].config.items() if not key.startswith('_')}
    config['num_layers']=4;model=MOSSImageTransformer(**config)
    folder=tmp_path/'base'/'transformer'
    (folder/'config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
    save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
    from moss_image_local_refiner_grid_test import topology
    spec=topology(model,profile)
    if method=='controlnet':
        from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
        restore_topology(model,spec)
        save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(folder/'diffusion_pytorch_model.safetensors'),
            metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    trainer=owner(tmp_path,tmp_path/'run',method,body=method=='lora',cfg_uncond_drop_rate=0.,
        **(dict(dit_rewiring_mode='configure',dit_rewiring_spec=spec) if method=='lora' else {}))
    before=deepcopy(trainer.text_encoder.state_dict());data=live.dataset(tmp_path)
    run(trainer,data,total_steps=2)
    assert any(not torch.equal(value,trainer.text_encoder.state_dict()[key]) for key,value in before.items() if key.startswith('visual.'))
    checkpoint=next(trainer.output_dir.glob('*step_000002.safetensors'))
    from core.models.moss_image.loader import load_components
    parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    states={name:deepcopy(parts[name].state_dict()) for name in ('transformer','text_encoder')}
    from moss_image_reference_generation_test import manager_for
    from moss_image_generation_backend_test import params
    from core.models.moss_image.reference_training import load_images
    images,_=load_images(data.items[0]['reference_images'])
    from PIL import Image
    with Image.open(data.items[0]['reference_images'][0]) as source:condition=source.convert('RGB')
    control=dict(model_path=str(checkpoint),strength=1.)
    values=params(width=32,height=32,cfg_scale=1.,ref_images=images,
        moss_image_options=dict(max_sequence_length=128,uncond_skip_layers=[1]),
        **(dict(loras=[dict(path=str(checkpoint))]) if method=='lora' else
            dict(controlnets=[control],controlnet_images=[dict(control,image=condition)])))
    original_spec=deepcopy(getattr(parts['transformer'],'_residual_unet_spec',None))
    assert manager_for(parts,tmp_path).generate_txt2img(values)[0]
    assert values['moss_image_actual']['visual_adapters']
    assert getattr(parts['transformer'],'_residual_unet_spec',None)==original_spec
    for name,state in states.items():assert all(torch.equal(value,parts[name].state_dict()[key]) for key,value in state.items())
