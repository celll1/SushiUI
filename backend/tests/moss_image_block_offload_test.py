"""Actual MOSS mutable-engine backward and CPU-master residency."""
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image.block_offload import setup_training_block_swap,move_component
from core.models.moss_image.model import MOSSImageTransformer
from moss_image_native_test import CONFIG


def actual_model(profile):
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=4)).train()
    if profile=='residual':
        from moss_image_training_public_test import topology
        from core.models.moss_image.residual_unet import restore_topology
        restore_topology(model,topology(model,preserve=False))
    elif profile=='parent':
        from moss_image_parent_grid_test import parent_spec
        from core.models.moss_image.residual_unet import restore_topology
        restore_topology(model,parent_spec(model))
    if profile in ('hybrid','parent_hybrid','hybrid_cpu','parent_hybrid_cpu'):
        from moss_image_hybrid_test import graph
        from core.models.moss_image.residual_unet import restore_topology
        restore_topology(model,graph(model,profile.startswith('parent'),storage='cpu' if profile.endswith('_cpu') else 'gpu'))
        with torch.no_grad():
            for value in model.rewiring_modules.parameters():value.add_(torch.randn_like(value)*.01)
            if profile.startswith('parent'):
                model.parent_token_io.features.fine_input.weight.normal_(std=.01)
                model.parent_token_io.features.phase.normal_(std=.01)
    return model


def install_sgd(model):
    handles=[]
    for parameter in model.parameters():
        if not parameter.requires_grad:continue
        def update(parameter):
            with torch.no_grad():parameter.add_(parameter.grad,alpha=-.001)
            parameter.grad=None
        handles.append(parameter.register_post_accumulate_grad_hook(update))
    return handles


@pytest.mark.parametrize('profile',['native','residual','parent','hybrid','parent_hybrid','hybrid_cpu','parent_hybrid_cpu'])
@pytest.mark.parametrize('limit',[0,2,None])
def test_mutable_native_backward_matches_resident_and_preserves_masters(monkeypatch,profile,limit,cuda=False):
    if not cuda:
        from ming_image_01_block_offload_test import cpu_transfers
        cpu_transfers(monkeypatch)
    torch.manual_seed(91)
    expected=actual_model(profile)
    actual=actual_model(profile)
    actual.load_state_dict(expected.state_dict())
    device='cuda' if cuda else 'cpu'
    expected.to(device);actual.to(device)
    actual._training_gradient_checkpointing_blocks=4 if limit is None else limit
    owner=SimpleNamespace(transformer=actual,blocks_to_swap=3,layer_offload_conductor=None,
        gradient_checkpointing=True,device=torch.device('cuda'),use_pinned_memory=False,block_swap_ring_size=2)
    setup_training_block_swap(owner)
    conductor=owner.layer_offload_conductor
    setup_training_block_swap(owner)
    assert actual.gradient_checkpointing
    assert owner.layer_offload_conductor is conductor and conductor.swappable==(1,2,3)
    assert all(actual._should_checkpoint_block(index) for index in conductor.swappable)
    left=install_sgd(expected);right=install_sgd(actual);conductor.register_optimizer_hooks()
    x=torch.randn(1,8,4,6,device=device);text=torch.randn(1,5,16,device=device);time=torch.tensor([400.],device=device)
    target=expected(x,time,text).sample
    value=actual(x,time,text).sample
    torch.testing.assert_close(value,target,atol=2e-6,rtol=2e-6)
    target.square().mean().backward();value.square().mean().backward()
    conductor.finish_backward();conductor.flush()
    assert not conductor.engine.active
    for key,tensor in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key].cpu(),tensor.cpu(),atol=3e-6,rtol=2e-5)
    before={id(p):p.data_ptr() for index in conductor.swappable for p in actual.layers[index].parameters()}
    move_component(actual,'cpu');move_component(actual,'cuda')
    assert before=={id(p):p.data_ptr() for index in conductor.swappable for p in actual.layers[index].parameters()}
    assert conductor.engine.stats().d2h_bytes>0
    conductor.cleanup()
    assert actual._should_checkpoint_block(3)==(limit is None)
    for handle in left+right:handle.remove()
    if not cuda:assert not torch.cuda.is_initialized()


def test_block_swap_preflight_rejects_invalid_settings():
    from core.models.moss_image.training_options import preflight_training
    for change in ({'blocks_to_swap':True},{'blocks_to_swap':-1},{'gradient_checkpointing':False},
                   {'block_swap_h2d_only':True},
                   {'optimizer':'unsupported'},{'block_swap_ring_size':0}):
        with pytest.raises(ValueError):preflight_training(dict({'blocks_to_swap':1},**change),method='full_finetune')
    preflight_training(dict(blocks_to_swap=1,optimizer='adamw',gradient_accumulation_steps=2,use_ema=True),method='full_finetune')


def test_gated_teacher_swap_refuses_before_allocating():
    from moss_image_training_public_test import topology
    from core.models.moss_image.residual_unet import restore_topology
    model=actual_model('native');restore_topology(model,topology(model))
    owner=SimpleNamespace(transformer=model,blocks_to_swap=2,gradient_checkpointing=True)
    with pytest.raises(ValueError,match='gated teacher'):setup_training_block_swap(owner)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA trainer integration')
@pytest.mark.parametrize('method,profile',[('full','native'),('lora','native'),('controlnet','native'),('relora','native'),
    ('full','parent'),('lora','parent'),('controlnet','parent'),('relora','parent'),('full','residual'),('lora','residual'),('controlnet','residual'),('lora','packed'),('full','pinned'),('full','swap'),('lora','adamw8bit'),('full','adamw8bit_ringbuffer'),('lora','lion8bit_ringbuffer')])
def test_cuda_shared_training_preview_save_and_resume(tmp_path,method,profile,optimizer_override=None,pinned_override=None,storage='gpu',preview_sampler=None,preview_schedule=None,algorithm='lora',decompose=False,preview_guidance=None,crop_options=None,regularization_options=None):
    from moss_image_training_public_test import package,topology
    from moss_image_parent_grid_test import parent_spec
    from core.models.moss_image.residual_unet import restore_topology,native_config,model_topology_metadata
    from safetensors.torch import save_file
    import json
    model=package(tmp_path)
    optimizer=profile if profile in ('adamw8bit','adamw8bit_ringbuffer','lion8bit_ringbuffer') else 'adafactor'
    if optimizer!='adafactor':profile='native'
    if optimizer_override is not None:optimizer=optimizer_override
    pinned=profile=='pinned' if pinned_override is None else pinned_override
    if profile=='pinned':profile='native'
    if profile=='packed':
        from core.models.moss_image.conversion import convert_shard
        config=dict(native_config(model),dim=256,ffn_dim=256,num_heads=4)
        model=MOSSImageTransformer(**config)
        source=tmp_path/'base/transformer/diffusion_pytorch_model.safetensors'
        save_file(model.state_dict(),str(source))
        source.with_name('config.json').write_text(json.dumps(dict(config,_class_name='MOSSImageTransformer')))
        packed=tmp_path/'packed.safetensors'
        convert_shard(source,packed,config,expected_keys=model.state_dict(),provenance={'test':True})
        source.write_bytes(packed.read_bytes())
    if profile not in ('native','packed','swap'):
        if profile in ('hybrid','parent_hybrid'):
            from moss_image_hybrid_test import graph
            spec=graph(model,profile=='parent_hybrid',storage)
        else:spec=parent_spec(model) if profile=='parent' else topology(model,preserve=False)
        restore_topology(model,spec)
        save_file(model.state_dict(),str(tmp_path/'base/transformer/diffusion_pytorch_model.safetensors'),
            metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from moss_image_vae_swap_test import dataset
    data=dataset(tmp_path)
    for item in data.items:item['reference_images']=[item['image_path']]
    options=dict(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'run'),device='cuda',
        weight_dtype='fp32',training_dtype='fp32',mixed_precision=False,blocks_to_swap=3,
        use_pinned_memory=pinned,train_config=dict(seed=47,optimizer=optimizer,
            controlnet_type='lllite',bucket_strategy='resize',dit_gradient_checkpointing_blocks=0,
            latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly',block_swap_ring_size=1 if pinned else 2))
    if profile=='swap':
        from moss_image_vae_swap_test import target_codec
        target=target_codec(tmp_path,16,3)
        options['train_config'].update(vae_swap_source='file:'+str(target),bundle_vae=True,
            vae_swap_calibration_samples=2,vae_swap_calibration_resolution=128)
    def owner(resume=None,folder=None):
        chosen=dict(options,output_dir=str(folder)) if folder is not None else options
        extra=dict(resume_from_checkpoint=resume)
        if method=='full':return FullParameterTrainer(**chosen,**extra)
        if method=='controlnet':return ControlNetTrainer(**chosen,**extra,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
        if method=='relora':return ReLoRATrainer(**chosen,**extra,lora_rank=2,lora_alpha=2,relora_merge_every=1,restart_warmup_steps=0)
        return LoRATrainer(**chosen,**extra,lora_rank=2,lora_alpha=2,adapter_algorithm=algorithm,weight_decompose=decompose)
    values=dict(num_epochs=3,total_steps=1,batch_size=1,save_every_n_steps=1,
        sample_every_n_steps=1,sample_prompts=[{'positive':'a cat'}],sample_width=32,sample_height=32,
        sample_steps=2,sample_guidance_scale=1.,enable_bucketing=False,base_resolutions=[32],
        optimizer_type=optimizer,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    if preview_sampler is not None:
        options['train_config'].update(sample_sampler=preview_sampler,sample_schedule_type=preview_schedule)
        values.update(sample_sampler=preview_sampler,sample_schedule_type=preview_schedule)
    if preview_guidance:
        options['train_config'].update(preview_guidance)
        values.update(preview_guidance)
    options['train_config'].update(crop_options or {})
    options['train_config'].update(regularization_options or {})
    values.update(crop_options or {})
    trainer=owner();conductor=trainer.layer_offload_conductor
    assert conductor is not None
    trainer.train([data],**values)
    conductor.flush();assert not conductor.engine.active
    assert list(trainer.output_dir.glob('*step_000001.safetensors'))
    assert list((trainer.output_dir/'samples').glob('*.webp'))
    if preview_sampler is not None:
        from api.training_media import cached_sample_params
        saved=cached_sample_params(next((trainer.output_dir/'samples').glob('*.webp')))
        actual=json.loads(saved['moss_image_sampling_actual'])
        assert actual['sampler']==preview_sampler and actual['schedule_type']==preview_schedule
        if not preview_guidance:assert actual['model_evaluations']==(5 if preview_sampler=='pndm' else 3 if preview_sampler in ('heun','dpm2') else 2)
        else:
            assert actual['guidance_trace']
            for key,value in preview_guidance.items():
                section=actual['nag']['options'] if key.startswith('sample_nag_') else actual['guidance']
                assert section[key.removeprefix('sample_')]==value
    resumed=owner('latest');resumed_conductor=resumed.layer_offload_conductor
    assert resumed_conductor is not None
    resumed.train([data],**dict(values,total_steps=2,resume_from_checkpoint='latest'))
    assert resumed._optimizer_update_step==2
    assert resumed_conductor._closed and not resumed_conductor.engine.active
    straight=owner(folder=tmp_path/'straight')
    straight.train([data],**dict(values,total_steps=2))
    expected=straight.controlnet if method=='controlnet' else straight.transformer
    actual=resumed.controlnet if method=='controlnet' else resumed.transformer
    for key,value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key].cpu(),value.cpu(),atol=2e-6,rtol=2e-5)


@pytest.mark.parametrize('method',['lora','full_finetune','controlnet','relora'])
def test_public_block_swap_http_yaml_contract(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,swapped_blocks=1)


def test_official_depth_default_teacher_refuses_in_header_preflight(tmp_path):
    import json
    from moss_image_training_public_test import package
    from core.models.moss_image.training_options import preflight_training
    package(tmp_path)
    config=tmp_path/'base/transformer/config.json'
    value=json.loads(config.read_text());value['num_layers']=42;config.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='gated teacher'):
        preflight_training(dict(model_path=str(tmp_path/'base'),blocks_to_swap=1,dit_rewiring_mode='configure'),method='full_finetune')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='actual CUDA trainer integration')
@pytest.mark.parametrize('method,profile,optimizer,pinned,storage',[
    ('full','hybrid','adafactor',False,'gpu'),('lora','hybrid','adafactor',False,'gpu'),
    ('controlnet','hybrid','adafactor',False,'gpu'),('full','parent_hybrid','adafactor',False,'gpu'),
    ('lora','parent_hybrid','adafactor',False,'gpu'),('controlnet','parent_hybrid','adafactor',False,'gpu'),
    ('full','parent_hybrid','adafactor',True,'cpu'),('lora','hybrid','adamw8bit',False,'cpu'),
    ('full','parent_hybrid','adamw8bit_ringbuffer',False,'gpu'),('lora','parent_hybrid','lion8bit_ringbuffer',False,'cpu')])
def test_cuda_hybrid_shared_training_preview_save_and_resume(tmp_path,method,profile,optimizer,pinned,storage):
    test_cuda_shared_training_preview_save_and_resume(tmp_path,method,profile,
        optimizer_override=optimizer,pinned_override=pinned,storage=storage)


def test_hybrid_recomputed_skip_refuses_before_allocation_and_preload(tmp_path):
    from moss_image_hybrid_test import graph
    from core.models.moss_image.residual_unet import restore_topology,model_topology_metadata,native_config
    from core.models.moss_image.training_options import preflight_training
    model=actual_model('native');spec=graph(model,True,storage='recompute');restore_topology(model,spec)
    owner=SimpleNamespace(transformer=model,blocks_to_swap=2,gradient_checkpointing=True,block_swap_h2d_only=False)
    with pytest.raises(ValueError,match='compressed hybrid skips'):setup_training_block_swap(owner)
    from moss_image_training_public_test import package
    from safetensors.torch import save_file
    import json
    model=package(tmp_path);spec=graph(model,True,storage='recompute');restore_topology(model,spec)
    save_file(model.state_dict(),str(tmp_path/'base/transformer/diffusion_pytorch_model.safetensors'),
        metadata=dict(model_type='moss_image',moss_image_config=json.dumps(native_config(model)),**model_topology_metadata(model)))
    with pytest.raises(ValueError,match='compressed hybrid skips'):
        preflight_training(dict(model_path=str(tmp_path/'base'),blocks_to_swap=1,optimizer='adafactor',
            gradient_checkpointing=True,gradient_accumulation_steps=1),method='full_finetune')


@pytest.mark.parametrize('parent',[False,True])
def test_inherited_hybrid_relora_swap_refuses_before_loading(tmp_path,monkeypatch,parent):
    from moss_image_hybrid_test import equip
    from core.models.moss_image.training_options import preflight_training
    from core.models.moss_image import loader
    from core.training.relora_trainer import ReLoRATrainer
    equip(tmp_path,parent)
    options=dict(model_path=str(tmp_path/'base'),weight_dtype='fp32',lora_dtype='fp32',mixed_precision=False,
        blocks_to_swap=1,optimizer='adafactor',gradient_checkpointing=True,gradient_accumulation_steps=1)
    with pytest.raises(ValueError,match='resident blocks'):preflight_training(options,method='relora')
    def forbidden(*args,**kwargs):raise AssertionError('Hybrid ReLoRA loaded weights before rejection')
    monkeypatch.setattr(loader,'load_components',forbidden)
    with pytest.raises(ValueError,match='resident blocks'):
        ReLoRATrainer(model_path=str(tmp_path/'base'),weight_dtype='fp32',lora_dtype='fp32',mixed_precision=False,
            train_config=options,training_dtype='fp32',blocks_to_swap=1,device='cpu',output_dir=str(tmp_path/'run'),relora_merge_every=1)
