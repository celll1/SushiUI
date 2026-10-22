"""CPU transfer-protocol parity for source-bound frozen refiner training."""
from copy import deepcopy
from types import SimpleNamespace
import shutil,json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from core.models.moss_image import frozen_refiner as policy
from core.models.moss_image.model import load_transformer
from moss_image_frozen_swap_integration_test import cpu_setup
from moss_image_native_io_training_test import compare_state


def source(root,profile,storage):
    if storage=='convrot':
        from moss_image_packed_frozen_refiner_adapter_test import source as packed
        return packed(root,profile)
    from moss_image_reference_generation_test import equipped
    from moss_image_frozen_refiner_adapter_test import source as floating
    from core.models.moss_image.residual_unet import native_config
    parts=equipped(root)[0]
    if profile=='native':
        model=load_transformer(root/'base',dtype=torch.float32);model.layers.extend(deepcopy(model.layers));model.register_to_config(num_layers=len(model.layers))
        folder=root/'base'/'transformer';save_file(model.state_dict(),str(folder/'diffusion_pytorch_model.safetensors'))
        (folder/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')))
    return floating(root,profile,equipped=lambda root:(parts,))


def owner(root,folder,method,*,blocks=3,resume=None,storage='floating',partitioned=False,text=False,only_text=False):
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    config=dict(training_method=method,seed=17,use_reference_images=True,text_encoding_mode='onthefly_gpu',
        latent_encoding_mode='swap_onthefly',moss_image_max_sequence_length=128,gradient_checkpointing=True,
        latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit',
        blocks_to_swap=blocks,block_swap_h2d_only=method!='relora',block_swap_ring_size=1,optimizer='adamw',
        use_ema=True,ema_decay=.7,ema_update_every=1,gradient_accumulation_steps=3,
        dit_partition_training_enabled=partitioned,dit_partition_mode='fixed',dit_partition_fixed_count=2,
        full_finetune_dequantize_int8_base=method=='relora',train_adapter=method!='controlnet' and not only_text,
        fp8_base_dtype=storage if storage.startswith('fp8') else None)
    common=dict(model_path=str(root/'base'),output_dir=str(folder),device='cpu',blocks_to_swap=blocks,weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':return ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,train_text_encoder=text)
    cls=LoRATrainer if method=='lora' else ReLoRATrainer
    return cls(**common,train_unet=not only_text and not (method=='relora' and storage.startswith('fp8')),train_text_encoder=text,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
        **({} if method=='lora' else dict(relora_merge_every=2,restart_warmup_steps=0)))


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr','dora'])
@pytest.mark.parametrize('controlled',[False,True])
def test_streamed_frozen_refiner_independent_dense_gradient_oracle(tmp_path,monkeypatch,profile,dtype,algorithm,controlled):
    from moss_image_refiner_cache_test import equipped
    from moss_image_refiner_conditioning_test import lora_file,session,control_model,manual_refined
    from core.models.moss_image.lora import flatten_to_key
    from core.models.moss_image.block_offload import setup_training_block_swap
    cpu_setup(monkeypatch);actual=equipped(profile,dtype);reference=equipped(profile,dtype)
    path=lora_file(tmp_path,actual,algorithm)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    old,new=flatten_to_key('layers.0.proj.q'),flatten_to_key('layers.2.proj.q')
    save_file({key.replace(old,new):v for key,v in load_file(str(path)).items()},str(path),metadata=metadata)
    sessions=[];conductor=None
    try:
        for model in (actual,reference):
            model.requires_grad_(False);policy.configure(SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit')))
            own,part=session(model,path);sessions.append((own,part))
            for entry in own.state('transformer').owned:
                for p in entry.composite().get_branch(entry.branch_name).trainable_parameters():p.requires_grad_(True)
            model.train()
        trainer=SimpleNamespace(transformer=actual,blocks_to_swap=3,layer_offload_conductor=None,gradient_checkpointing=True,device='cuda',
            use_pinned_memory=False,block_swap_ring_size=1,block_swap_h2d_only=True,config=dict(training_method='lora',latent_refiner='inherit',blocks_to_swap=3,block_swap_h2d_only=True))
        setup_training_block_swap(trainer);conductor=trainer.layer_offload_conductor
        assert 2 in conductor.swappable
        before={i:{k:v.clone() for k,v in planes.items()} for i,planes in conductor._masters.items()}
        control=control_model(actual) if controlled else None;other=deepcopy(control)
        x=torch.randn(2,8,4,6,dtype=dtype,requires_grad=True);times=torch.tensor([320.,760.],requires_grad=True)
        context=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
        values=[v.detach().clone().requires_grad_() for v in (x,times,context)];pixels=torch.rand(2,3,64,96) if controlled else None
        result=actual(x,times,context,mask,control=control,control_images=pixels).sample
        expected=manual_refined(reference,*values,mask,other,pixels)
        tol=2e-6 if dtype==torch.float32 else .002 if dtype==torch.float16 else .012
        torch.testing.assert_close(result,expected,rtol=tol,atol=tol)
        result.float().square().mean().backward();expected.float().square().mean().backward();conductor.finish_backward();conductor.flush()
        for a,b in zip((x,times,context),values):
            assert a.grad is not None and a.grad.abs().sum()>0
            torch.testing.assert_close(a.grad,b.grad,rtol=tol,atol=tol)
        reference_grads={k:p.grad for k,p in reference.named_parameters() if p.requires_grad}
        for key,p in actual.named_parameters():
            if not p.requires_grad:continue
            if p.grad is None:assert reference_grads[key] is None
            else:torch.testing.assert_close(p.grad,reference_grads[key],rtol=tol,atol=tol,msg=key)
        if controlled:
            for a,b in zip(control.parameters(),other.parameters()):
                if a.grad is None:assert b.grad is None
                else:torch.testing.assert_close(a.grad,b.grad,rtol=tol,atol=tol)
        for i,state in before.items():compare_state(state,conductor._masters[i])
        assert not conductor.managed_tensor_ids().intersection(id(p) for p in actual.parameters() if p.requires_grad)
        assert not conductor.managed_tensor_ids().intersection(id(p) for p in actual.latent_detail_refiner.parameters())
        assert conductor.engine.stats().d2h_bytes==0 and not conductor.engine.active
    finally:
        if conductor is not None:conductor.cleanup()
        for own,part in sessions:own.unload([part])


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
@pytest.mark.parametrize('storage',['floating','convrot','fp8_e4m3fn'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_real_streamed_refiner_resident_parity_ema_pending_resume(tmp_path,monkeypatch,method,storage,profile,partitioned,*,corrupt=False,preview=False,only_text=False):
    from moss_image_reference_training_test import dataset,run
    from moss_image_fp8_base_test import fp8_comparisons
    from moss_image_fp8_frozen_refiner_test import fp8_state,cold_generation
    from core.training.checkpoint_runtime import RUNTIME_KEY
    cpu_setup(monkeypatch);fp8_comparisons(monkeypatch);source(tmp_path,profile,storage);items=dataset(tmp_path)
    text=only_text or profile=='parent_hybrid';options=dict(storage=storage,partitioned=partitioned,text=text,only_text=only_text)
    args=dict(total_steps=6,multi_noise_timesteps=2,gradient_accumulation_steps=3,save_every_n_steps=2)
    if preview:args.update(sample_every_n_steps=2,sample_prompts=[dict(positive='a cat')],sample_width=64,sample_height=64,sample_steps=1,sample_guidance_scale=1.,sample_image_format='png')
    preview_checks=[]
    def watch(trainer):
        if not preview:return trainer
        original=trainer._dispatch_sample
        def generate(*a,**kw):
            modules=[m for name in ('transformer','text_encoder','vae','controlnet') if (module:=getattr(trainer,name,None)) is not None for m in module.modules()]
            modes=[m.training for m in modules];rng=torch.get_rng_state().clone()
            try:return original(*a,**kw)
            finally:
                assert [m.training for m in modules]==modes
                assert torch.equal(torch.get_rng_state(),rng)
                preview_checks.append(True)
        trainer._dispatch_sample=generate
        return trainer
    resident=watch(owner(tmp_path,tmp_path/'resident'/'run',method,blocks=0,**options));run(resident,items,**args)
    streamed=watch(owner(tmp_path,tmp_path/'streamed'/'run',method,**options));conductor=streamed.layer_offload_conductor
    frozen=deepcopy(streamed.transformer.latent_detail_refiner.state_dict());packed=fp8_state(streamed.transformer)
    run(streamed,items,**args)
    for name in ('transformer','text_encoder')+ (('controlnet',) if method=='controlnet' else ()):
        compare_state(getattr(resident,name).state_dict(),getattr(streamed,name).state_dict())
    compare_state(resident.optimizer.state_dict()['state'],streamed.optimizer.state_dict()['state']);compare_state(resident.ema_shadow,streamed.ema_shadow)
    compare_state(frozen,streamed.transformer.latent_detail_refiner.state_dict());compare_state(packed,fp8_state(streamed.transformer))
    payload=torch.load(streamed.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)
    assert payload[RUNTIME_KEY]['gradients']
    contract=payload[RUNTIME_KEY]['recipe']['arch']['frozen_refiner_stream'] if 'arch' in payload[RUNTIME_KEY]['recipe'] else payload[RUNTIME_KEY]['recipe']['frozen_refiner_stream']
    assert contract['policy']==('merge-refresh' if method=='relora' else 'h2d-only')
    folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for path in streamed.output_dir.glob('*step_000002*'):shutil.copy2(path,folder/path.name)
    if corrupt:
        target=folder/'run_step_000002_optimizer.pt';payload=torch.load(target,map_location='cpu',weights_only=True)
        recipe=payload[RUNTIME_KEY]['recipe'];(recipe['arch'] if 'arch' in recipe else recipe)['frozen_refiner_stream']['source']['weights_sha256']='0'*64
        torch.save(payload,target)
    resumed=watch(owner(tmp_path,folder,method,resume='latest',**options));other=resumed.layer_offload_conductor
    if corrupt:
        before=deepcopy(resumed.transformer.state_dict())
        with pytest.raises(ValueError):run(resumed,items,'latest',**args)
        compare_state(before,resumed.transformer.state_dict())
    else:
        run(resumed,items,'latest',**args)
        for name in ('transformer','text_encoder')+ (('controlnet',) if method=='controlnet' else ()):
            compare_state(getattr(streamed,name).state_dict(),getattr(resumed,name).state_dict())
        compare_state(streamed.optimizer.state_dict()['state'],resumed.optimizer.state_dict()['state']);compare_state(streamed.ema_shadow,resumed.ema_shadow)
        assert streamed._optimizer_update_step==resumed._optimizer_update_step==2
        if not text:
            path=next(p for p in streamed.output_dir.glob('*step_000006.safetensors') if '_ema_' not in p.name)
            cold_generation(streamed,path,tmp_path/'base')
        if preview:
            assert preview_checks and list(streamed.output_dir.glob('samples/*.png')) and list(resumed.output_dir.glob('samples/*.png'))
    for trainer,c in ((streamed,conductor),(resumed,other)):
        frozen_ids={id(p) for p in trainer.transformer.latent_detail_refiner.parameters()}
        if only_text:assert all(not p.requires_grad for p in trainer.transformer.parameters())
        assert frozen_ids.isdisjoint(c.managed_tensor_ids())
        assert frozen_ids.isdisjoint(id(p) for g in trainer.optimizer.param_groups for p in g['params'])
        assert c.engine.stats().d2h_bytes==0 and not c.engine.active
        c.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_streamed_fp8_e5m2_partitioned_refiner(tmp_path,monkeypatch,method):
    test_real_streamed_refiner_resident_parity_ema_pending_resume(tmp_path,monkeypatch,method,'fp8_e5m2','parent_hybrid',True)


@pytest.mark.parametrize('method',['lora','relora'])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_only_qwen_scope_crosses_streamed_frozen_base_and_refiner(tmp_path,monkeypatch,method,profile):
    test_real_streamed_refiner_resident_parity_ema_pending_resume(tmp_path,monkeypatch,method,'floating',profile,True,only_text=True)


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_changed_streamed_refiner_recipe_refuses_pending_restore(tmp_path,monkeypatch,method):
    test_real_streamed_refiner_resident_parity_ema_pending_resume(tmp_path,monkeypatch,method,'floating','native',False,corrupt=True)


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_streamed_refiner_preview_restores_slots_and_training_mode(tmp_path,monkeypatch,method):
    test_real_streamed_refiner_resident_parity_ema_pending_resume(tmp_path,monkeypatch,method,'fp8_e5m2','parent_hybrid',True,preview=True)


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_public_streamed_frozen_refiner_create_edit_yaml(tmp_path,monkeypatch,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,'native','floating')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        extra_training_options=dict(latent_refiner='inherit',blocks_to_swap=3,block_swap_h2d_only=method!='relora',
            gradient_checkpointing=True,gradient_accumulation_steps=3,use_ema=True))


@pytest.mark.parametrize('damage',['branch','binding','manifest','mode','owned'])
def test_streamed_refiner_root_guard_rejects_drift_before_layers(tmp_path,monkeypatch,damage):
    cpu_setup(monkeypatch);source(tmp_path,'native','floating');trainer=owner(tmp_path,tmp_path/'run','lora');model=trainer.transformer
    conductor=trainer.layer_offload_conductor;calls=[]
    hook=model.layers[0].register_forward_pre_hook(lambda *_:calls.append(True))
    args=(torch.zeros(1,8,4,4),torch.tensor([400.]),torch.zeros(1,5,256))
    with torch.no_grad():assert torch.isfinite(model(*args).sample).all()
    conductor.flush();calls.clear()
    if damage=='branch':del model.latent_detail_refiner
    elif damage=='binding':delattr(model,policy.ATTR)
    elif damage=='manifest':model.local_refiner_manifest['entries'][0]['seed']+=1
    elif damage=='mode':model.local_refiner_training_mode='joint'
    else:model.latent_detail_refiner.out.weight.requires_grad_(True)
    try:
        with pytest.raises(ValueError,match='ownership|binding|manifest'):model(*args)
        assert not calls
    finally:hook.remove();conductor.cleanup()


@pytest.mark.parametrize('method,frozen,groups',[('lora',False,0),('controlnet',False,0),('relora',True,0),('relora',False,2)])
def test_mutable_or_nonconventional_refiner_swap_stays_refused(method,frozen,groups):
    with pytest.raises(ValueError):policy.validate_options(dict(training_method=method,latent_refiner='inherit',
        blocks_to_swap=3,block_swap_h2d_only=frozen,num_optimizer_groups=groups))
