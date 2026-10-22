"""Frozen refiner ownership, source binding and real adapter continuation."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from core.models.moss_image.model import load_transformer
from core.models.moss_image.residual_unet import restore_topology,native_config,model_topology_metadata
from core.models.moss_image.codec_artifact import native_metadata
from core.models.common.vae_source import read_vae_declaration
from core.models.components.local_refiner import metadata_for
from core.models.moss_image import frozen_refiner as policy


def source(root,profile='native',equipped=None,refiner_profile=None):
    from moss_image_reference_training_test import equipped as default
    from moss_image_local_refiner_grid_test import equip,topology
    parts=(equipped or default)(root)[0];model=load_transformer(root/'base',dtype=torch.float32)
    if profile!='native':
        model.layers.extend(deepcopy(model.layers));model.register_to_config(num_layers=len(model.layers))
        restore_topology(model,topology(model,profile))
    branch=equip(model,read_vae_declaration(native_metadata(parts['vae'])))
    if refiner_profile:
        from core.models.moss_image.local_refiner import make_spec,PREFIX
        from core.models.components.local_refiner import create_refiner,make_manifest,manifest_entry
        spec=make_spec(model.config,model._moss_refiner_codec,refiner_profile,topology=getattr(model,'_residual_unet_spec',None))
        branch=create_refiner(spec,seed=23);model.add_module('latent_detail_refiner',branch)
        model.local_refiner_manifest=make_manifest([manifest_entry(spec,prefix=PREFIX,seed=23)])
    with torch.no_grad():branch.out.weight.normal_(std=.03)
    model.local_refiner_training_mode='joint'
    path=root/'base'/'transformer'/'diffusion_pytorch_model.safetensors'
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata() or {}
    metadata.update({**native_metadata(parts['vae']),**metadata_for(model),**model_topology_metadata(model)},moss_image_config=json.dumps(native_config(model)))
    (path.parent/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')),encoding='utf-8')
    state={**model.state_dict(),**{'vae.'+key:value for key,value in parts['vae'].state_dict().items()}}
    save_file({key:value.contiguous() for key,value in state.items()},str(path),metadata=metadata)
    loaded=load_transformer(root/'base',dtype=torch.float32)
    assert policy.declaration(loaded)==policy.declaration(model)
    return loaded


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
@pytest.mark.parametrize('text',[False,True])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('ema',[False,True])
def test_frozen_refiner_native_exact_reference_continuation(tmp_path,monkeypatch,method,text,profile,ema):
    import moss_image_reference_training_test as helper
    equipped=helper.equipped;owner=helper.owner;seen=[]
    monkeypatch.setattr(helper,'equipped',lambda root:source(root,profile,equipped=equipped))
    def frozen(*args,**kwargs):
        kwargs.update(latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit')
        trainer=owner(*args,**kwargs);seen.append((trainer,deepcopy(trainer.transformer.latent_detail_refiner.state_dict())))
        return trainer
    monkeypatch.setattr(helper,'owner',frozen)
    helper.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,text,ema=ema)
    assert seen
    for trainer,before in seen:
        assert all(not p.requires_grad and p.grad is None for p in trainer.transformer.latent_detail_refiner.parameters())
        assert all(torch.equal(value,trainer.transformer.latent_detail_refiner.state_dict()[key]) for key,value in before.items())
        assert policy.metadata(trainer)
        frozen_ids={id(p) for p in trainer.transformer.latent_detail_refiner.parameters()}
        assert frozen_ids.isdisjoint(id(p) for group in trainer.optimizer.param_groups for p in group['params'])
        assert not any('latent_detail_refiner' in key for key in getattr(trainer,'ema_shadow',{}))
    if not text:
        from core.models.moss_image.lora import make_session,component
        from core.models.moss_image.topology_adapter import load_session
        from core.models.moss_image.control import MossImageControl
        from core.models.moss_image.control_global import bind
        from core.models.moss_image.vae_alignment import codec_contract
        trainer=seen[0][0];loaded=load_transformer(tmp_path/'base',dtype=torch.float32).eval()
        before=deepcopy(loaded.state_dict());trainer.transformer.eval()
        path=next(p for p in trainer.output_dir.glob('*step_000006.safetensors') if '_ema_' not in p.name)
        x=torch.randn(2,8,4,4);t=torch.tensor([230.,670.]);text_values=torch.randn(2,5,loaded.config.text_dim)
        mask=torch.ones(2,5,dtype=torch.bool);pixels=torch.rand(2,3,64,64)
        session=None;part=component(loaded)
        if method=='controlnet':
            control=MossImageControl.load(path,loaded.config,topology=getattr(loaded,'_residual_unet_spec',None),codec_geometry=codec_contract(loaded));bind(control,loaded)
        else:
            session=make_session(lambda value:value,lambda *a:None)
            load_session(session,[dict(path=str(path),strength=1.)],loaded,part)
        try:
            with torch.no_grad():
                expected=trainer.transformer(x,t,text_values,mask,**(dict(control=trainer.controlnet,control_images=pixels) if method=='controlnet' else {})).sample
                actual=loaded(x,t,text_values,mask,**(dict(control=control,control_images=pixels) if method=='controlnet' else {})).sample
            torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
        finally:
            if session is not None:session.unload([part])
        assert all(torch.equal(value,loaded.state_dict()[key]) for key,value in before.items())



@pytest.mark.parametrize('algorithm',['lora','loha','lokr','dora'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('controlled',[False,True])
def test_frozen_refiner_all_gradients_match_explicit_prediction_feature_oracle(tmp_path,algorithm,dtype,profile,controlled):
    from types import SimpleNamespace
    from moss_image_refiner_conditioning_test import equipped,lora_file,session,control_model,manual_refined
    actual=equipped(profile,dtype);path=lora_file(tmp_path,actual,algorithm)
    reference=equipped(profile,dtype);owners=[]
    for model in (actual,reference):
        model.requires_grad_(False)
        policy.configure(SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit',latent_refiner_training_mode='base_only')))
        owner,part=session(model,path);owners.append((owner,part))
        for owned in owner.state('transformer').owned:
            for parameter in owned.composite().get_branch(owned.branch_name).trainable_parameters():parameter.requires_grad_(True)
        model.train()
    actual.gradient_checkpointing=True;reference.gradient_checkpointing=False
    control=control_model(actual) if controlled else None;other=deepcopy(control)
    x=torch.randn(2,8,4,6,dtype=dtype,requires_grad=True);t=torch.tensor([320.,760.],requires_grad=True)
    text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    values=[value.detach().clone().requires_grad_() for value in (x,t,text)];pixels=torch.rand(2,3,64,96) if controlled else None
    before=deepcopy(actual.latent_detail_refiner.state_dict())
    try:
        output=actual(x,t,text,mask,control=control,control_images=pixels).sample
        expected=manual_refined(reference,*values,mask,other,pixels)
        tolerance=2e-6 if dtype==torch.float32 else .002 if dtype==torch.float16 else .012
        torch.testing.assert_close(output,expected,atol=tolerance,rtol=tolerance)
        output.float().square().mean().backward();expected.float().square().mean().backward()
        for a,b in zip((x,t,text),values):
            assert a.grad is not None and a.grad.abs().sum()>0
            torch.testing.assert_close(a.grad,b.grad,atol=tolerance,rtol=tolerance)
        pairs=list(zip(actual.named_parameters(),reference.named_parameters()))
        if controlled:pairs+=list(zip(control.named_parameters(),other.named_parameters()))
        for (name,a),(key,b) in pairs:
            assert name==key
            if a.grad is None:assert b.grad is None
            else:torch.testing.assert_close(a.grad,b.grad,atol=tolerance,rtol=tolerance,msg=name)
        assert all(parameter.grad is None and not parameter.requires_grad for parameter in actual.latent_detail_refiner.parameters())
        assert all(torch.equal(value,actual.latent_detail_refiner.state_dict()[key]) for key,value in before.items())
    finally:
        for owner,part in owners:owner.unload([part])


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_public_frozen_refiner_create_edit_yaml_resolves_omission(tmp_path,monkeypatch,method):
    import moss_image_training_public_test as helper
    source(tmp_path);monkeypatch.setattr(helper,'saved_components',lambda root:None)
    _,config=helper.test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,return_config=True,
        extra_training_options=dict(latent_refiner='inherit'))
    assert config['latent_refiner_training_mode']=='base_only'


@pytest.mark.parametrize('change',[dict(latent_refiner='attach'),dict(latent_refiner_training_mode='joint'),
    dict(latent_refiner_training_mode='refiner_only'),dict(blocks_to_swap=1),dict(fbcache_enable=True),dict(spectrum_enable=True),dict(fp8_base_dtype='unsupported')])
def test_frozen_refiner_invalid_update_and_runtime_options_refuse(change):
    with pytest.raises(ValueError):policy.validate_options({**dict(latent_refiner='inherit',latent_refiner_training_mode='base_only'),**change})


@pytest.mark.parametrize('damage',['weights','manifest','missing','malformed'])
def test_refiner_source_binding_rejects_incompatible_resume_and_generation(tmp_path,damage):
    from types import SimpleNamespace
    from moss_image_refiner_cache_test import equipped
    model=equipped();model.requires_grad_(False)
    trainer=SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit',latent_refiner_training_mode='base_only'))
    policy.configure(trainer);metadata=policy.metadata(trainer)
    if damage=='weights':
        with torch.no_grad():model.latent_detail_refiner.out.weight.add_(.1)
    elif damage=='manifest':model.local_refiner_manifest['entries'][0]['seed']+=1
    elif damage=='missing':metadata={}
    else:metadata[policy.KEY]='{}'
    with pytest.raises(ValueError):policy.validate_metadata(metadata,model,required=True)


def test_control_resave_retains_frozen_refiner_binding(tmp_path):
    from moss_image_refiner_conditioning_test import equipped,control_model
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.control_global import bind
    model=equipped();control=control_model(model);path=tmp_path/'control.safetensors'
    control.save(path,extra_metadata={policy.KEY:json.dumps(policy.declaration(model))})
    loaded=MossImageControl.load(path,model.config);bind(loaded,model)
    copy=tmp_path/'copy.safetensors';loaded.save(copy)
    with safe_open(str(copy),framework='pt',device='cpu') as handle:assert policy.read(handle.metadata())==policy.declaration(model)
    with torch.no_grad():model.latent_detail_refiner.out.weight.add_(.1)
    with pytest.raises(ValueError,match='source differs'):bind(loaded,model)


def test_frozen_refiner_unfreezing_and_silent_update_are_rejected():
    from types import SimpleNamespace
    from moss_image_refiner_cache_test import equipped
    model=equipped();model.requires_grad_(False)
    trainer=SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit',latent_refiner_training_mode='base_only'))
    policy.configure(trainer);model.latent_detail_refiner.out.weight.requires_grad_(True)
    with pytest.raises(ValueError,match='ownership'):policy.permitted(model)
    model.latent_detail_refiner.out.weight.requires_grad_(False)
    with torch.no_grad():model.latent_detail_refiner.out.weight.add_(.1)
    with pytest.raises(ValueError,match='weights changed'):policy.metadata(trainer)


@pytest.mark.parametrize('method',['lora','relora'])
def test_frozen_refiner_text_only_scope_keeps_backbone_input_checkpoints(tmp_path,monkeypatch,method):
    import moss_image_reference_training_test as helper
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    equipped=helper.equipped;observed=[];trainers=[];refiner_checkpoints=[]
    monkeypatch.setattr(helper,'equipped',lambda root:source(root,'parent_hybrid',equipped=equipped))
    def owner(root,folder,method='lora',*,text=True,resume=None,dtype='fp32',model_path=None,**options):
        config=dict(seed=17,use_reference_images=True,text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
            moss_image_max_sequence_length=128,gradient_checkpointing=True,cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=True)
        config.update(options)
        config.update(latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit',train_adapter=False)
        cls=LoRATrainer if method=='lora' else ReLoRATrainer
        trainer=cls(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',weight_dtype=dtype,
            training_dtype=dtype,vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config,
            train_unet=False,train_text_encoder=True,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
            **({} if method=='lora' else dict(relora_merge_every=2,restart_warmup_steps=0)))
        original=trainer.transformer._should_checkpoint_block
        def check(index):
            value=original(index)
            if torch.is_grad_enabled():observed.append(value)
            return value
        trainer.transformer._should_checkpoint_block=check;trainers.append(trainer)
        predict=trainer.transformer.latent_detail_refiner.predict
        def refined(*args,**kwargs):
            if torch.is_grad_enabled():refiner_checkpoints.append(kwargs.get('checkpoint_blocks'))
            return predict(*args,**kwargs)
        trainer.transformer.latent_detail_refiner.predict=refined
        return trainer
    monkeypatch.setattr(helper,'owner',owner)
    helper.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,True,ema=True)
    assert any(observed) and refiner_checkpoints and all(refiner_checkpoints)
    for trainer in trainers:
        assert all(not p.requires_grad for p in trainer.transformer.parameters())
        assert policy.metadata(trainer)


@pytest.mark.parametrize('profile',['image_p2_k128_l4','image_p2_k256_l4'])
def test_legacy_preset_inheritance_keeps_saved_normalization_and_parameters(tmp_path,profile):
    from types import SimpleNamespace
    from core.training.local_refiner import preflight_config
    model=source(tmp_path,refiner_profile=profile)
    module=model.latent_detail_refiner;before=deepcopy(module.state_dict())
    config=dict(latent_refiner='inherit',_local_refiner_mode_explicit=False)
    preflight_config(config,str(tmp_path/'base'),method='lora')
    assert config['latent_refiner_training_mode']=='base_only'
    policy.configure(SimpleNamespace(transformer=model,config=config))
    assert model.latent_detail_refiner is module and module.spec.profile==profile
    assert all(torch.equal(value,module.state_dict()[key]) for key,value in before.items())
