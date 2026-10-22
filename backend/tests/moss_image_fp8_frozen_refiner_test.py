"""FP8 frozen-refiner gradients, exact ownership, continuation and cold replay."""
from copy import deepcopy
from types import SimpleNamespace
import json
import pytest
import torch
from torch import nn
from core.models.moss_image import frozen_refiner as policy,fp8_base as fp8
from core.models.moss_image.model import load_transformer


def equal(a,b):
    return torch.equal(a.view(torch.uint8),b.view(torch.uint8)) if a.dtype in fp8.DTYPES.values() else torch.equal(a,b)


def fp8_state(model):
    return {path:deepcopy(fp8.base_at(model,path).state_dict()) for path in fp8.native_paths(model) if isinstance(fp8.base_at(model,path),fp8.FrozenFP8Linear)}


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16,torch.float16])
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('controlled',[False,True])
def test_fp8_refiner_explicit_dense_graph_gradients(tmp_path,kind,dtype,profile,algorithm,controlled):
    from moss_image_refiner_cache_test import equipped
    from moss_image_refiner_conditioning_test import lora_file,session,control_model,manual_refined
    actual=equipped(profile,dtype).requires_grad_(False)
    config=dict(training_method='lora',latent_refiner='inherit',latent_refiner_training_mode='base_only',fp8_base_dtype=kind)
    own=SimpleNamespace(transformer=actual,config=config,weight_dtype=dtype)
    policy.configure(own);fp8.configure_training(own)
    reference=equipped(profile,dtype).requires_grad_(False)
    policy.configure(SimpleNamespace(transformer=reference,config=dict(training_method='lora',latent_refiner='inherit')))
    for path in fp8.native_paths(reference):
        old=actual.get_submodule(path)
        dense=nn.Linear(old.in_features,old.out_features,bias=old.bias is not None,dtype=dtype)
        with torch.no_grad():
            dense.weight.copy_((old.weight.float()*old.weight_scale[:,None]).to(dtype))
            if old.bias is not None:dense.bias.copy_(old.bias.to(dtype))
        parent,slot=path.rsplit('.',1) if '.' in path else ('',path);setattr(reference.get_submodule(parent) if parent else reference,slot,dense)
    path=lora_file(tmp_path,actual,algorithm);owners=[];before=fp8_state(actual)
    try:
        for model in (actual,reference):
            model.requires_grad_(False)
            owner,part=session(model,path);owners.append((owner,part))
            for owned in owner.state('transformer').owned:
                for p in owned.composite().get_branch(owned.branch_name).trainable_parameters():p.requires_grad_(True)
            model.train()
        actual.gradient_checkpointing=True
        control=control_model(actual) if controlled else None;other=deepcopy(control)
        if controlled:control._moss_fp8_record=actual._moss_fp8_record
        x=torch.randn(2,8,4,6,dtype=dtype,requires_grad=True);times=torch.tensor([320.,760.],requires_grad=True)
        text=torch.randn(2,5,16,dtype=dtype,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
        values=[v.detach().clone().requires_grad_() for v in (x,times,text)];pixels=torch.rand(2,3,64,96) if controlled else None
        result=actual(x,times,text,mask,control=control,control_images=pixels).sample
        expected=manual_refined(reference,*values,mask,other,pixels)
        tol=2e-6 if dtype==torch.float32 else .002 if dtype==torch.float16 else .012
        torch.testing.assert_close(result,expected,atol=tol,rtol=tol)
        result.float().square().mean().backward();expected.float().square().mean().backward()
        for a,b in zip((x,times,text),values):
            assert a.grad is not None and a.grad.abs().sum()>0
            torch.testing.assert_close(a.grad,b.grad,atol=tol,rtol=tol)
        gradients={k:p.grad for k,p in reference.named_parameters() if p.requires_grad}
        for key,p in actual.named_parameters():
            if not p.requires_grad:continue
            if p.grad is None:assert gradients[key] is None
            else:torch.testing.assert_close(p.grad,gradients[key],atol=tol,rtol=tol,msg=key)
        if controlled:
            for a,b in zip(control.parameters(),other.parameters()):
                if a.grad is None:assert b.grad is None
                else:torch.testing.assert_close(a.grad,b.grad,atol=tol,rtol=tol)
        for name,state in fp8_state(actual).items():
            for key,value in state.items():assert equal(value,before[name][key])
        assert all(not p.requires_grad and p.grad is None for p in actual.latent_detail_refiner.parameters())
        policy.metadata(own)
    finally:
        for owner,part in owners:owner.unload([part])


def source(root,profile,packed=False):
    if packed:
        from moss_image_packed_frozen_refiner_adapter_test import source as prepare
    else:
        from moss_image_frozen_refiner_adapter_test import source as prepare
    if packed:return prepare(root,profile)
    from moss_image_reference_generation_test import equipped
    return prepare(root,profile,equipped=equipped)


def serialized_source(root,kind):
    from core.training.full_parameter_trainer import FullParameterTrainer
    full=FullParameterTrainer(model_path=str(root/'base'),output_dir=str(root/'full-run'),device='cpu',weight_dtype='fp32',training_dtype='fp32',output_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=False,
        train_config=dict(seed=17,fp8_base_dtype=kind,latent_refiner='inherit',latent_refiner_training_mode='refiner_only',dit_rewiring_mode='inherit',bundle_vae=True,moss_image_max_sequence_length=128))
    result=full.adapter.write_checkpoint(0,0,root/'full.safetensors')
    policy.validate_fp8(load_transformer(result,dtype=torch.float32),exact=True)
    return result


def owner(root,folder,method,*,text=False,resume=None,kind='fp8_e4m3fn',model_path=None,**options):
    config=dict(seed=17,use_reference_images=True,text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly',
        moss_image_max_sequence_length=128,gradient_checkpointing=True,cfg_uncond_drop_rate=.4,cfg_uncond_drop_per_mnt=True,
        latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit',fp8_base_dtype=kind,
        full_finetune_dequantize_int8_base=method=='relora',train_adapter=method!='controlnet')
    config.update(options)
    common=dict(model_path=str(model_path or root/'base'),output_dir=str(folder),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,resume_from_checkpoint=resume,train_config=config)
    if method=='controlnet':
        from core.training.controlnet_trainer import ControlNetTrainer
        return ControlNetTrainer(**common,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4,train_text_encoder=text)
    from core.training.lora_trainer import LoRATrainer
    from core.training.relora_trainer import ReLoRATrainer
    cls=LoRATrainer if method=='lora' else ReLoRATrainer
    return cls(**common,train_unet=method!='relora',train_text_encoder=text,lora_rank=2,lora_alpha=2,lora_dtype='fp32',
        **({} if method=='lora' else dict(relora_merge_every=2,restart_warmup_steps=0)))


def cold_generation(trainer,checkpoint,source):
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    from core.models.moss_image.control import MossImageControl
    from core.models.moss_image.control_global import bind
    from core.models.moss_image.vae_alignment import codec_contract
    from core.models.moss_image.fp8_control import install_generation
    model=load_transformer(source,dtype=torch.float32).eval();trainer.transformer.eval()
    before=deepcopy(model.state_dict());session=make_session(lambda value:value,lambda *a:None);part=component(model)
    controlled=hasattr(trainer,'controlnet')
    if controlled:
        control=MossImageControl.load(checkpoint,model.config,topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model));bind(control,model)
        files=load_session(session,[],model,part);install_generation(session,files,model,control,part)
    else:load_session(session,[dict(path=str(checkpoint),strength=1.)],model,part)
    x=torch.randn(2,8,4,4);times=torch.tensor([230.,670.]);text=torch.randn(2,5,model.config.text_dim);mask=torch.ones(2,5,dtype=torch.bool);pixels=torch.rand(2,3,64,64)
    try:
        with torch.no_grad():
            expected=trainer.transformer(x,times,text,mask,**(dict(control=trainer.controlnet,control_images=pixels) if controlled else {})).sample
            result=model(x,times,text,mask,**(dict(control=control,control_images=pixels) if controlled else {})).sample
        torch.testing.assert_close(result,expected,atol=3e-6,rtol=2e-5)
    finally:session.unload([part])
    assert before.keys()==model.state_dict().keys()
    for key,value in before.items():assert equal(value,model.state_dict()[key])


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('method',['lora','controlnet','relora'])
@pytest.mark.parametrize('text',[False,True])
def test_actual_fp8_refiner_reference_ema_pending_resume_and_replay(tmp_path,monkeypatch,kind,profile,method,text,*,packed=False,serialized=False,inherit_request=False):
    import moss_image_reference_training_test as helper
    from moss_image_fp8_base_test import fp8_comparisons
    fp8_comparisons(monkeypatch);seen=[]
    source_path=[tmp_path/'base']
    def prepare(root):
        model=source(root,profile,packed)
        if serialized:
            source_path[0]=serialized_source(root,kind)
            model=load_transformer(source_path[0],dtype=torch.float32)
        return model
    monkeypatch.setattr(helper,'equipped',prepare)
    def make(*args,**kwargs):
        trainer=owner(*args,**kwargs,kind=None if inherit_request else kind,model_path=source_path[0])
        seen.append((trainer,fp8_state(trainer.transformer),deepcopy(trainer.transformer.latent_detail_refiner.state_dict())))
        return trainer
    monkeypatch.setattr(helper,'owner',make)
    helper.test_native_reference_updates_and_exact_continuation(tmp_path,monkeypatch,method,text,ema=True)
    for trainer,storage,branch in seen:
        assert bool(storage)==(not serialized or not inherit_request or method!='relora')
        for name,state in fp8_state(trainer.transformer).items():
            for key,value in state.items():assert equal(value,storage[name][key])
        for key,value in branch.items():assert equal(value,trainer.transformer.latent_detail_refiner.state_dict()[key])
        assert policy.metadata(trainer)
        frozen={id(p) for p in trainer.transformer.latent_detail_refiner.parameters()}
        assert frozen.isdisjoint(id(p) for group in trainer.optimizer.param_groups for p in group['params'])
        assert not any('latent_detail_refiner' in k for k in trainer.ema_shadow)
    if not text:
        trainer=seen[0][0];checkpoint=next(p for p in trainer.output_dir.glob('*step_000006.safetensors') if '_ema_' not in p.name)
        cold_generation(trainer,checkpoint,source_path[0])


@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_convrot_to_fp8_refiner_keeps_only_remaining_execution_targets(tmp_path,monkeypatch,method):
    test_actual_fp8_refiner_reference_ema_pending_resume_and_replay(tmp_path,monkeypatch,'fp8_e4m3fn','parent_hybrid',method,False,packed=True)


@pytest.mark.parametrize('damage',['missing','targets','dtype','shape','grad','scale','codes','declaration'])
def test_fp8_refiner_runtime_and_export_drift_refuse(damage):
    from moss_image_refiner_cache_test import equipped
    model=equipped().requires_grad_(False);own=SimpleNamespace(transformer=model,weight_dtype=torch.float32,config=dict(training_method='lora',latent_refiner='inherit',fp8_base_dtype='fp8_e4m3fn'))
    policy.configure(own);fp8.configure_training(own);path=next(iter(model._moss_fp8_record['targets']));layer=fp8.base_at(model,path)
    if damage=='missing':del model._moss_fp8_record
    elif damage=='targets':model._moss_fp8_record['targets'].pop(path)
    elif damage=='dtype':layer.weight=layer.weight.to(torch.float8_e5m2)
    elif damage=='shape':layer.weight=layer.weight[:1]
    elif damage=='grad':layer.weight_scale.requires_grad_(True)
    elif damage=='scale':layer.weight_scale.add_(.01)
    elif damage=='codes':layer.weight=layer.weight.roll(1,0)
    else:model._moss_fp8_record['function_sha256']='0'*64
    with pytest.raises(ValueError):
        if damage in ('scale','codes','declaration'):policy.metadata(own)
        else:policy.permitted(model)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet','relora'])
@pytest.mark.parametrize('inherit_request',[False,True])
def test_saved_fp8_full_refiner_training_resume_and_replay(tmp_path,monkeypatch,kind,method,inherit_request):
    test_actual_fp8_refiner_reference_ema_pending_resume_and_replay(tmp_path,monkeypatch,kind,'parent_hybrid',method,False,serialized=True,inherit_request=inherit_request)


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('method',['lora','controlnet','relora'])
def test_public_fp8_frozen_refiner_create_edit_yaml(tmp_path,monkeypatch,kind,method):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root,'native')
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,method,model_path_override=str(root/'base'),
        extra_training_options=dict(latent_refiner='inherit',fp8_base_dtype=kind,train_unet=method=='lora',
            train_adapter=method!='controlnet',training_dtype='fp32',**(dict(lora_dtype='fp32') if method=='relora' else {})))


@pytest.mark.parametrize('kind',fp8.DTYPES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_refined_fp8_base_window_replays_current_features_and_restores(kind,profile):
    from moss_image_refiner_cache_test import equipped
    from moss_image_native_test import inputs
    model=equipped(profile);own=SimpleNamespace(transformer=equipped(profile).requires_grad_(False),weight_dtype=torch.float32,
        config=dict(training_method='lora',latent_refiner='inherit',fp8_base_dtype=kind))
    policy.configure(own);fp8.configure_training(own)
    file=SimpleNamespace(metadata=fp8.metadata(own),name='refined',branch_name='refined',step_range=(200,800))
    active=dict(value=True);session=SimpleNamespace(file_active=lambda file:active['value'])
    before=deepcopy(model.state_dict());prepared=fp8.prepare_generation([file],model);restore=fp8.install_generation(session,[file],model,prepared)
    try:
        with torch.no_grad():
            for enabled in (True,False,True):
                active['value']=enabled;args=inputs()
                if enabled:expected=own.transformer(*args).sample
                else:
                    original=equipped(profile);expected=original(*args).sample
                torch.testing.assert_close(model(*args).sample,expected,rtol=0,atol=0)
    finally:restore()
    assert before.keys()==model.state_dict().keys()
    for key,value in before.items():assert equal(value,model.state_dict()[key])


def test_export_rejects_divergent_trainer_and_model_fp8_declarations():
    from moss_image_refiner_cache_test import equipped
    model=equipped().requires_grad_(False);own=SimpleNamespace(transformer=model,weight_dtype=torch.float32,
        config=dict(training_method='lora',latent_refiner='inherit',fp8_base_dtype='fp8_e4m3fn'))
    policy.configure(own);fp8.configure_training(own)
    own._moss_fp8_record=deepcopy(own._moss_fp8_record);own._moss_fp8_record['dtype']='fp8_e5m2'
    with pytest.raises(ValueError,match='trainer/model'):policy.metadata(own)


@pytest.mark.parametrize('method',['full','full_finetune','lora','controlnet','relora'])
@pytest.mark.parametrize('managed',[False,True])
def test_adapter_resume_rebuild_does_not_accept_changed_checkpoint_policy(method,managed):
    from moss_image_fp8_full_test import owner as original
    own=original('fp8_e4m3fn');saved=fp8.metadata(own)
    own.resume_from_checkpoint='checkpoint';own._manages_own_resume=managed
    own.config.update(training_method=method,fp8_base_dtype='fp8_e5m2',train_unet=False,train_adapter=False)
    own.train_unet=False
    if managed and method in ('lora','controlnet','relora'):
        fp8.configure_training(own)
        with pytest.raises(ValueError,match='FP8 base contract'):fp8.validate_resume(own,saved)
    else:
        with pytest.raises(ValueError,match='ownership/dtype policy'):fp8.configure_training(own)
