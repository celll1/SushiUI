"""Optimized ConvRot/refiner CPU graph and artifact contracts; no CUDA acceptance."""
from copy import deepcopy
from types import SimpleNamespace
import pytest
import torch
from core.models.moss_image import frozen_refiner as frozen,convrot_training as policy
from moss_image_packed_frozen_refiner_adapter_test import source

MODES=('transient_bf16','cached_bf16','prefetch_bf16')


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('algorithm',['lora','loha','lokr'])
@pytest.mark.parametrize('controlled',[False,True])
def test_optimized_refiner_independent_dense_graph(tmp_path,monkeypatch,mode,profile,algorithm,controlled):
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_refiner_conditioning_test import lora_file,session,control_model,manual_refined
    from core.models.common.convrot_int8_linear import materialize_convrot_linears
    cpu_backend(monkeypatch);actual=source(tmp_path,profile,torch.bfloat16).requires_grad_(False);reference=deepcopy(actual)
    paths=list(policy.packed(actual));before={p:deepcopy(m.state_dict()) for p,m in policy.packed(actual).items()}
    assert materialize_convrot_linears(reference,torch.bfloat16)>0
    del reference._moss_dit_execution
    hooks=[reference.get_submodule(p).register_forward_hook(lambda _m,_a,out:out+.03125) for p in paths]
    config=dict(training_method='lora',latent_refiner='inherit',qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16')
    trainer=SimpleNamespace(transformer=actual,config=config,device='cpu',weight_dtype=torch.bfloat16,training_dtype=torch.bfloat16)
    frozen.configure(trainer);policy.configure_training(trainer)
    frozen.configure(SimpleNamespace(transformer=reference,config=dict(latent_refiner='inherit')))
    path=lora_file(tmp_path,actual,algorithm);sessions=[]
    try:
        for model in (actual,reference):
            own,part=session(model,path);sessions.append((own,part))
            for item in own.state('transformer').owned:
                for p in item.composite().get_branch(item.branch_name).trainable_parameters():p.requires_grad_(True)
            model.train()
        actual.gradient_checkpointing=True
        control=control_model(actual) if controlled else None;other=deepcopy(control)
        if control is not None:control._moss_convrot_record=deepcopy(trainer.moss_convrot_report['record'])
        x=torch.randn(2,8,4,6,dtype=torch.bfloat16,requires_grad=True);t=torch.tensor([320.,760.],requires_grad=True)
        text=torch.randn(2,5,256,dtype=torch.bfloat16,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
        values=[v.detach().clone().requires_grad_() for v in (x,t,text)];pixels=torch.rand(2,3,64,96) if controlled else None
        actual_out=actual(x,t,text,mask,control=control,control_images=pixels).sample
        expected=manual_refined(reference,*values,mask,other,pixels)
        torch.testing.assert_close(actual_out,expected,atol=.012,rtol=.012)
        actual_out.float().square().mean().backward();expected.float().square().mean().backward()
        for a,b in zip((x,t,text),values):
            assert a.grad is not None and a.grad.abs().sum()>0
            torch.testing.assert_close(a.grad,b.grad,atol=.012,rtol=.012)
        grads={k:p.grad for k,p in reference.named_parameters() if p.requires_grad}
        for name,p in actual.named_parameters():
            if not p.requires_grad:continue
            if p.grad is None:assert grads[name] is None
            else:torch.testing.assert_close(p.grad,grads[name],atol=.012,rtol=.012,msg=name)
        if controlled:
            for a,b in zip(control.parameters(),other.parameters()):
                if a.grad is None:assert b.grad is None
                else:torch.testing.assert_close(a.grad,b.grad,atol=.012,rtol=.012)
        for name,m in policy.packed(actual).items():
            for key,value in before[name].items():assert torch.equal(value,m.state_dict()[key])
        assert all(not p.requires_grad and p.grad is None for p in actual.latent_detail_refiner.parameters())
        frozen.metadata(trainer)
        assert policy.refiner_execution(actual)
    finally:
        policy.release_cache(actual,'cpu')
        for own,part in sessions:own.unload([part])
        for hook in hooks:hook.remove()


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('partitioned',[False,True])
def test_real_optimized_refiner_qwen_pending_preview_and_generation(tmp_path,monkeypatch,mode,profile,partitioned,*,blocks=0,corrupt=False,resume_mode=None):
    import core.training.lora_trainer as module
    import moss_image_frozen_caption_relora_test as fixture
    from moss_image_convrot_integration_test import test_actual_qwen_pending_optimizer_preview_and_generation as run
    owners=[];base=module.LoRATrainer
    class Trainer(base):
        def __init__(self,*args,**kwargs):
            kwargs['train_config'].update(latent_refiner='inherit',latent_refiner_training_mode='base_only',dit_rewiring_mode='inherit')
            super().__init__(*args,**kwargs);owners.append(self)
    monkeypatch.setattr(module,'LoRATrainer',Trainer)
    monkeypatch.setattr(fixture,'source',lambda root,profile,**kwargs:source(root,profile))
    run(tmp_path,monkeypatch,mode,profile,partitioned,blocks=blocks,corrupt=corrupt,resume_mode=resume_mode)
    for trainer in owners:
        assert frozen.permitted(trainer.transformer)
        frozen.metadata(trainer)
        ids={id(p) for p in trainer.transformer.latent_detail_refiner.parameters()}
        assert ids.isdisjoint(id(p) for g in trainer.optimizer.param_groups for p in g['params'])
        assert not any('latent_detail_refiner' in key for key in trainer.ema_shadow)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
def test_transient_refiner_h2d_streaming(tmp_path,monkeypatch,profile):
    test_real_optimized_refiner_qwen_pending_preview_and_generation(tmp_path,monkeypatch,'transient_bf16',profile,True,blocks=3)


@pytest.mark.parametrize('mode',MODES)
def test_optimized_refiner_changed_function_refuses_resume(tmp_path,monkeypatch,mode):
    test_real_optimized_refiner_qwen_pending_preview_and_generation(tmp_path,monkeypatch,mode,'native',False,corrupt=True)


@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('damage',['record','record_type','mode_type','function','targets','force','fused','cached','prefetch'])
def test_optimized_refiner_live_execution_guard(tmp_path,monkeypatch,mode,damage):
    from moss_image_convrot_cpu_backend import cpu_backend
    cpu_backend(monkeypatch);model=source(tmp_path,dtype=torch.bfloat16).requires_grad_(False)
    trainer=SimpleNamespace(transformer=model,config=dict(latent_refiner='inherit',training_method='lora',weight_dtype='bf16',training_dtype='bf16',qwen_convrot_training_forward=mode),
        device='cpu',weight_dtype=torch.bfloat16,training_dtype=torch.bfloat16)
    frozen.configure(trainer);policy.configure_training(trainer);model.train()
    calls=[];hook=model.layers[0].register_forward_pre_hook(lambda *_:calls.append(1))
    args=(torch.zeros(1,8,4,4),torch.tensor([400.]),torch.zeros(1,5,256,dtype=torch.bfloat16))
    try:
        with torch.no_grad():assert torch.isfinite(model(*args).sample).all()
        assert calls;calls.clear();child=next(iter(policy.packed(model).values()))
        if damage=='record':del model._moss_convrot_report
        elif damage=='record_type':model._moss_convrot_report['record']=object()
        elif damage=='mode_type':model._moss_convrot_report['mode']=[]
        elif damage=='function':model._moss_convrot_report['record']['base_function']='dequantized'
        elif damage=='targets':model._moss_convrot_report['record']['targets'].pop()
        elif damage=='force':child._force_dequant=True
        elif damage=='fused':child._frozen_training_fused=False
        elif damage=='cached':child._frozen_training_cached_backward=not child._frozen_training_cached_backward
        else:child._frozen_training_prefetch_backward=not child._frozen_training_prefetch_backward
        with pytest.raises(ValueError,match='ConvRot'):model(*args)
        assert not calls
    finally:hook.remove();policy.release_cache(model,'cpu')


@pytest.mark.parametrize('mode',MODES)
def test_public_optimized_refiner_create_edit_yaml(tmp_path,monkeypatch,mode):
    from moss_image_training_public_test import test_public_http_create_edit_and_yaml_preflight
    root=tmp_path/'source';root.mkdir();source(root)
    test_public_http_create_edit_and_yaml_preflight(tmp_path,monkeypatch,'lora',model_path_override=str(root/'base'),
        extra_training_options=dict(latent_refiner='inherit',qwen_convrot_training_forward=mode,weight_dtype='bf16',training_dtype='bf16'))


@pytest.mark.parametrize('mode,resume_mode',[('cached_bf16','prefetch_bf16'),('prefetch_bf16','cached_bf16')])
def test_same_optimized_function_continues_across_cache_policy(tmp_path,monkeypatch,mode,resume_mode):
    test_real_optimized_refiner_qwen_pending_preview_and_generation(tmp_path,monkeypatch,mode,'parent_hybrid',True,resume_mode=resume_mode)


@pytest.mark.parametrize('profile',['native','parent_hybrid'])
@pytest.mark.parametrize('function',['dequantized','convrot_bf16'])
def test_equipped_generation_active_window_zero_and_rollback(tmp_path,monkeypatch,profile,function):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from moss_image_convrot_cpu_backend import cpu_backend
    from moss_image_convrot_generation_test import artifact
    from core.models.moss_image.lora import make_session,component
    from core.models.moss_image.topology_adapter import load_session
    cpu_backend(monkeypatch);model=source(tmp_path,profile,torch.bfloat16).eval()
    before={k:v.clone() for k,v in model.state_dict().items()};binding=frozen.declaration(model)
    base=model.layers[0].proj['q'];path,_,_=artifact(tmp_path,model,function)
    with safe_open(str(path),framework='pt',device='cpu') as handle:metadata=handle.metadata()
    from core.models.moss_image.residual_unet import model_topology_metadata
    metadata.update(model_topology_metadata(model))
    metadata[frozen.KEY]=json.dumps(binding);save_file(load_file(str(path)),str(path),metadata=metadata)
    session=make_session(str,lambda *a:None);part=component(model)
    args=(torch.randn(1,8,4,4),torch.tensor([400.]),torch.randn(1,5,256,dtype=torch.bfloat16))
    with torch.no_grad():native=model(*args).sample
    try:
        load_session(session,[dict(path=str(path),step_range=[250,750])],model,part)
        with torch.no_grad():
            for step in (0,7):
                session.set_step(step,8);torch.testing.assert_close(model(*args).sample,native,rtol=0,atol=0)
            session.set_step(5,8);active=model(*args).sample
            assert torch.isfinite(active).all() and not torch.equal(active,native)
        session.unload([part]);load_session(session,[dict(path=str(path),strength=0.)],model,part)
        with torch.no_grad():torch.testing.assert_close(model(*args).sample,native,rtol=0,atol=0)
        session.unload([part]);metadata[frozen.KEY]=json.dumps(dict(binding,weights_sha256='0'*64))
        save_file(load_file(str(path)),str(path),metadata=metadata)
        with pytest.raises(ValueError,match='refiner'):load_session(session,[dict(path=str(path))],model,part)
        assert model.layers[0].proj['q'] is base and policy.describe(model) is None
        assert frozen.declaration(model)==binding
        for key,value in model.state_dict().items():assert torch.equal(value,before[key])
        with torch.no_grad():torch.testing.assert_close(model(*args).sample,native,rtol=0,atol=0)
    finally:session.unload([part])
