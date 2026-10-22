"""Folded refiner/parent scopes, canonical reduction and fail-closed replay policy."""
from copy import deepcopy
from types import SimpleNamespace
import shutil
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image import training_depth as depth,repa
from core.models.moss_image.partition import execute,training_plan
from moss_image_partition_test import owner
import moss_image_unet_folded_test as unit
from moss_image_unet_folded_integration_test import OPTIONS


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('front,back',[(0,1),(1,0)])
def test_one_sided_without_summary(profile,front,back):
    unit.test_dense_teacher_independent_surrogate_all_gradients_rng_and_repa(profile,front,back,torch.float32,True,True,summary=False)


@pytest.mark.parametrize('up,down',[(2,1),(3,1),(3,2),(1,2),(3,4)])
@pytest.mark.parametrize('hybrid',[False,True])
def test_rational_parent_teacher_and_surrogate(monkeypatch,up,down,hybrid):
    from core.models.components.parent_grid import ParentGrid
    from core.models.moss_image.residual_unet import restore_topology
    original=unit.body
    def make(profile,summary,dtype):
        value=original('residual',False,dtype);spec=deepcopy(value._residual_unet_spec)
        spec['parent_grid']=ParentGrid(down*16,up*16).declaration();restore_topology(value,None)
        if hybrid:
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,{'main':value.config.dim})
        restore_topology(value,spec)
        if summary:
            from core.models.moss_image.partition_global import configure_training,NAME
            from moss_image_partition_global_test import OPTIONS as GLOBAL
            configure_training(SimpleNamespace(transformer=value,config=GLOBAL))
            with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
        return value
    monkeypatch.setattr(unit,'body',make)
    unit.test_dense_teacher_independent_surrogate_all_gradients_rng_and_repa('parent',1,1,torch.float32,True,True,shape=(8*down,12*down))


def test_identity_parent_matches_deterministic_native_fold_values_and_shared_gradients():
    from core.rewiring.spec import build_spec
    from core.models.components.parent_grid import ParentGrid
    from core.models.moss_image.residual_unet import restore_topology,native_config
    torch.manual_seed(67)
    native=unit.body('residual',False,torch.float32);restore_topology(native,None)
    value=unit.body('residual',False,torch.float32);restore_topology(value,None)
    restore_topology(value,build_spec('moss_image',[dict(name='main',block_count=4)],[],native_config(value),parent_grid=ParentGrid(16,16).declaration()))
    missing,unexpected=value.load_state_dict(native.state_dict(),strict=False)
    assert not unexpected and all(key.startswith('parent_token_io.') for key in missing)
    value.parent_token_io.requires_grad_(False)
    for item in (native,value):unit.freeze(item,1,1);item.layers[2].eval();item.gradient_checkpointing=True
    states=torch.randn(2,8,3,5,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True);text=torch.randn(2,5,16,requires_grad=True)
    others=[v.detach().clone().requires_grad_() for v in (states,times,text)];config=dict(OPTIONS)
    before=torch.get_rng_state()
    with depth.training_forward(owner(native,config)):expected=native(states,times,text).sample
    expected.square().mean().backward();assert torch.equal(before,torch.get_rng_state())
    with depth.training_forward(owner(value,config)):actual=value(*others).sample
    actual.square().mean().backward();assert torch.equal(before,torch.get_rng_state())
    torch.testing.assert_close(actual,expected,atol=4e-6,rtol=3e-4)
    for a,b in zip((states,times,text),others):torch.testing.assert_close(a.grad,b.grad,atol=4e-6,rtol=3e-4)
    for (name,a),(key,b) in zip(native.named_parameters(),value.named_parameters()):
        assert name==key and (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=4e-6,rtol=3e-4,msg=name)


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('caption_grad',[False,True])
def test_refiner_corrected_base_features_gradients_and_single_refine(profile,mode,caption_grad):
    from moss_image_local_refiner_grid_test import equip
    from moss_image_local_refiner_test import codec,pack,unpack
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.local_refiner import prepare_training,base_context
    torch.manual_seed(47)
    value=unit.body(profile,True,torch.float32);reference=unit.body('hybrid' if profile=='hybrid_recompute' else profile,True,torch.float32)
    for item in (value,reference):
        branch=equip(item,read_vae_declaration(native_metadata(codec())))
        with torch.no_grad():branch.out.weight.normal_(std=.03)
        item.local_refiner_training_mode=mode;unit.freeze(item,1,1);prepare_training(item);item._repa_tap_depth=1
    reference.load_state_dict(value.state_dict());value.gradient_checkpointing=True
    states=torch.randn(2,8,8,12,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,requires_grad=caption_grad);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_(v.requires_grad) for v in (states,times,text)]
    trainer=owner(value,dict(OPTIONS,dit_partition_fixed_count=4,dit_partition_halo_tokens=1));plan=training_plan(trainer,states)
    calls=[];original=value.latent_detail_refiner.predict
    def predict(*args,**kwargs):calls.append(True);return original(*args,**kwargs)
    value.latent_detail_refiner.predict=predict
    before=torch.get_rng_state()
    with depth.training_forward(trainer):actual=execute(trainer,states,times,text,mask)
    after=torch.get_rng_state();actual.square().mean().backward()
    assert torch.equal(after,torch.get_rng_state()) and len(calls)==1
    branch=reference.latent_detail_refiner;captured=[]
    hook=reference.final_norm_video.register_forward_pre_hook(lambda module,args:captured.append(args[0]));del reference.latent_detail_refiner
    torch.set_rng_state(before)
    gradient_base=not(mode=='refiner_only' and not caption_grad)
    try:
        with base_context(reference,conditioning_requires_grad=caption_grad):base,_=unit.independent(reference,*others,mask,plan,True,1,1)
    finally:hook.remove();reference.add_module('latent_detail_refiner',branch)
    assert torch.equal(after,torch.get_rng_state());hidden=None
    stride=4 if gradient_base else 2
    for i,region in enumerate(plan.regions):
        window,core,local=region.input,region.core,region.core_in_input
        teacher=torch.cat(captured[i*stride:i*stride+2]).reshape(2,window.height,window.width,-1)
        if gradient_base:
            surrogate=torch.cat(captured[i*stride+2:i*stride+4]).reshape_as(teacher)
            teacher=teacher+(surrogate-surrogate.detach())
        grid=teacher.movedim(-1,1);crop=grid[...,local.top:local.bottom,local.left:local.right]
        padded=F.pad(crop,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom));hidden=padded if hidden is None else hidden+padded
    expected=pack(branch.predict(unpack(others[0]),unpack(base),hidden.movedim(1,-1),(others[1]/1000).reshape(2,1),checkpoint_blocks=False))
    expected.square().mean().backward();torch.testing.assert_close(actual,expected,atol=4e-6,rtol=3e-4)
    for a,b in zip((states,times,text),others):
        assert (a.grad is None)==(b.grad is None)
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=4e-6,rtol=3e-4)
    for (name,a),(key,b) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (a.grad is None)==(b.grad is None),name
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=4e-6,rtol=3e-4,msg=name)


@pytest.mark.parametrize('method',['full','lora','relora'])
def test_corrupt_folded_recipe_refuses_before_update(tmp_path,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,'gated');items=data(tmp_path)
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=OPTIONS)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64])
    train(baseline,items,**args);folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
    state[RUNTIME_KEY]['recipe']['unet_folded_blockskip']['surrogate']='ordinary-block-jacobians';torch.save(state,path)
    resumed=training_owner(tmp_path,folder,method,extra=OPTIONS,resume='latest');before=deepcopy(resumed.transformer.state_dict())
    with pytest.raises(ValueError):train(resumed,items,'latest',**args)
    for key,value in before.items():assert torch.equal(value,resumed.transformer.state_dict()[key]),key


def test_private_base_guard_and_cancel_restore_all_contexts(monkeypatch):
    from core.rewiring.parent_grid import _calls
    value=unit.body('parent',True,torch.float32);image=torch.randn(1,8,4,6);time=torch.tensor([300.]);text=torch.randn(1,5,16)
    with pytest.raises(ValueError,match='internal execution scope'):value(image,time,text,_folded_base=True)
    def fail(*args,**kwargs):raise RuntimeError('cancel folded teacher')
    monkeypatch.setattr(value.layers[1],'forward',fail)
    with pytest.raises(RuntimeError,match='cancel folded teacher'):
        with depth.training_forward(owner(value,OPTIONS)):value(image,time,text)
    assert depth._ACTIVE.get() is None and not depth.fold_base_active(value) and not _calls.get() and repa._ACTIVE.get() is None
