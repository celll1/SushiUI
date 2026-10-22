"""Rational grids, refiner gradients, canonical parity and route-recipe boundaries."""
from copy import deepcopy
from types import SimpleNamespace
import sys,shutil
import pytest
import torch
import torch.nn.functional as F
from core.models.moss_image import training_depth as depth
from core.models.moss_image.partition import execute,training_plan
from moss_image_partition_test import owner
import moss_image_unet_routing_test as unit
from moss_image_unet_routing_integration_test import config


@pytest.mark.parametrize('up,down',[(2,1),(3,1),(3,2),(1,2),(3,4)])
@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('span',['down','up'])
def test_rational_parent_route_positions_gradients_and_rng(monkeypatch,up,down,hybrid,span):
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
            from moss_image_partition_global_test import OPTIONS
            configure_training(SimpleNamespace(transformer=value,config=OPTIONS))
            with torch.no_grad():getattr(value,NAME).out.weight.normal_(std=.1)
        return value
    monkeypatch.setattr(unit,'body',make)
    unit.test_cross_resolution_routing_all_gradients_rotary_text_and_rng(monkeypatch,'parent_hybrid' if hybrid else 'parent',
        'combined',span,torch.float32,True,True,ratio=(up,down),shape=(8*down,12*down))


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute','nested','anisotropic'])
@pytest.mark.parametrize('kind',['tread','combined'])
def test_without_global_summaries(monkeypatch,profile,kind):
    unit.test_cross_resolution_routing_all_gradients_rotary_text_and_rng(monkeypatch,profile,kind,'down',torch.float32,True,True,summary=False)


@pytest.mark.parametrize('kind',['tread','combined'])
def test_identity_parent_matches_canonical_native_span_math_and_rng(kind):
    from core.rewiring.spec import build_spec
    from core.models.components.parent_grid import ParentGrid
    from core.models.moss_image.residual_unet import restore_topology,native_config
    torch.manual_seed(53)
    native=unit.body('residual',False,torch.float32);restore_topology(native,None)
    value=unit.body('residual',False,torch.float32);restore_topology(value,None)
    restore_topology(value,build_spec('moss_image',[dict(name='main',block_count=4)],[],native_config(value),parent_grid=ParentGrid(16,16).declaration()))
    missing,unexpected=value.load_state_dict(native.state_dict(),strict=False)
    assert not unexpected and missing and all(key.startswith('parent_token_io.') for key in missing)
    value.parent_token_io.requires_grad_(False)
    value.gradient_checkpointing=True;native.gradient_checkpointing=True
    settings=dict(unit.options(kind,'down'),repa_enable=False)
    image=torch.randn(2,8,3,5,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_() for v in (image,times,text)]
    before=torch.get_rng_state()
    with depth.training_forward(owner(native,settings)):expected=native(image,times,text,mask).sample
    after=torch.get_rng_state();expected.square().mean().backward();assert torch.equal(after,torch.get_rng_state())
    torch.set_rng_state(before)
    with depth.training_forward(owner(value,settings)):actual=value(*others,mask).sample
    assert torch.equal(after,torch.get_rng_state()) and torch.equal(expected,actual)
    actual.square().mean().backward();assert torch.equal(after,torch.get_rng_state())
    for a,b in zip((image,times,text),others):torch.testing.assert_close(a.grad,b.grad,atol=4e-6,rtol=3e-4)
    for (name,a),(key,b) in zip(native.named_parameters(),value.named_parameters()):
        assert name==key;torch.testing.assert_close(a.grad,b.grad,atol=4e-6,rtol=3e-4,msg=name)


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
@pytest.mark.parametrize('caption_grad',[False,True])
def test_refiner_restored_route_canvas_all_gradients(monkeypatch,profile,mode,caption_grad):
    from moss_image_local_refiner_grid_test import equip
    from moss_image_local_refiner_test import codec,pack,unpack
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.vae_source import read_vae_declaration
    from core.models.moss_image.local_refiner import prepare_training,base_context
    import core.models.moss_image.residual_unet as runtime
    torch.manual_seed(91)
    value=unit.body(profile,True,torch.float32);reference=unit.body('hybrid' if profile=='hybrid_recompute' else profile,True,torch.float32)
    for item in (value,reference):
        branch=equip(item,read_vae_declaration(native_metadata(codec())))
        with torch.no_grad():branch.out.weight.normal_(std=.03)
        item.local_refiner_training_mode=mode;prepare_training(item)
    reference.load_state_dict(value.state_dict());value.gradient_checkpointing=True
    states=torch.randn(2,8,8,12,requires_grad=True);times=torch.tensor([200.,600.],requires_grad=True)
    text=torch.randn(2,5,16,requires_grad=caption_grad);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,1]],dtype=torch.bool)
    others=[v.detach().clone().requires_grad_(v.requires_grad) for v in (states,times,text)]
    settings=config();trainer=owner(value,dict(settings,dit_partition_fixed_count=4,dit_partition_halo_tokens=1));plan=training_plan(trainer,states)
    before=torch.get_rng_state()
    with depth.training_forward(trainer):actual=execute(trainer,states,times,text,mask)
    after=torch.get_rng_state();actual.square().mean().backward();assert torch.equal(after,torch.get_rng_state())
    branch=reference.latent_detail_refiner;captured=[]
    hook=reference.final_norm_video.register_forward_pre_hook(lambda module,args:captured.append(args[0]));del reference.latent_detail_refiner
    monkeypatch.setattr(runtime,'run_joint',unit.oracle_port);torch.set_rng_state(before)
    try:
        with base_context(reference,conditioning_requires_grad=caption_grad):
            base,_=unit.independent(reference,*others,mask,plan,profile,(2,1) if profile=='parent' else (1,1),settings,True)
    finally:hook.remove();reference.add_module('latent_detail_refiner',branch)
    assert torch.equal(after,torch.get_rng_state());hidden=None
    for i,region in enumerate(plan.regions):
        window,core,local=region.input,region.core,region.core_in_input
        grid=torch.cat(captured[i*2:(i+1)*2]).reshape(2,window.height,window.width,-1).movedim(-1,1)
        crop=grid[...,local.top:local.bottom,local.left:local.right]
        padded=F.pad(crop,(core.left,plan.full_width-core.right,core.top,plan.full_height-core.bottom));hidden=padded if hidden is None else hidden+padded
    expected=pack(branch.predict(unpack(others[0]),unpack(base),hidden.movedim(1,-1),(others[1]/1000).reshape(2,1),checkpoint_blocks=False))
    expected.square().mean().backward();torch.testing.assert_close(actual,expected,atol=4e-6,rtol=3e-4)
    for left,right in zip((states,times,text),others):
        assert (left.grad is None)==(right.grad is None)
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=3e-4)
    for (name,left),(key,right) in zip(value.named_parameters(),reference.named_parameters()):
        assert name==key and (left.grad is None)==(right.grad is None),name
        if left.grad is not None:torch.testing.assert_close(left.grad,right.grad,atol=4e-6,rtol=3e-4,msg=name)


@pytest.mark.parametrize('method',['full','lora','relora'])
def test_corrupt_routing_transport_recipe_refuses_before_update(tmp_path,method):
    from moss_image_frozen_caption_relora_test import source
    from moss_image_unet_partition_test import training_owner,data
    from moss_image_control_training_test import train
    from core.training.checkpoint_runtime import RUNTIME_KEY
    source(tmp_path,'gated');items=data(tmp_path);settings=config()
    baseline=training_owner(tmp_path,tmp_path/'baseline'/'run',method,extra=settings)
    args=dict(total_steps=4,save_every_n_steps=2,multi_noise_timesteps=2,gradient_accumulation_steps=3,base_resolutions=[64])
    train(baseline,items,**args);folder=tmp_path/'resumed'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'):shutil.copy2(file,folder/file.name)
    path=folder/'run_step_000002_optimizer.pt';state=torch.load(path,map_location='cpu',weights_only=True)
    state[RUNTIME_KEY]['recipe']['unet_token_routing']['transport']='missing-scatter';torch.save(state,path)
    resumed=training_owner(tmp_path,folder,method,extra=settings,resume='latest');before=deepcopy(resumed.transformer.state_dict())
    with pytest.raises(ValueError):train(resumed,items,'latest',**args)
    for key,value in before.items():assert torch.equal(value,resumed.transformer.state_dict()[key]),key


@pytest.mark.parametrize('algorithm,decompose',[('loha',False),('lokr',False),('lora',True)])
def test_extended_adapter_pending_continuation(tmp_path,monkeypatch,algorithm,decompose):
    import moss_image_trainer_test as shared
    from moss_image_frozen_caption_relora_test import source
    from moss_image_partition_global_test import OPTIONS as GLOBAL
    monkeypatch.setattr(shared,'saved_components',lambda root:source(root,'gated'))
    shared.test_shared_checkpoint_weight_and_optimizer_continuation(tmp_path,monkeypatch,'lora',2,4,8,2,
        algorithm=algorithm,decompose=decompose,resolution=64,depth_options=dict(GLOBAL,**config()))


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid_recompute'])
def test_zero_routing_ratio_preserves_stochastic_output_and_rng(profile):
    torch.manual_seed(37)
    value=unit.body(profile,True,torch.float32);reference=unit.body(profile,True,torch.float32);reference.load_state_dict(value.state_dict())
    value.gradient_checkpointing=True;reference.gradient_checkpointing=True
    image=torch.randn(2,8,4,6);times=torch.tensor([200.,600.]);text=torch.randn(2,5,16)
    settings=dict(config(),tread_drop_ratio=0.)
    before=torch.get_rng_state()
    with depth.training_forward(owner(reference,dict(settings,tread_enable=False))):expected=reference(image,times,text).sample
    after=torch.get_rng_state();torch.set_rng_state(before)
    with depth.training_forward(owner(value,settings)):actual=value(image,times,text).sample
    assert torch.equal(expected,actual) and torch.equal(after,torch.get_rng_state()) and depth._ACTIVE.get() is None


def test_single_cell_parent_grid_disables_routing_without_random_selection():
    from core.rewiring.spec import build_spec
    from core.models.components.parent_grid import ParentGrid
    from core.models.moss_image.residual_unet import restore_topology,native_config
    def make():
        value=unit.body('residual',False,torch.float32);restore_topology(value,None)
        restore_topology(value,build_spec('moss_image',[dict(name='main',block_count=4)],[],native_config(value),parent_grid=ParentGrid(16,8).declaration()))
        return value
    value=make();reference=make();reference.load_state_dict(value.state_dict())
    image=torch.randn(1,8,2,2);times=torch.tensor([300.]);text=torch.randn(1,2,16);settings=config()
    before=torch.get_rng_state()
    with depth.training_forward(owner(reference,dict(settings,tread_enable=False))):expected=reference(image,times,text).sample
    after=torch.get_rng_state();torch.set_rng_state(before)
    with depth.training_forward(owner(value,settings)):
        actual=value(image,times,text).sample
        assert depth._ACTIVE.get()['unet_indices']=={(1,1):None}
    assert torch.equal(expected,actual) and torch.equal(after,torch.get_rng_state())


def test_unknown_replay_grid_refuses_without_redrawing_rng():
    before=torch.get_rng_state()
    state=dict(ratio=.5,start=0,end=2,unet_indices={(2,2):torch.tensor([0,2])})
    with pytest.raises(ValueError,match='undeclared replay grid'):depth.unet_kept(state,1,2,3)
    assert torch.equal(before,torch.get_rng_state())
