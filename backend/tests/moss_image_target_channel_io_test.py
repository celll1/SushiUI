"""MOSS channel-outer target IO: full-function and parent-head CPU oracles."""
from copy import deepcopy
import pytest
import torch
from core.models.moss_image.model import MOSSImageTransformer
from core.models.moss_image.target_channel_io import fuse,MossTargetChannelIO
from core.models.components.latent_adapter import SpatialAlignmentPair,backbone_width
from core.models.components.vae_alignment import SpatialLatentBridge
from core.models.components.vae_registry import _pack_2x2,_unpack_2x2
from core.models.components.target_channel_io import shifted
from moss_image_native_test import CONFIG
from latent_adapter_contract_test import declaration


def make_model(old,new,gaussian=False):
    record=declaration(old,new,8)
    if gaussian:
        from core.models.components.gaussian_alignment import POLICY
        from core.models.components.latent_adapter import NOISE_ESTIMATE,NOISE_OUTPUT_ESTIMATE
        record.update(version=2,noise_policy=POLICY,noise_estimate=NOISE_ESTIMATE,noise_output=NOISE_OUTPUT_ESTIMATE)
    pair=SpatialAlignmentPair(record)
    incoming,outgoing=SpatialLatentBridge(new,old),SpatialLatentBridge(old,new)
    for bridge in (incoming,outgoing):
        bridge.initialize(torch.randn(bridge.source_channels*9,bridge.target_channels)*.05,torch.randn(bridge.target_channels)*.1)
    pair.initialize_from_pair(incoming,outgoing)
    if gaussian:pair.noise_prior.capture([torch.randn(1,new,12,16) for _ in range(3)])
    model=MOSSImageTransformer(**dict(CONFIG,num_layers=3,latent_channels=backbone_width(record)*4)).eval()
    model.add_module('vae_latent_bridge',pair)
    return model,incoming,outgoing


@pytest.mark.parametrize('old,new,gaussian',[(3,7,False),(7,3,False),(4,4,False),(3,7,True)])
def test_native_target_channels_match_full_legacy_function_and_gradients(old,new,gaussian):
    torch.manual_seed(72);source,_,_=make_model(old,new,gaussian)
    target=deepcopy(source);fuse(target,target.vae_latent_bridge)
    assert target.video_embedder.in_features==target.final_linear_video.out_features==new*4
    assert target.config.latent_channels==new*4
    assert not hasattr(target.vae_latent_bridge,'input')
    x=_pack_2x2(torch.randn(2,new,8,12));text=torch.randn(2,5,16)
    for time in (torch.tensor([0.,1000.]),torch.tensor([125.,750.])):
        expected=source(x,time,text).sample;actual=target(x,time,text).sample
        torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
    target(x,time,text).sample.square().mean().backward()
    source(x,time,text).sample.square().mean().backward()
    for name,p in target.layers.named_parameters():
        torch.testing.assert_close(p.grad,dict(source.layers.named_parameters())[name].grad,atol=2e-6,rtol=3e-4)
    for p in (target.video_embedder.weight,target.final_linear_video.weight,target.vae_latent_bridge.input_halo,target.vae_latent_bridge.output_halo):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0


@pytest.mark.parametrize('factor',[2,3])
def test_parent_spatial_heads_share_native_fine_features_and_phase_readout(factor):
    from core.models.moss_image.residual_unet import native_config,restore_topology
    from core.rewiring.spec import build_spec
    from core.models.components.parent_grid import ParentGrid
    torch.manual_seed(81);model,_,_=make_model(3,7,True);fuse(model,model.vae_latent_bridge)
    restore_topology(model,build_spec('moss_image',[dict(name='main',block_count=3)],[],native_config(model),parent_grid=ParentGrid(16,16*factor).declaration()))
    with torch.no_grad():
        model.parent_token_io.features.fine_input.weight.normal_(0,.1)
        model.parent_token_io.features.phase.normal_(0,.1)
        pair=model.vae_latent_bridge;pair.output_halo.zero_();pair.output_halo[0].copy_(model.final_linear_video.weight)
        pair.output_bias.zero_();pair.output_noise.zero_()
    captured=[];handle=model.final_linear_video.register_forward_hook(lambda m,a,o:captured.append(o.detach().clone()))
    x=_pack_2x2(torch.randn(1,7,8,12));text=torch.randn(1,5,16)
    try:actual=model(x,torch.tensor([300.]),text).sample
    finally:handle.remove()
    center=_unpack_2x2(captured[0].transpose(1,2).reshape(1,28,4,6))
    torch.testing.assert_close(_unpack_2x2(actual),center+shifted(center,-1,-1),atol=1e-6,rtol=1e-6)


def test_target_io_checkpoint_identity_and_precision():
    model,_,_=make_model(3,7,True);fuse(model,model.vae_latent_bridge)
    pair=model.vae_latent_bridge;restored=MossTargetChannelIO(pair.declaration,model.config.dim)
    restored.load_state_dict(pair.state_dict(),strict=True);assert restored.ready
    original=pair.input_noise.detach().clone();pair.bfloat16().float()
    assert pair.input_noise.dtype==pair.output_noise.dtype==torch.float32
    torch.testing.assert_close(pair.input_noise,original,rtol=0,atol=0)
    mismatch=MossTargetChannelIO(dict(pair.declaration,source='registry:other'),model.config.dim)
    with pytest.raises(ValueError,match='identity'):mismatch.load_state_dict(restored.state_dict(),strict=True)



@pytest.mark.parametrize('gaussian',[False,True])
def test_existing_global_summary_projection_is_folded_with_the_codec(gaussian):
    from core.models.moss_image.partition_global import NAME,MossPartitionGlobalAdapter,metadata_for,install,validate_loaded
    torch.manual_seed(93);source,_,_=make_model(3,7,gaussian)
    summary=MossPartitionGlobalAdapter(source.config.latent_channels,source.config.dim,4,3)
    with torch.no_grad():summary.out.weight.normal_(0,.1)
    source.add_module(NAME,summary)
    target=deepcopy(source);fuse(target,target.vae_latent_bridge)
    assert target.moss_partition_global_adapter.channels==28
    x=_pack_2x2(torch.randn(2,7,8,12));time=torch.tensor([200.,800.]);text=torch.randn(2,5,16)
    torch.testing.assert_close(target(x,time,text).sample,source(x,time,text).sample,atol=2e-5,rtol=2e-5)
    declaration=metadata_for(target)
    fresh=MOSSImageTransformer(**dict(CONFIG,num_layers=3,latent_channels=28))
    install(fresh,declaration)
    fresh.vae_latent_bridge=deepcopy(target.vae_latent_bridge)
    fresh.moss_partition_global_adapter.load_state_dict(target.moss_partition_global_adapter.state_dict(),assign=True)
    validate_loaded(fresh)
    assert fresh.moss_partition_global_adapter.declaration()==target.moss_partition_global_adapter.declaration()



def test_fresh_target_calibration_preserves_optimizer_identity_including_global():
    import weakref
    from core.models.components.latent_io import resize_latent_io
    from core.models.components.wiring import MOSS_IMAGE_LATENT_IO
    from core.models.moss_image.target_channel_io import allocate_global
    from core.models.moss_image.partition_global import NAME,MossPartitionGlobalAdapter
    torch.manual_seed(51);source,incoming,outgoing=make_model(3,7,True)
    with torch.no_grad():
        source.video_embedder.weight[:,12:].zero_();source.final_linear_video.weight[12:].zero_()
    original=MossPartitionGlobalAdapter(12,source.config.dim,4,3)
    with torch.no_grad():original.out.weight.normal_(0,.1)
    expanded=MossPartitionGlobalAdapter(28,source.config.dim,4,3)
    with torch.no_grad():
        expanded.summary_queries.copy_(original.summary_queries);expanded.out.weight.copy_(original.out.weight)
        for name in ('key','value','query'):
            getattr(expanded,name).weight.zero_()
            getattr(expanded,name).weight[:,:12].copy_(getattr(original,name).weight[:,:12])
            getattr(expanded,name).weight[:,-2:].copy_(getattr(original,name).weight[:,-2:])
    source.add_module(NAME,expanded)
    target=deepcopy(source);record=dict(source.vae_latent_bridge.declaration,channel_io='target_channels_v1')
    target.vae_latent_bridge=MossTargetChannelIO(record,target.config.dim)
    pair=target.vae_latent_bridge
    pair.noise_prior.load_state_dict(source.vae_latent_bridge.noise_prior.state_dict())
    pair._source_weights=(source.video_embedder.weight[:,:12].detach().clone(),source.final_linear_video.weight[:12].detach().clone())
    pair._model_ref=weakref.ref(target);pair.__dict__['_source_global']=original
    allocate_global(target,original,record)
    identities={id(p) for p in target.parameters()}
    pair.initialize_from_pair(incoming,outgoing)
    assert identities=={id(p) for p in target.parameters()}
    assert not hasattr(pair,'_source_global') and not hasattr(pair,'_source_weights')
    x=_pack_2x2(torch.randn(1,7,8,12));time=torch.tensor([300.]);text=torch.randn(1,5,16)
    torch.testing.assert_close(target(x,time,text).sample,source(x,time,text).sample,atol=2e-5,rtol=2e-5)


def test_codec_io_and_bridge_learning_rate_ownership_and_resume_contract():
    from types import SimpleNamespace
    from core.models.moss_image.vae_alignment import optimizer_groups,optimizer_policy
    from core.training.arch.moss_image import MossImageArchHandler
    model,_,_=make_model(3,7,True);fuse(model,model.vae_latent_bridge)
    owner=SimpleNamespace(transformer=model,config=dict(training_method='full_finetune',vae_swap_io_lr_factor=7.,vae_swap_bridge_lr_factor=3.))
    groups=optimizer_groups(owner,list(model.parameters()),.01)
    by_name={group['name']:group for group in groups}
    assert by_name['moss_codec_io']['lr']==.07 and by_name['moss_codec_bridge']['lr']==.03
    named={id(p):name for name,p in model.named_parameters()}
    for name in ('video_embedder.weight','final_linear_video.weight','vae_latent_bridge.input_halo','vae_latent_bridge.output_halo'):
        assert name in [named[id(p)] for p in by_name['moss_codec_io']['params']]
    assert 'vae_latent_bridge.input_noise' in [named[id(p)] for p in by_name['moss_codec_bridge']['params']]
    flat=[id(p) for group in groups for p in group['params']]
    assert len(flat)==len(set(flat))==len(list(model.parameters()))
    arch=MossImageArchHandler();current=dict(codec_optimizer=optimizer_policy(owner))
    # The codec mismatch is checked before other runtime policy validators.
    with pytest.raises(ValueError,match='codec optimizer policy'):arch.validate_training_runtime_recipe(owner,{},current)



def test_target_summary_requires_its_saved_codec_layout():
    from core.models.moss_image.partition_global import NAME,MossPartitionGlobalAdapter,validate_loaded
    model,_,_=make_model(3,7,False)
    model.add_module(NAME,MossPartitionGlobalAdapter(28,model.config.dim,4,3,channel_io='target_channels_v1'))
    with pytest.raises(ValueError,match='layout disagrees'):validate_loaded(model)



def test_partition_native_halo_and_noise_use_the_full_canvas_once(monkeypatch):
    from core.models.moss_image.vae_alignment import input_boundary,DirectBoundary
    from core.models.moss_image.partition import Coordinates
    from core.training.partition import PartitionBox
    import torch.nn.functional as F
    model,_,_=make_model(3,7,True);fuse(model,model.vae_latent_bridge)
    pair=model.vae_latent_bridge;image=torch.randn(2,7,12,16);canvas=_pack_2x2(image)
    time=torch.tensor([200.,800.]);sigma=time/1000;box=PartitionBox(1,2,5,7)
    calls=[];estimate=pair.noise_prior.estimate
    def observe(value,*args,**kwargs):calls.append(tuple(value.shape));return estimate(value,*args,**kwargs)
    monkeypatch.setattr(pair.noise_prior,'estimate',observe)
    local=canvas[...,box.top:box.bottom,box.left:box.right]
    mapped,context=input_boundary(model,local,time,partition=Coordinates(6,8,box),full_canvas=canvas)
    assert isinstance(context,DirectBoundary) and mapped is local and calls==[tuple(image.shape)]
    expected=F.conv2d(image,pair.input_halo,stride=2,padding=1)+(1-sigma[:,None,None,None])*pair.input_bias[None,:,None,None]
    expected=expected+sigma[:,None,None,None]*F.conv2d(context.full_estimate,pair.input_noise,stride=2,padding=1)
    expected=expected.permute(0,2,3,1)[:,box.top:box.bottom,box.left:box.right]
    torch.testing.assert_close(context.embedding,expected,rtol=0,atol=0)
    torch.testing.assert_close(context.estimate,context.full_estimate[...,box.top*2:box.bottom*2,box.left*2:box.right*2],rtol=0,atol=0)


@pytest.mark.parametrize('value',[None,True,0.,-1.,1001.,float('nan'),float('inf')])
def test_codec_lr_factors_refuse_invalid_values_before_loading(value):
    from core.models.moss_image.training_options import preflight_training
    for key in ('vae_swap_io_lr_factor','vae_swap_bridge_lr_factor'):
        with pytest.raises(ValueError,match=key):preflight_training({key:value},method='full')



def test_frozen_dit_full_run_does_not_bind_inactive_codec_lr_factors():
    from types import SimpleNamespace
    from core.models.moss_image.vae_alignment import optimizer_policy
    model,_,_=make_model(3,7,False);fuse(model,model.vae_latent_bridge)
    owner=SimpleNamespace(transformer=model,train_unet=False,config=dict(training_method='full_finetune',vae_swap_io_lr_factor=7.))
    assert optimizer_policy(owner) is None
