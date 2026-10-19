"""Native channel bases preserve paired functions and keep new directions trainable."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from core.models.components.native_channel_basis import POLICY,ProjectionSeed,bind_seed,fold_input,fold_output
from core.models.components.latent_adapter import SpatialAlignmentPair,NOISE_ESTIMATE,NOISE_OUTPUT_ESTIMATE
from core.models.components.latent_io import resize_latent_io
from core.models.components.vae_alignment import SpatialLatentBridge
from core.models.components.wiring import LatentIOSpec
from backend.tests.latent_adapter_contract_test import declaration


class SmallConv(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.incoming=nn.Conv2d(channels,8,3,padding=1)
        self.body=nn.Conv2d(8,8,3,padding=1)
        self.outgoing=nn.Conv2d(8,channels,3,padding=1)
    def forward(self,value):
        return self.outgoing(F.silu(self.body(F.silu(self.incoming(value)))))


@pytest.mark.parametrize('old,new,gaussian',[(2,5,False),(3,3,False),(5,2,False),(2,5,True),(5,2,True)])
@pytest.mark.parametrize('kind',['eps_minus_x0','x0_minus_eps','epsilon','v','x0'])
def test_full_spatial_function_and_new_direction_gradients(old,new,gaussian,kind):
    torch.manual_seed(42)
    original=SmallConv(old)
    model=deepcopy(original)
    spec=LatentIOSpec('incoming','outgoing','conv','conv','','',1,0,1,True)
    seed=ProjectionSeed.capture(model,spec,old)
    resize_latent_io(model,spec,new)
    ids={name:id(value) for name,value in model.named_parameters()}
    record=dict(declaration(old,new),channel_io=POLICY)
    if gaussian:
        from core.models.components.gaussian_alignment import POLICY as NOISE,GaussianNoiseAlignment
        record.update(version=2,noise_policy=NOISE,noise_estimate=NOISE_ESTIMATE,noise_output=NOISE_OUTPUT_ESTIMATE)
    pair=SpatialAlignmentPair(record)
    incoming,outgoing=SpatialLatentBridge(new,old),SpatialLatentBridge(old,new)
    for bridge in (incoming,outgoing):
        bridge.initialize(torch.randn(bridge.source_channels*9,bridge.target_channels)*.04,
                          torch.randn(bridge.target_channels)*.1)
    noise=None
    if gaussian and new>=old:
        legacy=dict(record);legacy.pop('channel_io')
        noise=GaussianNoiseAlignment(legacy);noise.capture(incoming,outgoing)
    if gaussian:
        pair.noise_prior.capture([torch.randn(1,new,8,12) for _ in range(3)])
    bind_seed(pair,seed)
    pair.initialize_from_pair(incoming,outgoing)
    assert ids=={name:id(value) for name,value in model.named_parameters()}
    assert pair.input.source_channels==pair.input.target_channels==new
    assert pair.output.source_channels==pair.output.target_channels==new
    assert not hasattr(pair,'_native_projection_seeds')
    restored=SpatialAlignmentPair(record)
    restored.load_state_dict(pair.state_dict(),strict=True)
    assert restored.ready
    state=torch.randn(2,new,8,12);sigma=torch.tensor([.25,.75]);fraction=sigma[:,None,None,None]
    alpha=(1-sigma.square()).sqrt() if kind in ('epsilon','v') else 1-sigma
    estimate=pair.noise_prior.estimate(state,sigma,alpha=alpha) if gaussian else None
    old_input=incoming.diffusion_state(state,alpha=alpha)
    if noise is not None:old_input=old_input+fraction*noise.input_delta(estimate)
    expected=outgoing.prediction(original(old_input),kind=kind,sigma=sigma)
    if noise is not None and kind!='x0':
        coefficient=alpha[:,None,None,None] if kind=='v' else (-1 if kind=='x0_minus_eps' else 1)
        expected=expected+coefficient*noise.residual(estimate)
    native=model(restored.diffusion_state(state,alpha=alpha,sigma=sigma))
    actual=restored.prediction(native,kind=kind,x_t=state,sigma=sigma,alpha=alpha)
    assert actual.shape==state.shape and torch.isfinite(actual).all()
    if new>=old:torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    else:assert pair._native_basis_receipt['projected']
    (actual-torch.randn_like(actual)).square().mean().backward()
    assert model.outgoing.weight.grad.abs().sum()>0
    if new>old:
        u,_,vh=torch.linalg.svd(incoming.projection.weight.double()[:,:,1,1],full_matrices=False)
        basis=u@vh
        complement=torch.eye(new,dtype=torch.float64)-basis.T@basis
        assert (complement@model.outgoing.weight.grad.double().flatten(1)).abs().sum()>1e-7


@pytest.mark.parametrize('incoming,outgoing',[('outer','outer'),('inner','inner'),('outer','inner'),('inner','outer')])
def test_patch_orders_padding_and_repeated_inputs(incoming,outgoing):
    torch.manual_seed(7)
    old,new,d,p,repeat,extra=3,5,8,4,2,1
    basis=torch.randn(old,new,dtype=torch.float64)
    spec=LatentIOSpec('','','packed_linear','packed_linear',incoming,outgoing,p,extra,repeat,True)
    original=torch.randn(d,repeat*(old+extra)*p,dtype=torch.float64)
    source=torch.randn(2,repeat,new+extra,p,dtype=torch.float64)
    target=torch.einsum('drnk,cn->drck',source[:,:,:new],basis)
    target=torch.cat((target,source[:,:,new:]),2)
    if incoming=='inner':source,target=source.transpose(2,3),target.transpose(2,3)
    converted=fold_input(original,basis,spec,target_shape=(d,repeat*(new+extra)*p))
    torch.testing.assert_close(F.linear(source.flatten(1),converted),F.linear(target.flatten(1),original))
    weight=torch.randn(old*p,d,dtype=torch.float64)
    hidden=torch.randn(2,d,dtype=torch.float64)
    values=F.linear(hidden,weight).reshape(2,old,p) if outgoing=='outer' else F.linear(hidden,weight).reshape(2,p,old).transpose(1,2)
    expected=torch.einsum('bcp,cn->bnp',values,basis)
    if outgoing=='inner':expected=expected.transpose(1,2)
    converted=fold_output(weight,basis,spec,target_shape=(new*p,d),old_channels=old)
    torch.testing.assert_close(F.linear(hidden,converted),expected.flatten(1))


def test_transposed_temporal_head_uses_the_output_channel_axis():
    spec=LatentIOSpec('','','conv','conv_transpose','','',1,0,3,True)
    weight=torch.randn(8,3,4,dtype=torch.float64)
    basis=torch.randn(3,5,dtype=torch.float64)
    converted=fold_output(weight,basis,spec,target_shape=(8,5,4),old_channels=3)
    hidden=torch.randn(2,8,6,dtype=torch.float64)
    expected=torch.einsum('bct,cn->bnt',F.conv_transpose1d(hidden,weight,stride=4),basis)
    torch.testing.assert_close(F.conv_transpose1d(hidden,converted,stride=4),expected)


@pytest.mark.parametrize('payload',[False,True])
@pytest.mark.parametrize('order,phases,coordinates',[('outer',1,2),('inner',4,3)])
def test_side_inputs_preserve_patch_order_and_coordinate_columns(payload,order,phases,coordinates):
    from core.models.components.native_channel_basis import AuxiliaryInputSeed
    model=nn.Module()
    module=nn.Module()
    for name in ('key','value','query'):setattr(module,name,nn.Linear(3*phases+coordinates,8,bias=False))
    if payload:model.packet={'state':{k:v.clone() for k,v in module.state_dict().items()}}
    else:model.adapter=module
    seed=AuxiliaryInputSeed.capture(model,'adapter','packet',3,phases=phases,order=order,coordinates=coordinates)
    basis=torch.linalg.svd(torch.randn(3,5,dtype=torch.float64),full_matrices=False)
    basis=basis.U@basis.Vh
    if payload:
        model.packet['state']={k:torch.zeros(8,5*phases+coordinates) for k in model.packet['state']}
    else:
        for name in ('key','value','query'):setattr(module,name,nn.Linear(5*phases+coordinates,8,bias=False))
    for original,(_,value) in zip(seed.weights.values(),seed.prepare(basis)):
        torch.testing.assert_close(value[:,-coordinates:],original[:,-coordinates:])
        packet=torch.randn(2,5,phases,dtype=torch.float64)
        source=torch.einsum('bnp,cn->bcp',packet,basis)
        if order=='inner':packet,source=packet.transpose(1,2),source.transpose(1,2)
        coordinate=torch.randn(2,coordinates,dtype=torch.float64)
        torch.testing.assert_close(F.linear(torch.cat((packet.flatten(1),coordinate),1),value),
            F.linear(torch.cat((source.flatten(1),coordinate),1),original))


def test_calibration_updates_fresh_ema_in_place_and_rejects_started_ema():
    from types import SimpleNamespace
    model=SmallConv(2)
    spec=LatentIOSpec('incoming','outgoing','conv','conv','','',1,0,1,True)
    seed=ProjectionSeed.capture(model,spec,2)
    resize_latent_io(model,spec,5)
    pair=SpatialAlignmentPair(dict(declaration(2,5),channel_io=POLICY))
    model.pair=pair
    order=list(model.named_parameters())
    trainer=SimpleNamespace(use_ema=True,_ema_step_counter=1,_ema_param_order=order,
        ema_shadow={name:parameter.detach().clone() for name,parameter in order})
    bind_seed(pair,seed,trainer=trainer)
    bridges=SpatialLatentBridge(5,2),SpatialLatentBridge(2,5)
    for bridge in bridges:
        bridge.initialize(torch.randn(bridge.source_channels*9,bridge.target_channels)*.1,
            torch.randn(bridge.target_channels)*.1)
    before={name:p.clone() for name,p in model.named_parameters()}
    with pytest.raises(ValueError,match='unstarted EMA'):pair.initialize_from_pair(*bridges)
    for name,p in model.named_parameters():torch.testing.assert_close(p,before[name],rtol=0,atol=0)
    trainer._ema_step_counter=0
    pair.initialize_from_pair(*bridges)
    for name,p in model.named_parameters():torch.testing.assert_close(trainer.ema_shadow[name],p,rtol=0,atol=0)
    assert [(name,id(p)) for name,p in order]==[(name,id(p)) for name,p in model.named_parameters()]
