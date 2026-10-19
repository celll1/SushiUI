"""Opt-in CUDA acceptance; ordinary CPU suites never initialize a CUDA context."""
import os

import pytest
import torch

from native_channel_basis_test import SmallConv
from core.models.components.native_channel_basis import POLICY,ProjectionSeed,bind_seed
from core.models.components.latent_adapter import SpatialAlignmentPair
from core.models.components.latent_io import resize_latent_io
from core.models.components.vae_alignment import SpatialLatentBridge
from core.models.components.wiring import LatentIOSpec
from latent_adapter_contract_test import declaration


@pytest.fixture(autouse=True)
def full_precision_kernels():
    matmul,cudnn=torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    try:yield
    finally:
        torch.backends.cuda.matmul.allow_tf32=matmul
        torch.backends.cudnn.allow_tf32=cudnn


@pytest.mark.skipif(os.environ.get('SUSHI_NATIVE_CHANNEL_GPU_SMOKE')!='1',reason='Explicit idle-GPU acceptance only')
@pytest.mark.parametrize('old,new',[(4,16),(16,64),(64,16)])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_cuda_native_channel_forward_backward_restore(tmp_path,old,new,dtype):
    from copy import deepcopy
    from contextlib import nullcontext
    assert torch.cuda.is_available()
    torch.manual_seed(91)
    source=SmallConv(old)
    native=deepcopy(source)
    spec=LatentIOSpec('incoming','outgoing','conv','conv','','',1,0,1,True)
    seed=ProjectionSeed.capture(native,spec,old)
    resize_latent_io(native,spec,new)
    record=dict(declaration(old,new),channel_io=POLICY)
    pair=SpatialAlignmentPair(record)
    incoming,outgoing=SpatialLatentBridge(new,old),SpatialLatentBridge(old,new)
    for bridge in (incoming,outgoing):
        bridge.initialize(torch.randn(bridge.source_channels*9,bridge.target_channels)*.02,
            torch.randn(bridge.target_channels)*.02)
    bind_seed(pair,seed);pair.initialize_from_pair(incoming,outgoing)
    source,native,pair,incoming,outgoing=[module.cuda() for module in (source,native,pair,incoming,outgoing)]
    state=torch.randn(2,new,16,24,device='cuda');sigma=torch.tensor([.25,.75],device='cuda')
    with torch.no_grad():expected=outgoing.flow_velocity(source(incoming.flow_state(state,sigma)),convention='eps_minus_x0')
    precision=torch.autocast('cuda',dtype=dtype) if dtype==torch.bfloat16 else nullcontext()
    with precision:actual=pair.flow_velocity(native(pair.flow_state(state,sigma)),convention='eps_minus_x0')
    assert actual.shape==state.shape and torch.isfinite(actual).all()
    if new>=old:
        relative=float((actual.float()-expected).square().mean()/expected.square().mean().clamp_min(1e-8))
        assert relative<(1e-3 if dtype==torch.bfloat16 else 1e-9),relative
    loss=(actual.float()-torch.randn_like(actual)).square().mean()
    loss.backward()
    assert native.outgoing.weight.grad is not None and torch.isfinite(native.outgoing.weight.grad).all()
    assert native.outgoing.weight.grad.abs().sum()>0
    path=tmp_path/'native.pt'
    torch.save(dict(model=native.state_dict(),pair=pair.state_dict()),path)
    saved=torch.load(path,map_location='cpu',weights_only=True)
    restored=SpatialAlignmentPair(record);restored.load_state_dict(saved['pair'],strict=True)
    assert restored.ready and restored.input.target_channels==restored.output.source_channels==new
    native.cpu().load_state_dict(saved['model'],strict=True)
