"""Independent codec-grid and diffusion invariants for source-N/D swaps."""
from dataclasses import replace
from math import lcm

import pytest
import torch

from core.models.components.grid_transport import (
    SpatialGridTransport, TemporalGridTransport, VideoGridTransport,
    align_declaration, align_video_declaration, native_declaration,
)
from core.models.components.latent_adapter import ImageCodecContract, validate_declaration
from core.models.components.video_latent_adapter import VideoCodecContract


@pytest.mark.parametrize('policy',['preserve_nd','target_native'])
def test_api_defaults_and_yaml_preserve_the_requested_codec_policy(policy):
    from api.routes import TrainingRunCreateRequest
    from core.training.training_config import _build_train_section
    request=TrainingRunCreateRequest(base_model_path='anima',training_method='full_finetune',
        total_steps=1,vae_swap_token_policy=policy)
    section=_build_train_section(request.model_dump(),total_steps=1,epochs=None,
        train_unet=True,train_text_encoder=False,arch='anima')
    assert section['vae_swap_token_policy']==policy
    assert section['latent_refiner']=='off'


def test_source_grid_calibration_uses_a_shared_physical_canvas():
    from core.models.components.latent_adapter import calibration_canvas_side
    d=ImageCodecContract(7,24,4,'identity',1,3).declaration(
        source='test',source_identity='old',target_identity='new',old_channels=4,old_scale=8)
    d=align_declaration(d,{})
    assert calibration_canvas_side(128,d)==144


@pytest.mark.parametrize('policy',['target_native','preserve_nd'])
def test_new_gaussian_swap_uses_estimates_with_fractional_scales(policy):
    from core.models.components.gaussian_alignment import POLICY
    from core.models.components.latent_adapter import SpatialAlignmentPair,uses_exposure_noise
    d=ImageCodecContract(4,12,4,'identity',1,3).declaration(
        source='test',source_identity='old',target_identity='new',old_channels=2,old_scale=8)
    d=align_declaration(dict(d,noise_policy=POLICY),dict(vae_swap_token_policy=policy))
    validate_declaration(d)
    assert d['version']==2 and not uses_exposure_noise(d)
    assert d['new_channels']==4 and d['new_scale']==12
    assert hasattr(SpatialAlignmentPair(d),'noise_prior')


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('channels,old,new', [(64,8,16),(4,16,8),(7,8,16),(5,8,12),(3,1,16),(128,16,32)])
@pytest.mark.parametrize('frames', [0,3])
def test_spatial_view_is_lossless_and_retains_source_grid(dtype, channels, old, new, frames):
    side = lcm(old,new)*2
    shape = (2,channels,*([frames] if frames else []),side//new,side//new)
    raw = torch.randn(shape, dtype=dtype, requires_grad=True)
    view = SpatialGridTransport(channels,new,old)
    model = view.encode(raw)
    assert model.shape[-2:] == (side//old,)*2
    assert model.shape[1] == view.model_channels
    restored = view.decode(model)
    assert torch.equal(restored, raw)
    restored.float().square().sum().backward()
    torch.testing.assert_close(raw.grad, 2*raw, rtol=0, atol=0)
    # The transport is linear, so all noise/prediction parameterizations commute.
    raw_noise = torch.randn_like(raw)
    for alpha, sigma in [(1.,0.),(.6,.8),(0.,1.)]:
        actual = view.encode(alpha*raw+sigma*raw_noise)
        expected = alpha*view.encode(raw)+sigma*view.encode(raw_noise)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)


@pytest.mark.parametrize('old,new', [(1920,1920),(1920,960),(1920,3840),(1920,1280)])
def test_audio_view_preserves_native_values_and_source_hop(old,new):
    samples = lcm(old,new)*4
    view = TemporalGridTransport(7,new,old)
    raw = torch.randn(2,7,samples//new)
    latent = view.encode(raw)
    assert latent.shape == (2,view.model_channels,samples//old)
    assert torch.equal(view.decode(latent),raw)


def codec(channels,spatial,temporal,policy):
    return VideoCodecContract(ImageCodecContract(channels,spatial,5,'per_channel',1,3),temporal,policy)


@pytest.mark.parametrize('source,native', [
    (codec(4,32,8,'causal_first_frame_v1'),codec(8,16,4,'minimax_h3_chunks_v1')),
    (codec(8,16,4,'minimax_h3_chunks_v1'),codec(4,32,8,'causal_first_frame_v1')),
    (codec(4,32,8,'causal_first_frame_v1'),codec(8,8,1,'independent_frames_v1')),
])
def test_video_default_keeps_native_codec_frame_clock(source,native):
    declaration = native.image.declaration(source='test',source_identity='old',target_identity='new',
        old_channels=source.image.latent_channels,old_scale=source.image.spatial_scale)
    declaration, exposed = align_video_declaration(declaration,{},source=source,native=native,patch=1)
    validate_declaration(declaration)
    assert exposed == native
    assert 'video_transport' not in declaration
    assert native_declaration(declaration)['new_channels'] == native.image.latent_channels
    tested = 0
    for pixels in range(1,700):
        try:
            old_frames,new_frames=source.latent_frames(pixels),native.latent_frames(pixels)
        except ValueError:
            continue
        assert exposed.latent_frames(pixels)==new_frames
        tested+=1
    assert tested>3


def test_source_patch_stride_survives_pixel_to_latent_patch_change():
    d=ImageCodecContract(64,16,5,'per_channel',1,3).declaration(
        source='test',source_identity='old',target_identity='new',old_channels=3,old_scale=1)
    aligned=align_declaration(d,{},source_patch=32,target_patch=4)
    assert aligned['new_scale']==16
    assert aligned['new_channels']==64
    assert aligned['hidden_grid']['source_stride']==32
    assert aligned['hidden_grid']['target_stride']==64
    assert align_declaration(d,dict(vae_swap_token_policy='target_native')) == d


def test_phase_aligned_partition_inputs_preserve_full_canvas_codec_values():
    from types import SimpleNamespace
    from core.models.components.latent_adapter import model_grid_alignment
    from core.inference.qwen_image_21_partition import Bounds, GenerationPlan, align_plan_inputs
    from core.models.components.parent_grid import ParentGrid
    d=ImageCodecContract(7,24,4,'identity',1,3).declaration(
        source='test',source_identity='old',target_identity='new',old_channels=4,old_scale=8)
    model=SimpleNamespace(_residual_unet_spec=dict(parent_grid=ParentGrid(16,24).declaration(),regions=[
        dict(id='middle',parent=None,down_factor=[2,2])]),
        vae_latent_bridge=SimpleNamespace(declaration=align_declaration(d,{})))
    assert model_grid_alignment(model,2)==(4,4)
    plan=GenerationPlan(12,12,(Bounds(0,0,12,5),Bounds(0,5,12,12)),
        (Bounds(0,0,12,5),Bounds(0,5,12,12)),'manual')
    aligned=align_plan_inputs(plan,model_grid_alignment(model,2))
    value=torch.randn(1,7,24,24)
    for box in aligned.inputs:
        cropped=value[...,box.top*2:box.bottom*2,box.left*2:box.right*2]
        assert torch.equal(cropped,value[...,box.top*2:box.bottom*2,box.left*2:box.right*2])
        assert ParentGrid(16,24).shape(cropped.shape[-2]//2,cropped.shape[-1]//2)==(
            cropped.shape[-2]*3//4,cropped.shape[-1]*3//4)


def test_codec_view_rejects_tampered_geometry():
    d=ImageCodecContract(64,16,5,'per_channel',1,3).declaration(
        source='test',source_identity='old',target_identity='new',old_channels=16,old_scale=8)
    d=align_declaration(d,{})
    d['hidden_grid']['target_stride']=31
    with pytest.raises(ValueError,match='native replacement-codec'):
        validate_declaration(d)


def test_v3_source_grid_is_refused_at_runtime():
    from core.models.components.latent_adapter import NormalizedImageVAE
    from core.models.components.video_latent_adapter import NormalizedVideoVAE
    d=ImageCodecContract(64,16,5,'per_channel',1,3).declaration(
        source='test',source_identity='old',target_identity='new',old_channels=16,old_scale=8)
    grid=SpatialGridTransport(64,16,8)
    d.update(version=3,token_policy='source_grid_v1',new_channels=grid.model_channels,
        new_scale=grid.model_scale,grid_transport=grid.declaration())
    validate_declaration(d)
    with pytest.raises(ValueError,match='v3 source-grid'):
        NormalizedImageVAE(torch.nn.Identity(),d)
    with pytest.raises(ValueError,match='v3 source-grid'):
        NormalizedVideoVAE(torch.nn.Identity(),None,declaration=d)
