"""Native IO migration retains shared learning state and removes every bridge path."""
from dataclasses import dataclass, field
import json

import pytest
import torch

from backend.tests.target_channel_io_test import make_model
from core.models.anima.native_io_conversion import convert, migrate_optimizer, output_features, RidgeProjection, condition_input
from core.models.components import native_codec_io as codec
from core.models.anima.vae_alignment import latent_geometry, noise_kwargs


def source(old=3,new=7,gaussian=True):
    model, _, _ = make_model(old,new,gaussian)
    model.vae_latent_bridge.declaration.update(target_identity='1'*16, source_identity='2'*64)
    return model


@pytest.mark.parametrize('old,new,gaussian',[(3,7,True),(7,3,False),(4,4,False)])
def test_conversion_keeps_shared_objects_and_has_no_bridge_or_noise_path(old,new,gaussian):
    model = source(old,new,gaussian)
    before = dict(model.named_parameters())
    receipt = convert(model)
    assert model.in_channels == model.out_channels == new
    assert not hasattr(model, 'vae_latent_bridge')
    assert not any('noise' in k or 'bridge' in k or 'halo' in k for k in model.state_dict())
    for name in receipt['shared_parameters']:
        assert dict(model.named_parameters())[name] is before[name]
    assert latent_geometry(model) == (16, new)
    assert noise_kwargs(model, torch.randn(1, new, 8, 12)) == {}
    value = torch.randn(2, new, 1, 8, 12)
    result = model(value, torch.tensor([.25, .8]), torch.randn(2, 5, 32), padding_mask=torch.zeros(2, 1, 8, 12))
    assert result.shape == value.shape and torch.isfinite(result).all()
    result.square().mean().backward()
    for p in (model.x_embedder.proj[1].weight, model.final_layer.linear.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_wrong_diffusion_channels_are_refused():
    model = source(); convert(model)
    with pytest.raises(ValueError, match='declared'):
        model(torch.randn(1, 6, 1, 8, 12), torch.tensor([.25]), torch.randn(1, 5, 32))


@pytest.mark.parametrize('position', [False, True])
def test_global_adapter_remains_native_and_keeps_shared_values(position):
    from core.models.anima.partition_global import install
    model = source()
    install(model, dict(schema_version=1, algorithm='anima_partition_global', latent_channels=10,
        hidden_dim=64, rank=8, summary_tokens=3, target_patch_size=2, coordinate_axes=['height', 'width']))
    with torch.no_grad():model.anima_partition_global_adapter.out.weight.normal_()
    if position:
        model.anima_partition_global_adapter.enable_position()
        with torch.no_grad():model.anima_partition_global_adapter.position.weight.normal_()
        saved_position = model.anima_partition_global_adapter.position.weight.detach().clone()
    saved = model.anima_partition_global_adapter.out.weight.detach().clone()
    convert(model)
    a = model.anima_partition_global_adapter
    assert a.latent_channels == 7 and a.channel_io is None
    assert not hasattr(a, 'input_noise')
    assert torch.equal(a.out.weight, saved)
    if position:
        assert torch.equal(a.position.weight, saved_position)
    assert a(torch.randn(1, 7, 1, 8, 12)).shape == (1, 1, 4, 6, 64)


@pytest.mark.parametrize('kind', ['topology', 'exposure', 'identity'])
def test_unsupported_source_is_refused_before_io_changes(kind):
    model = source(); before = model.x_embedder.proj[1]
    if kind == 'topology':model._residual_unet_spec = {'unsupported': True}
    if kind == 'exposure':model.vae_latent_bridge.declaration.pop('noise_output')
    if kind == 'identity':model.vae_latent_bridge.declaration.pop('target_identity')
    with pytest.raises(ValueError):convert(model)
    assert model.x_embedder.proj[1] is before and hasattr(model, 'vae_latent_bridge')


def test_native_metadata_roundtrip_and_missing_bridge_weights(tmp_path):
    from safetensors.torch import save_file
    from core.models.anima.residual_unet import native_config
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.components.spatial_swap import artifact_metadata
    model = source(); convert(model)
    md = dict(artifact_metadata(model), transformer_config=json.dumps(native_config(model)))
    path = tmp_path/'model.safetensors'
    sd = {'net.'+k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(path), metadata=md)
    restored = load_anima_dit(str(path), dtype=torch.float32, latent_channels=7)
    assert latent_geometry(restored) == (16, 7)
    assert codec.read(md) == codec.declaration(model)
    value = torch.randn(1, 7, 1, 8, 12); t = torch.tensor([.4]); context = torch.randn(1, 5, 32)
    mask = torch.zeros(1, 1, 8, 12)
    with torch.no_grad():torch.testing.assert_close(restored(value, t, context, padding_mask=mask), model(value, t, context, padding_mask=mask), rtol=0, atol=0)
    with pytest.raises(ValueError, match='VAE channels'):
        load_anima_dit(str(path), dtype=torch.float32, latent_channels=8)
    sd['net.vae_latent_bridge.forbidden'] = torch.ones(1)
    save_file(sd, str(path), metadata=md)
    with pytest.raises(ValueError, match='forbidden'):
        load_anima_dit(str(path), dtype=torch.float32, latent_channels=7)
    sd.pop('net.vae_latent_bridge.forbidden')
    sd.pop('net.final_layer.linear.weight')
    save_file(sd,str(path),metadata=md)
    with pytest.raises(ValueError,match='native transformer'):
        load_anima_dit(str(path),dtype=torch.float32,latent_channels=7)


def test_native_manifest_rejects_geometry_and_bridge_ambiguity():
    model = source(); convert(model)
    md = codec.metadata(model)
    with pytest.raises(ValueError, match='bridge'):
        codec.read(dict(md, **{'component.vae.alignment': '{}'}))
    for changes in ({'scale': 0}, {'channels': True}, {'target_identity': 'invalid'}, {'version': True}):
        with pytest.raises(ValueError):codec.validate(dict(codec.declaration(model), **changes))


@dataclass
class Resolved:
    latent_channels: int = 7
    scale_factor: int = 2
    ndim: int = 4
    norm: str = 'shift_scale'
    norm_pack: int = 1
    latent_hash: str = '1'*16
    config: dict = field(default_factory=lambda: {'in_channels': 3})
    state_dict: object = None
    source: str = 'registry:test'
    identity_native: bool = False


def test_native_vae_restores_normalization_and_physical_compression():
    from diffusers import AutoencoderKL
    inner = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=7, block_out_channels=(8, 8),
        down_block_types=('DownEncoderBlock2D',)*2, up_block_types=('UpDecoderBlock2D',)*2,
        norm_num_groups=4, layers_per_block=1, scaling_factor=.5, shift_factor=.1).eval()
    model = source(); convert(model)
    d = dict(codec.declaration(model), scale=2)
    wrapper, _ = codec.restore_codec(inner, Resolved(), d)
    with torch.no_grad():
        z = wrapper.encode(torch.randn(1, 3, 32, 48)).latent_dist.mode()
        assert z.shape == (1, 7, 16, 24)
        assert wrapper.decode(z).sample.shape == (1, 3, 32, 48)
    for bad in (Resolved(scale_factor=4), Resolved(latent_hash='3'*64), Resolved(norm='identity')):
        with pytest.raises(ValueError, match='identity or geometry'):codec.validate_codec(bad, d)


def payload():
    names = ['transformer.blocks.0.self_attn.q_proj.weight', 'transformer.x_embedder.proj.1.weight_kept',
        'transformer.x_embedder.proj.1.weight_fresh', 'transformer.final_layer.linear.weight_kept',
        'transformer.vae_latent_bridge.input.projection.weight']
    return {'state': {i: {'state1': torch.arange(4), 'step': 133852} for i in range(len(names))},
        'param_groups': [{'params': list(range(len(names)))}], '_sushi_param_names': [names],
        '_sushi_local_refiner_parked': {'old': 'archived'}}


def test_optimizer_preserves_shared_moments_and_resets_reparameterized_io():
    old = payload(); result, receipt = migrate_optimizer(old)
    assert set(old['state']) == set(range(5))
    assert result['state'] == {0: old['state'][0]} and result['state'][0] is old['state'][0]
    assert len(receipt['reset']) == 4 and len(receipt['kept']) == 1
    assert receipt['removed_parked_refiner'] and '_sushi_local_refiner_parked' not in result
    assert result['state'][0]['step'] == 133852


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'duplicate_id', 'foreign', 'length'])
def test_unsafe_optimizer_names_fail_closed(kind):
    old = payload()
    if kind == 'missing':old.pop('_sushi_param_names')
    if kind == 'duplicate':old['_sushi_param_names'][0][1] = old['_sushi_param_names'][0][0]
    if kind == 'duplicate_id':old['param_groups'][0]['params'][1] = old['param_groups'][0]['params'][0]
    if kind == 'foreign':old['_sushi_param_names'][0][0] = 'unet.foreign'
    if kind == 'length':old['_sushi_param_names'][0].pop()
    with pytest.raises(ValueError):migrate_optimizer(old)


def test_ridge_projection_recovers_a_full_rank_channel_map():
    torch.manual_seed(71)
    x = torch.randn(300, 12); weight = torch.randn(9, 12); y = x @ weight.T
    fit = RidgeProjection(); fit.add(x[:100], y[:100]); fit.add(x[100:], y[100:])
    actual = fit.finish(1e-8).float()
    torch.testing.assert_close(actual, weight, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError):fit.finish(0)


def test_output_phase_order_matches_native_unpatch():
    from einops import rearrange
    value = torch.arange(2*7*1*8*12).reshape(2, 7, 1, 8, 12)
    features = output_features(value).reshape(2, 1, 4, 6, 28)
    restored = rearrange(features, 'b t h w (p q c) -> b c t (h p) (w q)', p=2, q=2, c=7)
    assert torch.equal(value, restored)


def test_input_conditioning_keeps_mask_columns_and_uses_the_same_linear_layer():
    torch.manual_seed(3)
    weight = torch.randn(48, 20)
    weight[:, :8] *= .001
    value, receipt = condition_input(weight, .2)
    assert value.shape == weight.shape and torch.equal(value[:, -4:], weight[:, -4:])
    s = torch.linalg.svdvals(value[:, :-4].double())
    assert s.min() >= s.max()*.2-1e-6 and receipt['changed_directions'] > 0
    with pytest.raises(ValueError):condition_input(weight,-1)


def test_native_io_group_contains_both_complete_patch_projections():
    from types import SimpleNamespace
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    model = source();convert(model)
    trainer = SimpleNamespace(transformer=model, learning_rate=1e-4, config={'vae_swap_io_lr_factor':10.})
    groups = AnimaFullParameterAdapter(trainer).arch_param_groups()
    io = next(g for g in groups if g['name']=='vae_swap_io')
    assert io['lr'] == 1e-3
    assert {id(p) for p in io['params']} == {id(model.x_embedder.proj[1].weight), id(model.final_layer.linear.weight)}
    assert len([p for g in groups for p in g['params']]) == len({id(p) for p in model.parameters()})


def test_restored_native_codec_skips_paired_calibration_and_resize(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from diffusers import AutoencoderKL
    from core.training.arch.anima import AnimaArchHandler
    from core.training.vae_swap import apply_latent_space
    model=source();convert(model)
    codec.install(model,dict(codec.declaration(model),scale=2))
    inner=AutoencoderKL(in_channels=3,out_channels=3,latent_channels=7,block_out_channels=(8,8),
        down_block_types=('DownEncoderBlock2D',)*2,up_block_types=('UpDecoderBlock2D',)*2,
        norm_num_groups=4,layers_per_block=1)
    vae,_=codec.restore_codec(inner,Resolved(),codec.declaration(model))
    trainer=SimpleNamespace(transformer=model,vae=vae,is_anima=True,arch=AnimaArchHandler(),
        config={'vae_swap_source':'registry:test','training_method':'full_finetune'},training_method='full_finetune')
    denied=Mock(side_effect=AssertionError('must not reinitialize the restored native codec'))
    monkeypatch.setattr('core.training.vae_swap.apply_configured_vae_swap',denied)
    before={id(p) for p in model.parameters()}
    apply_latent_space(trainer,Resolved())
    assert trainer.wiring.vae_scale_factor == 2 and trainer.wiring.latent_channels == 7
    assert {id(p) for p in model.parameters()} == before
    denied.assert_not_called()
    trainer.arch.apply_vae_swap(trainer,Resolved(),module=inner)
    from core.models.components.latent_adapter import NormalizedImageVAE
    assert isinstance(trainer.vae,NormalizedImageVAE) and trainer.vae.inner is inner
    assert trainer.wiring.vae_scale_factor == 2 and trainer.wiring.vae_norm == 'identity'


@pytest.mark.parametrize('route',['txt2img','img2img','inpaint'])
def test_native_sampling_uses_codec_geometry_through_partition_executor(route):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    model=source();convert(model);model.eval()
    cond=dict(prompt_embeds=torch.randn(1,5,32),t5_input_ids=None,t5_attn_mask=None,source_mask=None)
    uncond=dict(cond,prompt_embeds=torch.zeros(1,5,32))
    options=dict(anima_partition=dict(mode='manual',halo_tokens=2,
        layout=dict(axis='x',ratio=.5,first=None,second=None)))
    kwargs=dict(transformer=model,scheduler=AnimaFlowMatchScheduler(),cond_embeds=cond,uncond_embeds=uncond,
        num_inference_steps=2,guidance_scale=3.,spectrum_params=options,
        generator=torch.Generator().manual_seed(7),device='cpu',dtype=torch.float32)
    if route=='txt2img':kwargs.update(height=128,width=192)
    else:kwargs.update(init_latents=torch.zeros(1,7,1,8,12),denoising_strength=1.)
    if route=='inpaint':kwargs['mask_latents']=torch.ones(1,1,1,8,12)
    with torch.no_grad():value=getattr(ops,'sample_'+route)(**kwargs)
    assert value.shape==(1,7,1,8,12) and torch.isfinite(value).all()
    assert options['anima_partition_actual']['regions']
    assert not hasattr(model,'vae_latent_bridge')
