"""Production training, geometry, artifacts and sampling for the parent-token U-Net."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from core.models.anima.residual_unet import native_config, restore_topology, default_topology, configure_training_topology
from core.rewiring.spec import OPERATORS, build_spec, checkpoint_metadata, read_checkpoint_metadata
from backend.tests.vae_swap_noise_leak_test import _estimated_pair
from backend.tests.anima_local_refiner_test import equip, call


def tiny(dtype=torch.float32, refiner=False, blocks=6, aligned=True):
    from core.models.anima.anima_models import Anima
    channels = 6 if aligned else 2
    model = Anima(max_img_h=64, max_img_w=64, max_frames=1, in_channels=channels, out_channels=channels,
        model_channels=24, num_blocks=blocks, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    if aligned:
        model.vae_latent_bridge = _estimated_pair(2, 4,
            codec_identities=dict(source_identity='synthetic-source', target_identity='synthetic-target'))
    if refiner:
        equip(model)
        torch.nn.init.normal_(model.latent_detail_refiner.out.weight, std=.01)
    return model.to(dtype=dtype).eval()


def topology(model, *, legacy=False):
    operators = OPERATORS if legacy else dict(OPERATORS, up='nearest', position_policy='parent_average')
    return build_spec('anima', [dict(name='main', block_count=6)],
        [dict(id='middle', stream='main', parent=None, start_block=1, end_block=5,
              down_factor=[2, 2], **operators)], native_config(model),
        token_lift=None if legacy else 'anima_parent_2x2_v1')


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('refiner', [False, True])
def test_native_training_forward_matches_teacher_and_runs_expected_blocks(dtype, refiner):
    model = tiny(dtype, refiner)
    teacher = deepcopy(model)
    restore_topology(model, topology(model))
    x, t, text = torch.randn(2, 4, 1, 8, 12).to(dtype), torch.tensor([.25, .75]).to(dtype), torch.randn(2, 3, 12).to(dtype)
    counts = []
    handles = [block.register_forward_pre_hook(lambda m, args: counts.append(args[0].shape[2:4])) for block in model.blocks]
    try:
        with torch.no_grad():
            expected, actual = call(teacher, x, t, text), call(model, x, t, text)
    finally:
        for handle in handles:
            handle.remove()
    assert counts == [(8, 12), *[(4, 6)]*4, (8, 12)]
    tolerance = 2e-5 if dtype == torch.float32 else .06
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize('with_hybrid', [False, True])
def test_full_adapter_registers_lift_gradients_and_resume_round_trip(tmp_path, with_hybrid):
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.models.anima.anima_loader import load_anima_dit
    model = tiny(refiner=True).train().requires_grad_(True)
    spec = topology(model)
    if with_hybrid:
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec = default_hybrid_spec(spec, {'main': model.model_channels})
    restore_topology(model, spec)
    model.enable_gradient_checkpointing()
    trainer = SimpleNamespace(transformer=model, config=dict(learning_rate=1e-4, training_method='full_finetune'),
        learning_rate=1e-4, unet_lr=None, vae=None)
    adapter = AnimaFullParameterAdapter(trainer)
    groups = adapter.arch_param_groups()
    registered = {id(p) for group in groups for p in group['params']}
    assert all(id(p) in registered for p in model.token_lift_io.parameters())
    optimizer = torch.optim.AdamW(groups, weight_decay=0.)
    x, t, text = torch.randn(2, 4, 1, 8, 12), torch.tensor([.25, .75]), torch.randn(2, 3, 12)
    loss = (call(model, x, t, text)-torch.randn_like(x)).square().mean()
    loss.backward()
    for p in (*model.token_lift_io.parameters(), model.blocks[0].self_attn.q_proj.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    expected = call(model, x, t, text).detach()
    path = tmp_path/'trained.safetensors'
    codec = SimpleNamespace(provenance='synthetic', locator='synthetic')
    with patch('api.param_defaults.resolve_bundle_vae', return_value=False), \
         patch('core.training.vae_swap.swap_metadata', return_value=(codec, False, {})):
        adapter.write_checkpoint(1, 0, path)
    restored = load_anima_dit(str(path), dtype=torch.float32)
    assert restored._residual_unet_spec == spec
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
    # Saved SplitLinear IO is merged, so the first forward changes reduction order.
    torch.testing.assert_close(call(restored, x, t, text), expected, atol=1e-5, rtol=1e-5)
    optimizer_state = deepcopy(optimizer.state_dict())
    restored.requires_grad_(True).train()
    trainer.transformer = restored
    resumed = torch.optim.AdamW(adapter.arch_param_groups(), weight_decay=0.)
    resumed.load_state_dict(optimizer_state)
    for item in (optimizer, resumed):
        item.zero_grad(set_to_none=True)
    model.train()
    call(model, x, t, text).square().mean().backward()
    call(restored, x, t, text).square().mean().backward()
    optimizer.step(); resumed.step()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match='without edits'):
        configure_training_topology(restored, dict(dit_rewiring_mode='configure', dit_rewiring_spec=topology(restored, legacy=True)), resuming=True)
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    with safe_open(str(path), framework='pt') as handle:
        metadata = handle.metadata()
    broken = load_file(str(path))
    broken.pop('net.token_lift_io.fine_input.weight')
    bad = tmp_path/'missing.safetensors'
    save_file(broken, str(bad), metadata=metadata)
    with pytest.raises(ValueError, match='token-lift structural weights'):
        load_anima_dit(str(bad), dtype=torch.float32)


def test_default_preset_and_legacy_declarations_are_independent():
    from core.models.anima.config import ANIMA_DIT_CONFIG
    model = tiny()
    config = dict(ANIMA_DIT_CONFIG, in_channels=6, out_channels=6)
    spec = default_topology(config, alignment=model.vae_latent_bridge.declaration)
    assert spec['token_lift'] == 'anima_parent_2x2_v1'
    assert [(r['start_block'], r['end_block'], r['up'], r['position_policy']) for r in spec['regions']] == [(2, 26, 'nearest', 'parent_average')]
    old = topology(model, legacy=True)
    encoded = checkpoint_metadata(old)
    assert read_checkpoint_metadata(encoded) == old and 'token_lift' not in old
    restore_topology(model, old)
    configure_training_topology(model, dict(dit_rewiring_mode='inherit'))
    assert model._residual_unet_spec == old and not hasattr(model, 'token_lift_io')
    from core.rewiring.training import validate_training_features
    with pytest.raises(ValueError, match='full-parameter'):
        validate_training_features(dict(training_method='lora', dit_rewiring_spec=spec), 'anima')


@pytest.mark.parametrize('refiner', [False, True])
def test_partition_generation_uses_lifted_grid_and_refiner_context(refiner):
    from core.models.anima.partition_generation import AnimaPartitionExecutor
    model = tiny(refiner=refiner)
    restore_topology(model, topology(model))
    x, t, text = torch.randn(1, 4, 1, 14, 22), torch.tensor([.5]), torch.randn(1, 3, 12)
    settings = dict(mode='manual', halo_tokens=0, layout=dict(axis='x', ratio=.5, first=None, second=None))
    options = {}
    with torch.no_grad():
        y = AnimaPartitionExecutor(model, settings, options=options)(x, t, text, padding_mask=x.new_zeros(1, 1, 14, 22))
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert options['anima_partition_actual']['regions']


def test_tile_parent_rotary_matches_global_crop_at_every_level():
    from core.training.partition import PartitionBox
    model = tiny()
    restore_topology(model, topology(model))
    with torch.no_grad():
        model.token_lift_io.position_mix.fill_(.3)
    x, t, text = torch.randn(1, 4, 1, 12, 16), torch.tensor([.5]), torch.randn(1, 3, 12)
    seen = []
    handles = [block.register_forward_pre_hook(lambda m, a, kw: seen.append((a[0].shape[2:4], kw['rope_emb_L_1_1_D'].clone())), with_kwargs=True) for block in model.blocks]
    try:
        call(model, x, t, text)
        full = seen[:]; seen.clear()
        box = PartitionBox(1, 1, 4, 6)
        call(model, x[..., 2:8, 2:12], t, text, partition_box=box, partition_full_latents=x)
    finally:
        for handle in handles:
            handle.remove()
    for index, ((shape, rope), (tile, actual)) in enumerate(zip(full, seen)):
        scale = 2 if index in (0, 5) else 1
        expected = rope.reshape(*shape, -1)[scale:4*scale, scale:6*scale]
        torch.testing.assert_close(actual.reshape(*tile, -1), expected)


def test_inspection_and_rest_preview_select_new_training_default(tmp_path):
    import asyncio
    import httpx
    from fastapi import FastAPI
    from safetensors.torch import save_file
    from core.models.components.spatial_swap import artifact_metadata
    from core.rewiring.inspect import inspect_model
    from api.rewiring_routes import router
    from api.routes import TrainingRunCreateRequest
    model = tiny(blocks=28)
    path = tmp_path/'source.safetensors'
    metadata = dict(artifact_metadata(model), model_type='anima',
        transformer_config=json.dumps(native_config(model)))
    save_file({'net.'+k: v.contiguous() for k, v in model.state_dict().items()}, str(path), metadata=metadata)
    info = inspect_model(str(path))
    spec = info['default_spec']
    assert spec['token_lift'] == 'anima_parent_2x2_v1'
    assert info['latent_scale_factor'] == info['pixel_alignment'] == 32
    assert len(spec['regions']) == 1 and spec['regions'][0]['up'] == 'nearest'
    request = TrainingRunCreateRequest(training_method='full_finetune', base_model_path=str(path),
        total_steps=1, dit_rewiring_mode='configure', dit_rewiring_spec=spec)
    assert request.dit_rewiring_spec == spec
    app = FastAPI(); app.include_router(router)
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            response = await client.post('/models/rewiring/validate', json=dict(spec=spec, token_height=32, token_width=48))
            assert response.status_code == 200, response.text
            result = response.json()
            assert result['spec'] == spec
            assert [b['tokens'] for b in result['plan']['blocks']] == [1536]*2+[384]*24+[1536]*2
    asyncio.run(check())


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_partition_training_backpropagates_through_lift_and_global_adapter(dtype):
    from core.models.anima.anima_models import LLMAdapter
    from core.models.anima.partition_global import configure_training
    from core.models.anima.partition_training import training_plan, backward_regions, region_count
    model = tiny(dtype).train()
    model.llm_adapter = LLMAdapter(12, 12, 12, num_layers=1, num_heads=2).to(dtype=dtype)
    restore_topology(model, topology(model))
    config = dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=2, dit_partition_halo_tokens=2,
        dit_partition_global_adapter_enabled=True, dit_partition_global_rank=4, dit_partition_global_tokens=2)
    global_adapter = configure_training(model, config).to(dtype=dtype)
    torch.nn.init.normal_(global_adapter.out.weight, std=.01)
    model.enable_gradient_checkpointing()
    owner = SimpleNamespace(config=config, transformer=model, device=torch.device('cpu'),
        training_dtype=dtype, reconstruction_loss_weight=0., mixed_precision=False,
        _current_epoch=0, _current_batch_position=0, log_extra_metric=lambda *args: None)
    clean, noise = torch.randn(2, 4, 12, 20).to(dtype), torch.randn(2, 4, 12, 20).to(dtype)
    aux = {key: torch.ones(2, 3, dtype=torch.long) for key in ('source_mask', 't5_input_ids', 't5_attn_mask')}
    result = backward_regions(owner, clean=clean, noise=noise, sigma=torch.tensor([.25, .75]).to(dtype),
        prompt_embeds=torch.randn(2, 3, 12).to(dtype), anima_aux=aux,
        plan=training_plan(owner, clean), backward_scale=1.)
    assert all(torch.isfinite(torch.tensor(value)) for value in result)
    for p in (*model.token_lift_io.parameters(), global_adapter.out.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    config.update(dit_partition_mode='token_threshold', dit_partition_full_frame_max_tokens=100)
    assert region_count(owner, clean) > 1  # Fine grid has 240 tokens; the parent grid has 60.


def test_same_run_vae_swap_resolves_selected_native_preset_to_lift(monkeypatch):
    from core.models.anima.vae_alignment import initialize_swap
    from core.rewiring.spec import rebase_spec
    model = tiny(blocks=28, aligned=False)
    owner = SimpleNamespace(transformer=model,
        config=dict(dit_rewiring_mode='configure', dit_rewiring_spec=default_topology(native_config(model))))
    def install_codec(trainer, resolved, **kwargs):
        kwargs['resize'](6)
        trainer.config['dit_rewiring_spec'] = rebase_spec(trainer.config['dit_rewiring_spec'], native_config(model))
        model.vae_latent_bridge = _estimated_pair(2, 4)
        return 'resized'
    monkeypatch.setattr('core.models.components.spatial_swap.initialize_image_swap', install_codec)
    handler = SimpleNamespace(resolve_wiring=lambda trainer: SimpleNamespace(vae_scale_factor=8))
    result = initialize_swap(owner, SimpleNamespace(scale_factor=16, latent_channels=4), handler=handler)
    assert result == 'resized'
    spec = owner.config['dit_rewiring_spec']
    assert spec == default_topology(native_config(model), alignment=model.vae_latent_bridge.declaration)
    assert spec['token_lift'] == 'anima_parent_2x2_v1'
