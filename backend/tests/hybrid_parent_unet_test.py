"""Zero-output hybrid additions preserve existing native-codec parent U-Nets."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from core.rewiring.hybrid_spec import build_hybrid_spec, default_hybrid_spec, legacy_topology
from core.rewiring.spec import checkpoint_metadata, read_checkpoint_metadata, preview_plan
from core.models.components.parent_grid import ParentGrid


def hybrid(base, width, storage='gpu'):
    value = default_hybrid_spec(base, {'main': width})
    return build_hybrid_spec(base, stream_widths=value['stream_widths'],
        boundaries=[dict(item, fusion='full_rank') for item in value['boundaries']],
        refiners=value['refiners'], skips=[dict(item, storage=storage) for item in value['skips']])


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('storage', ['gpu', 'cpu', 'recompute'])
def test_anima_lift_parity_gradients_and_checkpointing(dtype, storage):
    from anima_token_lift_training_test import tiny, topology, call, restore_topology
    torch.manual_seed(613)
    model = tiny(dtype, refiner=True)
    base = topology(model)
    restore_topology(model, base)
    with torch.no_grad():
        model.token_lift_io.fine_input.weight.normal_(0, .01)
        model.token_lift_io.position_mix.fill_(.03)
    x = torch.randn(1, 4, 1, 8, 12).to(dtype)
    text = torch.randn(1, 3, 12).to(dtype)
    times = [torch.tensor([t]).to(dtype) for t in (.15, .5, .9)]
    with torch.no_grad():
        expected = [call(model, x, t, text) for t in times]
    old_ids = {name: id(p) for name, p in model.named_parameters()}
    graph = hybrid(base, 24, storage)
    restore_topology(model, graph)
    assert legacy_topology(graph) == base
    assert read_checkpoint_metadata(checkpoint_metadata(graph)) == graph
    assert all(id(dict(model.named_parameters())[name]) == identity for name, identity in old_ids.items())
    counts = []
    hooks = [block.register_forward_pre_hook(lambda _, args: counts.append(args[0].shape[2:4])) for block in model.blocks]
    try:
        with torch.no_grad():
            for t, reference in zip(times, expected):
                torch.testing.assert_close(call(model, x, t, text), reference, rtol=0, atol=0)
    finally:
        for hook in hooks:
            hook.remove()
    assert counts == [(8, 12), *[(4, 6)]*4, (8, 12)]*3
    model.train().enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        call(model, x, times[1], text).float().square().mean().backward()
        optimizer.step()
    for name, parameter in model.rewiring_modules.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
        assert parameter in optimizer.state


def test_anima_parent_hybrid_strict_artifact(tmp_path):
    from anima_token_lift_training_test import tiny, topology, call, restore_topology
    from core.models.anima.residual_unet import native_config, model_topology_metadata
    from core.models.anima.anima_loader import load_anima_dit
    model = tiny()
    restore_topology(model, topology(model))
    graph = hybrid(model._residual_unet_spec, 24)
    restore_topology(model, graph)
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    trainer = SimpleNamespace(transformer=model, config=dict(learning_rate=1e-4, training_method='full_finetune'),
                              learning_rate=1e-4, unet_lr=None, vae=None)
    groups = AnimaFullParameterAdapter(trainer).arch_param_groups()
    owned = {id(parameter) for group in groups for parameter in group['params']}
    assert all(id(parameter) in owned for parameter in model.rewiring_modules.parameters())
    assert all(id(parameter) in owned for parameter in model.token_lift_io.parameters())
    x, t, text = torch.randn(1, 4, 1, 8, 12), torch.tensor([.5]), torch.randn(1, 3, 12)
    call(model, x, t, text).square().mean().backward()
    with torch.no_grad():
        for parameter in model.rewiring_modules.parameters():
            if parameter.grad is not None:
                parameter.add_(parameter.grad, alpha=-.01)
    metadata = dict(model_topology_metadata(model), model_type='anima',
                    transformer_config=json.dumps(native_config(model)))
    from core.models.components.spatial_swap import artifact_metadata
    metadata.update(artifact_metadata(model))
    weights = {'net.'+key: value.detach().contiguous() for key, value in model.state_dict().items()}
    path = tmp_path/'parent_hybrid.safetensors'
    save_file(weights, str(path), metadata=metadata)
    loaded = load_anima_dit(str(path), device='cpu', dtype=torch.float32).eval()
    from core.models.anima.vae_alignment import split_passthrough_io
    split_passthrough_io(loaded)
    assert loaded._residual_unet_spec == graph
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(call(loaded, x, t, text), call(model, x, t, text), rtol=0, atol=0)
    missing = dict(weights)
    missing.pop(next(key for key in missing if 'rewiring_modules.' in key))
    save_file(missing, str(tmp_path/'broken.safetensors'), metadata=metadata)
    with pytest.raises(ValueError, match='hybrid module weights'):
        load_anima_dit(str(tmp_path/'broken.safetensors'), device='cpu', dtype=torch.float32)


@pytest.mark.parametrize('storage', ['gpu', 'cpu', 'recompute'])
def test_qwen_shared_parent_hybrid(storage, tmp_path):
    from hybrid_qwen_test import model_and_spec, _forward
    from core.models.qwen_image_21.residual_unet import restore_topology
    model, _, base = model_and_spec()
    model.eval()
    base = dict(base, regions=[dict(base['regions'][0], up='nearest')],
                parent_grid=ParentGrid(16, 32).declaration())
    restore_topology(model, base)
    x = torch.randn(1, 8, 12, 8)
    with torch.no_grad():
        expected = _forward(model, x)
    graph = hybrid(base, 32, storage)
    restore_topology(model, graph)
    with torch.no_grad():
        torch.testing.assert_close(_forward(model, x), expected, rtol=0, atol=0)
    _forward(model, x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.rewiring_modules.parameters())
    assert len(preview_plan(graph, 16, 24)['blocks']) == 6
    from core.models.qwen_image_21.residual_unet import model_topology_metadata
    from core.models.qwen_image_21.artifact import load_transformer, artifact_metadata
    from core.models.common.single_file_format import save_single_file_state
    path = tmp_path/'parent_hybrid_qwen.safetensors'
    save_single_file_state(model.state_dict(), dict(artifact_metadata('transformer', dict(model.config)),
        **model_topology_metadata(model)), str(path))
    loaded, _ = load_transformer(str(path), dict(model.config), torch.float32)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(_forward(loaded, x), expected, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize('padding', ['zero_masked', 'learned'])
def test_ming_shared_parent_hybrid_layers_references(padding):
    from ming_image_01_rewiring_test import config, spec_for
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.residual_unet import restore_topology
    torch.manual_seed(219)
    model = create_transformer(config(padding), device='cpu', dtype=torch.float32).eval()
    if padding == 'learned':
        with torch.no_grad():
            model.x_pad_token.normal_(0, .02)
            model.cap_pad_token.normal_(0, .02)
    base = spec_for(model)
    base = dict(base, regions=[dict(base['regions'][0], up='nearest')],
                parent_grid=ParentGrid(16, 32).declaration())
    restore_topology(model, base)
    images = [torch.randn(16, 3 if padding == 'learned' else 1, 16, 16)]
    references = [torch.randn(16, 2, 16, 16)]
    text, captions = [torch.randn(5, 8)], [torch.randn(3, 24)]
    def forward():
        return model(images, torch.tensor([.4]), text, cap_feats_2=captions, ref_x=references).sample[0]
    with torch.no_grad():
        expected = forward()
    restore_topology(model, hybrid(base, model.dim))
    with torch.no_grad():
        torch.testing.assert_close(forward(), expected, rtol=0, atol=0)
    forward().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.rewiring_modules.parameters())


def test_default_module_api_preserves_selected_parent_operators():
    from anima_token_lift_training_test import tiny, topology
    from api.rewiring_routes import HybridBuildRequest, build_hybrid
    base = topology(tiny())
    request = dict(base_spec=base, stream_widths={'main': 24}, boundaries=[], refiners=[], skips=[], use_default_modules=True)
    graph = build_hybrid(HybridBuildRequest(**request))['spec']
    assert legacy_topology(graph) == base
    assert graph['boundaries'] and graph['refiners'] and graph['skips']
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as failure:
        build_hybrid(HybridBuildRequest(**dict(request, skips=graph['skips'])))
    assert failure.value.status_code == 422
    from api.rewiring_routes import HybridInitializationRequest
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match='zero-output initialization'):
        HybridInitializationRequest(model_path='native.safetensors', output_name='new.safetensors',
                                    dataset_id=1, spec=graph)


def test_fresh_swap_keeps_explicit_hybrid_and_installs_anima_lift():
    from anima_token_lift_training_test import tiny, topology
    from core.models.anima.residual_unet import native_config
    from core.rewiring.parent_grid import configure_swap
    model = tiny()
    base = topology(model)
    base.pop('token_lift')
    graph = hybrid(base, 24)
    config = dict(dit_rewiring_mode='configure', dit_rewiring_spec=graph)
    declaration = dict(model.vae_latent_bridge.declaration, hidden_grid=ParentGrid(16, 32).declaration())
    configure_swap(model, config, 'anima', declaration, lambda: native_config(model))
    assert model._residual_unet_spec['method'] == 'hybrid_unet_ssdit'
    assert model._residual_unet_spec['token_lift'] == 'anima_parent_2x2_v1'
    assert model._residual_unet_spec['regions'] == base['regions']
    assert model.rewiring_modules.declaration == config['dit_rewiring_spec']


def test_anima_partition_initial_parity_with_matching_context():
    from anima_token_lift_training_test import tiny, topology, restore_topology
    from core.models.anima.partition_generation import AnimaPartitionExecutor
    from core.rewiring.hybrid_partition import resolved_partition_halo, spatial_codec_radius
    model = tiny()
    base = topology(model)
    graph = hybrid(base, 24)
    halo = resolved_partition_halo(graph, 'main', 0,
        codec_radius=spatial_codec_radius(model.vae_latent_bridge, 2))
    settings = dict(mode='manual', halo_tokens=halo,
                    layout=dict(axis='x', ratio=.5, first=None, second=None))
    x, t, text = torch.randn(1, 4, 1, 16, 32), torch.tensor([.5]), torch.randn(1, 3, 12)
    restore_topology(model, base)
    first, second = {}, {}
    with torch.no_grad():
        expected = AnimaPartitionExecutor(model, settings, options=first)(x, t, text, padding_mask=x.new_zeros(1, 1, 16, 32))
    restore_topology(model, graph)
    with torch.no_grad():
        actual = AnimaPartitionExecutor(model, settings, options=second)(x, t, text, padding_mask=x.new_zeros(1, 1, 16, 32))
    assert len(second['anima_partition_actual']['regions']) == 2
    assert second['anima_partition_actual']['largest_input_tokens'] < second['anima_partition_actual']['full_target_tokens']
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('source,target', [(16, 32), (32, 32), (24, 32), (32, 16)])
def test_parent_halo_is_converted_to_native_codec_tokens(source, target):
    from anima_token_lift_training_test import tiny, topology
    from core.rewiring.hybrid_partition import convolution_halo, resolved_partition_halo
    base = topology(tiny())
    base.pop('token_lift')
    base['parent_grid'] = ParentGrid(source, target).declaration()
    graph = hybrid(base, 24)
    fine = max(convolution_halo(graph, 'main'))
    halo = resolved_partition_halo(graph, 'main', 0, codec_radius=(2, 2))
    required_pixels = fine*source+2*target
    assert halo*target >= required_pixels
    assert (halo-2)*target < required_pixels
