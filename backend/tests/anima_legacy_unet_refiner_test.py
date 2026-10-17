"""Legacy U-Nets restore the outer grid consumed by the trained local refiner."""
from unittest.mock import patch

import pytest
import torch

from backend.tests.anima_token_lift_training_test import tiny, topology
from backend.tests.anima_local_refiner_test import call
from core.models.anima.local_refiner import refine, validate_options, supports_outer_grid
from core.models.anima.residual_unet import restore_topology


def graph(model, hybrid):
    spec = topology(model, legacy=True)
    spec['regions'][0].update(up='nearest', position_policy='parent_average')
    if hybrid:
        from core.rewiring.hybrid_spec import default_hybrid_spec
        spec = default_hybrid_spec(spec, {'main': model.model_channels})
    return spec


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('hybrid', [False, True])
def test_outer_grid_and_explicit_refiner_assembly_match_with_backward(dtype, hybrid):
    model = tiny(dtype, refiner=True).train().requires_grad_(True)
    spec = graph(model, hybrid)
    restore_topology(model, spec)
    validate_options(dict(training_method='full_finetune', dit_rewiring_spec=spec))
    model.enable_gradient_checkpointing()
    x, t, text = torch.randn(2, 4, 1, 8, 12).to(dtype), torch.tensor([.25, .75]).to(dtype), torch.randn(2, 3, 12).to(dtype)
    counts = []
    handles = [block.register_forward_pre_hook(lambda m, args: counts.append(args[0].shape[2:4]))
               for block in model.blocks]
    try:
        actual = call(model, x, t, text)
    finally:
        for handle in handles:
            handle.remove()
    assert counts == [(4, 6), *[(2, 3)]*4, (4, 6)]
    prediction, hidden = model._forward_mini_train_dit_base(x, t, text,
        padding_mask=x.new_zeros(2, 1, 8, 12))
    assert hidden.shape == (2, 1, 4, 6, model.model_channels)
    torch.testing.assert_close(actual, refine(model, x, prediction, hidden, t))
    actual.float().square().mean().backward()
    for parameter in (model.latent_detail_refiner.context_proj.weight, model.blocks[2].self_attn.q_proj.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0


@pytest.mark.parametrize('hybrid', [False, True])
def test_legacy_equipped_artifact_strict_restore_and_preflight(tmp_path, hybrid):
    from safetensors.torch import save_file
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config, model_topology_metadata
    from core.models.components.spatial_swap import artifact_metadata
    from core.models.components.local_refiner import metadata_for
    from core.training.local_refiner import preflight_config
    import json
    model = tiny(refiner=True)
    restore_topology(model, graph(model, hybrid))
    metadata = dict(artifact_metadata(model), **metadata_for(model), **model_topology_metadata(model),
                    transformer_config=json.dumps(native_config(model)))
    path = tmp_path/'legacy_refiner.safetensors'
    save_file({'net.'+key: value.contiguous() for key, value in model.state_dict().items()}, str(path), metadata=metadata)
    restored = load_anima_dit(str(path), dtype=torch.float32, device='cpu')
    assert not hasattr(restored, 'token_lift_io')
    assert restored._residual_unet_spec == model._residual_unet_spec
    x, t, text = torch.randn(1, 4, 1, 8, 12), torch.tensor([.5]), torch.randn(1, 3, 12)
    torch.testing.assert_close(call(model, x, t, text), call(restored, x, t, text))
    with patch('core.model_loader.ModelLoader.detect_model_type', return_value='anima'):
        preflight_config(dict(latent_refiner='inherit', dit_rewiring_mode='inherit'), str(path), method='full_finetune')


def test_parent_grid_and_foreign_streams_remain_refused():
    assert supports_outer_grid(None)
    spec = graph(tiny(refiner=True), False)
    assert supports_outer_grid(spec)
    assert not supports_outer_grid(dict(spec, parent_grid={'unsupported': True}))
    assert not supports_outer_grid(dict(spec, streams=[dict(name='other', block_count=6)]))
    assert not supports_outer_grid(dict(spec, architecture='other'))
