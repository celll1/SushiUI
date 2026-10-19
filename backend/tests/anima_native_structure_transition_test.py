"""Native target-channel heads retain their strict identity across parent U-Nets."""
from copy import deepcopy
import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from backend.tests.anima_clean_io_test import clean_model, arguments, TextOnly
from backend.tests.target_channel_io_test import make_model
from core.models.anima.target_channel_io import fuse
from core.models.anima.residual_unet import configure_training_topology, native_config, model_topology_metadata
from core.models.components.spatial_swap import artifact_metadata
from core.rewiring.spec import build_spec, OPERATORS
from core.rewiring.hybrid_spec import default_hybrid_spec


def identity_matches(pair):
    digest = hashlib.sha256(json.dumps(pair.declaration, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).digest()
    return pair.identity.tolist() == list(digest)


@pytest.mark.parametrize('clean', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_native_6fine_16coarse_6fine_hybrid_preserves_output_and_saved_identity(tmp_path, clean, dtype):
    from core.models.anima.anima_loader import load_anima_dit
    torch.manual_seed(612)
    if clean:
        model, _ = clean_model()
    else:
        model, _, _ = make_model(3, 7, True)
        fuse(model, model.vae_latent_bridge)
        with torch.no_grad(): model.vae_latent_bridge.output_noise.zero_()
        model.vae_latent_bridge.output_noise.requires_grad_(False)
        model.vae_latent_bridge.remove_output_noise()
        model.llm_adapter = TextOnly()
    model.blocks = torch.nn.ModuleList([deepcopy(model.blocks[i % 3]) for i in range(28)])
    model.num_blocks = 28
    model.to(dtype=dtype).eval()
    args = {k:v.to(dtype) if v.is_floating_point() else v for k,v in arguments(batch=1).items()}
    if clean: args['return_clean_prediction'] = True
    with torch.no_grad(): expected = model(**args)
    shared = dict(model.named_parameters())
    base = build_spec('anima', [dict(name='main', block_count=28)],
        [dict(id='middle', stream='main', parent=None, start_block=6, end_block=22,
            down_factor=[2, 2], **dict(OPERATORS, up='nearest', position_policy='parent_average'))],
        native_config(model))
    spec = default_hybrid_spec(base, {'main':64})
    config = dict(training_method='full_finetune', dit_structure_transition=True,
        vae_swap_token_policy='preserve_nd', dit_rewiring_mode='configure', dit_rewiring_spec=spec)
    configure_training_topology(model, config, resuming=True)
    pair = model.vae_latent_bridge
    assert pair.ready and identity_matches(pair) and not hasattr(pair, 'output_noise')
    assert all(dict(model.named_parameters())[name] is value for name,value in shared.items())
    counts = []
    hooks = [block.register_forward_pre_hook(lambda m,a:counts.append(tuple(a[0].shape[2:4]))) for block in model.blocks]
    with torch.no_grad(): actual = model(**args)
    for hook in hooks: hook.remove()
    assert counts == [(8, 12)]*6+[(4, 6)]*16+[(8, 12)]*6
    tolerance = .06 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    metadata = dict(artifact_metadata(model), **model_topology_metadata(model))
    metadata['transformer_config'] = json.dumps(native_config(model))
    path = tmp_path/'native_parent_hybrid.safetensors'
    save_file({'net.'+name:value.contiguous() for name,value in model.state_dict().items()}, str(path), metadata=metadata)
    restored = load_anima_dit(str(path), dtype=dtype, latent_channels=7).to(dtype=dtype).eval()
    assert identity_matches(restored.vae_latent_bridge) and not hasattr(restored.vae_latent_bridge, 'output_noise')
    for name,value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    # Reloaded FP32 GEMMs can differ by a few ULPs despite bit-identical tensors.
    reload_tolerance = 1e-6 if dtype == torch.float32 else 0
    with torch.no_grad():
        torch.testing.assert_close(restored(**args), actual, atol=reload_tolerance, rtol=reload_tolerance)
    configure_training_topology(restored, dict(config, vae_swap_token_policy='target_native', dit_rewiring_spec=None), resuming=True)
    assert identity_matches(restored.vae_latent_bridge)
    assert not hasattr(restored, 'token_lift_io') and not hasattr(restored, 'rewiring_modules')
    with torch.no_grad():
        torch.testing.assert_close(restored(**args), expected, atol=reload_tolerance, rtol=reload_tolerance)


def test_grid_rebinding_rejects_prediction_contract_changes_before_mutation():
    model, _ = clean_model()
    pair = model.vae_latent_bridge
    declaration = deepcopy(pair.declaration)
    identity = pair.identity.clone()
    with pytest.raises(ValueError, match='prediction contract'):
        pair.rebind_hidden_grid({k:v for k,v in declaration.items() if k != 'output_prediction'})
    assert pair.declaration == declaration
    assert torch.equal(pair.identity, identity)
