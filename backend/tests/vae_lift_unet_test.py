"""Pool/restore and position oracles for a lifted Anima U-Net initialization."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from core.experiments.vae_lift_unet import AnimaLiftUNetProbe, RestorePolicy, pool_rotary
from core.experiments.vae_token_lift import AnimaTokenLiftProbe


def model():
    from core.models.anima.anima_models import Anima
    return Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=2, out_channels=2,
        model_channels=24, num_blocks=6, num_heads=2, mlp_ratio=1.,
        crossattn_emb_channels=12, use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)


def regions(deep=False):
    outer = dict(id='outer', stream='main', parent=None, start_block=1, end_block=5, down_factor=[2, 2])
    inner = dict(id='inner', stream='main', parent='outer', start_block=2, end_block=4, down_factor=[2, 2])
    return [outer, inner] if deep else [outer]


@pytest.mark.parametrize('sigma', [0., .25, .75, 1.])
@pytest.mark.parametrize('pool', ['avg_pool', 'rms_pool'])
def test_one_level_nearest_preserves_lifted_flat_function_and_block_geometry(sigma, pool):
    torch.manual_seed(731)
    native = model().eval()
    flat = AnimaTokenLiftProbe(deepcopy(native)).eval()
    unet = AnimaLiftUNetProbe(native, regions(), up='nearest', down=pool).eval()
    x, t, text = torch.randn(2, 2, 1, 8, 12), torch.full((2,), sigma), torch.randn(2, 5, 12)
    mask = torch.randn(2, 1, 8, 12)
    counts = []
    hooks = [block.register_forward_pre_hook(lambda module, values: counts.append(values[0].shape[2:4]))
             for block in native.blocks]
    try:
        with torch.no_grad():
            expected = flat(x, t, text, padding_mask=mask)
            actual = unet(x, t, text, padding_mask=mask)
    finally:
        for hook in hooks:
            hook.remove()
    assert counts == [(8, 12), *[(4, 6)]*4, (8, 12)]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_bilinear_and_deeper_pooling_do_not_preserve_initial_teacher():
    torch.manual_seed(731)
    native = model().eval()
    probes = [AnimaTokenLiftProbe(native), AnimaLiftUNetProbe(native, regions(), up='bilinear'),
              AnimaLiftUNetProbe(native, regions(True), up='nearest'),
              AnimaLiftUNetProbe(native, regions(), up='nearest', position='doubled')]
    x, t, text = torch.randn(2, 2, 1, 8, 12), torch.tensor([.25, .75]), torch.randn(2, 5, 12)
    with torch.no_grad():
        outputs = [probe(x, t, text, padding_mask=torch.zeros(2, 1, 8, 12)) for probe in probes]
    assert all((value-outputs[0]).square().mean() > 1e-7 for value in outputs[1:])


def test_nearest_delta_preserves_arbitrary_child_residual_while_bilinear_adds_aliases():
    from core.rewiring.runtime import run_rewired_stream
    from core.rewiring.spec import OPERATORS, build_spec
    topology = build_spec('toy', [dict(name='main', block_count=3)],
        [dict(id='middle', stream='main', parent=None, start_block=1, end_block=2,
              down_factor=[2, 2], **OPERATORS)], {})
    hidden = torch.randn(2, 8*12, 7)

    def execute(index, value, context):
        return 1.7*value+2 if index == 1 else value

    def residual(value):
        grid = value.transpose(1, 2).reshape(2, 7, 8, 12)
        return grid-F.interpolate(F.avg_pool2d(grid, 2), scale_factor=2, mode='nearest')

    nearest = run_rewired_stream(hidden, topology, 'main', 8, 12, 0, None, execute,
        lambda *args: None, extensions=RestorePolicy('nearest'))
    bilinear = run_rewired_stream(hidden, topology, 'main', 8, 12, 0, None, execute,
        lambda *args: None, extensions=RestorePolicy('bilinear'))
    torch.testing.assert_close(residual(nearest), residual(hidden), atol=1e-6, rtol=1e-6)
    assert (residual(bilinear)-residual(hidden)).square().mean() > .001


def test_rotary_pooling_uses_parent_coordinates_and_keeps_position_gradients():
    source = torch.randn(8, 12, 4, requires_grad=True)
    pooled = pool_rotary(source.reshape(96, 1, 1, 4), 8, 12, 4, 6)
    expected = torch.stack([torch.stack([source[2*y:2*y+2, 2*x:2*x+2].mean((0, 1))
                                        for x in range(6)]) for y in range(4)])
    torch.testing.assert_close(pooled.reshape(4, 6, 4), expected)
    pooled.square().sum().backward()
    assert torch.isfinite(source.grad).all() and source.grad.abs().sum() > 0


def test_unet_fine_paths_remain_trainable_with_native_checkpointing():
    torch.manual_seed(731)
    native = model().requires_grad_(False)
    native.enable_gradient_checkpointing()
    unet = AnimaLiftUNetProbe(native, regions()).train()
    x, t, text = torch.randn(2, 2, 1, 8, 12), torch.tensor([.25, .75]), torch.randn(2, 5, 12)
    output = unet(x, t, text, padding_mask=torch.zeros(2, 1, 8, 12))
    (output-torch.randn_like(output)).square().mean().backward()
    for gradient in (unet.fine_input.weight.grad, unet.phase.grad, unet.position_mix.grad):
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert 'prepare_embedded_sequence' not in native.__dict__


def test_existing_local_refiner_receives_coarse_context_after_unet_restore():
    class Refiner(nn.Module):
        def project_context(self, hidden, grid):
            assert hidden.shape[1:3] == tuple(n//2 for n in grid)
            return hidden.mean(-1).repeat_interleave(2, 1).repeat_interleave(2, 2)[:, None]

        def predict(self, x_t, q_base, hidden, step_context, **kwargs):
            return q_base+.02*self.project_context(hidden, x_t.shape[-2:])

    native = model().eval()
    native.latent_detail_refiner = Refiner()
    flat, unet = AnimaTokenLiftProbe(native), AnimaLiftUNetProbe(native, regions())
    x, t, text = torch.randn(2, 2, 1, 8, 12), torch.tensor([.25, .75]), torch.randn(2, 5, 12)
    with torch.no_grad():
        expected = flat(x, t, text, padding_mask=torch.zeros(2, 1, 8, 12))
        actual = unet(x, t, text, padding_mask=torch.zeros(2, 1, 8, 12))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
