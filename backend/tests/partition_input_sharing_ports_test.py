"""Other audited partition adapters retain real global-adapter gradients."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from partition_input_sharing_test import group_partition_inputs


@pytest.mark.parametrize('guidance', [False, True])
@pytest.mark.parametrize('cap', [0., .25])
def test_qwen_shared_real_transformer_global_and_encoder_gradients(monkeypatch, guidance, cap):
    from core.models.qwen_image_21.vendor import QwenImage21Transformer2DModel
    from core.training.qwen_partition import QwenPartitionGlobalAdapter
    from core.training.arch.qwen_image_21 import QwenImage21ArchHandler
    from core.training.ops import qwen_image_21_ops as ops
    import core.training.partition as shared

    torch.manual_seed(104)
    model = QwenImage21Transformer2DModel(in_channels=8, out_channels=8, num_layers=1,
        attention_head_dim=16, num_attention_heads=2, context_in_dim=32,
        mlp_ratio=2, axes_dims_rope=(4, 6, 6))
    model.qwen_partition_global_adapter = QwenPartitionGlobalAdapter(8, 32, rank=4, summary_tokens=3)
    torch.nn.init.normal_(model.qwen_partition_global_adapter.out.weight, std=.03)
    other = deepcopy(model)
    clean, noise = torch.randn(2, 32, 8), torch.randn(2, 32, 8)
    feature = torch.randn(2, 3, 32)
    results, leaves = [], []
    for current, share in ((model, False), (other, True)):
        monkeypatch.setattr(shared, 'can_share_partition_inputs', lambda *a, enabled=share: enabled)
        leaf = feature.clone().requires_grad_(); leaves.append(leaf)
        metrics, calls = {}, []
        handle = current.qwen_partition_global_adapter.register_forward_hook(lambda *a: calls.append(True))
        owner = SimpleNamespace(transformer=current, device=torch.device('cpu'), training_dtype=torch.float32,
            mixed_precision=False, use_grad_scaler=False, arch=QwenImage21ArchHandler(),
            _active_mnt_noise=noise, reconstruction_loss_weight=.2,
            _collect_concept_sample_loss=True, log_extra_metric=metrics.__setitem__,
            _qwen_guidance_blank_encoding=(torch.zeros(1, 3, 32), torch.ones(3, dtype=torch.bool)),
            config=dict(dit_partition_fixed_count=4, dit_partition_halo_tokens=32,
                guidance_loss_weight=.4 if guidance else 0., guidance_loss_extrapolation_max_rms=cap))
        result = ops.train_step_partitioned_backward(owner, latents=clean, encoder_features=leaf * 2,
            encoder_mask=torch.ones(2, 3, dtype=torch.bool), timesteps=torch.tensor([.2, .8]),
            latent_h=4, latent_w=8, backward_scale=.125, cfg_drop_mask=torch.tensor([False, True]))
        handle.remove()
        results.append((result, owner._pending_concept_sample_loss))
        assert len(calls) == (1 if share else 4) * (2 if guidance else 1)
        assert metrics['qwen_partition_unique_inputs'] == (1 if share else 4)
    for a, b in zip(results[0], results[1]):
        torch.testing.assert_close(torch.as_tensor(a), torch.as_tensor(b), rtol=1e-5, atol=2e-6)
    for (name, a), (_, b) in zip(model.named_parameters(), other.named_parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None: torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6, msg=name)
    torch.testing.assert_close(leaves[0].grad, leaves[1].grad, rtol=2e-4, atol=2e-6)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in other.qwen_partition_global_adapter.parameters())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('guided', [False, True])
def test_ming_shared_global_reference_and_condition_gradients(monkeypatch, guided):
    from core.models.ming_image_01.model_definition import create_transformer
    from core.models.ming_image_01.conditioning import MingConditioning
    from core.models.ming_image_01.partition_global import MingPartitionGlobalAdapter
    from core.models.ming_image_01.partition import MingPartitionAdapter
    from core.models.ming_image_01.partition_training import backward_regions
    from ming_image_01_rewiring_test import config
    import core.training.partition as shared

    torch.manual_seed(105)
    model = create_transformer(config('learned'), device='cpu', dtype=torch.float32)
    torch.nn.init.constant_(model.x_pad_token, .02)
    torch.nn.init.constant_(model.cap_pad_token, .03)
    model.ming_partition_global_adapter = MingPartitionGlobalAdapter(16, 24, rank=4, summary_tokens=2)
    torch.nn.init.normal_(model.ming_partition_global_adapter.out.weight, std=.03)
    other = deepcopy(model)
    clean, noise = torch.randn(2, 16, 3, 16, 24), torch.randn(2, 16, 3, 16, 24)
    query, direct = torch.randn(2, 5, 8), torch.randn(2, 3, 24)
    references = [torch.randn(16, 1, 16, 16), torch.randn(16, 2, 16, 16)]
    weights = torch.tensor([[0., 1., 2.], [0., 2., 1.]])
    sigma = torch.tensor([.2, .8])
    plan = MingPartitionAdapter().build_fixed_plan(8, 12, count=4, halo=32)
    results, leaves = [], []
    for current, share in ((model, False), (other, True)):
        monkeypatch.setattr(shared, 'can_share_partition_inputs', lambda *a, enabled=share: enabled)
        q, d = query.clone().requires_grad_(), direct.clone().requires_grad_()
        refs = [r.clone().requires_grad_() for r in references]; leaves.append([q, d, *refs])
        batch = SimpleNamespace(clean=clean, frame_weights=weights, reference_latents=[r*2 for r in refs],
            conditioning=MingConditioning(q*2, d*2))
        metrics, calls = {}, []
        handle = current.ming_partition_global_adapter.register_forward_hook(lambda *a: calls.append(True))
        owner = SimpleNamespace(transformer=current, device=torch.device('cpu'), training_dtype=torch.float32,
            mixed_precision=False, reconstruction_loss_weight=.2, _collect_concept_sample_loss=True,
            log_extra_metric=metrics.__setitem__, config=dict(guidance_loss_weight=.4 if guided else 0.,
                guidance_loss_extrapolation_max_rms=.25, guidance_loss_scale=3.))
        values = backward_regions(owner, batch, sigma=sigma, noise=noise, plan=plan, backward_scale=.125)
        handle.remove()
        results.append((values, owner._pending_concept_sample_loss))
        assert len(calls) == (1 if share else 4) * (2 if guided else 1)
    for a, b in zip(results[0], results[1]):
        torch.testing.assert_close(torch.as_tensor(a), torch.as_tensor(b), rtol=1e-5, atol=2e-6)
    for (name, a), (_, b) in zip(model.named_parameters(), other.named_parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None: torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6, msg=name)
    for a, b in zip(*leaves):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in other.ming_partition_global_adapter.parameters())
    assert not torch.cuda.is_initialized()
