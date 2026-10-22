"""Identical input boxes retain each loss core and every native gradient."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.set_num_threads(1)

from core.training.partition import (
    PartitionBox, PartitionRegion, build_fixed_partition_plan,
    group_partition_inputs, can_share_partition_inputs,
)


def test_groups_keep_nonconsecutive_core_indices_and_exact_boxes():
    a, b = PartitionBox(0, 0, 8, 8), PartitionBox(0, 1, 8, 9)
    regions = tuple(PartitionRegion(PartitionBox(0, i, 2, i + 1), box)
                    for i, box in enumerate((a, b, a)))
    groups = group_partition_inputs(regions)
    assert [g.input for g in groups] == [a, b]
    assert [[i for i, _ in g.members] for g in groups] == [[0, 2], [1]]
    assert len(group_partition_inputs(regions, share=False)) == 3


@pytest.mark.parametrize('layer', [nn.Dropout(.1), nn.RReLU(), nn.BatchNorm2d(2),
                                  nn.InstanceNorm2d(2, track_running_stats=True)])
def test_stochastic_or_stateful_training_falls_back(layer):
    model = nn.Sequential(layer)
    assert not can_share_partition_inputs(model, {})
    assert can_share_partition_inputs(model.eval(), {})


@pytest.mark.parametrize('key', ['block_skip_rate', 'blockskip_enable', 'tread_enable'])
def test_stochastic_structure_falls_back(key):
    assert not can_share_partition_inputs(nn.Linear(2, 2), {key: .1})


def test_distributed_collective_order_is_not_coalesced(monkeypatch):
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    assert not can_share_partition_inputs(nn.Linear(2, 2), {})


@pytest.mark.parametrize('halo', [0, 2, 32])
@pytest.mark.parametrize('count', [2, 4])
def test_grouped_linear_core_gradient_matches_independent_forwards(halo, count):
    torch.manual_seed(102)
    plan = build_fixed_partition_plan(8, 12, count=count, halo=halo, seed=7)
    source = torch.randn(2, 8, 12, 3, dtype=torch.float64)
    target = torch.randn_like(source)
    first = nn.Linear(3, 3).double()
    second = deepcopy(first)
    for model, shared in ((first, False), (second, True)):
        for group in group_partition_inputs(plan.regions, share=shared):
            box = group.input
            value = model(source[:, box.top:box.bottom, box.left:box.right])
            terms = []
            for _, region in group.members:
                core, local = region.core, region.core_in_input
                prediction = value[:, local.top:local.bottom, local.left:local.right]
                expected = target[:, core.top:core.bottom, core.left:core.right]
                terms.append((prediction - expected).square().mean() * core.tokens / plan.full_tokens)
            sum(terms).backward()
    for a, b in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('guided', [False, True])
@pytest.mark.parametrize('halo', [0, 2, 32])
@pytest.mark.parametrize('checkpoint', [False, True])
def test_anima_global_and_condition_gradients_preserved(monkeypatch, tmp_path, guided, halo, checkpoint):
    from core.models.anima.anima_models import Anima, LLMAdapter
    from core.models.anima.partition_global import configure_training, NAME
    from core.models.anima.partition_training import backward_regions
    import core.training.partition as shared

    torch.manual_seed(103)
    model = Anima(max_img_h=64, max_img_w=64, max_frames=1,
        in_channels=4, out_channels=4, model_channels=24, num_blocks=2,
        num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    model.llm_adapter = LLMAdapter(12, 12, 12, num_layers=1, num_heads=2, self_attn=True)
    model.use_llm_adapter = True
    for p in model.parameters():
        if p.ndim >= 2: nn.init.normal_(p, std=.03)
    settings = dict(dit_partition_training_enabled=True, dit_partition_global_adapter_enabled=True,
        dit_partition_global_rank=4, dit_partition_global_tokens=2,
        dit_partition_gradient_checkpointing_blocks=1,
        guidance_loss_weight=.4 if guided else 0., guidance_loss_scale=3.,
        guidance_loss_extrapolation_max_rms=.3, guidance_loss_schedule='sigma')
    adapter = configure_training(model, settings)
    nn.init.normal_(adapter.out.weight, std=.03)
    if checkpoint: model.enable_gradient_checkpointing()
    other = deepcopy(model)
    plan = build_fixed_partition_plan(8, 12, count=4, halo=halo, seed=2)
    clean = torch.randn(2, 4, 16, 24)
    noise, sigma = torch.randn_like(clean), torch.tensor([.2, .8])
    features = torch.randn(2, 3, 12)
    aux = {k: torch.ones(2, 3, dtype=torch.long) for k in ('source_mask', 't5_input_ids', 't5_attn_mask')}
    results = []
    leaves = []
    for current, share in ((model, False), (other, True)):
        monkeypatch.setattr(shared, 'can_share_partition_inputs', lambda *a, enabled=share: enabled)
        leaf = features.clone().requires_grad_(); leaves.append(leaf)
        metrics, calls = {}, []
        handle = getattr(current, NAME).register_forward_hook(lambda *a: calls.append(True))
        owner = SimpleNamespace(config=settings, transformer=current, device=torch.device('cpu'),
            training_dtype=torch.float32, mixed_precision=False, reconstruction_loss_weight=.2,
            _collect_concept_sample_loss=True, log_extra_metric=metrics.__setitem__,
            _guidance_null_encoding=(torch.zeros(3, 12), {k: v[0] for k, v in aux.items()}))
        path = tmp_path / str(share)
        values = backward_regions(owner, clean=clean, noise=noise, sigma=sigma,
            prompt_embeds=leaf * 2, anima_aux=aux, plan=plan, backward_scale=.125,
            cfg_drop_mask=torch.tensor([False, True]), debug_save_path=path)
        handle.remove()
        saved = torch.load(path / 'latents_t0.2000.pt', weights_only=True)
        results.append((values, owner._pending_concept_sample_loss, saved['predicted_velocity']))
        expected_calls = len(group_partition_inputs(plan.regions, share=share)) * (2 if guided else 1)
        assert len(calls) == expected_calls
        assert metrics['anima_partition_unique_inputs'] == len(group_partition_inputs(plan.regions, share=share))
    for a, b in zip(results[0], results[1]):
        torch.testing.assert_close(torch.as_tensor(a), torch.as_tensor(b), rtol=1e-5, atol=2e-6)
    for (name, a), (_, b) in zip(model.named_parameters(), other.named_parameters()):
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6, msg=name)
    torch.testing.assert_close(leaves[0].grad, leaves[1].grad, rtol=2e-4, atol=2e-6)
    for p in getattr(other, NAME).parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert not torch.cuda.is_initialized()
