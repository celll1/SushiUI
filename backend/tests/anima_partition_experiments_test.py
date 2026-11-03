"""Partition CFG replay matches a stitched autograd oracle and shared input jitter."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None
torch.set_num_threads(1)

from core.models.anima.partition_training import backward_regions, training_plan, activation_workload
from core.training.anima_experiment_config import validate
from core.training.anima_experiments import Experiments, penalty
from anima_experiments_test import runtime


class TileModel(nn.Module):
    patch_spatial = 2

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(.3))
        self.condition_gain = nn.Parameter(torch.tensor(.4))
        self.blocks = nn.ModuleList([nn.Identity()])
        self.blocks[0].gradient_checkpoint_mode = 'standard'
        self.calls = []

    def forward(self, x, timesteps, context, *, partition_box, partition_full_latents,
                partition_full_noise, **kwargs):
        self.calls.append(dict(x=x.detach().clone(), sigma=timesteps.detach().clone(),
            full=partition_full_latents.detach().clone(), noise=partition_full_noise.detach().clone(),
            box=partition_box))
        width = x.shape[-1]
        position = (torch.arange(width, device=x.device) + 2*partition_box.left + 1) / 10
        condition = context.mean((1, 2))[:, None, None, None, None]
        global_context = partition_full_latents.mean((1, 2, 3, 4))[:, None, None, None, None]
        def apply(value):
            return self.gain * (value + global_context) + self.condition_gain * condition * position
        return checkpoint(apply, x, use_reentrant=False) if torch.is_grad_enabled() else apply(x)


def owner(config, model=None):
    model = model or TileModel()
    rt = runtime(config)
    rt.draws = dict(pair=torch.tensor([.1, .8, .2]), jitter=torch.tensor([.3, .6, .9]))
    def draw(stream, count):
        rt.counters[stream] += 1
        return rt.draws[stream][:count]
    rt.draw = draw
    rt.peek_draw = lambda stream, count: rt.draws[stream][:count]
    metrics = {}
    result = SimpleNamespace(config=config, transformer=model, transformer_original=model,
        _anima_experiments=rt, device=torch.device('cpu'), training_dtype=torch.float32,
        reconstruction_loss_weight=0., mixed_precision=False,
        _guidance_null_encoding=(torch.zeros(512, 3), {
            key: torch.ones(512, dtype=torch.long) for key in ('source_mask', 't5_input_ids', 't5_attn_mask')}),
        log_extra_metric=lambda name, value: metrics.__setitem__(name, value), metrics=metrics)
    return result


def inputs():
    generator = torch.Generator().manual_seed(913)
    clean = torch.randn(3, 2, 8, 12, generator=generator)
    return (clean, torch.randn(clean.shape, generator=generator), torch.tensor([.05, .5, .95]),
        torch.arange(1., 4.)[:, None, None].expand(3, 512, 3),
        {key: torch.ones(3, 512, dtype=torch.long) for key in ('source_mask', 't5_input_ids', 't5_attn_mask')})


def stitched(model, canvas, noise, labels, text, plan):
    result = torch.zeros_like(canvas)
    for region in plan.regions:
        box, core = region.input, region.core
        local = canvas[..., 2*box.top:2*box.bottom, 2*box.left:2*box.right]
        value = model(x=local.unsqueeze(2), timesteps=labels, context=text,
            partition_box=box, partition_full_latents=canvas.unsqueeze(2), partition_full_noise=noise.unsqueeze(2)).squeeze(2)
        relative = region.core_in_input
        result[..., 2*core.top:2*core.bottom, 2*core.left:2*core.right] = \
            value[..., 2*relative.top:2*relative.bottom, 2*relative.left:2*relative.right]
    return result


@pytest.mark.parametrize('mode', ['off', 'mismatch', 'aligned'])
@pytest.mark.parametrize('count,halo', [(2, 0), (4, 2), (4, 20)])
@pytest.mark.parametrize('q', [.05, .5, 1.])
def test_partition_loss_and_both_branch_gradients_match_stitched_oracle(mode, count, halo, q):
    config = dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=count, dit_partition_halo_tokens=halo,
        dit_partition_split_ratio_min=.3, dit_partition_split_ratio_max=.7,
        anima_cfg_penalty_enabled=True, anima_cfg_pair_probability=q,
        anima_cfg_penalty_weight=.01, anima_input_jitter_mode=mode, anima_input_jitter_strength=.4)
    trainer = owner(config)
    reference = copy.deepcopy(trainer.transformer)
    clean, noise, sigma, text, aux = inputs()
    dropped = torch.tensor([True, False, True])
    plan = training_plan(trainer, clean)
    scale = .125
    actual = backward_regions(trainer, clean=clean, noise=noise, sigma=sigma, prompt_embeds=text,
        anima_aux=aux, plan=plan, backward_scale=scale, cfg_drop_mask=dropped)
    physical = sigma if mode == 'off' else sigma - trainer._anima_experiments.draws['jitter']*.4*sigma*(1-sigma)
    canvas = (1-physical[:, None, None, None])*clean + physical[:, None, None, None]*noise
    labels = physical if mode == 'aligned' else sigma
    conditional = stitched(reference, canvas, noise, labels, text, plan)
    unconditional = stitched(reference, canvas, noise, labels, torch.zeros_like(text), plan)
    selected = (trainer._anima_experiments.draws['pair'] < q).nonzero().flatten()
    target = noise-clean
    cond_flow = (conditional-target).square().flatten(1).mean(1)
    null_flow = (unconditional-target).square().flatten(1).mean(1)
    flow = torch.where(dropped, null_flow, cond_flow)
    flow = flow.scatter(0, selected, .9*cond_flow[selected] + .1*null_flow[selected]).mean()
    cap, _ = penalty(conditional[selected], unconditional[selected], probability=q, full_batch=3,
        scale=7, step=.05, maximum=.025)
    expected = flow + .01*cap
    (expected*scale).backward()
    assert actual[0] == pytest.approx(float(expected.detach()), rel=2e-6, abs=2e-6)
    assert actual[1] == pytest.approx(float(flow.detach()), rel=2e-6, abs=2e-6)
    for name, parameter in trainer.transformer.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad, rtol=3e-6, atol=3e-6)
    assert trainer._anima_experiments.counters == {'pair': 1, 'jitter': int(mode != 'off')}
    assert trainer.metrics['anima_cfg_pair_count'] == len(selected)
    assert trainer.metrics['anima_cfg_cap_loss'] == pytest.approx(float(cap.detach()), rel=2e-6, abs=2e-6)
    for call in trainer.transformer.calls:
        if len(call['sigma']) == 2 * len(selected) and len(call['sigma']) != 3 + len(selected):
            torch.testing.assert_close(call['full'][:len(selected), :, 0], canvas[selected])
            torch.testing.assert_close(call['sigma'][:len(selected)], labels[selected])
            torch.testing.assert_close(call['full'][len(selected):], call['full'][:len(selected)])
            continue
        torch.testing.assert_close(call['full'][:3, :, 0], canvas)
        torch.testing.assert_close(call['sigma'][:3], labels)
        if len(selected):
            torch.testing.assert_close(call['full'][3:], call['full'][selected])
            torch.testing.assert_close(call['noise'][3:], call['noise'][selected])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode', ['off', 'mismatch', 'aligned'])
def test_jitter_only_partition_and_saved_physical_sigma(tmp_path, mode):
    trainer = owner(dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=2, anima_input_jitter_mode=mode, anima_input_jitter_strength=.4))
    clean, noise, sigma, text, aux = inputs()
    result = backward_regions(trainer, clean=clean, noise=noise, sigma=sigma, prompt_embeds=text,
        anima_aux=aux, plan=training_plan(trainer, clean), backward_scale=1., debug_save_path=tmp_path)
    assert all(torch.isfinite(torch.tensor(result)))
    assert trainer._anima_experiments.counters == {'pair': 0, 'jitter': int(mode != 'off')}
    data = torch.load(next(tmp_path.glob('latents_*.pt')), weights_only=True)
    torch.testing.assert_close(data['predicted_latent'],
        data['noisy_latents'] - data['physical_input_sigma']*data['predicted_velocity'])
    assert (data['physical_input_sigma'] == data['timestep']) == (mode != 'mismatch')


@pytest.mark.parametrize('weight', [0., .001])
def test_partition_survey_only_evaluates_pairs_and_reuses_expanded_canvases(weight):
    class Counted(TileModel):
        def __init__(self):
            super().__init__()
            self.rows = []
        def forward(self, x, *args, **kwargs):
            self.rows.append((torch.is_grad_enabled(), len(x), kwargs['partition_full_latents'].data_ptr()))
            return super().forward(x, *args, **kwargs)
    model = Counted()
    trainer = owner(dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=2, dit_partition_halo_tokens=0, anima_cfg_penalty_enabled=True,
        anima_cfg_pair_probability=.25, anima_cfg_penalty_weight=weight), model)
    trainer._anima_experiments.draws['pair'] = torch.tensor([.1, .8, .9])
    clean, noise, sigma, text, aux = inputs()
    result = backward_regions(trainer, clean=clean, noise=noise, sigma=sigma, prompt_embeds=text,
        anima_aux=aux, plan=training_plan(trainer, clean), backward_scale=1.,
        cfg_drop_mask=torch.tensor([True, False, True]))
    survey = [row for row in model.rows if not row[0]]
    gradient = [row for row in model.rows if row[0]]
    assert len(gradient) == 2 and all(row[1] == 4 for row in gradient)
    assert len({row[2] for row in gradient}) == 1
    assert len(survey) == (2 if weight else 0)
    assert all(row[1] == 2 for row in survey)
    if survey:assert len({row[2] for row in survey}) == 1
    assert all(torch.isfinite(torch.tensor(result)))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_shared_partition_input_reuses_gradient_forward_for_canvas_penalty():
    trainer = owner(dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=4, dit_partition_halo_tokens=20, anima_cfg_penalty_enabled=True,
        anima_cfg_pair_probability=.5, anima_cfg_penalty_weight=.01))
    clean, noise, sigma, text, aux = inputs()
    backward_regions(trainer, clean=clean, noise=noise, sigma=sigma, prompt_embeds=text,
        anima_aux=aux, plan=training_plan(trainer, clean), backward_scale=1.,
        cfg_drop_mask=torch.tensor([True, False, True]))
    assert len(trainer.transformer.calls) == 1
    assert trainer.metrics['anima_cfg_pair_count'] == 2
    assert trainer.metrics['anima_cfg_cap_loss'] > 0


def test_distinct_input_groups_reserve_pending_parameter_gradients_at_cold_start():
    trainer = owner(dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=2, dit_partition_halo_tokens=0))
    clean, *_ = inputs()
    reserve = sum(p.numel() * p.element_size() for p in trainer.transformer.parameters())
    assert activation_workload(trainer, clean).cold_extra_bytes == reserve
    for p in trainer.transformer.parameters():
        p.grad = torch.zeros_like(p)
    assert activation_workload(trainer, clean).cold_extra_bytes == 0


def test_conditioning_geometry_has_a_separate_memory_scope():
    trainer = owner(dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=2))
    clean, *_ = inputs()
    trainer._anima_activation_conditioning_shape={'embeddings':[128,1024]}
    short=activation_workload(trainer,clean)
    trainer._anima_activation_conditioning_shape={'embeddings':[512,1024]}
    assert short.scope != activation_workload(trainer,clean).scope


def test_full_frame_cold_start_reserves_the_complete_gradient_set():
    trainer=owner(dict(dit_partition_training_enabled=False))
    clean,*_=inputs()
    workload=activation_workload(trainer,clean)
    assert not workload.sequential and not workload.use_cross_bucket_fit
    assert workload.cold_extra_bytes==sum(p.numel()*p.element_size() for p in trainer.transformer.parameters())


@pytest.mark.parametrize('alias', ['dit', 'qwen'])
def test_api_admits_partition_with_all_experiments_and_budgets_actual_pair_rows(alias):
    from api.routes import TrainingRunCreateRequest
    config = dict(anima_mlp_constraint_enabled=True, anima_cfg_penalty_enabled=True,
        anima_experiment_reference_path='/synthetic/start.safetensors',
        anima_input_jitter_mode='mismatch', anima_input_jitter_strength=.1,
        **{f'{alias}_partition_training_enabled': True})
    validate(config, arch='anima', full=True)
    request = TrainingRunCreateRequest(training_method='full_finetune', base_model_path='synthetic.safetensors', **config)
    assert request.anima_cfg_penalty_enabled
    trainer = owner(dict(config, dit_partition_mode='fixed', dit_partition_fixed_count=2))
    clean, *_ = inputs()
    workload = activation_workload(trainer, clean)
    assert workload.batch == 5
    assert workload.sample_rows == (2, 1, 2)
    assert trainer._anima_experiments.counters == {'pair': 0, 'jitter': 0}
    trainer._anima_experiments.draws['pair'] = torch.ones(3)
    no_pairs = activation_workload(trainer, clean)
    assert no_pairs.batch == 3 and no_pairs.scope != workload.scope
    assert no_pairs.sample_rows == (1, 1, 1)
    trainer.config['anima_cfg_penalty_enabled'] = False
    assert activation_workload(trainer, clean).batch == 3


def test_partition_pairs_refuse_in_backward_updates_before_any_survey():
    trainer = owner(dict(dit_partition_training_enabled=True, dit_partition_mode='fixed',
        dit_partition_fixed_count=2, anima_cfg_penalty_enabled=True))
    trainer.use_fused_backward = True
    clean, noise, sigma, text, aux = inputs()
    with pytest.raises(ValueError, match='delayed ordinary'):
        backward_regions(trainer, clean=clean, noise=noise, sigma=sigma, prompt_embeds=text,
            anima_aux=aux, plan=training_plan(trainer, clean), backward_scale=1.)
    assert trainer.transformer.calls == []


def test_replay_uses_full_canvas_threshold_and_handles_zero_branch_difference():
    from core.training.anima_experiments import PartitionPenalty, PairConditioning
    for values in ([0., 0.], [.01, 1.]):
        trainer = owner(dict(anima_cfg_penalty_enabled=True))
        selected = torch.tensor([0])
        pairing = PairConditioning(selected, torch.zeros(1, dtype=torch.bool), torch.zeros(2, 1, 1), {})
        cap = PartitionPenalty(trainer, pairing, 1)
        pieces = [torch.tensor([[[[value]]]], requires_grad=True) for value in values]
        for value in pieces:
            cap.observe(value, torch.zeros_like(value), .5)
        cap.finalize()
        actual = sum(cap.region_loss(value, torch.zeros_like(value), .5) for value in pieces)
        whole = torch.cat(pieces, dim=-1)
        expected, _ = penalty(whole, torch.zeros_like(whole), probability=.25, full_batch=1,
            scale=7, step=.05, maximum=.025)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual, pieces, retain_graph=True), torch.autograd.grad(expected, pieces)):
            torch.testing.assert_close(a, b)
            assert torch.isfinite(a).all()


def test_real_hybrid_cnn_global_model_projects_mlp_and_resumes_identically(tmp_path):
    from safetensors.torch import save_file
    from core.models.anima.anima_models import Anima, LLMAdapter
    from core.models.anima.partition_global import configure_training, NAME
    from core.models.anima.residual_unet import restore_topology, native_config
    from core.rewiring.spec import build_spec, OPERATORS
    from core.rewiring.hybrid_spec import build_hybrid_spec
    from core.depth.conversion import construct
    torch.manual_seed(391)
    model = Anima(max_img_h=64, max_img_w=64, max_frames=1,
        in_channels=4, out_channels=4, model_channels=24, num_blocks=28,
        num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    model.llm_adapter = LLMAdapter(12, 12, 12, num_layers=1, num_heads=2, self_attn=True)
    model.use_llm_adapter = True
    base = build_spec('anima', [dict(name='main', block_count=28)], [
        dict(id='middle', stream='main', parent=None, start_block=6, end_block=22,
             down_factor=[2, 2], **OPERATORS)], native_config(model))
    spec = build_hybrid_spec(base, stream_widths=dict(main=24),
        boundaries=[dict(id='boundary', region='middle', rank=4, kernel=3)],
        refiners=[dict(id='entry', stream='main', after_block=0, rank=4, kernel=3)],
        skips=[dict(id='skip', stream='main', source_after=0, destination_before=27, rank=4)])
    restore_topology(model, spec)
    model, _ = construct(model, 'anima', dict(remove=[], insert=[],
        multiscale_regions=[dict(region='middle', width=8)]))
    config = dict(dit_partition_training_enabled=True, dit_partition_mode='fixed', dit_partition_fixed_count=2,
        dit_partition_global_adapter_enabled=True, dit_partition_global_rank=4, dit_partition_global_tokens=2,
        anima_experiment_reference_path=str(tmp_path / 'start.safetensors'),
        anima_mlp_constraint_enabled=True, anima_mlp_constraint_radius=.005,
        anima_cfg_penalty_enabled=True, anima_cfg_pair_probability=1., anima_cfg_penalty_weight=.001,
        anima_cfg_penalty_max_rms=1e-8,
        anima_input_jitter_mode='mismatch', anima_input_jitter_strength=.1, optimizer='adamw')
    adapter = configure_training(model, config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0, .02)
    model.train().enable_gradient_checkpointing()
    save_file({'net.'+key: value.contiguous() for key, value in model.state_dict().items()}, config['anima_experiment_reference_path'])
    trainer = owner(config, model)
    trainer.arch = SimpleNamespace(name='anima')
    trainer.trains_base_weights = True
    trainer.output_dir = tmp_path / 'output'
    trainer.model_path = config['anima_experiment_reference_path']
    trainer.cfg_null_drop_rate = lambda: .1
    trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    trainer._anima_experiments = Experiments(trainer)
    trainer._anima_experiments.ensure_started(trainer)
    trainer._guidance_null_encoding = (torch.zeros(512, 12), trainer._guidance_null_encoding[1])
    clean, noise = torch.randn(2, 4, 16, 24), torch.randn(2, 4, 16, 24)
    text = torch.randn(2, 512, 12)
    aux = {key: torch.ones(2, 512, dtype=torch.long) for key in ('source_mask', 't5_input_ids', 't5_attn_mask')}
    kwargs = dict(clean=clean, noise=noise, sigma=torch.tensor([.05, .95]), prompt_embeds=text,
        anima_aux=aux, plan=training_plan(trainer, clean), backward_scale=1., cfg_drop_mask=torch.tensor([True, False]))
    result = backward_regions(trainer, **kwargs)
    assert all(torch.isfinite(torch.tensor(result))) and trainer.metrics['anima_cfg_cap_loss'] > 0, trainer.metrics
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in adapter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.rewiring_multiscale.parameters())
    trainer.optimizer.step()
    rt = trainer._anima_experiments
    assert len(rt.projections) == 32 and set(rt.projections.values()) == {1}
    for key, (_, parameter) in rt.targets.items():
        assert (parameter-rt.references[key]).norm() <= .005*rt.references[key].norm()+1e-6
    saved_weights = copy.deepcopy(model.state_dict())
    saved_optimizer = copy.deepcopy(trainer.optimizer.state_dict())
    saved_experiment = rt.state()
    def continuation():
        trainer.optimizer.zero_grad(set_to_none=True)
        loss = backward_regions(trainer, **kwargs)
        trainer.optimizer.step()
        return loss, copy.deepcopy(model.state_dict()), rt.state()
    expected = continuation()
    model.load_state_dict(saved_weights)
    trainer.optimizer.load_state_dict(saved_optimizer)
    rt.restore(saved_experiment)
    actual = continuation()
    assert actual[0] == expected[0] and actual[2] == expected[2]
    for key in expected[1]:
        torch.testing.assert_close(actual[1][key], expected[1][key], rtol=0, atol=0)
    changed = copy.deepcopy(saved_experiment)
    changed['contract']['partition']['plan']['fixed_count'] = 4
    with pytest.raises(ValueError, match='changed across resume'):
        rt.restore(changed)
