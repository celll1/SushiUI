"""CPU numerical and autograd contracts; no real-model updates."""
from pathlib import Path
import itertools
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.cuda.get_device_capability = lambda *a, **k: (8, 9)
torch.cuda._lazy_init = lambda *a, **k: None
torch._C._cuda_init = lambda *a, **k: None

from core.training.anima_experiment_config import settings, validate
from core.training.anima_experiments import (
    Experiments, jitter_inputs, paired_loss, penalty, project_candidate, restore,
)


def runtime(config=None):
    result = object.__new__(Experiments)
    result.config = settings(config or {})
    result.counters = {'pair': 0, 'jitter': 0}
    result.projections = {};result.targets = {};result.references = {}
    result.digest = 'synthetic-reference';result.started = True
    result.null_rate = .1 if result.config['anima_cfg_penalty_enabled'] else None
    return result


def test_projection_is_identity_inside_ball_and_preserves_direction_outside():
    reference = torch.tensor([[3., 4.]])
    inside = reference + torch.tensor([[.01, -.01]])
    original = inside.clone();project_candidate(inside, reference, .1)
    assert torch.equal(inside, original)
    outside = reference + torch.tensor([[6., 8.]])
    project_candidate(outside, reference, .1)
    torch.testing.assert_close(outside, reference + torch.tensor([[.3, .4]]))
    torch.testing.assert_close((outside-reference).norm(), reference.norm() * .1)


def test_projection_rejects_zero_reference_and_nonfinite_candidate():
    with pytest.raises(ValueError, match='positive finite'):
        project_candidate(torch.ones(2), torch.zeros(2), .1)
    with pytest.raises(FloatingPointError):
        project_candidate(torch.full((2,), float('nan')), torch.ones(2), .1)


def test_adamw_projection_preserves_moments_and_skips_missing_grad_or_zero_lr():
    p=nn.Parameter(torch.ones(3));baseline=nn.Parameter(p.detach().clone())
    opt=torch.optim.AdamW([p],lr=1.,weight_decay=.01)
    control=torch.optim.AdamW([baseline],lr=1.,weight_decay=.01)
    rt=runtime({'anima_mlp_constraint_enabled':True,'anima_mlp_constraint_radius':.1})
    rt.targets={id(p):('blocks.6.mlp.layer1.weight',p)};rt.references={id(p):p.detach().clone()}
    trainer=SimpleNamespace(optimizer=opt,use_fused_backward=False)
    rt._install_projection(trainer)
    p.grad=torch.ones_like(p);baseline.grad=torch.ones_like(baseline)
    opt.step();control.step()
    assert (p-1).norm() <= .1*math.sqrt(3)+1e-6
    for key in ('exp_avg','exp_avg_sq','step'):assert torch.equal(opt.state[p][key],control.state[baseline][key])
    assert sum(rt.projections.values())==1
    p.grad=None;opt.step()
    opt.param_groups[0]['lr']=0;p.grad=torch.ones_like(p);before=p.detach().clone();opt.step()
    assert torch.equal(p,before) and sum(rt.projections.values())==1


@pytest.mark.parametrize('fused',[False,True])
def test_per_parameter_projection_runs_inside_fp32_before_stochastic_writeback(fused):
    from core.training.optimizers.stochastic_rounding import attach_stochastic_rounding, fp32_master_update, Fp32ScratchPool
    p=nn.Parameter(torch.ones(8,dtype=torch.bfloat16));p.grad=torch.ones_like(p)
    seen=[]
    @torch.no_grad()
    def update(group,param,gindex,pindex):
        seen.append(param.dtype);param.add_(param.grad,alpha=-float(group['lr']))
    opt=SimpleNamespace(param_groups=[{'params':[p],'lr':1.}],update_step=update)
    rt=runtime({'anima_mlp_constraint_enabled':True,'anima_mlp_constraint_radius':.1})
    rt.targets={id(p):('blocks.6.mlp.layer1.weight',p)};rt.references={id(p):torch.ones(8)}
    trainer=SimpleNamespace(optimizer=opt,use_fused_backward=fused,optimizer_stochastic_rounding=True)
    rt._install_projection(trainer)
    if fused:
        with torch.no_grad(),fp32_master_update(p,Fp32ScratchPool()):opt.update_step(opt.param_groups[0],p,0,0)
    else:
        attach_stochastic_rounding(opt);opt.update_step(opt.param_groups[0],p,0,0)
    assert seen==[torch.float32] and sum(rt.projections.values())==1
    assert p.dtype==torch.bfloat16 and (p.float()-1).norm() <= .11*math.sqrt(8)
    metrics = {}
    rt.log_projection_metrics(SimpleNamespace(log_extra_metric=metrics.__setitem__))
    assert metrics['anima_mlp_radius_ratio_max'] == pytest.approx(10.)
    assert metrics['anima_mlp_projected_fraction'] == 1.


def test_native_fused_bnb_seam_projects_once_before_writeback_without_touching_state():
    from core.training.optimizers.adamw8bit_fused import adamw8bit_step_param
    p = nn.Parameter(torch.ones(8, dtype=torch.bfloat16));p.grad = torch.ones_like(p)
    moments = {'state1': torch.tensor([2, 3], dtype=torch.uint8), 'state2': torch.tensor([4], dtype=torch.uint8)}
    opt = SimpleNamespace(param_groups=[{'params': [p], 'lr': 1.}], state={p: moments},
        initialized=True, prefetch_state=lambda _: None, is_paged=False, stochastic_rounding=True)
    seen = []
    @torch.no_grad()
    def update(group, param, gindex, pindex):
        seen.append((param.dtype, param.grad.dtype));param.sub_(param.grad)
    opt.update_step = update
    rt = runtime({'anima_mlp_constraint_enabled': True, 'anima_mlp_constraint_radius': .1})
    rt.targets = {id(p): ('blocks.6.mlp.layer1.weight', p)};rt.references = {id(p): torch.ones(8)}
    rt._install_projection(SimpleNamespace(optimizer=opt, optimizer_stochastic_rounding=True, use_fused_backward=True))
    before = {key: value.clone() for key, value in moments.items()}
    adamw8bit_step_param(opt, p, opt.param_groups[0])
    assert seen == [(torch.float32, torch.float32)] and sum(rt.projections.values()) == 1
    assert (p.float()-1).norm() <= .11*math.sqrt(8)
    assert all(torch.equal(value, before[key]) for key, value in moments.items())


def test_importance_corrected_loss_and_gradients_equal_full_pairs_in_expectation():
    c = torch.tensor([[[[2.]]], [[[3.]]]], requires_grad=True)
    u = torch.zeros_like(c, requires_grad=True)
    full, _ = penalty(c, u, probability=1, full_batch=2, scale=2, step=1, maximum=1)
    losses=[]
    for flags in itertools.product((False, True), repeat=2):
        index=torch.tensor(flags).nonzero().flatten()
        loss,_=penalty(c[index],u[index],probability=.5,full_batch=2,scale=2,step=1,maximum=1)
        losses.append(loss)
    average=torch.stack(losses).mean()
    torch.testing.assert_close(average,full)
    for a,b in zip(torch.autograd.grad(average,(c,u),retain_graph=True),torch.autograd.grad(full,(c,u))):
        torch.testing.assert_close(a,b)
        assert torch.isfinite(a).all()


def test_zero_norm_and_empty_selection_have_finite_zero_gradients():
    c=torch.zeros(2,3,2,2,requires_grad=True);u=torch.zeros_like(c,requires_grad=True)
    loss,_=penalty(c,u,probability=1,full_batch=2,scale=7,step=.05,maximum=.025)
    gradients=torch.autograd.grad(loss,(c,u))
    assert all(torch.equal(g,torch.zeros_like(g)) for g in gradients)
    loss,_=penalty(c[:0],u[:0],probability=.25,full_batch=2,scale=7,step=.05,maximum=.025)
    assert loss==0
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(loss,(c,u)))


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_jitter_modes_preserve_endpoints_and_zero_amplitude(dtype):
    clean=torch.ones(4,2,3,3,dtype=dtype);noise=-clean
    sigma=torch.tensor([0.,.25,.75,1.],dtype=dtype)
    expected=(1-sigma[:,None,None,None])*clean+sigma[:,None,None,None]*noise
    for mode in ('off','mismatch','aligned'):
        x,t,s=jitter_inputs(clean,noise,sigma,mode=mode,strength=0)
        assert torch.equal(x,expected) and t is sigma
    draws=torch.tensor([.9,.5,.5,.9])
    x,t,s=jitter_inputs(clean,noise,sigma,mode='mismatch',strength=.8,draws=draws)
    assert t is sigma and torch.equal(x[0],clean[0]) and torch.equal(x[-1],noise[-1])
    assert torch.all(s.flatten()[1:-1] < sigma.float()[1:-1])
    y,label,coefficient=jitter_inputs(clean,noise,sigma,mode='aligned',strength=.8,draws=draws)
    assert torch.equal(x,y) and torch.equal(s,coefficient)
    assert torch.equal(label,coefficient.flatten().to(dtype))


def test_paired_flow_preserves_null_probability_and_weight_zero_control():
    c=torch.full((2,1,1,1),2.,requires_grad=True);u=torch.zeros_like(c,requires_grad=True)
    target=torch.ones_like(c);main=torch.cat((u[:1],c[1:]))
    rt=runtime({'anima_cfg_penalty_enabled':True,'anima_cfg_penalty_weight':0,'anima_cfg_pair_probability':1})
    trainer=SimpleNamespace(_anima_experiments=rt,cfg_null_drop_rate=lambda:.1)
    loss=paired_loss(trainer,main,target,(torch.arange(2),c,u))
    expected=.9*(c-target).square().mean()+.1*(u-target).square().mean()
    torch.testing.assert_close(loss,expected)
    for actual,wanted in zip(torch.autograd.grad(loss,(c,u),retain_graph=True),torch.autograd.grad(expected,(c,u))):
        torch.testing.assert_close(actual,wanted)


def test_private_rng_is_independent_of_global_noise_and_resumes_exactly():
    rt=runtime();torch.manual_seed(11);state=torch.random.get_rng_state()
    rt.draw('pair',4);saved=rt.state();expected=rt.draw('jitter',4)
    assert torch.equal(state,torch.random.get_rng_state())
    restored=runtime();restored.restore(saved)
    assert torch.equal(restored.draw('jitter',4),expected)
    changed=runtime({'anima_cfg_pair_probability':.5})
    with pytest.raises(ValueError,match='changed across resume'):changed.restore(saved)
    with pytest.raises(ValueError,match='Cannot disable'):
        restore(SimpleNamespace(),{'anima_experiments':saved})
    changed_rate = runtime();changed_rate.null_rate = .2
    with pytest.raises(ValueError,match='changed across resume'):changed_rate.restore(saved)


@pytest.mark.parametrize('change',[
 {'anima_cfg_pair_probability':0}, {'anima_input_jitter_strength':1},
 {'anima_cfg_reference_scale':1}, {'anima_mlp_constraint_radius':float('nan')},
])
def test_invalid_parameters_refused(change):
    with pytest.raises(ValueError):validate(change)


def test_admission_does_not_filter_sigma_or_silently_accept_fused_pairs():
    config={'anima_cfg_penalty_enabled':True,'anima_experiment_reference_path':'/synthetic/start.safetensors'}
    validate(config,arch='anima',full=True)
    for extra in ({'blocks_to_swap':1},{'tread_enable':True},{'block_skip_rate':.1},
                  {'reconstruction_loss_weight':.1},{'train_text_encoder':True}):
        with pytest.raises(ValueError):validate(dict(config,**extra),arch='anima',full=True)
    with pytest.raises(ValueError):validate(config,arch='sdxl',full=True)
    with pytest.raises(ValueError):validate(config,arch='anima',full=False)


class TinyVelocity(nn.Module):
    def __init__(self):
        super().__init__();self.gain=nn.Parameter(torch.tensor(.3));self.calls=[]
    def forward(self,x,timesteps,context,**kwargs):
        self.calls.append((x.detach().clone(),timesteps.detach().clone(),context.detach().clone()))
        return self.gain*x+context.mean((1,2)).reshape(-1,1,1,1,1)


def test_real_anima_step_pairs_low_and_high_sigma_with_original_caption_retained():
    from core.training.ops.anima_ops import train_step
    model=TinyVelocity();rt=runtime({'anima_cfg_penalty_enabled':True,'anima_cfg_pair_probability':1})
    clean=torch.ones(2,2,2,2);noise=torch.full_like(clean,-.3);sigma=torch.tensor([.05,.95])
    aux={key:torch.ones(2,512,dtype=torch.long) for key in ('source_mask','t5_input_ids','t5_attn_mask')}
    blank=(torch.zeros(512,3),{key:torch.ones(512,dtype=torch.long) for key in aux})
    trainer=SimpleNamespace(config={},_anima_experiments=rt,device=torch.device('cpu'),training_dtype=torch.float32,
        transformer=model,transformer_original=model,reconstruction_loss_weight=0.,mixed_precision=False,
        _active_mnt_noise=noise,_guidance_null_encoding=blank,cfg_null_drop_rate=lambda:.1)
    loss,_,_=train_step(trainer,clean,torch.ones(2,512,3),aux,timesteps=sigma,
                        cfg_drop_mask=torch.tensor([True,False]))
    assert len(model.calls)==1 and len(model.calls[0][0])==4
    x,t,context=model.calls[0]
    assert torch.equal(t,torch.tensor([.05,.95,.05,.95]))
    torch.testing.assert_close(x[:2],x[2:])
    assert torch.equal(context.mean((1,2)),torch.tensor([0.,1.,1.,0.]))
    expected_x=(1-sigma[:,None,None,None])*clean+sigma[:,None,None,None]*noise
    c=model.gain*expected_x+1;u=model.gain*expected_x;target=noise-clean
    expected=.9*(c-target).square().mean()+.1*(u-target).square().mean()
    torch.testing.assert_close(loss,expected)
    torch.testing.assert_close(torch.autograd.grad(loss,model.gain,retain_graph=True)[0],
                               torch.autograd.grad(expected,model.gain)[0])
    assert not torch.cuda.is_initialized()


class TinyTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(28):
            block = nn.Module();block.mlp = nn.Module()
            block.mlp.layer1 = nn.Linear(2, 2, bias=False)
            block.mlp.layer2 = nn.Linear(2, 2, bias=False)
            self.blocks.append(block)


def make_trainer(tmp_path, **config):
    from safetensors.torch import save_file
    model = TinyTrunk()
    reference = tmp_path / 'immutable.safetensors'
    save_file({'net.' + key: value for key, value in model.state_dict().items()}, reference)
    return SimpleNamespace(config=dict(anima_experiment_reference_path=str(reference),
        anima_mlp_constraint_enabled=True, optimizer='adamw', **config),
        arch=SimpleNamespace(name='anima'), trains_base_weights=True,
        output_dir=tmp_path / 'trial', model_path=str(reference), transformer_original=model,
        optimizer=torch.optim.AdamW(model.parameters(), lr=.1), use_fused_backward=False)


@pytest.mark.parametrize('scope,count', [('middle', 32), ('all', 56)])
def test_reference_is_exact_immutable_start_and_pins_all_resume_settings(tmp_path, scope, count):
    from core.training.anima_experiments import file_sha256
    trainer = make_trainer(tmp_path, anima_mlp_constraint_scope=scope)
    before = file_sha256(trainer.model_path)
    rt = Experiments(trainer)
    assert len(rt.references) == count
    assert all(ref.dtype == torch.float32 and ref.device.type == 'cpu' for ref in rt.references.values())
    rt.ensure_started(trainer)
    source = next(iter(rt.references.values())).clone()
    for parameter in trainer.transformer_original.parameters():
        parameter.grad = torch.ones_like(parameter)
    trainer.optimizer.step()
    assert sum(rt.projections.values()) == count
    assert torch.equal(source, next(iter(rt.references.values())))
    assert file_sha256(trainer.model_path) == before
    saved = rt.state();rt.draw('pair', 3);rt.restore(saved)
    assert rt.counters == saved['counters']
    trainer.config['anima_mlp_constraint_radius'] = .02
    changed = Experiments(trainer)
    with pytest.raises(ValueError, match='changed across resume'):changed.restore(saved)


def test_reference_rotation_missing_target_and_unrelated_start_are_refused(tmp_path):
    from safetensors.torch import save_file
    trainer = make_trainer(tmp_path)
    trainer.output_dir = tmp_path
    with pytest.raises(ValueError, match='outside'):Experiments(trainer)
    trainer.output_dir = tmp_path / 'trial'
    rt = Experiments(trainer)
    other = tmp_path / 'other.safetensors';save_file({'different': torch.ones(1)}, other)
    with pytest.raises(ValueError, match='declared reference'):rt.restore(None, other)
    trainer.transformer_original.blocks[6].mlp.layer1.weight.requires_grad_(False)
    with pytest.raises(ValueError, match='trainability'):Experiments(trainer)
    trainer.transformer_original.blocks[6].mlp.layer1.weight.requires_grad_(True)
    save_file({'different': torch.ones(1)}, Path(trainer.model_path))
    with pytest.raises(ValueError, match='reference or trainability'):Experiments(trainer)


def test_projection_metrics_share_the_loss_step_and_do_not_leak_to_skipped_updates():
    from core.training.base_trainer import BaseTrainer
    parameters = [nn.Parameter(torch.ones(4)) for _ in range(4)]
    optimizer = torch.optim.AdamW([
        {'params': [p], 'lr': lr} for p, lr in zip(parameters, (.001, 1., 0., 1.))
    ], weight_decay=0.)
    rt = runtime({'anima_mlp_constraint_radius': .1})
    rt.targets = {id(p): (str(i), p) for i, p in enumerate(parameters)}
    rt.references = {id(p): p.detach().clone() for p in parameters}
    trainer = SimpleNamespace(optimizer=optimizer, use_fused_backward=False,
        _anima_experiments=rt, _extra_metrics={}, _metrics_buffer=[], _metrics_flush_interval=100,
        current_epoch=0, resume_seq=2, _feed_lr_trigger_signals=lambda *args: None)
    trainer.log_extra_metric = lambda name, value: BaseTrainer.log_extra_metric(trainer, name, value)
    rt._install_projection(trainer)
    BaseTrainer._log_metrics_to_db(trainer, 10, loss=.2)
    for p in parameters[:3]:
        p.grad = torch.ones_like(p)
    optimizer.step()
    BaseTrainer._log_metrics_to_db(trainer, 10, grad_norm=1.)
    row = trainer._metrics_buffer[0]
    assert row['step'] == 10 and row['loss'] == .2
    assert row['extra']['anima_mlp_radius_ratio_mean'] == pytest.approx(5.005, rel=1e-5)
    assert row['extra']['anima_mlp_radius_ratio_max'] == pytest.approx(10.)
    assert row['extra']['anima_mlp_projected_fraction'] == .5
    assert row['extra']['anima_mlp_updated_count'] == 2
    assert row['extra']['anima_mlp_radius_limit'] == 1.
    for group in optimizer.param_groups:
        group['lr'] = 0.
    optimizer.step()
    BaseTrainer._log_metrics_to_db(trainer, 11, loss=.1)
    assert trainer._metrics_buffer[1]['extra'] is None


@pytest.mark.parametrize('count', [0, 2])
def test_cfg_monitor_distinguishes_raw_weighted_and_absent_pair_rms(count):
    from core.training.anima_experiments import log_pairs
    metrics = {}
    trainer = SimpleNamespace(_anima_experiments=runtime({'anima_cfg_penalty_weight': .003}),
                              log_extra_metric=metrics.__setitem__)
    log_pairs(trainer, count, torch.tensor(2. if count else 0.), torch.tensor([.01, .02])[:count])
    assert metrics['anima_cfg_pair_count'] == count
    assert metrics['anima_cfg_cap_loss'] == (2. if count else 0.)
    assert metrics['anima_cfg_penalty_loss'] == pytest.approx(.006 if count else 0.)
    assert metrics['anima_cfg_rms_limit'] == trainer._anima_experiments.config['anima_cfg_penalty_max_rms']
    assert ('anima_cfg_extra_rms_max' in metrics) == bool(count)


def test_cached_projection_uses_one_norm_read_and_does_not_copy_an_in_radius_candidate():
    from collections import Counter
    from torch.utils._python_dispatch import TorchDispatchMode
    calls = Counter()
    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            calls[str(func)] += 1
            return func(*args, **(kwargs or {}))
    reference = torch.ones(32, 32)
    candidate = reference + .001
    before = candidate.clone()
    limit = reference.norm() * .1
    limit_value = float(limit)
    with Trace():
        project_candidate(candidate, reference, .1, limit=limit, limit_value=limit_value)
    assert torch.equal(candidate, before)
    assert calls['aten.linalg_vector_norm.default'] == 1
    assert calls['aten._local_scalar_dense.default'] == 1
    assert calls['aten.copy_.default'] == 0 and calls['aten.where.self'] == 0


@pytest.mark.parametrize('headroom,expected', [(3 * 1024**3, True), (512 * 1024**2, False)])
def test_reference_cache_is_bounded_once_before_dispatch_and_keeps_cpu_source(monkeypatch, headroom, expected):
    rt = runtime()
    device = torch.device('cuda:0')
    transfers = []
    class Reference:
        def numel(self):return 32
        def element_size(self):return 4
        def to(self, destination):
            transfers.append(destination)
            return 'device-copy'
    reference = Reference()
    rt.targets = {1: ('matrix', SimpleNamespace(device=device))}
    rt.references = {1: reference}
    rt._device_references = {}
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda d: (headroom, 48 * 1024**3))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda d: 0)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda d: 0)
    trainer = SimpleNamespace(activation_dispatch_margin_gb=1., use_fused_backward=False)
    rt.prepare_reference_cache(trainer, device)
    rt.prepare_reference_cache(trainer, device)
    assert bool(rt._device_references) == expected
    assert transfers == ([device] if expected else [])
    assert rt.references[1] is reference


def test_cfg_logging_defers_device_scalars_and_reuses_the_null_cache(monkeypatch):
    from core.training import guidance_loss
    from core.training.anima_experiments import log_pairs, prepare_pairs
    logs, pending, calls = {}, {}, []
    trainer = SimpleNamespace(_anima_experiments=runtime({'anima_cfg_penalty_enabled': True}),
        log_extra_metric=logs.__setitem__, defer_extra_metric=pending.__setitem__,
        _guidance_null_encoding=(torch.zeros(512, 3), {k: torch.ones(512, dtype=torch.long)
            for k in ('source_mask', 't5_input_ids', 't5_attn_mask')}))
    original = guidance_loss.null_rows
    def counted(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)
    monkeypatch.setattr(guidance_loss, 'null_rows', counted)
    text = torch.ones(2, 512, 3)
    aux = {k: torch.ones(2, 512, dtype=torch.long) for k in ('source_mask', 't5_input_ids', 't5_attn_mask')}
    for _ in range(2):prepare_pairs(trainer, text, aux, None)
    assert calls == [1] and trainer._anima_experiments.counters['pair'] == 2
    log_pairs(trainer, 1, torch.tensor(2.), torch.tensor([.03]))
    assert set(pending) == {'anima_cfg_cap_loss', 'anima_cfg_penalty_loss',
                            'anima_cfg_extra_rms_mean', 'anima_cfg_extra_rms_max'}
    assert 'anima_cfg_cap_loss' not in logs


def test_training_state_entry_refuses_missing_experiment_resume_sidecar(tmp_path):
    from core.training.base_trainer import BaseTrainer
    trainer = SimpleNamespace(_anima_experiments=runtime(), run_name='synthetic-trial',
        _resume_sidecar_path=lambda step, suffix: tmp_path / ('missing' + suffix))
    with pytest.raises(ValueError, match='requires its saved training state'):
        BaseTrainer.load_training_state(trainer, 12)


def test_loss_microbatch_and_equal_size_rank_means_preserve_gradients():
    c = torch.linspace(0, 2, 8).reshape(4, 2, 1, 1).requires_grad_()
    u = torch.zeros_like(c, requires_grad=True)
    kwargs = dict(probability=.5, scale=7, step=.05, maximum=.025)
    whole, _ = penalty(c[[0, 3]], u[[0, 3]], full_batch=4, **kwargs)
    pieces = [penalty(c[[index]], u[[index]], full_batch=2, **kwargs)[0] for index in (0, 3)]
    reduced = torch.stack(pieces).mean()
    torch.testing.assert_close(whole, reduced)
    for a, b in zip(torch.autograd.grad(whole, (c, u), retain_graph=True), torch.autograd.grad(reduced, (c, u))):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize('mode', ['off', 'mismatch', 'aligned'])
def test_real_step_uses_physical_mixing_but_separate_model_time(mode):
    from core.training.ops.anima_ops import train_step
    model = TinyVelocity();rt = runtime({'anima_input_jitter_mode': mode, 'anima_input_jitter_strength': .8})
    sigma = torch.tensor([.25, .75]);clean = torch.ones(2, 2, 2, 2);noise = -clean
    trainer = SimpleNamespace(config={}, _anima_experiments=rt, device=torch.device('cpu'),
        training_dtype=torch.float32, transformer=model, transformer_original=model,
        reconstruction_loss_weight=0., mixed_precision=False, _active_mnt_noise=noise)
    aux = {key: torch.ones(2, 512, dtype=torch.long) for key in ('source_mask', 't5_input_ids', 't5_attn_mask')}
    loss, _, _ = train_step(trainer, clean, torch.ones(2, 512, 3), aux, timesteps=sigma)
    x, label, _ = model.calls[0];physical = ((1 - x.squeeze(2)) / 2).mean((1, 2, 3))
    if mode == 'off':
        assert rt.counters['jitter'] == 0
        torch.testing.assert_close(physical, sigma)
    else:
        assert rt.counters['jitter'] == 1 and torch.all(physical < sigma)
    torch.testing.assert_close(label, physical if mode == 'aligned' else sigma)
    assert torch.isfinite(loss) and torch.isfinite(torch.autograd.grad(loss, model.gain)[0])


def test_yaml_roundtrip_and_non_full_methods_are_refused(monkeypatch):
    import yaml
    from core.training import training_config as tc
    monkeypatch.setattr(tc, '_detect_arch', lambda _: 'anima')
    params = dict(total_steps=2, train_text_encoder=False, anima_cfg_penalty_enabled=True,
        anima_experiment_reference_path='/synthetic/start.safetensors', anima_experiment_seed=77,
        anima_input_jitter_mode='aligned', anima_input_jitter_strength=.2)
    common = dict(run_name='synthetic-trial', base_model_path='synthetic.safetensors',
        output_dir='trial', dataset_path='synthetic-data')
    text = tc.TrainingConfigGenerator.generate_full_finetune_config(params, **common)
    restored = yaml.safe_load(text)['config']['process'][0]['train']
    assert settings(restored) == settings(params)
    for generator in (tc.TrainingConfigGenerator.generate_lora_config,
                      tc.TrainingConfigGenerator.generate_relora_config,
                      tc.TrainingConfigGenerator.generate_controlnet_config):
        with pytest.raises(ValueError, match='Full FT'):generator(params, **common)


@pytest.mark.parametrize('extra', [
    {'danbooru_aug_enable': True, 'danbooru_aug_caption_dropout_rate': .1},
    {'cfg_uncond_drop_rate': 0, '_dataset_caption_configs': [('synthetic', {'caption_dropout_rate': .1})]},
])
def test_pairs_refuse_whole_caption_dropout_even_when_null_rate_is_zero(extra):
    config = dict(anima_cfg_penalty_enabled=True, anima_experiment_reference_path='/synthetic/start.safetensors', **extra)
    with pytest.raises(ValueError, match='original captions'):validate(config, arch='anima', full=True)


def test_api_and_openapi_read_canonical_defaults_and_refuse_nonfinite():
    import yaml
    from api.param_defaults import TRAINING_DEFAULTS
    from api.routes import TrainingRunCreateRequest
    from core.training.anima_experiment_config import KEYS
    request = TrainingRunCreateRequest(training_method='full_finetune', base_model_path='synthetic.safetensors')
    spec = yaml.safe_load((Path(__file__).resolve().parents[2] / 'openapi.yaml').read_text(encoding='utf-8'))
    schemas = spec['components']['schemas']
    schema = next(value for value in schemas.values() if set(KEYS) <= value.get('properties', {}).keys())
    for key in KEYS:
        assert request.model_dump()[key] == TRAINING_DEFAULTS[key]
        assert key in schema['properties']
    for key, value in [('anima_cfg_penalty_weight', float('nan')), ('anima_cfg_reference_step', float('inf')),
                       ('anima_input_jitter_strength', 1), ('anima_cfg_pair_probability', 0)]:
        with pytest.raises(ValueError):
            TrainingRunCreateRequest(training_method='full_finetune', base_model_path='synthetic.safetensors', **{key: value})
    assert not torch.cuda.is_initialized()
