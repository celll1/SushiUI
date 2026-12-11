"""Independent Anima Full FT experiments; no output teachers or inference changes."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import wraps
import hashlib
import math
from pathlib import Path

import torch

from .anima_experiment_config import active, validate


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(16 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_name(name):
    return name.removeprefix('module.').removeprefix('net.')


@torch.no_grad()
def project_candidate(candidate, reference, radius, *, limit=None, limit_value=None):
    """Preserve an in-ball candidate exactly, without modifying optimizer moments."""
    if candidate.dtype != torch.float32 or reference.dtype != torch.float32:
        raise ValueError('MLP projection requires an FP32 candidate and reference')
    baseline = reference.to(device=candidate.device)
    delta = candidate - baseline
    distance = torch.linalg.vector_norm(delta)
    distance_value = float(distance)
    if not math.isfinite(distance_value):
        raise FloatingPointError('Non-finite Anima MLP update candidate')
    if limit is None:
        limit = torch.linalg.vector_norm(baseline) * radius
        limit_value = float(limit)
    if limit_value is None or not math.isfinite(limit_value) or limit_value <= 0:
        raise ValueError('Anima MLP reference matrix must have a positive finite norm')
    if distance_value > limit_value:
        scale = (limit / distance.clamp_min(torch.finfo(torch.float32).tiny)).clamp(max=1)
        candidate.copy_(baseline + scale * delta)
    return distance.detach(), limit.detach()


def penalty(conditional, unconditional, *, probability, full_batch, scale, step, maximum):
    if conditional.shape != unconditional.shape or full_batch <= 0 or not 0 < probability <= 1:
        raise ValueError('Invalid Anima CFG pair shape or inclusion probability')
    delta = conditional.float() - unconditional.float()
    if not torch.isfinite(delta).all():
        raise FloatingPointError('Non-finite Anima CFG pair prediction')
    # vector_norm has a finite zero subgradient; sqrt(mean(square)) does not.
    rms = (torch.linalg.vector_norm(delta.flatten(1), dim=1) / math.sqrt(delta[0].numel())
           if len(delta) else delta.flatten(1).sum(1))
    displacement = abs(step) * (scale - 1) * rms
    loss = (displacement / maximum - 1).relu().square().sum() / (probability * full_batch)
    return loss, displacement


def terminal_gap(conditional, unconditional, sigma, *, pool):
    """Pooled clean-estimate gap per row; the conditional branch is a fixed reference."""
    if conditional.shape != unconditional.shape or sigma.shape != (len(conditional),):
        raise ValueError('Invalid Anima terminal CFG pair geometry')
    gap = (unconditional.float() - conditional.detach().float()) * sigma.float().reshape(-1, *([1] * (conditional.ndim - 1)))
    if not torch.isfinite(gap).all():
        raise FloatingPointError('Non-finite Anima CFG pair prediction')
    gap = gap.flatten(1, -3) if gap.ndim > 4 else gap
    return torch.nn.functional.avg_pool2d(gap, pool, ceil_mode=True).flatten(1)


def terminal_ramp(sigma, sigma_min):
    return ((sigma.float() - sigma_min) / (1 - sigma_min)).clamp(0, 1)


def terminal_cap(sigma, config):
    """Gap cap interpolated from gap_cap at sigma_min to gap_cap_terminal at sigma 1 (0 keeps it constant)."""
    low = config['anima_cfg_penalty_gap_cap']
    high = config['anima_cfg_penalty_gap_cap_terminal'] or low
    return low + (high - low) * terminal_ramp(sigma, config['anima_cfg_penalty_sigma_min'])


def hinge(excess, config):
    """Squared hinge; the huber shape continues linearly beyond delta with a matching value and slope."""
    if config['anima_cfg_penalty_hinge'] == 'squared':
        return excess.square(), 2 * excess
    delta = config['anima_cfg_penalty_huber_delta']
    linear = excess > delta
    value = torch.where(linear, delta * (2 * excess - delta), excess.square())
    return value, torch.where(linear, torch.full_like(excess, 2 * delta), 2 * excess)


def terminal_penalty(conditional, unconditional, sigma, *, probability, full_batch, config):
    if full_batch <= 0 or not 0 < probability <= 1:
        raise ValueError('Invalid Anima CFG pair inclusion probability')
    pooled = terminal_gap(conditional, unconditional, sigma, pool=config['anima_cfg_penalty_pool'])
    # vector_norm keeps a finite zero subgradient where the gap vanishes.
    rms = (torch.linalg.vector_norm(pooled, dim=1) / math.sqrt(pooled.shape[1])
           if len(pooled) else pooled.sum(1))
    excess = (rms / terminal_cap(sigma, config).to(rms.device) - 1).relu()
    value, _ = hinge(excess, config)
    loss = (terminal_ramp(sigma, config['anima_cfg_penalty_sigma_min']).to(rms.device) * value).sum() / (probability * full_batch)
    return loss, rms


class TerminalMean:
    """Residual shared by all terminal-band rows, removed from their targets.

    A fine-tuning set cannot estimate the caption-independent part of E[x0 | caption] at sigma 1,
    so it is held at the starting model's value; caption-specific differences are still learned.
    One grid serves every bucket because per-bucket estimates would see too few terminal rows.
    """

    def __init__(self, config):
        self.sigma_min = config['anima_terminal_mean_sigma_min']
        self.grid = config['anima_terminal_mean_grid']
        self.horizon = float(config['anima_terminal_mean_horizon'])
        self.total = None
        self.weight = 0.
        self.rows = 0

    def ramp(self, sigma):
        return terminal_ramp(sigma, self.sigma_min)

    def shift(self, target, sigma):
        """Steady state subtracts ramp * mean; the fill ratio weight/horizon starts the correction at 0."""
        ramp = self.ramp(sigma).to(target.device)
        if self.total is None or not bool((ramp > 0).any()):
            return target
        if self.total.shape[0] != target.shape[1]:
            raise ValueError('Anima terminal mean channels disagree with the training target')
        correction = torch.nn.functional.interpolate((self.total / self.horizon).to(target.device)[None],
            size=target.shape[-2:], mode='bilinear', align_corners=False)
        return target.float() - ramp.reshape(-1, 1, 1, 1) * correction

    @torch.no_grad()
    def observe(self, residual, sigma, trainer=None):
        ramp = self.ramp(sigma).to(residual.device)
        rows = (ramp > 0).nonzero(as_tuple=True)[0]
        if not len(rows):
            return
        pooled = torch.nn.functional.adaptive_avg_pool2d(residual[rows].float(), self.grid)
        if not torch.isfinite(pooled).all():
            raise FloatingPointError('Non-finite Anima terminal residual')
        if self.total is None:
            self.total = torch.zeros_like(pooled[0])
        elif self.total.shape != pooled.shape[1:]:
            raise ValueError('Anima terminal mean geometry disagrees with the training target')
        forget = 1 - 1 / self.horizon
        for weight, value in zip(ramp[rows].tolist(), pooled):
            keep = forget ** (weight * weight)
            self.total.mul_(keep).add_(value.to(self.total.device), alpha=weight)
            self.weight = keep * self.weight + weight * weight
            self.rows += 1
        if trainer is not None and hasattr(trainer, 'log_extra_metric'):
            mean = self.total / max(self.weight, torch.finfo(torch.float32).tiny)
            trainer.log_extra_metric('anima_terminal_mean_rms', float(mean.square().mean().sqrt()))
            trainer.log_extra_metric('anima_terminal_mean_fill', self.weight / self.horizon)

    def state(self):
        return {'grid': self.grid, 'horizon': self.horizon, 'weight': self.weight, 'rows': self.rows,
                'channels': None if self.total is None else int(self.total.shape[0]),
                'total': None if self.total is None else self.total.flatten().cpu().tolist()}

    def restore(self, state):
        if state is None:
            print('[Anima experiments] Terminal mean starts empty')
            return
        if state.get('grid') != self.grid or state.get('total') is None:
            print('[Anima experiments] Terminal mean grid changed or empty; starting empty')
            return
        total = torch.tensor(state['total'], dtype=torch.float32).reshape(state['channels'], self.grid, self.grid)
        weight = float(state['weight'])
        if not torch.isfinite(total).all() or not math.isfinite(weight) or weight < 0:
            raise ValueError('Invalid saved Anima terminal mean')
        # The sums scale with the horizon; rescaling keeps the estimated mean on a horizon change.
        scale = self.horizon / float(state['horizon'])
        self.total, self.weight, self.rows = total * scale, weight * scale, int(state['rows'])


class NullPriorHold:
    """Hold the empty-caption terminal prior at the value it had when the hold started.

    Null rows at sigma >= sigma_min drop their flow loss with the ramp (a fine-tuning set cannot
    estimate that prior), and their predictions are pulled back by the drift of the null clean
    estimate from a reference captured from the model's own first null rows. The drift absorbs
    leakage from conditional rows without identifying its path.
    """

    def __init__(self, config):
        self.sigma_min = config['anima_null_prior_sigma_min']
        self.grid = config['anima_null_prior_grid']
        self.horizon = float(config['anima_null_prior_horizon'])
        self.reference_rows = float(config['anima_null_prior_reference_rows'])
        self.reference = None
        self.capture_total, self.capture_weight = None, 0.
        self.total, self.weight = None, 0.
        self.rows = 0

    def ramp(self, sigma):
        return terminal_ramp(sigma, self.sigma_min)

    def drift(self):
        return None if self.reference is None else self.total / self.weight - self.reference

    def terms(self, sigma, physical, shape):
        """Per-row ramp and velocity correction (None while the reference is being captured)."""
        ramp = self.ramp(sigma).reshape(-1)
        drift = self.drift()
        if drift is None:
            return ramp, None
        correction = torch.nn.functional.interpolate(drift.to(ramp.device)[None], size=shape[-2:],
            mode='bilinear', align_corners=False)
        # x0 = x_t - s v, so moving x0 by -drift moves v by +drift / s.
        return ramp, correction / physical.float().reshape(-1, 1, 1, 1).to(ramp.device)

    @torch.no_grad()
    def observe(self, clean_estimate, sigma, trainer=None):
        ramp = self.ramp(sigma).to(clean_estimate.device)
        rows = (ramp > 0).nonzero(as_tuple=True)[0]
        if not len(rows):
            return
        pooled = torch.nn.functional.adaptive_avg_pool2d(clean_estimate[rows].float(), self.grid)
        if not torch.isfinite(pooled).all():
            raise FloatingPointError('Non-finite Anima null clean estimate')
        forget = 1 - 1 / self.horizon
        for weight, value in zip(ramp[rows].tolist(), pooled):
            self.rows += 1
            if self.reference is None:
                if self.capture_total is None:
                    self.capture_total = torch.zeros_like(value)
                self.capture_total.add_(value, alpha=weight)
                self.capture_weight += weight
                if self.capture_weight >= self.reference_rows:
                    self.reference = self.capture_total / self.capture_weight
                    self.total, self.weight = self.capture_total.clone(), self.capture_weight
                continue
            keep = forget ** weight
            self.total.mul_(keep).add_(value.to(self.total.device), alpha=weight)
            self.weight = keep * self.weight + weight
        if trainer is not None and hasattr(trainer, 'log_extra_metric'):
            drift = self.drift()
            trainer.log_extra_metric('anima_null_prior_reference_fill',
                                     1. if drift is not None else self.capture_weight / self.reference_rows)
            if drift is not None:
                trainer.log_extra_metric('anima_null_prior_drift_rms', float(drift.square().mean().sqrt()))

    def state(self):
        flat = lambda value: None if value is None else value.flatten().cpu().tolist()
        channels = next((int(v.shape[0]) for v in (self.reference, self.capture_total) if v is not None), None)
        return {'grid': self.grid, 'horizon': self.horizon, 'channels': channels, 'rows': self.rows,
                'reference': flat(self.reference), 'capture_total': flat(self.capture_total),
                'capture_weight': self.capture_weight, 'total': flat(self.total), 'weight': self.weight}

    def restore(self, state):
        if state is None:
            print('[Anima experiments] Null prior hold starts capturing its reference')
            return
        if state.get('grid') != self.grid or state.get('channels') is None:
            print('[Anima experiments] WARNING: null prior grid changed or empty; recapturing the reference '
                  'from the current model')
            return
        shape = (state['channels'], self.grid, self.grid)
        load = lambda key: None if state.get(key) is None else torch.tensor(state[key], dtype=torch.float32).reshape(shape)
        reference, capture, total = load('reference'), load('capture_total'), load('total')
        if any(v is not None and not torch.isfinite(v).all() for v in (reference, capture, total)):
            raise ValueError('Invalid saved Anima null prior state')
        self.reference, self.capture_total = reference, capture
        self.capture_weight, self.rows = float(state['capture_weight']), int(state['rows'])
        if reference is not None:
            # The running sums scale with the horizon; rescaling keeps the running mean.
            scale = self.horizon / float(state['horizon'])
            self.total, self.weight = total * scale, float(state['weight']) * scale


def null_branch_loss(prediction, target, ramp, correction):
    """Per-row loss of an empty-caption prediction under the null prior hold."""
    flow = (prediction.float() - target.float()).square().flatten(1).mean(1)
    ramp = ramp.to(flow.device)
    if correction is None:
        return (1 - ramp) * flow
    hold = (prediction.float() - prediction.detach().float() - correction.to(flow.device)).square().flatten(1).mean(1)
    return (1 - ramp) * flow + ramp * hold


def null_prior(trainer):
    runtime = getattr(trainer, '_anima_experiments', None)
    return None if runtime is None else getattr(runtime, 'null_prior', None)


def terminal_mean(trainer):
    runtime = getattr(trainer, '_anima_experiments', None)
    return None if runtime is None else getattr(runtime, 'terminal_mean', None)


def jitter_inputs(clean, noise, timesteps, *, mode, strength, draws=None):
    if mode == 'off' or strength == 0:
        view = timesteps.reshape(-1, *([1] * (clean.ndim - 1))).to(clean.dtype)
        return (1 - view) * clean + view * noise, timesteps, view
    if mode not in ('mismatch', 'aligned') or not 0 <= strength < 1:
        raise ValueError('Invalid Anima input jitter configuration')
    sigma = timesteps.float()
    if draws is None or draws.shape != sigma.shape:
        raise ValueError('Input jitter requires one independent uniform draw per image')
    if (not (torch.isfinite(sigma) & (sigma >= 0) & (sigma <= 1)).all()
            or not (torch.isfinite(draws) & (draws >= 0) & (draws < 1)).all()):
        raise ValueError('Input jitter requires finite sigma in [0,1] and uniform draws in [0,1)')
    coefficient = sigma - draws.to(sigma.device).float() * strength * sigma * (1 - sigma)
    view = coefficient.reshape(-1, *([1] * (clean.ndim - 1)))
    mixed = ((1 - view) * clean.float() + view * noise.float()).to(clean.dtype)
    label = coefficient.to(timesteps.dtype) if mode == 'aligned' else timesteps
    return mixed, label, view


class Experiments:
    def __init__(self, trainer):
        self.config = validate(trainer.config, arch=trainer.arch.name,
                               full=bool(getattr(trainer, 'trains_base_weights', False)))
        reference = Path(self.config['anima_experiment_reference_path']).expanduser().resolve()
        if not reference.is_file() or reference.suffix != '.safetensors':
            raise ValueError('Anima experiment reference must be an existing single-file safetensors checkpoint')
        if reference.is_relative_to(Path(trainer.output_dir).resolve()):
            raise ValueError('Keep the immutable Anima reference outside this run output/rotation directory')
        self.reference = reference
        self.digest = file_sha256(reference)
        self.started = False
        self.counters = {'pair': 0, 'jitter': 0}
        self.projections = {}
        self.targets = {}
        self.references = {}
        self.null_rate = (float(trainer.cfg_null_drop_rate() or 0)
                          if self.config['anima_cfg_penalty_enabled'] else None)
        self.partition_contract = None
        self.terminal_mean = None
        self.null_prior = None
        if self.config['anima_null_prior_enabled']:
            if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                raise ValueError('Anima null prior hold supports a single training process')
            if not self.config['anima_cfg_penalty_enabled'] and not float(trainer.cfg_null_drop_rate() or 0):
                raise ValueError('Anima null prior hold needs empty-caption predictions: enable caption dropout or CFG pairs')
            self.null_prior = NullPriorHold(self.config)
        if self.config['anima_terminal_mean_enabled']:
            if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                raise ValueError('Anima terminal mean removal supports a single training process')
            self.terminal_mean = TerminalMean(self.config)
        if self.config['anima_cfg_penalty_enabled']:
            from core.models.anima.partition_training import _tile_budgets, config_value, full_frame_mix_options
            if config_value(trainer.config, 'training_enabled'):
                self.partition_contract = dict(loss='full_canvas_rms_replay_v1', plan={
                    key: config_value(trainer.config, key) for key in
                    ('mode', 'fixed_count', 'full_frame_max_tokens', 'halo_tokens',
                     'split_ratio_min', 'split_ratio_max', 'seed')})
                plan = self.partition_contract['plan']
                probability, ceiling = full_frame_mix_options(trainer.config)
                if probability:
                    plan['full_frame_mix'] = dict(probability=probability, max_tokens=ceiling)
                if plan['mode'] == 'tile_budget':
                    budgets, cap = _tile_budgets(trainer.config)
                    plan.update(tile_budgets=[[tokens, weight] for tokens, weight in budgets.items()],
                                max_regions=cap)
                gkv = getattr(trainer.transformer_original, 'anima_global_kv', None)
                declaration = getattr(trainer.transformer_original, '_anima_stagewise', None)
                if gkv is not None:
                    self.partition_contract['execution'] = dict(gkv.metadata())
                elif declaration is not None:
                    self.partition_contract['execution'] = dict(declaration)
        model = trainer.transformer_original
        from core.models.components.target_channel_io import predicts_clean
        if predicts_clean(model):
            raise ValueError('Anima experiments currently require a velocity output head')
        if self.config['anima_input_jitter_mode'] != 'off':
            from core.models.anima.vae_alignment import noise_kwargs
            if noise_kwargs(model, torch.zeros(1)):
                raise ValueError('Anima input jitter does not support aligned/swapped codec noise kwargs')
        if self.config['anima_cfg_penalty_enabled']:
            if getattr(trainer, 'use_fused_backward', False) or getattr(trainer, 'fused_optimizer_groups', None):
                raise ValueError('Anima CFG pairs do not support fused backward updates')
            for module in model.modules():
                stochastic = isinstance(module, (torch.nn.RReLU, torch.nn.modules.batchnorm._BatchNorm))
                stochastic |= isinstance(module, torch.nn.modules.instancenorm._InstanceNorm) and module.track_running_stats
                stochastic |= isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p > 0
                if stochastic:
                    raise ValueError('Anima CFG pairs require deterministic forwards without dropout or running statistics')
        if self.config['anima_mlp_constraint_enabled']:
            first, stop = (6, 22) if self.config['anima_mlp_constraint_scope'] == 'middle' else (0, 28)
            wanted = {f'blocks.{i}.mlp.layer{j}.weight' for i in range(first, stop) for j in (1, 2)}
            self.targets = {id(p): (normalize_name(name), p) for name, p in model.named_parameters()
                            if normalize_name(name) in wanted}
            if {name for name, p in self.targets.values()} != wanted:
                raise ValueError('Anima MLP constraint target matrices are missing or duplicated')
            from safetensors import safe_open
            with safe_open(reference, framework='pt', device='cpu') as source:
                keys = set(source.keys())
                for name, p in self.targets.values():
                    if p.dtype not in (torch.float32, torch.bfloat16):
                        raise ValueError('Anima MLP projection supports FP32 or stochastic BF16 owner weights')
                    candidates = [key for key in (name, 'net.' + name) if key in keys]
                    if len(candidates) != 1 or not p.requires_grad:
                        raise ValueError(f'Anima MLP reference or trainability mismatch: {name}')
                    baseline = source.get_tensor(candidates[0]).float().clone()
                    if baseline.shape != p.shape or not torch.isfinite(baseline).all() or baseline.norm() == 0:
                        raise ValueError(f'Invalid Anima MLP reference matrix: {name}')
                    self.references[id(p)] = baseline
            self._install_projection(trainer)

    def _install_projection(self, trainer):
        optimizer = trainer.optimizer
        self._projection_metrics = {}
        self._device_references = {}
        self._reference_limits = {}
        self._reference_cache_prepared = False
        if getattr(trainer, 'fused_optimizer_groups', None) is not None:
            raise ValueError('Anima MLP constraints do not support fused optimizer groups')
        owned = [p for group in optimizer.param_groups for p in group['params']]
        if any(sum(p is q for q in owned) != 1 for name, p in self.targets.values()):
            raise ValueError('Each constrained Anima matrix must belong to exactly one optimizer group')
        radius = self.config['anima_mlp_constraint_radius']

        @torch.no_grad()
        def apply(p, group):
            if id(p) not in self.targets or p.grad is None or float(group['lr']) == 0:
                return
            baseline = self._device_references.get(id(p), self.references[id(p)]).to(p.device)
            key = (id(p), p.device)
            if key not in self._reference_limits:
                limit = torch.linalg.vector_norm(baseline) * radius
                limit_value = float(limit)
                if not math.isfinite(limit_value) or limit_value <= 0:
                    raise ValueError('Anima MLP reference matrix must have a positive finite norm')
                self._reference_limits[key] = (limit, limit_value)
            limit, limit_value = self._reference_limits[key]
            distance, limit = project_candidate(p, baseline, radius, limit=limit, limit_value=limit_value)
            self._projection_metrics[id(p)] = (distance / limit).detach()
            name = self.targets[id(p)][0]
            self.projections[name] = self.projections.get(name, 0) + 1

        if callable(getattr(optimizer, 'update_step', None)):
            if any(p.dtype == torch.bfloat16 for name, p in self.targets.values()) and not trainer.optimizer_stochastic_rounding:
                raise ValueError('BF16 Anima MLP constraints require FP32 stochastic-rounding candidates')
            original = optimizer.update_step

            def update(group, p, gindex, pindex):
                result = original(group, p, gindex, pindex)
                apply(p, group)
                return result
            # Install before stochastic rounding, inside both ordinary and fused candidates.
            optimizer.update_step = update
        elif isinstance(optimizer, torch.optim.AdamW) and not getattr(trainer, 'use_fused_backward', False):
            if any(p.dtype != torch.float32 for name, p in self.targets.values()):
                raise ValueError('Ordinary torch AdamW Anima MLP constraints require FP32 owner weights')
            def post_step(opt, args, kwargs):
                for group in opt.param_groups:
                    for p in group['params']:
                        apply(p, group)
            optimizer.register_step_post_hook(post_step)
        else:
            raise ValueError('Anima MLP constraints currently support AdamW and bitsandbytes AdamW8bit only')

    @torch.no_grad()
    def prepare_reference_cache(self, trainer, device):
        if getattr(self, '_reference_cache_prepared', False) or not self.targets:
            return
        self._reference_cache_prepared = True
        device = next(iter(self.targets.values()))[1].device if device.index is None else device
        if getattr(trainer, 'use_fused_backward', False) or any(p.device != device for _, p in self.targets.values()):
            return
        size = sum(value.numel() * value.element_size() for value in self.references.values())
        free, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        margin = trainer.activation_dispatch_margin_gb * 1024**3
        if free + reusable < size + margin:
            print('[Anima experiments] MLP reference cache: CPU (insufficient device headroom)')
            return
        # Called before activation dispatch measures resident memory and headroom.
        self._device_references = {key: value.to(device) for key, value in self.references.items()}
        print(f'[Anima experiments] MLP reference cache: {size / 1024**3:.3f} GiB on {device}')

    @torch.no_grad()
    def log_projection_metrics(self, trainer):
        pending = getattr(self, '_projection_metrics', {})
        self._projection_metrics = {}
        if not pending or not hasattr(trainer, 'log_extra_metric'):
            return
        values = list(pending.values())
        ratios = torch.stack([value.to(values[0].device) for value in values])
        mean, maximum, fraction = torch.stack((ratios.mean(), ratios.max(), (ratios > 1).float().mean())).tolist()
        for name, value in (
            ('anima_mlp_radius_ratio_mean', mean), ('anima_mlp_radius_ratio_max', maximum),
            ('anima_mlp_projected_fraction', fraction), ('anima_mlp_updated_count', len(values)),
            ('anima_mlp_radius_limit', 1.),
        ):
            trainer.log_extra_metric(name, value)

    def peek_draw(self, stream, count):
        cached = getattr(self, '_batch_draws', None)
        if cached is not None and stream not in cached:
            raise ValueError('Anima experiment stream is not enabled in this logical batch')
        if cached is not None and stream in cached:
            rows = getattr(self, '_draw_rows', None)
            values = cached[stream] if rows is None else cached[stream][slice(*rows)]
            if len(values) != count:
                raise ValueError('Anima experiment draws disagree with the logical batch slice')
            return values
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        generator = torch.Generator(device='cpu')
        seed = self.config['anima_experiment_seed'] + (104729 if stream == 'pair' else 130363)
        seed += self.counters[stream] * 1000003 + rank * 32452843
        generator.manual_seed(seed % (2**63))
        return torch.rand(count, generator=generator)

    def draw(self, stream, count):
        result = self.peek_draw(stream, count)
        if getattr(self, '_batch_draws', None) is None:
            self.counters[stream] += 1
        return result

    @contextmanager
    def batch_draw_scope(self, count):
        if getattr(self, '_batch_draws', None) is not None:
            raise RuntimeError('Anima experiment logical batch is already active')
        before = dict(self.counters)
        draws = {}
        if self.config['anima_cfg_penalty_enabled']:
            draws['pair'] = self.draw('pair', count)
        if self.config['anima_input_jitter_mode'] != 'off' and self.config['anima_input_jitter_strength'] > 0:
            draws['jitter'] = self.draw('jitter', count)
        self._batch_draws, self._draw_rows = draws, None
        try:
            yield
        except BaseException:
            self.counters = before
            raise
        finally:
            self._batch_draws, self._draw_rows = None, None

    def contract(self):
        result = {'version': 1, 'settings': self.config, 'reference_sha256': self.digest,
                'cfg_null_drop_rate': self.null_rate,
                'world_size': torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
                'targets': sorted(name for name, p in self.targets.values())}
        if getattr(self, 'partition_contract', None) is not None:
            result['partition'] = self.partition_contract
        return result

    def state(self):
        result = {'contract': self.contract(), 'counters': dict(self.counters),
                  'projection_counts': dict(self.projections)}
        if getattr(self, 'terminal_mean', None) is not None:
            result['terminal_mean'] = self.terminal_mean.state()
        if getattr(self, 'null_prior', None) is not None:
            result['null_prior'] = self.null_prior.state()
        return result

    def restore(self, state, source_checkpoint=None):
        if state is None:
            if source_checkpoint is None or file_sha256(source_checkpoint) != self.digest:
                raise ValueError('A new Anima experiment must start from its declared reference checkpoint')
            self.started = True
            return
        saved = state.get('contract')
        current = self.contract()
        if not _compatible_contract(saved, current):
            raise ValueError('Anima experimental objective/reference changed across resume')
        counters = state.get('counters', {})
        if set(counters) != {'pair', 'jitter'} or any(type(v) is not int or v < 0 for v in counters.values()):
            raise ValueError('Invalid Anima experimental RNG counters')
        self.counters = dict(counters)
        self.projections = dict(state.get('projection_counts', {}))
        if getattr(self, 'terminal_mean', None) is not None:
            self.terminal_mean.restore(state.get('terminal_mean'))
        if getattr(self, 'null_prior', None) is not None:
            self.null_prior.restore(state.get('null_prior'))
        self.started = True

    def ensure_started(self, trainer):
        if not self.started:
            self.restore(None, trainer.model_path)


TERMINAL_CFG_KEYS = ('anima_cfg_penalty_mode', 'anima_cfg_penalty_sigma_min',
                     'anima_cfg_penalty_pool', 'anima_cfg_penalty_gap_cap',
                     'anima_cfg_penalty_gap_cap_terminal', 'anima_cfg_penalty_hinge',
                     'anima_cfg_penalty_huber_delta')
CFG_OBJECTIVE_PREFIXES = ('anima_cfg_penalty_', 'anima_cfg_pair_', 'anima_cfg_reference_')
TERMINAL_MEAN_PREFIX = 'anima_terminal_mean_'
RESUME_CHANGEABLE_PREFIXES = (TERMINAL_MEAN_PREFIX, 'anima_null_prior_')


def _compatible_contract(saved, current):
    if not isinstance(saved, dict) or not isinstance(saved.get('settings'), dict):
        return False
    from api.param_defaults import TRAINING_DEFAULTS
    # Terminal mean removal and the null prior hold may change on resume; they carry their own state.
    without_mean = lambda contract: dict(contract, settings={
        key: value for key, value in contract['settings'].items() if not key.startswith(RESUME_CHANGEABLE_PREFIXES)})
    saved, current = without_mean(saved), without_mean(current)
    # Contracts saved before the terminal mode existed carry the displacement defaults implicitly.
    settings = dict(saved['settings'])
    for key in TERMINAL_CFG_KEYS:
        settings.setdefault(key, TRAINING_DEFAULTS[key])
    saved = dict(saved, settings=settings)
    pairs = [(saved, current)]
    if current['settings']['anima_cfg_penalty_mode'] == 'terminal_lowfreq':
        # Sanctioned objective changes: a paired run adopts the terminal constraint or retunes it.
        strip = lambda contract: dict(contract, settings={
            key: value for key, value in contract['settings'].items() if not key.startswith(CFG_OBJECTIVE_PREFIXES)})
        pairs.append((strip(saved), strip(current)))
    return any(old == new or _is_partition_execution_transition(old, new) for old, new in pairs)


def _is_partition_execution_transition(saved, current):
    if not isinstance(saved, dict):
        return False
    partition = current.get('partition', {})
    old_partition = saved.get('partition', {})
    new_algo = partition.get('execution', {}).get('algorithm')
    if new_algo not in ('stagewise_v1', 'global_kv_v1'):
        return False
    old_plan = dict(old_partition.get('plan', {}))
    plan = dict(partition.get('plan', {}))
    # An explicitly edited mixing band changes routing while preserving the CFG objective and RNG counters.
    old_plan.pop('full_frame_mix', None)
    plan.pop('full_frame_mix', None)
    if plan.get('mode') == 'tile_budget' and old_plan.get('mode') == 'token_threshold':
        plan.pop('tile_budgets', None)
        plan.pop('max_regions', None)
        plan['mode'] = 'token_threshold'
    old_norm = dict(old_partition, plan=old_plan)
    new_norm = dict(partition, plan=plan)
    old_algo = old_partition.get('execution', {}).get('algorithm')
    if ((new_algo == 'global_kv_v1' and old_algo in (None, 'stagewise_v1', 'global_kv_v1'))
            or (new_algo == 'stagewise_v1' and old_algo == 'global_kv_v1')):
        old_norm.pop('execution', None)
        new_norm.pop('execution', None)
    return dict(saved, partition=old_norm) == dict(current, partition=new_norm)


def experiment_batch(function):
    @wraps(function)
    def execute(trainer, mnt_latents, *args, **kwargs):
        runtime = getattr(trainer, '_anima_experiments', None)
        if runtime is None:
            return function(trainer, mnt_latents, *args, **kwargs)
        with runtime.batch_draw_scope(len(mnt_latents)):
            return function(trainer, mnt_latents, *args, **kwargs)
    return execute


def initialize(trainer):
    if not active(trainer.config):
        trainer._anima_experiments = None
        return
    trainer._anima_experiments = Experiments(trainer)
    runtime = trainer._anima_experiments
    config = runtime.config
    print('[Anima experiments] '
          f"MLP={len(runtime.targets)} matrices radius={config['anima_mlp_constraint_radius']}; "
          f"CFG={config['anima_cfg_penalty_enabled']} q={config['anima_cfg_pair_probability']} "
          f"weight={config['anima_cfg_penalty_weight']}; "
          f"jitter={config['anima_input_jitter_mode']} strength={config['anima_input_jitter_strength']}; "
          f"partition_replay={runtime.partition_contract is not None}")


def dump(trainer):
    runtime = getattr(trainer, '_anima_experiments', None)
    return runtime.state() if runtime is not None else None


def restore(trainer, state, source_checkpoint=None):
    runtime = getattr(trainer, '_anima_experiments', None)
    saved = (state or {}).get('anima_experiments')
    if runtime is None:
        if saved is not None:
            raise ValueError('Cannot disable Anima experiments when resuming their checkpoint')
    else:
        runtime.restore(saved, source_checkpoint)


@dataclass
class PairConditioning:
    indices: torch.Tensor
    dropped: torch.Tensor
    context: torch.Tensor
    auxiliary: dict
    sigma: torch.Tensor = None

    def expand(self, value):
        return torch.cat((value, value[self.indices])) if len(self.indices) else value

    def selected_rows(self, batch):
        count = len(self.indices)
        def select(value):
            return torch.cat((value[self.indices], value[batch:]))
        return PairConditioning(torch.arange(count, device=self.indices.device), self.dropped[self.indices],
            select(self.context), {key: select(value) for key, value in self.auxiliary.items()}, self.sigma)


def prepare_pairs(trainer, context, auxiliary, dropped, sigma=None):
    runtime = trainer._anima_experiments
    config = runtime.config
    batch, device = len(context), context.device
    eligible = runtime.draw('pair', batch) < config['anima_cfg_pair_probability']
    if config['anima_cfg_penalty_mode'] == 'terminal_lowfreq':
        if sigma is None:
            raise ValueError('Anima terminal CFG pairs require per-image sigma')
        eligible &= sigma.detach().float().cpu() >= config['anima_cfg_penalty_sigma_min']
    selected = eligible.nonzero().flatten().to(device)
    from core.training import guidance_loss
    source = guidance_loss.null_encoding(trainer)
    cached = getattr(runtime, '_null_device_cache', None)
    if cached is None or cached[0] is not source or cached[1:3] != (device, context.dtype):
        rows = guidance_loss.null_rows(trainer, 1, device, context.dtype)
        cached = runtime._null_device_cache = (source, device, context.dtype, rows)
    blank, blank_aux = cached[3]
    blank = blank.expand(batch, *blank.shape[1:])
    blank_aux = {key: value.expand(batch, *value.shape[1:]) for key, value in blank_aux.items()}
    def pad_pair(a, b, axis):
        length = max(a.shape[axis], b.shape[axis], 512)
        def pad(value):
            shape = list(value.shape);shape[axis] = length - value.shape[axis]
            return torch.cat((value, value.new_zeros(shape)), dim=axis) if shape[axis] else value
        return pad(a), pad(b)
    context, blank = pad_pair(context, blank, 1)
    auxiliary = dict(auxiliary)
    for key in ('source_mask', 't5_input_ids', 't5_attn_mask'):
        auxiliary[key], blank_aux[key] = pad_pair(auxiliary[key].to(device), blank_aux[key], 1)
    mask = torch.zeros(batch, device=device, dtype=torch.bool) if dropped is None else dropped.to(device, torch.bool)
    if mask.shape != (batch,):
        raise ValueError('Anima CFG labels must have one value per original image')
    def conditions(a, b):
        view = mask.reshape(batch, *([1] * (a.ndim - 1)))
        primary, other = torch.where(view, b, a), torch.where(view, a, b)
        return torch.cat((primary, other[selected]), dim=0)
    return PairConditioning(selected, mask, conditions(context, blank), {
        key: conditions(auxiliary[key], blank_aux[key]) for key in auxiliary},
        None if sigma is None else sigma.detach()[selected.to(sigma.device)])


def paired_forward(trainer, noisy, sigma, context, auxiliary, noise, padding, dropped,
                   *, pairing=None, partition_box=None, full_noisy=None, full_noise=None, full_inputs=None,
                   global_kv_state=None):
    pairing = pairing if pairing is not None else prepare_pairs(trainer, context, auxiliary, dropped, sigma)
    batch = len(noisy)
    expand = pairing.expand
    partition = {}
    if partition_box is not None:
        if full_noisy is None or full_noise is None:
            raise ValueError('Anima CFG partition pairs require the same full input and noise canvas')
        expanded_noisy, expanded_noise = full_inputs if full_inputs is not None else (expand(full_noisy), expand(full_noise))
        partition = dict(partition_box=partition_box, partition_full_latents=expanded_noisy,
                         partition_full_noise=expanded_noise)
    if global_kv_state is not None:
        partition['global_kv_state'] = global_kv_state
    from core.models.anima.vae_alignment import noise_kwargs
    precision = torch.autocast(device_type=trainer.device.type, dtype=trainer.training_dtype) if trainer.mixed_precision else nullcontext()
    with precision:
        result = trainer.transformer(
            **{key: expand(value) for key, value in noise_kwargs(trainer.transformer_original, noise).items()}, **partition,
            x=expand(noisy), timesteps=expand(sigma), context=pairing.context, padding_mask=expand(padding),
            target_input_ids=pairing.auxiliary['t5_input_ids'],
            target_attention_mask=pairing.auxiliary['t5_attn_mask'],
            source_attention_mask=pairing.auxiliary['source_mask'])
    return split_pair_prediction(result, pairing, batch)


def split_pair_prediction(result, pairing, batch):
    selected, mask = pairing.indices, pairing.dropped
    if result.ndim == 5:
        result = result.squeeze(2)
    primary, other = result[:batch], result[batch:]
    view = mask[selected].reshape(len(selected), *([1] * (primary.ndim - 1)))
    conditional = torch.where(view, other, primary[selected])
    unconditional = torch.where(view, primary[selected], other)
    return primary, (selected, conditional, unconditional)


def paired_flow_losses(prediction, target, pair, null_rate, *, primary_losses=None, dropped=None, hold=None):
    """``hold`` = (per-row ramp, per-row velocity correction or None) of the null prior hold."""
    indices, conditional, unconditional = pair
    per_image = ((prediction.float() - target.float()).square().flatten(1).mean(1)
                 if primary_losses is None else primary_losses)
    if hold is not None and primary_losses is None and dropped is not None:
        primary_null = null_branch_loss(prediction, target, *hold)
        per_image = torch.where(dropped.to(device=per_image.device, dtype=torch.bool), primary_null, per_image)
    selected_target = target[indices].float()
    def null_loss_of(value):
        if hold is None:
            return (value.float() - selected_target).square().flatten(1).mean(1)
        ramp, correction = hold
        index = indices.to(ramp.device)
        return null_branch_loss(value, selected_target, ramp[index],
                                None if correction is None else correction[index])
    if dropped is None:
        cond_loss = (conditional.float() - selected_target).square().flatten(1).mean(1)
        null_loss = null_loss_of(unconditional)
    else:
        mask = dropped.to(device=prediction.device, dtype=torch.bool)[indices]
        view = mask.reshape(len(indices), *([1] * (prediction.ndim - 1)))
        counterpart = torch.where(view, conditional, unconditional)
        other_loss = torch.where(mask, (counterpart.float() - selected_target).square().flatten(1).mean(1),
                                 null_loss_of(counterpart))
        cond_loss = torch.where(mask, other_loss, per_image[indices])
        null_loss = torch.where(mask, per_image[indices], other_loss)
    paired = (1 - null_rate) * cond_loss + null_rate * null_loss
    return per_image.scatter(0, indices, paired)


def log_pairs(trainer, count, cap, displacement):
    if hasattr(trainer, 'log_extra_metric'):
        config = trainer._anima_experiments.config
        terminal = config['anima_cfg_penalty_mode'] == 'terminal_lowfreq'
        defer = getattr(trainer, 'defer_extra_metric', None)
        emit = defer if callable(defer) else lambda name, value: trainer.log_extra_metric(name, float(value))
        trainer.log_extra_metric('anima_cfg_pair_count', count)
        emit('anima_cfg_cap_loss', cap.detach())
        emit('anima_cfg_penalty_loss', cap.detach() * config['anima_cfg_penalty_weight'])
        if terminal:
            trainer.log_extra_metric('anima_cfg_terminal_gap_cap', config['anima_cfg_penalty_gap_cap'])
        else:
            trainer.log_extra_metric('anima_cfg_rms_limit', config['anima_cfg_penalty_max_rms'])
        if count:
            prefix = 'anima_cfg_terminal_gap' if terminal else 'anima_cfg_extra_rms'
            emit(prefix + '_mean', displacement.detach().mean())
            emit(prefix + '_max', displacement.detach().max())


def paired_loss(trainer, prediction, target, pair, sigma=None, *, primary_losses=None, dropped=None, hold=None):
    runtime = trainer._anima_experiments;config = runtime.config
    indices, conditional, unconditional = pair
    flow = paired_flow_losses(prediction, target, pair, runtime.null_rate,
                              primary_losses=primary_losses, dropped=dropped, hold=hold).mean()
    if config['anima_cfg_penalty_mode'] == 'terminal_lowfreq':
        if sigma is None:
            raise ValueError('Anima terminal CFG penalty requires per-image sigma')
        cap, displacement = terminal_penalty(conditional, unconditional, sigma[indices.to(sigma.device)],
            probability=config['anima_cfg_pair_probability'], full_batch=len(target), config=config)
    else:
        cap, displacement = penalty(conditional, unconditional, probability=config['anima_cfg_pair_probability'],
            full_batch=len(target), scale=config['anima_cfg_reference_scale'], step=config['anima_cfg_reference_step'],
            maximum=config['anima_cfg_penalty_max_rms'])
    log_pairs(trainer, len(indices), cap, displacement)
    return flow + config['anima_cfg_penalty_weight'] * cap


class PartitionPenalty:
    """Replay the gradient of one canvas RMS while releasing each region graph."""
    def __init__(self, trainer, pairing, batch):
        self.trainer, self.pairing, self.batch = trainer, pairing, batch
        self.config = trainer._anima_experiments.config
        self.mean_square = pairing.context.new_zeros(len(pairing.indices), dtype=torch.float32)
        self.coverage = 0.
        self.terminal = self.config['anima_cfg_penalty_mode'] == 'terminal_lowfreq'

    def _square(self, conditional, unconditional):
        if self.terminal:
            # Pooled per region core; cells at core seams are pooled within each core.
            pooled = terminal_gap(conditional, unconditional, self.pairing.sigma.to(conditional.device),
                                  pool=self.config['anima_cfg_penalty_pool'])
            return pooled.square().mean(1)
        delta = conditional.float() - unconditional.float()
        return delta.square().flatten(1).mean(1)

    @torch.no_grad()
    def observe(self, conditional, unconditional, fraction):
        if len(conditional):
            self.mean_square.add_(fraction * self._square(conditional, unconditional))
        self.coverage += fraction

    @torch.no_grad()
    def finalize(self):
        if not math.isclose(self.coverage, 1., rel_tol=0, abs_tol=1e-6):
            raise ValueError('Anima CFG penalty survey must cover each supervised core exactly once')
        rms = self.mean_square.sqrt()
        if self.terminal:
            sigma = self.pairing.sigma.to(rms.device)
            displacement = rms
            alpha = 1 / terminal_cap(sigma, self.config)
            ramp = terminal_ramp(sigma, self.config['anima_cfg_penalty_sigma_min'])
        else:
            multiplier = abs(self.config['anima_cfg_reference_step']) * (self.config['anima_cfg_reference_scale'] - 1)
            displacement = multiplier * rms
            alpha = multiplier / self.config['anima_cfg_penalty_max_rms']
            ramp = torch.ones_like(rms)
        excess = (alpha * rms - 1).relu()
        value, slope = hinge(excess, self.config) if self.terminal else (excess.square(), 2 * excess)
        divisor = self.config['anima_cfg_pair_probability'] * self.batch
        self.cap = (ramp * value).sum() / divisor
        # d value / d mean_square = slope * alpha / (2 rms)
        self.coefficient = ramp * slope * alpha / (2 * rms.clamp_min(torch.finfo(torch.float32).tiny)) / divisor
        finite, active = torch.stack((torch.isfinite(self.mean_square).all() & torch.isfinite(self.cap)
                                     & torch.isfinite(self.coefficient).all(), (excess > 0).any())).tolist()
        if not finite:
            raise FloatingPointError('Non-finite Anima CFG full-canvas penalty')
        self.active = active
        log_pairs(self.trainer, len(rms), self.cap, displacement)

    def region_loss(self, conditional, unconditional, fraction):
        local = (self._square(conditional, unconditional) if len(conditional)
                 else (conditional.float() - unconditional.float()).flatten(1).sum(1))
        surrogate = fraction * (self.coefficient * local).sum()
        # Match the measured value and its full-canvas derivative, not tilewise RMS.
        return surrogate + (fraction * self.cap - surrogate.detach())
