"""Independent Anima Full FT experiments; no output teachers or inference changes."""
from __future__ import annotations

from contextlib import nullcontext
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
def project_candidate(candidate, reference, radius):
    """Preserve an in-ball candidate exactly, without modifying optimizer moments."""
    if candidate.dtype != torch.float32 or reference.dtype != torch.float32:
        raise ValueError('MLP projection requires an FP32 candidate and reference')
    baseline = reference.to(device=candidate.device)
    delta = candidate - baseline
    distance = torch.linalg.vector_norm(delta)
    if not torch.isfinite(distance):
        raise FloatingPointError('Non-finite Anima MLP update candidate')
    limit = torch.linalg.vector_norm(baseline) * radius
    if not torch.isfinite(limit) or limit <= 0:
        raise ValueError('Anima MLP reference matrix must have a positive finite norm')
    scale = (limit / distance.clamp_min(torch.finfo(torch.float32).tiny)).clamp(max=1)
    candidate.copy_(torch.where(distance > limit, baseline + scale * delta, candidate))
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


def jitter_inputs(clean, noise, timesteps, *, mode, strength, draws=None):
    if mode == 'off' or strength == 0:
        view = timesteps.reshape(-1, *([1] * (clean.ndim - 1))).to(clean.dtype)
        return (1 - view) * clean + view * noise, timesteps, view
    if mode not in ('mismatch', 'aligned') or not 0 <= strength < 1:
        raise ValueError('Invalid Anima input jitter configuration')
    sigma = timesteps.float()
    if draws is None or draws.shape != sigma.shape:
        raise ValueError('Input jitter requires one independent uniform draw per image')
    if (not torch.isfinite(sigma).all() or not ((sigma >= 0) & (sigma <= 1)).all()
            or not torch.isfinite(draws).all() or not ((draws >= 0) & (draws < 1)).all()):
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
            if any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules()):
                raise ValueError('Anima CFG pairs require a deterministic full forward without dropout')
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
            project_candidate(p, self.references[id(p)], radius)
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

    def draw(self, stream, count):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        generator = torch.Generator(device='cpu')
        seed = self.config['anima_experiment_seed'] + (104729 if stream == 'pair' else 130363)
        seed += self.counters[stream] * 1000003 + rank * 32452843
        generator.manual_seed(seed % (2**63))
        self.counters[stream] += 1
        return torch.rand(count, generator=generator)

    def contract(self):
        return {'version': 1, 'settings': self.config, 'reference_sha256': self.digest,
                'cfg_null_drop_rate': self.null_rate,
                'world_size': torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
                'targets': sorted(name for name, p in self.targets.values())}

    def state(self):
        return {'contract': self.contract(), 'counters': dict(self.counters),
                'projection_counts': dict(self.projections)}

    def restore(self, state, source_checkpoint=None):
        if state is None:
            if source_checkpoint is None or file_sha256(source_checkpoint) != self.digest:
                raise ValueError('A new Anima experiment must start from its declared reference checkpoint')
            self.started = True
            return
        if state.get('contract') != self.contract():
            raise ValueError('Anima experimental objective/reference changed across resume')
        counters = state.get('counters', {})
        if set(counters) != {'pair', 'jitter'} or any(type(v) is not int or v < 0 for v in counters.values()):
            raise ValueError('Invalid Anima experimental RNG counters')
        self.counters = dict(counters)
        self.projections = dict(state.get('projection_counts', {}))
        self.started = True

    def ensure_started(self, trainer):
        if not self.started:
            self.restore(None, trainer.model_path)


def initialize(trainer):
    if not active(trainer.config):
        trainer._anima_experiments = None
        return
    trainer._anima_experiments = Experiments(trainer)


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


def paired_forward(trainer, noisy, sigma, context, auxiliary, noise, padding, dropped):
    runtime = trainer._anima_experiments
    config = runtime.config
    batch = len(noisy)
    q = config['anima_cfg_pair_probability']
    selected = (runtime.draw('pair', batch) < q).nonzero().flatten().to(noisy.device)
    from core.training import guidance_loss
    blank, blank_aux = guidance_loss.null_rows(trainer, batch, noisy.device, context.dtype)
    def pad_pair(a, b, axis):
        length = max(a.shape[axis], b.shape[axis], 512)
        def pad(value):
            shape = list(value.shape);shape[axis] = length - value.shape[axis]
            return torch.cat((value, value.new_zeros(shape)), dim=axis)
        return pad(a), pad(b)
    context, blank = pad_pair(context, blank, 1)
    auxiliary = dict(auxiliary)
    for key in ('source_mask', 't5_input_ids', 't5_attn_mask'):
        auxiliary[key], blank_aux[key] = pad_pair(auxiliary[key].to(noisy.device), blank_aux[key], 1)
    mask = torch.zeros(batch, device=noisy.device, dtype=torch.bool) if dropped is None else dropped.to(noisy.device, torch.bool)
    def conditions(a, b):
        view = mask.reshape(batch, *([1] * (a.ndim - 1)))
        primary, other = torch.where(view, b, a), torch.where(view, a, b)
        return torch.cat((primary, other[selected]), dim=0)
    from core.models.anima.vae_alignment import noise_kwargs
    precision = torch.autocast(device_type=trainer.device.type, dtype=trainer.training_dtype) if trainer.mixed_precision else nullcontext()
    with precision:
        result = trainer.transformer(
            **noise_kwargs(trainer.transformer_original, torch.cat((noise, noise[selected]))),
            x=torch.cat((noisy, noisy[selected])), timesteps=torch.cat((sigma, sigma[selected])),
            context=conditions(context, blank), padding_mask=torch.cat((padding, padding[selected])),
            target_input_ids=conditions(auxiliary['t5_input_ids'], blank_aux['t5_input_ids']),
            target_attention_mask=conditions(auxiliary['t5_attn_mask'], blank_aux['t5_attn_mask']),
            source_attention_mask=conditions(auxiliary['source_mask'], blank_aux['source_mask']))
    if result.ndim == 5:
        result = result.squeeze(2)
    primary, other = result[:batch], result[batch:]
    view = mask[selected].reshape(len(selected), *([1] * (primary.ndim - 1)))
    conditional = torch.where(view, other, primary[selected])
    unconditional = torch.where(view, primary[selected], other)
    return primary, (selected, conditional, unconditional)


def paired_loss(trainer, prediction, target, pair):
    runtime = trainer._anima_experiments;config = runtime.config
    indices, conditional, unconditional = pair
    per_image = (prediction.float() - target.float()).square().flatten(1).mean(1)
    p_null = runtime.null_rate
    selected_target = target[indices].float()
    paired = ((1 - p_null) * (conditional.float() - selected_target).square().flatten(1).mean(1)
              + p_null * (unconditional.float() - selected_target).square().flatten(1).mean(1))
    flow = per_image.scatter(0, indices, paired).mean()
    cap, displacement = penalty(conditional, unconditional, probability=config['anima_cfg_pair_probability'],
        full_batch=len(target), scale=config['anima_cfg_reference_scale'], step=config['anima_cfg_reference_step'],
        maximum=config['anima_cfg_penalty_max_rms'])
    if hasattr(trainer, 'log_extra_metric'):
        trainer.log_extra_metric('anima_cfg_pair_count', len(indices))
        trainer.log_extra_metric('anima_cfg_cap_loss', float(cap.detach()))
        if len(indices):
            trainer.log_extra_metric('anima_cfg_extra_rms_mean', float(displacement.detach().mean()))
            trainer.log_extra_metric('anima_cfg_extra_rms_max', float(displacement.detach().max()))
    return flow + config['anima_cfg_penalty_weight'] * cap
