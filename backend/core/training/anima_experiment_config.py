"""Admission and persisted settings for opt-in Anima Full FT experiments."""
from __future__ import annotations

import math
from api.param_defaults import TRAINING_DEFAULTS

KEYS = tuple(key for key in TRAINING_DEFAULTS if key.startswith((
    'anima_experiment_', 'anima_mlp_constraint_', 'anima_cfg_penalty_',
    'anima_cfg_pair_', 'anima_cfg_reference_', 'anima_input_jitter_', 'anima_terminal_mean_',
    'anima_null_prior_')))


def settings(config):
    return {key: config.get(key, TRAINING_DEFAULTS[key]) for key in KEYS}


def active(config):
    value = settings(config)
    return bool(value['anima_mlp_constraint_enabled'] or value['anima_cfg_penalty_enabled']
                or value['anima_input_jitter_mode'] != 'off' or value['anima_terminal_mean_enabled']
                or value['anima_null_prior_enabled'])


def validate(config, *, arch=None, full=None):
    from core.models.anima.training_optimization import validate as validate_fusion
    validate_fusion(config, arch=arch, full=full)
    value = settings(config)
    for key in ('anima_mlp_constraint_enabled', 'anima_cfg_penalty_enabled', 'anima_terminal_mean_enabled',
                'anima_null_prior_enabled'):
        if type(value[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    seed = value['anima_experiment_seed']
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('anima_experiment_seed must be an integer in [0, 2^63)')
    for key, low, high, closed_low, closed_high in (
        ('anima_mlp_constraint_radius', 0, math.inf, False, False),
        ('anima_cfg_penalty_weight', 0, math.inf, True, False),
        ('anima_cfg_pair_probability', 0, 1, False, True),
        ('anima_cfg_reference_scale', 1, math.inf, False, False),
        ('anima_cfg_reference_step', 0, math.inf, False, False),
        ('anima_cfg_penalty_max_rms', 0, math.inf, False, False),
        ('anima_cfg_penalty_sigma_min', 0, 1, True, False),
        ('anima_cfg_penalty_gap_cap', 0, math.inf, False, False),
        ('anima_cfg_penalty_gap_cap_terminal', 0, math.inf, True, False),
        ('anima_cfg_penalty_huber_delta', 0, math.inf, False, False),
        ('anima_input_jitter_strength', 0, 1, True, False),
        ('anima_terminal_mean_sigma_min', 0, 1, True, False),
        ('anima_terminal_mean_horizon', 1, math.inf, True, False),
        ('anima_null_prior_sigma_min', 0, 1, True, False),
        ('anima_null_prior_horizon', 1, math.inf, True, False),
        ('anima_null_prior_reference_rows', 1, math.inf, True, False),
    ):
        number = value[key]
        if (isinstance(number, bool) or not isinstance(number, (int, float))
                or not math.isfinite(number) or number < low or number > high
                or number == low and not closed_low or number == high and not closed_high):
            raise ValueError(f'{key} is outside its finite experimental range')
    if value['anima_mlp_constraint_scope'] not in ('middle', 'all'):
        raise ValueError('Anima MLP constraint scope must be middle or all')
    if value['anima_cfg_penalty_mode'] not in ('displacement', 'terminal_lowfreq'):
        raise ValueError('Anima CFG penalty mode must be displacement or terminal_lowfreq')
    if value['anima_cfg_penalty_hinge'] not in ('squared', 'huber'):
        raise ValueError('Anima CFG penalty hinge must be squared or huber')
    if type(value['anima_cfg_penalty_pool']) is not int or value['anima_cfg_penalty_pool'] < 1:
        raise ValueError('anima_cfg_penalty_pool must be a positive integer')
    for key in ('anima_terminal_mean_grid', 'anima_null_prior_grid'):
        if type(value[key]) is not int or value[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if value['anima_terminal_mean_enabled'] and value['anima_null_prior_enabled']:
        raise ValueError('Anima terminal mean removal and the null prior hold both rewrite terminal targets; enable one')
    if value['anima_input_jitter_mode'] not in ('off', 'mismatch', 'aligned'):
        raise ValueError('Anima input jitter mode must be off, mismatch or aligned')
    if not active(value):
        return value
    if arch is not None and arch != 'anima' or full is False:
        raise ValueError('Anima experiments require Anima velocity Full FT')
    if not isinstance(value['anima_experiment_reference_path'], str) or not value['anima_experiment_reference_path'].strip():
        raise ValueError('Active Anima experiments require an immutable starting checkpoint path')
    refused = ('train_text_encoder', 'train_image_encoder', 'optimizer_schedule_free')
    if any(config.get(key) for key in refused):
        raise ValueError('Anima experiments require frozen encoders and a standard optimizer')
    if value['anima_mlp_constraint_enabled']:
        optimizer = config.get('optimizer', TRAINING_DEFAULTS['optimizer'])
        if str(optimizer).lower() not in ('adamw', 'adamw8bit'):
            raise ValueError('Anima MLP constraints support AdamW or AdamW8bit only')
        if int(config.get('num_optimizer_groups', 0) or 0) > 1:
            raise ValueError('Anima MLP constraints do not support fused optimizer groups')
    if value['anima_cfg_penalty_enabled'] or value['anima_input_jitter_mode'] != 'off':
        for key in ('tread_enable', 'block_skip_enable', 'blockskip_enable',
                    'crop_decode_loss_enable', 'repa_enable'):
            if config.get(key):
                raise ValueError(f'Anima paired/jitter experiments do not support {key}')
        if (any(float(config.get(key, 0) or 0) != 0 for key in
                ('guidance_loss_weight', 'reconstruction_loss_weight', 'block_skip_rate'))
                or config.get('guidance_loss_weight_schedule') == 'high_noise_smoothstep'
                and float(config.get('guidance_loss_high_noise_weight', 0) or 0) > 0):
            raise ValueError('Anima paired/jitter experiments require ordinary velocity MSE without auxiliary losses')
    if value['anima_terminal_mean_enabled'] or value['anima_null_prior_enabled']:
        # These objectives supervise the clean estimate directly and would reintroduce what is held.
        if config.get('crop_decode_loss_enable') or (
                any(float(config.get(key, 0) or 0) != 0 for key in ('guidance_loss_weight', 'reconstruction_loss_weight'))
                or config.get('guidance_loss_weight_schedule') == 'high_noise_smoothstep'
                and float(config.get('guidance_loss_high_noise_weight', 0) or 0) > 0):
            raise ValueError('Anima terminal mean removal and null prior hold require velocity MSE without reconstruction, crop-decode or guidance-target losses')
    if value['anima_cfg_penalty_enabled']:
        if int(config.get('blocks_to_swap', 0) or 0) > 0 or int(config.get('num_optimizer_groups', 0) or 0) > 1:
            raise ValueError('Anima CFG pairs require delayed ordinary optimizer updates; fused backward is not supported')
        from api.cfg_null_resolver import DATASET_CAPTION_CONFIGS_KEY, find_caption_dropout_conflicts
        if find_caption_dropout_conflicts(config, config.get(DATASET_CAPTION_CONFIGS_KEY)):
            raise ValueError('Anima CFG pairs require original captions; disable whole-caption augmentation dropout')
    return value
