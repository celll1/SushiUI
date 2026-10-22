"""Aligned empty-caption labels and sigma-dependent selection contracts."""
import torch


def select_empty_condition(embeddings,mask,labels,blank):
    if embeddings.ndim!=3 or mask.shape!=embeddings.shape[:2] or mask.dtype!=torch.bool:
        raise ValueError('MOSS per-MNT positive conditioning shape/mask mismatch')
    if labels is None or labels.shape!=(embeddings.shape[0],) or labels.dtype!=torch.bool:
        raise ValueError('MOSS per-MNT null labels must be a boolean batch vector')
    empty,empty_mask=blank
    if empty_mask.ndim==1:empty_mask=empty_mask.unsqueeze(0)
    if (empty.ndim!=3 or empty.shape[0]!=1 or empty.shape[2]!=embeddings.shape[2]
            or empty_mask.shape!=empty.shape[:2] or empty_mask.dtype!=torch.bool
            or not empty_mask.any() or not mask.any(dim=1).all()):
        raise ValueError('MOSS per-MNT empty-caption conditioning mismatch')
    if not labels.any():return embeddings,mask
    length=max(embeddings.shape[1],empty.shape[1])
    features=embeddings.new_zeros(embeddings.shape[0],length,embeddings.shape[2])
    masks=torch.zeros(embeddings.shape[0],length,device=features.device,dtype=torch.bool)
    features[:,:embeddings.shape[1]]=embeddings
    masks[:,:mask.shape[1]]=mask
    selected=labels.to(device=features.device)
    features[selected]=0;masks[selected]=False
    features[selected,:empty.shape[1]]=empty.detach().to(device=features.device,dtype=features.dtype)
    masks[selected,:empty_mask.shape[1]]=empty_mask.to(device=masks.device)
    return features,masks


def validate_sigma_schedule(config):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    enabled=config.get('qwen_cfg_null_sigma_schedule',defaults['qwen_cfg_null_sigma_schedule'])
    if type(enabled) is not bool:raise ValueError('MOSS sigma-null schedule must be boolean')
    if not enabled:return
    from core.training import guidance_loss as guidance
    from api.cfg_null_resolver import resolve_and_check
    rate=resolve_and_check(config,arch='moss_image').rate
    if not guidance.active(config) or not rate or guidance.mix_mode(config)!='stochastic':
        raise ValueError('MOSS sigma-null schedule requires active stochastic guidance and positive CFG-null drop rate')
    if config.get('multi_noise_timesteps',defaults['multi_noise_timesteps'])>1 and not config.get('cfg_uncond_drop_per_mnt',defaults['cfg_uncond_drop_per_mnt']):
        raise ValueError('MOSS sigma-null schedule requires cfg_uncond_drop_per_mnt=true with MNT > 1')


def sigma_recipe(config):
    from api.param_defaults import TRAINING_DEFAULTS as defaults
    if not config.get('qwen_cfg_null_sigma_schedule',defaults['qwen_cfg_null_sigma_schedule']):return None
    validate_sigma_schedule(config)
    from core.training import guidance_loss as guidance
    from api.cfg_null_resolver import resolve_and_check
    return dict(format='moss-sigma-null-shared-draw-v1',rate=resolve_and_check(config,arch='moss_image').rate,
        guidance={name:guidance.setting(config,name) for name in guidance.NAMES},
        multi_noise_timesteps=config.get('multi_noise_timesteps',defaults['multi_noise_timesteps']),
        per_mnt=config.get('cfg_uncond_drop_per_mnt',defaults['cfg_uncond_drop_per_mnt']))
