"""Anima admission and receipts for shared inference optimizations."""
from functools import wraps
import torch
from api.param_defaults import GENERATION_DEFAULTS as D
from core.inference.cfg_batch import pack_conditions
from core.inference.pointwise import fusion_scope
from core.rewiring.pointwise import fusion_scope as cnn_fusion_scope

OPTIONS = ("anima_cfg_batch", "anima_fuse_pointwise", "anima_reuse_allocator")

def enabled(options, name):
    value = (options or {}).get(name, D[name])
    if type(value) is not bool:
        raise ValueError(name + " must be boolean")
    return value

def optimized_sampler(function):
    @wraps(function)
    def run(*args, **kwargs):
        options = kwargs.get("spectrum_params")
        if options is None:
            import inspect
            options = inspect.signature(function).bind(*args, **kwargs).arguments.get("spectrum_params")
        if options is not None:
            options.pop("anima_cfg_batch_actual", None)
            options.pop("anima_allocator_actual", None)
        active = enabled(options, "anima_fuse_pointwise")
        record = dict(requested=active, calls=0, cuda_graphs=False, precision_casts=True)
        if options is not None:
            options["anima_fusion_actual"] = record
        try:
            with fusion_scope(record if active else None), cnn_fusion_scope(record if active else None):
                return function(*args, **kwargs)
        finally:
            if record.get('rewiring_failed'):
                from core.keep_hot import _add_generation_warning
                for kind, failure in record['rewiring_failed'].items():
                    _add_generation_warning('Anima CNN fusion '+kind+' fell back to eager: '+failure,
                                            'anima_cnn_fusion_fallback_'+kind)
            record["applied"] = record["calls"] > 0
            record["restored"] = True
    return run

def cfg_pair(model, options, cond, uncond, *, do_cfg, wrapped, reference, alignment):
    if not enabled(options, "anima_cfg_batch"):
        return None
    record = dict(requested=True, applied=False, calls=0)
    options["anima_cfg_batch_actual"] = record
    reason = None
    if not do_cfg:
        reason = "CFG inactive"
    elif wrapped or reference:
        reason = "branch-specific guidance/reference"
    elif any((options or {}).get(k) for k in ("fbcache_enable", "spectrum_enable")):
        reason = "prediction cache"
    elif (options.get("anima_partition") or {}).get("mode", "off") != "off":
        reason = "partitioned sampling"
    elif options.get("enable_block_swap"):
        reason = "streamed blocks"
    elif options.get("attention_type") not in (None, "flash", "native", "sdpa"):
        reason = "attention backend not batch-validated"
    elif alignment or any(getattr(model, k, None) is not None for k in
            ("vae_latent_bridge", "latent_detail_refiner", "token_lift_io")):
        reason = "codec/refiner extension"
    elif getattr(model, "training", True) or torch.is_grad_enabled():
        reason = "training/gradients"
    if reason is None:
        try:
            return pack_conditions(cond, uncond)
        except ValueError as error:
            reason = str(error)
    record["reason"] = reason
    return None

def predict_pair(driver, packed, latents, timestep, padding_mask, options):
    # Spatial activations grow with B=2; retain allocator/decode headroom.
    if latents.is_cuda:
        required = int(1.5 * 1024**3) + latents.shape[-2]*latents.shape[-1]//4*2048*2*32
        if torch.cuda.mem_get_info()[0] < required:
            options["anima_cfg_batch_actual"]["reason"] = "VRAM headroom"
            return None
    value = driver(x=torch.cat((latents, latents)),
        timesteps=torch.cat((timestep, timestep)),
        context=packed["prompt_embeds"],
        padding_mask=None if padding_mask is None else torch.cat((padding_mask, padding_mask)),
        target_input_ids=packed["t5_input_ids"], target_attention_mask=packed["t5_attn_mask"],
        source_attention_mask=packed["source_mask"])
    if not isinstance(value, torch.Tensor) or value.shape[0] != 2:
        raise ValueError("Anima batched CFG requires a tensor with two branches")
    record = options["anima_cfg_batch_actual"]
    record.update(applied=True, calls=record["calls"]+1)
    return value.chunk(2)
