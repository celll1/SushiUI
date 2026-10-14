"""Iris RGB guidance targets and layerwise null labels on native model sigma."""
import math
import torch
import torch.nn.functional as F
from api.param_defaults import TRAINING_DEFAULTS
from core.training.ops.qwen_image_21_ops import (
    resolve_guidance_weight_schedule, _guidance_mix_weight, _capped_guidance_scale)


def value(options, name):
    if name.startswith("guidance_loss_"):
        from core.training.guidance_loss import setting
        return setting(options, name.removeprefix("guidance_loss_"))
    key = "qwen_" + name
    supplied = options.get(key)
    return TRAINING_DEFAULTS[key] if supplied is None else supplied


def validate_options(options):
    limits = {"guidance_loss_weight":(0,1), "guidance_loss_high_noise_weight":(0,1),
              "guidance_loss_ramp_start":(0,1), "guidance_loss_ramp_end":(0,1),
              "guidance_loss_scale":(1,10), "guidance_loss_extrapolation_max_rms":(0,None)}
    for name, (low, high) in limits.items():
        selected = value(options, name)
        if (isinstance(selected, bool) or not isinstance(selected, (int,float))
                or not math.isfinite(selected) or selected < low or high is not None and selected > high):
            raise ValueError(f"Iris qwen_{name} requires a finite number within its public bounds")
    for name, choices in (("guidance_loss_mix_mode", {"stochastic","blend"}),
                          ("guidance_loss_schedule", {"constant","sigma"}),
                          ("guidance_loss_weight_schedule", {"constant","high_noise_smoothstep"})):
        if not isinstance(value(options,name),str) or value(options,name) not in choices:
            raise ValueError(f"Iris qwen_{name} has an unsupported mode")
    if type(value(options,"cfg_null_sigma_schedule")) is not bool:
        raise ValueError("Iris qwen_cfg_null_sigma_schedule requires a boolean")
    resolve_guidance_weight_schedule({"qwen_"+name:value(options,name) for name in
        ("guidance_loss_weight_schedule","guidance_loss_high_noise_weight","guidance_loss_ramp_start","guidance_loss_ramp_end")},
        value(options,"guidance_loss_weight"))
    if value(options,"cfg_null_sigma_schedule") and (not active(options) or value(options,"guidance_loss_mix_mode")!="stochastic"):
        raise ValueError("Iris sigma-null scheduling requires active stochastic guidance")


def active(options):
    return value(options,"guidance_loss_weight")>0 or (
        value(options,"guidance_loss_weight_schedule")=="high_noise_smoothstep"
        and value(options,"guidance_loss_high_noise_weight")>0)


def check_vector(vector, batch=None, *, label="sigma", boolean=False):
    if (not isinstance(vector,torch.Tensor) or vector.ndim!=1 or vector.numel()<1
            or batch is not None and vector.shape!=(batch,)):
        raise ValueError(f"Iris guidance {label} requires a nonempty [B] tensor")
    if boolean:
        if vector.dtype!=torch.bool:raise ValueError(f"Iris guidance {label} requires boolean values")
    elif (not vector.is_floating_point() or not torch.isfinite(vector).all()
          or (vector<0).any() or (vector>1).any()):
        raise ValueError(f"Iris guidance {label} requires finite values in [0,1]")
    return vector


def model_sigma(trainer, images, times):
    from core.training.ops.iris_3b_ops import _flow, discrete_training_indices, _validate_pixels
    _validate_pixels(trainer,images)
    if not isinstance(times,torch.Tensor):raise ValueError("Iris model sigma requires already sampled timesteps")
    indices=discrete_training_indices(trainer,images,times)
    return _flow(trainer,images).schedule.sigma_at(indices)


def condition(trainer, sigma, drop_mask=None):
    validate_options(trainer.config);check_vector(sigma)
    eligible=torch.ones_like(sigma,dtype=torch.bool)
    if drop_mask is not None:
        eligible &= ~check_vector(drop_mask,len(sigma),label="null labels",boolean=True).to(sigma.device)
    if not active(trainer.config) or not bool(eligible.any()):return None,None,None
    low=value(trainer.config,"guidance_loss_weight")
    ramp=resolve_guidance_weight_schedule({"qwen_"+name:value(trainer.config,name) for name in
        ("guidance_loss_weight_schedule","guidance_loss_high_noise_weight","guidance_loss_ramp_start","guidance_loss_ramp_end")},low)
    probability=_guidance_mix_weight(sigma,low,*ramp)*eligible.float()
    declaration=(None,None,eligible,low,value(trainer.config,"guidance_loss_scale"),
                 value(trainer.config,"guidance_loss_schedule"),*ramp)
    if value(trainer.config,"guidance_loss_mix_mode")=="blend":return declaration,probability,probability>0
    draw=getattr(trainer,"_guidance_draw",None)
    if draw is None:draw=getattr(trainer,"_qwen_guidance_draw",None)
    if draw is None:
        if value(trainer.config,"cfg_null_sigma_schedule"):
            raise ValueError("Iris sigma-null guidance requires the shared batch draw")
        draw=torch.rand_like(probability)
    draw=check_vector(draw,len(sigma),label="selection draw").to(probability.device)
    selected=(draw<probability)&eligible
    return declaration,selected.float(),selected


def sigma_null_drop_mask(options, sigma, max_rate, *, draw=None):
    validate_options(options);check_vector(sigma)
    if isinstance(max_rate,bool) or not isinstance(max_rate,(int,float)) or not math.isfinite(max_rate) or not 0<=max_rate<=1:
        raise ValueError("Iris sigma-null maximum rate requires a finite number in [0,1]")
    ramp=resolve_guidance_weight_schedule({"qwen_"+name:value(options,name) for name in
        ("guidance_loss_weight_schedule","guidance_loss_high_noise_weight","guidance_loss_ramp_start","guidance_loss_ramp_end")},
        value(options,"guidance_loss_weight"))
    probability=_guidance_mix_weight(sigma.detach().float().cpu(),value(options,"guidance_loss_weight"),*ramp)
    draw=torch.rand_like(probability) if draw is None else check_vector(draw,len(sigma),label="selection draw").detach().float().cpu()
    ceiling=probability+(1-probability)*max_rate
    return (draw>=probability)&(draw<ceiling),draw


def apply_null_condition(features, mask, drop_mask, blank):
    check_vector(drop_mask,features.shape[0],label="null labels",boolean=True)
    empty,empty_mask=blank
    if (features.ndim not in (3,4) or empty.ndim!=features.ndim or empty.shape[0]!=1
            or tuple(empty.shape[2:])!=tuple(features.shape[2:]) or min(empty.shape)<1
            or mask.shape!=features.shape[:2] or empty_mask.numel()!=empty.shape[1]
            or empty_mask.ndim not in (1,2) or empty_mask.ndim==2 and empty_mask.shape[0]!=1):
        raise ValueError("Iris null replacement requires matching native text/layer dimensions and token masks")
    if not bool(drop_mask.any()):return features,mask
    length=max(features.shape[1],empty.shape[1])
    result=F.pad(features,(0,0)*(features.ndim-2)+(0,length-features.shape[1])).clone()
    result_mask=F.pad(mask,(0,length-mask.shape[1])).clone()
    selected=drop_mask.to(features.device)
    result[selected]=0
    result[selected,:empty.shape[1]]=empty.to(features).expand(int(selected.sum()),*empty.shape[1:])
    selected_mask=drop_mask.to(mask.device)
    result_mask[selected_mask]=0
    result_mask[selected_mask,:empty.shape[1]]=empty_mask.reshape(-1).to(mask)
    return result,result_mask


def objective(trainer, prediction, target, null_prediction, sigma, declaration, mix, selected,
              *, effective_scale_override=None, loss_reducer=None):
    if prediction.ndim!=4 or prediction.shape!=target.shape or prediction.shape[1]!=3:
        raise ValueError("Iris guidance objective requires matching BCHW RGB velocity tensors")
    check_vector(sigma,prediction.shape[0])
    normal=(prediction.float()-target.float()).square().flatten(1).mean(1) if loss_reducer is None else loss_reducer(prediction,target)
    if declaration is None:return normal.mean(),normal,dict(normal=normal.mean().detach())
    check_vector(mix,len(sigma),label="loss mix");check_vector(selected,len(sigma),label="guided selection",boolean=True)
    effective=torch.full_like(sigma,declaration[4],dtype=torch.float32) if declaration[5]=="constant" else 1+(declaration[4]-1)*sigma.float()
    if bool(selected.any()) and null_prediction is None:
        raise ValueError("Iris selected guidance requires a detached null velocity")
    if null_prediction is None:
        return normal.mean(),normal,dict(normal=normal.mean().detach(),guided=normal.new_zeros(()),
            selected_fraction=selected.float().mean(),
            mix_weight=(_guidance_mix_weight(sigma,declaration[3],*declaration[6:])*declaration[2]).mean().detach())
    if null_prediction.shape!=target.shape:raise ValueError("Iris null velocity disagrees with the full RGB target")
    null=null_prediction.detach().float()
    cap=value(trainer.config,"guidance_loss_extrapolation_max_rms")
    distance=(sigma[:,None,None,None]*(target.float()-null)).square().flatten(1).mean(1)
    if effective_scale_override is not None:
        if (effective_scale_override.shape!=sigma.shape or not torch.isfinite(effective_scale_override).all()
                or (effective_scale_override<1).any()):
            raise ValueError("Iris guidance scale override requires finite [B] values >=1")
        effective=effective_scale_override.detach().to(device=sigma.device,dtype=torch.float32)
    elif cap>0:effective=_capped_guidance_scale(sigma,declaration,distance,cap)
    guided_target=null+effective[:,None,None,None]*(target.float()-null)
    guided=(prediction.float()-guided_target).square().flatten(1).mean(1) if loss_reducer is None else loss_reducer(prediction,guided_target)
    per_item=(1-mix)*normal+mix*guided
    metrics=dict(normal=normal.mean().detach(),guided=guided[selected].mean().detach() if bool(selected.any()) else normal.new_zeros(()),
                 selected_fraction=selected.float().mean(),mix_weight=(_guidance_mix_weight(sigma,declaration[3],*declaration[6:])*declaration[2]).mean().detach(),effective_scale=effective.detach(),
                 null_clean_rms=distance.detach().sqrt())
    return per_item.mean(),per_item,metrics



def validate_training_configuration(options):
    validate_options(options)
    if not value(options,"cfg_null_sigma_schedule"):return
    from api.cfg_null_resolver import resolve_and_check
    rate=resolve_and_check(options,arch="iris_3b").rate
    if not rate:
        raise ValueError("Iris sigma-null scheduling requires positive cfg_uncond_drop_rate")
    mnt=options.get("multi_noise_timesteps",TRAINING_DEFAULTS["multi_noise_timesteps"])
    if mnt>1 and not options.get("cfg_uncond_drop_per_mnt",TRAINING_DEFAULTS["cfg_uncond_drop_per_mnt"]):
        raise ValueError("Iris sigma-null scheduling requires cfg_uncond_drop_per_mnt=true with MNT > 1")


def teacher_prediction(trainer,noisy,model_time,selected,*,partition_input=None,control_context=None):
    if not bool(selected.any()):return None
    check=getattr(trainer,"_check_stop_requested",None)
    if check is not None:check()
    blank=getattr(trainer,"_qwen_guidance_blank_encoding",None)
    text_encoder=getattr(trainer,"text_encoder",None)
    if text_encoder is not None and (getattr(trainer,"train_text_encoder",False) or
            any(parameter.requires_grad for parameter in text_encoder.parameters())):
        blank=trainer.encode_caption("", requires_grad=False)
    if blank is None:raise ValueError("Iris guidance requires a cached frozen empty-caption encoding")
    empty,empty_mask=blank
    indices=selected.nonzero(as_tuple=True)[0]
    features=empty.to(device=trainer.device,dtype=trainer.weight_dtype).expand(len(indices),*empty.shape[1:])
    mask=empty_mask.reshape(1,-1).to(trainer.device).expand(len(indices),-1)
    if partition_input is not None and partition_input.full_pixels is not None:
        from dataclasses import replace
        partition_input=replace(partition_input,full_pixels=partition_input.full_pixels[indices])
    from contextlib import nullcontext
    precision=torch.autocast(device_type=torch.device(trainer.device).type,dtype=trainer.training_dtype) if trainer.mixed_precision else nullcontext()
    # Exit the null autocast scope before the positive forward to keep parameter casts differentiable.
    with torch.no_grad(),precision:
        output=trainer.transformer(noisy[indices].to(trainer.weight_dtype),model_time[indices],features,
            y_mask=mask,**({"partition_input":partition_input} if partition_input is not None else {}),
            **({"control_context":control_context.select(indices)} if control_context is not None else {})).x
        result=output.new_zeros(noisy.shape,dtype=torch.float32)
        result[indices]=output.float()
    return result


def log_metrics(trainer,metrics,selected):
    emit=getattr(trainer,"log_extra_metric",None)
    if emit is None:return
    for key in ("normal","guided","selected_fraction","mix_weight"):
        if key in metrics:emit("iris_guidance_loss_"+key,float(metrics[key]))
    if selected is not None and bool(selected.any()) and "effective_scale" in metrics:
        emit("iris_guidance_loss_effective_scale",float(metrics["effective_scale"][selected].mean()))
        emit("iris_guidance_loss_null_clean_rms",float(metrics["null_clean_rms"][selected].mean()))
