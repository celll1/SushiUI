"""Pixel-space inference and differentiable native flow objective."""

from core.inference.cancellation import GenerationCancelled

from contextlib import nullcontext
import math
import torch

from .guidance import GuidedSolver, resolve_guidance, requires_negative
from .nag import resolve_nag, enabled as nag_enabled
from .vendor.flow.schedule import resolution_shift
from .vendor.flow.transport import RectifiedFlow


class IrisCancelled(GenerationCancelled):
    pass


def training_loss(model, cfg, pixels, embeddings, mask, *, timestep_idx=None, noise=None, capture=()):
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError("Iris training requires RGB [B,3,H,W] pixels")
    flow = RectifiedFlow(cfg.flow, tokens=pixels.shape[-2] * pixels.shape[-1] // cfg.model.patch_size**2)
    return flow.training_loss(model, pixels, embeddings, timestep_idx=timestep_idx, noise=noise,
                              model_kwargs={"y_mask": mask, "capture": capture})


@torch.no_grad()
def sample(model, cfg, positive, negative, *, height, width, steps, cfg_scale, seed,
           device, sampler, strength=1.0, source=None, mask=None, step_callback=None,
           cancelled=None, before_step=None, guidance=None, fix_steps=None, outpaint_noise_init=False, nag_negative=None, attention_type=None, schedule_type=None, control_context=None, conditioning_provider=None, spectrum_params=None, forecast_identity=None, style_executor=None, guide_executor=None, negative_attention=None):
    """``negative_attention``: ``dict(alpha, negative, null)`` routes the negative through attention;
    a ``conditioning_provider`` then refreshes the two encodings as its 4th and 5th items."""
    from .sampling_schedule import time_grid, validate_schedule
    schedule_type = validate_schedule(schedule_type)
    controls = resolve_guidance(guidance)
    nag_controls = resolve_nag(guidance)
    patch = cfg.model.patch_size
    if any(type(value) is not int or value <= 0 or value % patch for value in (height, width)):
        raise ValueError(f"Iris dimensions must be positive multiples of {patch}")
    if type(steps) is not int or steps < 1 or not math.isfinite(cfg_scale):
        raise ValueError("Invalid Iris steps or CFG scale")
    if sampler not in ("dpmpp_2m", "euler", "heun"):
        raise ValueError(f"Unsupported Iris sampler: {sampler}")
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Iris strength must be between zero and one")
    if source is None and (strength != 1 or mask is not None):
        raise ValueError("Iris strength/mask requires source pixels")
    if fix_steps is None:
        from api.param_defaults import GENERATION_DEFAULTS
        fix_steps = GENERATION_DEFAULTS["img2img_fix_steps"]
    if type(fix_steps) is not bool or type(outpaint_noise_init) is not bool:
        raise ValueError("Iris fixed steps and outpaint noise initialization require booleans")
    if outpaint_noise_init and (source is None or mask is None or strength != 1):
        raise ValueError("Iris outpaint noise initialization requires masked source pixels at full strength")
    dtype = next(model.parameters()).dtype
    batch = positive.embeddings.shape[0]
    shape = (batch, 3, height, width)
    current_control=control_context
    if control_context is not None:
        from .control_network import IrisControlBundle,control_entries,prepare_context
        from .control_conditioning import IrisControlField
        for entry in control_entries(control_context):
            if not isinstance(entry.field,IrisControlField):
                raise ValueError("Iris sampling requires its native control context")
            values=entry.field.values
            if (values.shape[0]!=batch or tuple(values.shape[-2:])!=(height,width)
                    or values.device!=next(model.parameters()).device or entry.box is not None):
                raise ValueError("Iris sampling control must match the full batch/canvas/device")
            prepare_context(model,values[:,:1].expand(-1,3,-1,-1),entry,None,validate_only=True)
    def control_kwargs(copies):
        if current_control is None:return {}
        entries=control_entries(current_control)
        if not entries:return {}
        indices=torch.arange(batch,device=entries[0].field.values.device).repeat(copies)
        return dict(control_context=current_control.select(indices))
    if source is not None:
        if tuple(source.shape) != shape or not torch.isfinite(source).all():
            raise ValueError("Iris source pixels must match the generation batch and dimensions")
        source = source.to(device=device, dtype=torch.float32)
    if mask is not None:
        if tuple(mask.shape) not in ((batch, 1, height, width), shape) or not torch.isfinite(mask).all():
            raise ValueError("Iris mask must match source pixels")
        if mask.min() < 0 or mask.max() > 1:
            raise ValueError("Iris mask must be in [0,1], one denotes generated pixels")
        mask = mask.to(device=device, dtype=torch.float32)
    if cancelled is not None and cancelled():
        raise IrisCancelled("Iris generation cancelled")
    if source is not None and strength == 0:
        return source.clone()
    if negative_attention is not None:
        from .negative_attention import validate as validate_routing
        validate_routing(model, nag=nag_enabled(nag_controls),
                         style=style_executor is not None and style_executor.enabled)
    def prepare_conditioning(positive, negative, nag_negative, routed_negative=None, routed_null=None):
        if positive.embeddings.shape[0] != batch:
            raise ValueError("Iris scheduled conditioning must preserve batch size")
        cond = positive.embeddings.to(device=device, dtype=dtype)
        cond_mask = positive.mask.to(device=device)
        null = None
        cfg_mask = None
        if requires_negative(cfg_scale, controls):
            if negative is None:
                raise ValueError("Iris CFG requires negative/null conditioning")
            null = negative.embeddings.to(device=device, dtype=dtype).expand(batch, *([-1] * (cond.ndim - 1)))
            null_mask = negative.mask.to(device=device).expand(batch, -1)
            cfg_mask = torch.cat([null_mask, cond_mask])
        nag_text = nag_mask = None
        if nag_enabled(nag_controls):
            if nag_negative is None:
                raise ValueError("Iris NAG requires negative conditioning")
            nag_text=nag_negative.embeddings.to(device=device,dtype=dtype).expand(batch,*([-1]*(cond.ndim-1)))
            nag_mask=nag_negative.mask.to(device=device).expand(batch,-1)
        routed = None
        if negative_attention is not None:
            if routed_negative is None or routed_null is None:
                raise ValueError("Iris negative attention routing requires negative and empty-prompt conditioning")
            from .negative_attention import RoutedText
            rows = [(text.embeddings.to(device=device, dtype=dtype).expand(batch, *([-1] * (cond.ndim - 1))),
                     text.mask.to(device=device).expand(batch, -1)) for text in (routed_negative, routed_null)]
            routed = RoutedText(*rows[0], *rows[1], negative_attention["alpha"])
        return cond, cond_mask, null, cfg_mask, nag_text, nag_mask, routed
    cond, cond_mask, null, cfg_mask, nag_text, nag_mask, routed = prepare_conditioning(
        positive, negative, nag_negative,
        *(() if negative_attention is None else (negative_attention["negative"], negative_attention["null"])))
    def check_cancel():
        if cancelled is not None and cancelled():
            raise IrisCancelled("Iris generation cancelled")
    evaluation_phase=0
    def plain_predict(x, time, text):
        check_cancel()
        selected_mask = cond_mask if text is cond else cfg_mask[:x.shape[0]]
        sigma=float(time[0])/cfg.flow.num_train_timesteps
        noise_ratio=sigma/max(1-sigma,1e-8)
        if nag_text is not None and (nag_controls["nag_sigma_end"]==0 or noise_ratio>=nag_controls["nag_sigma_end"]):
            from .attention import attention_backend
            from api.param_defaults import GENERATION_DEFAULTS
            start=0 if text is cond else batch
            context=(batch,start,min(cfg.model.text_len,text.shape[1]),nag_controls)
            with attention_backend(model,attention_type or GENERATION_DEFAULTS["attention_type"],nag=context):
                output=model(torch.cat([x,x[start:start+batch]]).to(dtype),torch.cat([time,time[start:start+batch]]),torch.cat([text,nag_text]),y_mask=torch.cat([selected_mask,nag_mask]),**control_kwargs(x.shape[0]//batch+1)).x
            return output[:x.shape[0]].float()
        with routed.armed(model) if routed is not None and text is cond else nullcontext():
            return model(x.to(dtype), time, text, y_mask=selected_mask,**control_kwargs(x.shape[0]//batch)).x.float()
    def actual_predict(x,time,text):
        if style_executor is None or not style_executor.enabled:return plain_predict(x,time,text)
        first=0 if text is cond else batch
        return style_executor.predict(lambda:plain_predict(x,time,text),
            sigma=float(time[0])/cfg.flow.num_train_timesteps,time=time,
            positive=cond,positive_mask=cond_mask,first=first,batch=batch)
    def predict(x,time,text):
        if routed is not None and x.shape[0]==2*batch:
            # Routed rows carry extra text tokens, so the CFG pair runs as two forwards.
            return torch.cat([predict(x[:batch],time[:batch],null),predict(x[batch:],time[batch:],cond)])
        check_cancel()
        sigma=float(time[0])/cfg.flow.num_train_timesteps
        nag_active=nag_text is not None and (nag_controls["nag_sigma_end"]==0 or sigma/max(1-sigma,1e-8)>=nag_controls["nag_sigma_end"])
        key=(evaluation_phase,tuple(x.shape),nag_active)+((text is cond,) if routed is not None else ())
        def actual():
            with first_block.frame(model,key):return actual_predict(x,time,text)
        return forecasting.predict(key,actual)
    solver = GuidedSolver(predict, num_timesteps=cfg.flow.num_train_timesteps,
                           cfg_scale=cfg_scale, prediction=cfg.flow.prediction, controls=controls)
    noise = torch.randn(shape, generator=torch.Generator(device=device).manual_seed(seed),
                        device=device, dtype=torch.float32)
    from core.inference.initial_noise import perturb
    noise = perturb(noise)
    shift = resolution_shift(height * width // patch**2, cfg.flow.shift_law,
                             cfg.flow.shift, cfg.flow.shift_base_tokens)
    schedule_steps = (max(steps, int(steps / max(strength, .001)))
                      if source is not None and fix_steps else steps)
    grid = time_grid(schedule_steps, shift, cfg.flow.num_train_timesteps, schedule_type)
    if source is not None:
        start = schedule_steps-steps if fix_steps else min(steps-1, int(steps*(1-strength)))
        grid = grid[start:]
        x = noise if outpaint_noise_init else (1-grid[0])*source + grid[0]*noise
    else:
        x = noise
    history = []
    total = len(grid) - 1
    from .spectrum import OutputForecast
    from api.generation_status import add_warning
    guard_reason="Reference Guide" if guide_executor is not None and guide_executor.enabled else "reference style" if style_executor is not None and style_executor.enabled else "ControlNet" if control_context is not None else "untracked dynamic conditioning" if conditioning_provider is not None and forecast_identity is None else None
    forecasting=OutputForecast(spectrum_params,total,warn=lambda message,code:add_warning(message,code=code),guard_reason=guard_reason)
    from .fbcache import FirstBlockForecast
    first_block=FirstBlockForecast(spectrum_params,total,warn=lambda message,code:add_warning(message,code=code),
        spectrum=forecasting.enabled,guard_reason=guard_reason,model=model)
    for index, (s, t) in enumerate(zip(grid, grid[1:]), 1):
        check_cancel()
        if control_context is not None:
            bundle=control_context if isinstance(control_context,IrisControlBundle) else IrisControlBundle((control_context,))
            current_control=bundle.at_step(index-1,total)
        if before_step is not None:
            before_step(index-1,total)
        if conditioning_provider is not None:
            check_cancel()
            # Refresh after adapter activation; Heun corrections share this step's encoding.
            cond, cond_mask, null, cfg_mask, nag_text, nag_mask, routed = prepare_conditioning(
                *conditioning_provider(index-1,total))
        identity=forecast_identity(index-1,total) if forecast_identity is not None else None
        forecasting.begin_step(index-1,identity)
        first_block.begin_step(index-1,identity)
        evaluation_phase=0
        if style_executor is not None:style_executor.begin_step(index-1,total)
        if mask is not None:
            known = (1 - s) * source + s * noise
            x = mask * x + (1 - mask) * known
        out = solver._model_out(x, s, cond, null)
        clean = x - s * out
        if sampler == "euler":
            x = x + (t - s) * out
        elif sampler == "heun":
            proposal = x + (t - s) * out
            if t > 0:
                evaluation_phase=1
                corrected = solver._model_out(proposal, t, cond, null)
                x = x + (t - s) * (out + corrected) / 2
            else:
                x = proposal
        else:
            history.append((s, clean))
            if min(index, 2, total + 1 - index) == 1:
                x = solver._first_order(x, s, t, clean)
            else:
                x = solver._second_order(x, history[-2], history[-1], t)
            history = history[-2:]
        if guide_executor is not None and guide_executor.active(index-1,total):
            x=guide_executor.blend(x,index=index-1,total=total,sigma=t)
            clean=guide_executor.blend(clean,index=index-1,total=total,sigma=0.)
            if mask is not None:clean=mask*clean+(1-mask)*source
        if mask is not None:
            x = mask * x + (1 - mask) * ((1 - t) * source + t * noise)
        if step_callback is not None:
            step_callback(index, total, clean.clamp(-1, 1))
    check_cancel()
    x = x.clamp(-1, 1)
    return x if mask is None else mask * x + (1 - mask) * source
