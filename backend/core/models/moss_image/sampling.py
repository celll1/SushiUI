"""MOSS-native sigma grids and explicit flow-compatible solver selection."""
import torch

SAMPLERS=('euler','euler_a','heun','dpmpp_2m','dpmpp_sde','unipc','lms','dpm2','dpm2_a','ddim','ddpm','pndm')
SCHEDULES=('uniform','karras','exponential')
STOCHASTIC=frozenset(('euler_a','dpmpp_sde','dpm2_a','ddpm'))


def training_schedule(value):
    return 'uniform' if value=='sgm_uniform' else value


def validate_sampling(sampler,schedule):
    if sampler not in SAMPLERS:raise ValueError(f'MOSS sampler must be one of {SAMPLERS}')
    if schedule not in SCHEDULES:raise ValueError(f'MOSS schedule must be one of {SCHEDULES}')


def prepare_schedule(native,steps,device,schedule):
    native.set_timesteps(steps,device=device)
    if schedule=='uniform':return
    positive=native.sigmas[:-1].detach().cpu()
    ramp=torch.linspace(0,1,len(positive))
    high,low=positive[0],positive[-1]
    if schedule=='karras':values=(high.pow(1/7)+ramp*(low.pow(1/7)-high.pow(1/7))).pow(7)
    else:values=torch.exp(torch.log(high)+ramp*(torch.log(low)-torch.log(high)))
    total=native.config.num_train_timesteps;shift=native.config.training_shift
    grid=torch.linspace(1,shift/(total+shift-1),total)
    grid=(shift*grid/(1+(shift-1)*grid)).flip(0)
    upper=torch.searchsorted(grid,values).clamp(max=total-1);lower=(upper-1).clamp(min=0)
    nearest=torch.where((values-grid[lower]).abs()<=(grid[upper]-values).abs(),lower,upper)
    positive=torch.unique_consecutive(grid[nearest])
    native.sigmas=torch.cat((positive,positive.new_zeros(1))).to(device)
    native.timesteps=(positive*total).to(device)
    native.num_inference_steps=len(positive)


def schedule_start(scheduler,strength):
    return 0 if strength is None else min(len(scheduler.timesteps)-1,int(len(scheduler.timesteps)*(1-strength)))


def make_solver(native,sampler,start):
    if sampler in ('euler','euler_a','heun','dpm2','dpm2_a','ddim','ddpm'):return None
    from diffusers import DPMSolverMultistepScheduler,DPMSolverSinglestepScheduler,UniPCMultistepScheduler
    options=dict(num_train_timesteps=native.config.num_train_timesteps,prediction_type='flow_prediction',use_flow_sigmas=True,flow_shift=1.,solver_order=2)
    if sampler in ('lms','pndm'):
        from .lms import MossLMSScheduler
        from .pndm import MossPNDMScheduler
        cls=MossLMSScheduler if sampler=='lms' else MossPNDMScheduler
        solver=cls(num_train_timesteps=native.config.num_train_timesteps,prediction_type='flow_prediction')
    elif sampler=='dpmpp_2m':solver=DPMSolverMultistepScheduler(**options,algorithm_type='dpmsolver++')
    elif sampler=='dpmpp_sde':solver=DPMSolverSinglestepScheduler(**options,algorithm_type='sde-dpmsolver++')
    else:solver=UniPCMultistepScheduler(**options,disable_corrector=[0] if native.sigmas[0]==1 else [])
    solver.set_timesteps(len(native.timesteps),device=native.timesteps.device)
    solver.sigmas=native.sigmas.detach().cpu();solver.timesteps=native.timesteps
    if sampler in ('lms','pndm'):solver.sigmas=solver.sigmas.double()
    solver.set_begin_index(start)
    # The native grid starts at alpha=0; single-step second order needs finite history.
    if sampler=='dpmpp_sde' and native.sigmas[0]==1 and len(solver.order_list)>1:solver.order_list[1]=1
    return solver


def fixed_steps_option(value):
    from api.param_defaults import GENERATION_DEFAULTS
    value = GENERATION_DEFAULTS['img2img_fix_steps'] if value is None else value
    if type(value) is not bool:
        raise ValueError('MOSS img2img_fix_steps must be boolean')
    return value


def prepare_edit_schedule(native, steps, device, schedule, *, strength=None, fix_steps=None):
    """Build either the legacy full grid or an exact-count, native-grid edit suffix."""
    import math
    fix_steps = fixed_steps_option(fix_steps)
    if type(steps) is not int or steps < 1:
        raise ValueError('MOSS steps must be a positive integer')
    if schedule not in SCHEDULES:
        raise ValueError(f'MOSS schedule must be one of {SCHEDULES}')
    if strength is not None and (isinstance(strength, bool) or not isinstance(strength, (int, float))
                                 or not math.isfinite(strength) or not 0 < strength <= 1):
        raise ValueError('MOSS active edit strength must be in (0,1]')
    if strength is None or not fix_steps:
        prepare_schedule(native, steps, device, schedule)
        start = schedule_start(native, strength)
        return start, dict(fix_steps=fix_steps, applied=False, requested_steps=steps,
            expanded_steps=steps, grid_scope='full', effective_steps=len(native.timesteps)-start)
    total = native.config.num_train_timesteps
    if steps > total:
        raise ValueError(f'MOSS fixed steps exceed the native training grid maximum {total}')
    expanded = max(steps, int(steps / max(strength, .001)))
    prepare_schedule(native, steps, device, schedule)
    if expanded == steps and len(native.timesteps) == steps:
        return 0, dict(fix_steps=True, applied=True, requested_steps=steps, expanded_steps=expanded,
            expanded_start_index=0, grid_scope='active_suffix', effective_steps=steps)
    shift = native.config.shift
    train_shift = native.config.training_shift
    grid = torch.linspace(1, train_shift/(total+train_shift-1), total)
    grid = (train_shift*grid/(1+(train_shift-1)*grid)).flip(0)
    def nearest(values):
        upper = torch.searchsorted(grid, values).clamp(max=total-1)
        lower = (upper-1).clamp(min=0)
        return torch.where((values-grid[lower]).abs() <= (grid[upper]-values).abs(), lower, upper)
    ramp = torch.arange(expanded-steps, expanded, dtype=torch.float64) / max(expanded-1, 1)
    ramp = ramp.float()
    low = shift/(total+shift-1)
    if schedule == 'uniform':
        desired = 1 + ramp*(low-1)
        desired = shift*desired/(1+(shift-1)*desired)
    else:
        low = grid[nearest(torch.tensor([shift*low/(1+(shift-1)*low)]))[0]]
        desired = ((1+ramp*(low.pow(1/7)-1)).pow(7) if schedule == 'karras'
                   else torch.exp(ramp*torch.log(low)))
    indices = nearest(desired)
    minimum, maximum = int(indices[-1]), int(indices[0])
    available = maximum-minimum+1
    if steps > available:
        raise ValueError(f'MOSS fixed steps require {steps} distinct native times; this strength/schedule interval allows at most {available}. Lower steps or increase strength.')
    # Preserve endpoints and keep each point nearest within its remaining strict-order bounds.
    previous = maximum+1
    for index in range(steps):
        indices[index] = max(minimum+steps-index-1, min(int(indices[index]), previous-1))
        previous = int(indices[index])
    positive = grid[indices].to(device)
    native.sigmas = torch.cat((positive, positive.new_zeros(1)))
    native.timesteps = positive*total
    native.num_inference_steps = steps
    return 0, dict(fix_steps=True, applied=True, requested_steps=steps, expanded_steps=expanded,
        expanded_start_index=expanded-steps, grid_scope='active_suffix', effective_steps=steps,
        native_available_points=available, snapping='nearest_strict_bounds_v1')
