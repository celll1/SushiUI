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
