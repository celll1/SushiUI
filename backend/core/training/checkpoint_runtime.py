"""Opt-in named-gradient and stochastic continuation at completed batch seams."""
import random
import numpy as np
import torch
from core.training.occurrence_checkpoint import named_parameters

RUNTIME_KEY='_sushi_training_runtime'
PENDING_ATTR='_pending_training_runtime'


def enabled(trainer):
    return getattr(getattr(trainer,'arch',None),'training_runtime_contract',None)


def parameters(trainer):
    from core.training.base_trainer import all_optimizers
    return named_parameters(trainer,all_optimizers(trainer))


def capture_runtime(trainer,*,step):
    device=torch.device(trainer.device)
    from core.training.sample_occurrence import exposure_outer_rng
    # Completed exposure checkpoints must resume outside the seeded batch fork.
    outer=exposure_outer_rng()
    numpy=np.random.get_state() if outer is None else outer['numpy']
    device_index=device.index
    if device.type=='cuda' and device_index is None:device_index=torch.cuda.current_device()
    cpu_rng=torch.get_rng_state() if outer is None else outer['torch_cpu']
    cuda_rng=(torch.cuda.get_rng_state(device) if outer is None else outer['torch_cuda'][device_index]) if device.type=='cuda' else None
    python_rng=random.getstate() if outer is None else outer['python']
    buffer=getattr(trainer,'_runtime_latent_swap_buffer',None)
    stored=None if buffer is None else {key:(value[0].detach().to('cpu',copy=True),value[1]) for key,value in buffer.items()}
    recipe=getattr(getattr(trainer,'arch',None),'training_runtime_recipe',None)
    capture=getattr(getattr(trainer,'arch',None),'capture_training_runtime_extra',None)
    extra=capture(trainer,step) if callable(capture) else None
    capture_gradient=getattr(getattr(trainer,'arch',None),'capture_gradient_runtime',None)
    gradient=capture_gradient(trainer) if callable(capture_gradient) else None
    return dict(**({'gradient_state':gradient} if gradient is not None else {}),**({'architecture_state':extra} if extra is not None else {}),schema_version=1,contract=enabled(trainer),run_seed=trainer.run_seed,
        recipe=recipe(trainer) if callable(recipe) else None,
        latent_encoding_mode=trainer._latent_encoding_mode,text_encoding_mode=trainer._text_encoding_mode,
        latent_buffer=stored,next_latent_swap_batch=getattr(trainer,'_runtime_next_latent_swap_batch',-1),
        gradient_accumulation_steps=trainer._grad_accum_steps,torch_device=device.type,
        torch_cpu=cpu_rng,torch_cuda=None if cuda_rng is None else cuda_rng.cpu(),
        **({'rng_scope':'exposure-boundary-v1'} if getattr(trainer,'_concept_multiplier_active',False) else {}),
        numpy=[numpy[0],numpy[1].tolist(),numpy[2],numpy[3],numpy[4]],python=python_rng,
        gradients={name:p.grad.detach().to('cpu',copy=True) for name,p in parameters(trainer).items()
            if step%trainer._grad_accum_steps and p.grad is not None},
        grad_scaler=trainer.grad_scaler.state_dict() if trainer.use_grad_scaler else None)


def validate_envelope(runtime,contract):
    if (not isinstance(runtime,dict) or type(runtime.get('schema_version')) is not int
        or runtime['schema_version']!=1 or runtime.get('contract')!=contract):
        raise ValueError('Training runtime checkpoint schema/contract is missing or incompatible')
    required={'run_seed','gradient_accumulation_steps','torch_device','torch_cpu','torch_cuda','numpy','python','gradients','grad_scaler','latent_encoding_mode','text_encoding_mode','latent_buffer','next_latent_swap_batch'}
    if required-runtime.keys():raise ValueError('Training runtime checkpoint is incomplete')


def queue_runtime(trainer,payload):
    trainer._empty_runtime_optimizer_verified=False
    runtime=payload.pop(RUNTIME_KEY,None)
    setattr(trainer,PENDING_ATTR,runtime if runtime is not None else {'missing':True})
    validate_envelope(runtime,enabled(trainer))
    prepare=getattr(getattr(trainer,'arch',None),'prepare_training_runtime_payload',None)
    if callable(prepare):prepare(trainer,runtime,payload)
    scope=runtime.get('rng_scope')
    if scope not in (None,'exposure-boundary-v1') or bool(scope)!=bool(getattr(trainer,'_concept_multiplier_active',False)):
        raise ValueError('Training runtime exposure RNG scope differs or is missing')
    from core.rewiring.transition import model_receipt
    transitioning=model_receipt(trainer) is not None
    if not isinstance(runtime['gradients'],dict):raise ValueError('Training runtime gradients must be named tensors')
    if transitioning and runtime['gradients']:raise ValueError('DiT structure transition cannot restore pending runtime gradients')
    recipe=getattr(getattr(trainer,'arch',None),'training_runtime_recipe',None)
    if callable(recipe) and runtime.get('recipe')!=recipe(trainer):
        validator=getattr(trainer.arch,'validate_training_runtime_recipe',None)
        if not callable(validator):raise ValueError('Training runtime recipe differs from the saved checkpoint')
        validator(trainer,runtime.get('recipe'),recipe(trainer))
    if 'state' in payload and not payload['state'] and not transitioning:
        names=trainer._build_ema_param_name_map()
        current=[[names[id(p)] for p in group['params']] for group in trainer.optimizer.param_groups]
        if payload.get('_sushi_param_names')!=current or payload.get('_sushi_opt_class')!=type(trainer.optimizer).__name__:
            raise ValueError('Pending-gradient optimizer ownership differs from this run')
        trainer._empty_runtime_optimizer_verified=True
        from core.training.local_refiner import active_model
        preserve=getattr(getattr(trainer,'arch',None),'preserve_empty_optimizer_names',None)
        keep_named=callable(preserve) and preserve(trainer,payload)
        if active_model(trainer) is None and not getattr(trainer,'local_refiner_detached',None) and not keep_named:
            payload.pop('_sushi_param_names')
    if type(runtime['run_seed']) is not int:raise ValueError('Saved runtime seed must be an integer')
    if trainer.run_seed_drawn:trainer.run_seed=runtime['run_seed']
    elif trainer.run_seed!=runtime['run_seed']:raise ValueError('Saved runtime seed differs from configured run seed')
    validate=getattr(getattr(trainer,'arch',None),'validate_training_runtime_extra',None)
    if callable(validate):validate(trainer,runtime.get('architecture_state'))
    validate_gradient=getattr(getattr(trainer,'arch',None),'validate_gradient_runtime',None)
    if callable(validate_gradient):validate_gradient(trainer,runtime.get('gradient_state'))
    validate_optimizer=getattr(getattr(trainer,'arch',None),'validate_optimizer_runtime_payload',None)
    if callable(validate_optimizer):validate_optimizer(trainer,payload)


def restore_runtime(trainer,*,optimizer_restored):
    runtime=getattr(trainer,PENDING_ATTR,None)
    if runtime is None:return
    if not optimizer_restored:raise ValueError('Training runtime requires matching optimizer restoration')
    if (runtime['latent_encoding_mode']!=trainer._latent_encoding_mode or runtime['text_encoding_mode']!=trainer._text_encoding_mode):
        raise ValueError('Stochastic continuation requires the saved encoding modes')
    live_buffer=getattr(trainer,'_runtime_latent_swap_buffer',None)
    saved_buffer=runtime['latent_buffer']
    if (live_buffer is None)!=(saved_buffer is None):raise ValueError('Saved latent buffer mode differs from this run')
    if saved_buffer is not None:
        if not isinstance(saved_buffer,dict) or type(runtime['next_latent_swap_batch']) is not int:
            raise ValueError('Saved latent buffer structure is invalid')
        for key,pair in saved_buffer.items():
            if (not isinstance(key,str) or not isinstance(pair,(list,tuple)) or len(pair)!=2
                or not isinstance(pair[0],torch.Tensor) or not pair[0].is_floating_point()
                or not torch.isfinite(pair[0]).all()):
                raise ValueError('Saved latent buffer tensor is incompatible with this model')
            trainer.arch.validate_runtime_latent(trainer,pair[0])
    device=torch.device(trainer.device)
    if runtime['torch_device']!=device.type:
        raise ValueError('Stochastic continuation requires the saved execution device type')
    gradients=runtime['gradients']
    if gradients and runtime['gradient_accumulation_steps']!=trainer._grad_accum_steps:
        raise ValueError('Cannot change gradient accumulation with pending saved gradients')
    live=parameters(trainer)
    if gradients.keys()-live.keys():raise ValueError('Saved gradient ownership differs from this run')
    for name,value in gradients.items():
        if not isinstance(value,torch.Tensor) or value.shape!=live[name].shape or value.dtype!=live[name].dtype:
            raise ValueError('Saved gradient shape/precision differs from this run')
    scaler=runtime['grad_scaler']
    if (scaler is not None)!=trainer.use_grad_scaler:
        raise ValueError('Saved gradient scaler mode differs from this run')
    if scaler is not None and set(scaler)!=set(trainer.grad_scaler.state_dict()):
        raise ValueError('Saved gradient scaler state is incomplete')
    cpu_rng=runtime['torch_cpu']
    if not isinstance(cpu_rng,torch.Tensor) or cpu_rng.dtype!=torch.uint8 or cpu_rng.ndim!=1:
        raise ValueError('Saved CPU RNG state must be a byte vector')
    numpy=runtime['numpy']
    numpy_state=(numpy[0],np.asarray(numpy[1],dtype=np.uint32),*numpy[2:])
    np.random.RandomState().set_state(numpy_state)
    random.Random().setstate(runtime['python'])
    torch.Generator('cpu').set_state(runtime['torch_cpu'].cpu())
    if device.type=='cuda':torch.Generator(device).set_state(runtime['torch_cuda'].cpu())
    restore_gradient=getattr(getattr(trainer,'arch',None),'restore_gradient_runtime',None)
    if callable(restore_gradient):restore_gradient(trainer,runtime.get('gradient_state'))
    for name,p in live.items():
        value=gradients.get(name)
        p.grad=None if value is None else value.to(device=p.device,copy=True)
    if scaler is not None:trainer.grad_scaler.load_state_dict(scaler)
    if live_buffer is not None:
        live_buffer.clear()
        live_buffer.update({key:(value[0].clone(),value[1]) for key,value in saved_buffer.items()})
        trainer._runtime_next_latent_swap_batch=runtime['next_latent_swap_batch']
    np.random.set_state(numpy_state)
    random.setstate(runtime['python'])
    torch.set_rng_state(runtime['torch_cpu'].cpu())
    if device.type=='cuda':torch.cuda.set_rng_state(runtime['torch_cuda'].cpu(),device=device)
    setattr(trainer,PENDING_ATTR,None)


def bind_encoding_buffer(trainer,buffer,next_batch):
    trainer._runtime_latent_swap_buffer=buffer
    trainer._runtime_next_latent_swap_batch=next_batch
