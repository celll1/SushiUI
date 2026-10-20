"""Exclusive depth fitting jobs; loaded components are restored before releasing the gate."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import gc
from pathlib import Path
import threading
import time
import uuid

from core.model_state_coordinator import model_state_coordinator, ModelStateBusyError

_lock = threading.RLock()
_job = None
_thread = None
_cancel = threading.Event()


def status():
    with _lock:
        return deepcopy(_job) if _job else dict(state='idle')


def cancel(job_id):
    with _lock:
        if not _job or _job['job_id'] != job_id:
            raise ModelStateBusyError('Depth conversion job ID does not match')
        if _job['state'] in ('queued','running','cancelling'):
            _cancel.set(); _job['state'] = 'cancelling'
        return deepcopy(_job)


def _checked(manager, options):
    from core.depth.ports import port_for
    from core.depth.artifacts import describe_source
    info = manager.current_model_info or {}
    architecture = info.get('type')
    port = port_for(architecture)
    source = Path(options['model_path']).resolve(strict=True)
    if not info.get('source') or source != Path(info['source']).resolve(strict=True):
        raise ModelStateBusyError('Depth source must match the loaded native model')
    components = getattr(manager, architecture+'_components', None)
    if not isinstance(components, dict) or components.get('transformer') is None:
        raise ValueError('Depth conversion requires complete loaded native components')
    model = components['transformer']
    from core.adapters.session import AdapterSession
    for session in manager.__dict__.values():
        if isinstance(session,AdapterSession) and any(state.originals or state.wrapped or state.owned or state.cleanups
                for state in session._states.values()):
            raise ValueError('Depth conversion requires adapters unloaded from the inference session')
    port.validate(model)
    description=describe_source(source,architecture)
    if architecture=='moss_image':
        from core.models.moss_image.depth_resume import inspect_source
        inspect_source(options,description,model)
    return architecture, model, components, description


def preview(manager, options):
    from core.depth.conversion import preview as perform
    with manager._load_model_lock:
        if model_state_coordinator.snapshot()['mutation']:
            raise ModelStateBusyError('Loaded model lifecycle is changing')
        architecture,model,_,_ = _checked(manager,options)
        return perform(model,architecture,{k:options.get(k,[]) for k in ('remove','insert','replace','phase_regions','multiscale_regions')})


def start(manager, options):
    global _job,_thread
    from api.routes import _fp8_scaled_mm_busy_reason
    from core.depth.artifacts import destination
    from core.depth.conversion import preview as perform
    with _lock:
        if _thread is not None and _thread.is_alive():
            raise ModelStateBusyError('Depth conversion is already running')
    busy = _fp8_scaled_mm_busy_reason()
    if busy:
        raise ModelStateBusyError(busy)
    gate = model_state_coordinator.mutation('native depth conversion')
    gate.__enter__()
    try:
        with manager._load_model_lock:
            architecture,model,_,source = _checked(manager,options)
            proposed = perform(model,architecture,{k:options.get(k,[]) for k in
                ('remove','insert','replace','phase_regions','multiscale_regions')})
            if options['compensation']=='linear_fold' and proposed['removed']:
                from core.depth.linear import intervals
                from core.depth.ports import port_for
                port = port_for(architecture)
                for _,_,anchor in intervals(proposed, following=options['linear_following']):
                    port.linear_projection(getattr(model,port.blocks)[anchor])
            output = destination(source,options['output_name'],options['output_directory'])
            if output.exists() or output.is_symlink():
                raise FileExistsError('Depth output already exists')
            for key in ('resume_optimizer','resume_ema','resume_state'):
                if options.get(key) and not Path(options[key]).is_file():
                    raise FileNotFoundError(options[key])
            from core.depth.resume import validate_request
            validate_request(options,options['output_name'] if source['package'] else Path(options['output_name']).stem)
        with _lock:
            if _thread is not None and _thread.is_alive():
                raise ModelStateBusyError('Depth conversion is already running')
            _cancel.clear()
            job_id = uuid.uuid4().hex
            _job = dict(job_id=job_id,state='queued',model_path=options['model_path'],output_name=options['output_name'],
                        stage='queued',completed=0,total=0,error=None,result=None,started_at=time.time(),finished_at=None)
            snapshot = deepcopy(_job)
            _thread = threading.Thread(target=_run,args=(gate,manager,job_id,deepcopy(options)),
                                       daemon=True,name='depth-'+job_id)
            try:
                _thread.start()
            except BaseException:
                _thread=None; _job['state']='failed'
                raise
        return snapshot
    except BaseException:
        gate.__exit__(None,None,None)
        raise


@contextmanager
def _using(components, model):
    original = components['transformer']
    native = components.get('ming_native')
    native_model = getattr(native,'transformer',None)
    components['transformer'] = model
    if native is not None:native.transformer=model
    try:
        yield
    finally:
        components['transformer'] = original
        if native is not None:native.transformer=native_model


def _inventory():
    import importlib.util
    spec=importlib.util.spec_from_file_location('sushi_depth_inventory',
        Path(__file__).resolve().parents[2]/'tools'/'probe_inventory.py')
    inventory=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inventory)
    return inventory


def execute(manager, options, progress, cancelled):
    import torch
    from api.param_defaults import GENERATION_DEFAULTS
    from core.depth.artifacts import load_exact,publish,destination,source_digest
    from core.depth.conversion import construct
    from core.depth.examples import capture,byte_size,move,prediction,evaluate
    from core.depth.fitting import fit,_accept
    from core.depth.resume import sidecar_writer
    from core.rewiring.fitting import InitializationCancelled
    inventory=_inventory()
    upsert,ledger_path,refresh=inventory.upsert,inventory.ledger_path,inventory.refresh
    architecture,original,components,source = _checked(manager,options)
    output = destination(source,options['output_name'],options['output_directory'])
    identifier = 'depth-job-'+uuid.uuid4().hex
    staging_identifier=identifier+'-staging'
    upsert(ledger_path(),identifier,path=str(output.absolute()),owner='native-depth-conversion',
           purpose='Native layer insertion/removal candidate and optional resume state',kind='converted-model',
           state='running',reason='Retain until the candidate is reviewed; source and loaded model stay unchanged')
    original_devices = [(m,n,p.device) for m in original.modules() for n,p in m.named_parameters(recurse=False)]
    original_buffers = [(m,n,b.device) for m in original.modules() for n,b in m.named_buffers(recurse=False)]
    training_modes = [(m,m.training) for m in original.modules()]
    teacher=student=None
    rows=[]
    device=torch.device(getattr(manager,'device','cuda'))
    def release_cache():
        if device.type=='cuda':torch.cuda.empty_cache()
    dtype=torch.bfloat16 if options['precision']=='bf16' else torch.float32

    def register_staging(path):
        upsert(ledger_path(),staging_identifier,path=str(path),owner='native-depth-conversion',
               purpose='Atomic native depth publication staging',kind='temporary',state='running',
               reason='Owned transaction scratch; removed automatically after publication or rollback')

    def check():
        if cancelled():raise InitializationCancelled('Depth conversion cancelled')

    def call(network,args,kwargs):
        if options['precision']=='fp32':
            args,kwargs=move(args,device,float32=True),move(kwargs,device,float32=True)
        with torch.autocast(device.type,dtype=dtype,enabled=dtype==torch.bfloat16):
            return network(*args,**kwargs)

    def collect(network, indices, stage,budget=None):
        collected=[]
        flags=[(p,p.requires_grad) for p in network.parameters()]
        modes=[(m,m.training) for m in network.modules()]
        cast_hook=None
        if options['precision']=='fp32':
            cast_hook=network.register_forward_pre_hook(lambda m,a,k:
                (move(a,device,float32=True),move(k,device,float32=True)),with_kwargs=True)
        try:
            with _using(components,network):
                for completed,index in enumerate(indices):
                    check()
                    progress(dict(stage=stage,completed=completed,total=len(indices)))
                    params=deepcopy(GENERATION_DEFAULTS)
                    params.update(prompt=options['prompts'][index],negative_prompt=options['negative_prompt'],
                        width=options['width'],height=options['height'],steps=options['teacher_steps'],
                        cfg_scale=options['cfg_scale'],seed=options['seed']+index,
                        use_training_model=False,loras=[],controlnets=[],sampler='euler',
                        enable_block_swap=False,blocks_to_swap=0,unet_quantization='none',
                        text_encoder_quantization='none',attention_type='native',
                        qwen_image_21_kv_cache=False,fbcache_enable=False,use_torch_compile=False,nag_enable=False,
                        uncond_skip_layers=[],slg_layers=[],slg_scale=0.)
                    if architecture=='moss_image':
                        from api.param_defaults import MOSS_IMAGE_OPTIONS
                        params['moss_image_options']=dict(deepcopy(MOSS_IMAGE_OPTIONS),uncond_skip_layers=[],slg_layers=[],slg_scale=0.)
                    network.eval()
                    with capture(network,limit=options['examples_per_prompt'],
                            max_bytes=(options['max_cache_bytes'] if budget is None else budget)-byte_size(collected),
                            seed=options['seed']+index,cancelled=cancelled) as batch:
                        with torch.no_grad(),torch.autocast(device.type,dtype=dtype,enabled=dtype==torch.bfloat16):
                            generated=manager.generate_txt2img(params)
                        del generated
                    for row in batch:row['prompt']=index
                    collected.extend(batch)
        finally:
            if cast_hook is not None:cast_hook.remove()
            for p,flag in flags:p.requires_grad_(flag)
            for m,mode in modes:m.training=mode
        return collected

    def offload_conditioners():
        for key in ('text_encoder','vae'):
            module=components.get(key)
            if isinstance(module,torch.nn.Module):module.to('cpu')
        gc.collect();release_cache()

    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type=='cuda' else []):
            torch.manual_seed(options['seed'])
            original.to('cpu');release_cache()
            teacher=load_exact(original,architecture,source).eval().requires_grad_(False)
            if options['precision']=='fp32' or any(p.dtype==torch.float16 for p in teacher.parameters()):teacher.float()
            teacher.to(device)
            progress(dict(stage='teacher_trajectory',completed=0,total=len(options['prompts'])))
            rows=collect(teacher,list(range(len(options['prompts']))),'teacher_trajectory')
            if not rows:raise ValueError('Depth calibration captured no native model calls')
            # Samplers may offload the model; standalone fitting owns residency.
            offload_conditioners();teacher.to(device)
            with torch.no_grad():
                for row in rows:
                    check()
                    row['target']=prediction(call(teacher,move(row['args'],device),move(row['kwargs'],device))).detach().cpu()
            teacher.to('cpu');release_cache()
            student,plan=construct(teacher,architecture,{k:options.get(k,[]) for k in ('remove','insert','phase_regions','replace','multiscale_regions')})
            plan['recipe']={k:deepcopy(v) for k,v in options.items() if not k.startswith('_') and k not in
                            ('model_path','output_name','output_directory','resume_optimizer','resume_ema','resume_state')}
            student.to(device)
            if (plan['removed'] or plan.get('replaced') or plan.get('multiscale_regions')) and (options['local_updates'] or options['compensation']=='linear_fold'):teacher.to(device)
            if hasattr(student,'enable_gradient_checkpointing'):
                student.enable_gradient_checkpointing()
            elif hasattr(student,'gradient_checkpointing'):
                student.gradient_checkpointing=True
            fit_count=len(options['prompts'])-options['holdout_prompts']
            training=[r for r in rows if r['prompt']<fit_count]
            holdout=[r for r in rows if r['prompt']>=fit_count]

            def sampled_states(network,indices,stage):
                teacher.to('cpu');release_cache()
                extra=collect(network,indices,stage,options['max_cache_bytes']-byte_size(rows))
                offload_conditioners();network.to('cpu');release_cache();teacher.to(device)
                with torch.no_grad():
                    for row in extra:
                        check()
                        row['target']=prediction(call(teacher,move(row['args'],device),move(row['kwargs'],device))).detach().cpu()
                teacher.to('cpu');release_cache();network.to(device)
                return extra

            def rollouts(network):
                return sampled_states(network,list(range(fit_count)),'student_trajectory')

            def phase_start(phase):
                if phase!='local':teacher.to('cpu');release_cache()

            fit(teacher,student,plan,training,holdout,options,call,progress=progress,cancelled=cancelled,phase_start=phase_start,
                rollout_provider=rollouts if options['student_rollouts'] else None)
            own_holdout=sampled_states(student,list(range(fit_count,len(options['prompts']))),'holdout_generation')
            plan['metrics']['student_holdout_trajectory']=evaluate(student,own_holdout,call)
            _accept(plan['metrics']['student_holdout_trajectory'],options)
            own_holdout.clear()
            check()
            progress(dict(stage='saving',completed=0,total=1))
            teacher.to('cpu');student.to('cpu');release_cache()
            stem=options['output_name'] if source['package'] else Path(options['output_name']).stem
            writer=sidecar_writer(options,plan,student,stem,source=source,teacher=teacher)
            result=publish(student,teacher,source,plan,options['output_name'],cancelled=cancelled,sidecars=writer,
                           output_directory=options['output_directory'],register_staging=register_staging)
            upsert(ledger_path(),identifier,state='retained',
                   reason='Published candidate; retain for owner generation review and any requested continuation')
            return result
    finally:
        rows.clear()
        for network in (student,teacher):
            if network is not None:network.zero_grad(set_to_none=True);network.to('cpu')
        del student,teacher
        for m,n,placement in original_devices:
            p=m._parameters[n]
            if p.device!=placement:p.data=p.data.to(placement)
        for m,n,placement in original_buffers:
            if m._buffers[n].device!=placement:m._buffers[n]=m._buffers[n].to(placement)
        for m,mode in training_modes:m.training=mode
        gc.collect();release_cache()
        if not output.exists():
            upsert(ledger_path(),identifier,state='retained',reason='No candidate published; retain the registration for failure/cancellation review')
        refresh(ledger_path(),[identifier])
        if staging_identifier in inventory.read(ledger_path())['entries']:
            upsert(ledger_path(),staging_identifier,state='cleaned',reason='Transaction scratch was removed automatically; retain its zero-size receipt')
            refresh(ledger_path(),[staging_identifier])


def _run(gate,manager,job_id,options):
    from core.rewiring.fitting import InitializationCancelled
    result,error,terminal=None,None,'failed'

    def progress(event):
        with _lock:
            if _job and _job['job_id']==job_id:
                _job.update(event)
                if not _cancel.is_set():_job['state']='running'
    try:
        with manager._load_model_lock:
            result=execute(manager,options,progress,_cancel.is_set)
        terminal='completed'
        from api import routes
        routes._models_cache=None
    except InitializationCancelled:
        terminal='cancelled'
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
    finally:
        gate.__exit__(None,None,None)
        with _lock:
            if _job and _job['job_id']==job_id:
                _job.update(state=terminal,error=error,result=result,finished_at=time.time())
