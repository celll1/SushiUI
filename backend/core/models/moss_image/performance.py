"""Request-local MOSS timings; CUDA events are a standalone diagnostic opt-in."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_ACTIVE=ContextVar('moss_performance',default=None)
_ROLE=ContextVar('moss_performance_role',default=None)
_EVENTS=ContextVar('moss_performance_events',default=False)


@contextmanager
def cuda_event_profile(enabled=True):
    token=_EVENTS.set(bool(enabled))
    try:yield
    finally:_EVENTS.reset(token)


class Profile:
    def __init__(self,device,events=False):
        import torch
        self.device=torch.device(device)
        self.events=bool(events and self.device.type=='cuda')
        self.phases={};self.pending=[];self.handles=[];self.warnings=[]

    def note(self,error):
        text=type(error).__name__+': '+str(error)
        if text not in self.warnings:self.warnings.append(text)

    @contextmanager
    def phase(self,name,*,cuda=True):
        start_event=end_event=None
        if self.events and cuda:
            try:
                import torch
                with torch.cuda.device(self.device):
                    start_event=torch.cuda.Event(enable_timing=True)
                    end_event=torch.cuda.Event(enable_timing=True)
                    start_event.record()
            except Exception as error:self.note(error);start_event=None
        started=perf_counter()
        try:yield
        finally:
            elapsed=perf_counter()-started
            row=self.phases.setdefault(name,dict(calls=0,wall_seconds=0.,first_wall_seconds=elapsed,min_wall_seconds=elapsed,max_wall_seconds=elapsed))
            row['calls']+=1;row['wall_seconds']+=elapsed
            row['min_wall_seconds']=min(row['min_wall_seconds'],elapsed)
            row['max_wall_seconds']=max(row['max_wall_seconds'],elapsed)
            if start_event is not None:
                try:
                    import torch
                    with torch.cuda.device(self.device):end_event.record()
                    self.pending.append((row,start_event,end_event))
                except Exception as error:self.note(error)

    def watch(self,module,name):
        stack=[]
        def before(*args):
            if _ACTIVE.get() is not self:return
            role=_ROLE.get()
            context=self.phase(name if role is None else name+'.'+role)
            context.__enter__();stack.append(context)
        def after(*args):
            if _ACTIVE.get() is not self:return
            if stack:stack.pop().__exit__(None,None,None)
        self.handles.append(module.register_forward_pre_hook(before))
        self.handles.append(module.register_forward_hook(after,always_call=True))

    def finish(self,status):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        started=perf_counter()
        for row,begin,end in self.pending:
            try:
                end.synchronize()
                value=float(begin.elapsed_time(end))
                row.setdefault('first_cuda_ms',value)
                row['cuda_calls']=row.get('cuda_calls',0)+1
                row['cuda_ms']=row.get('cuda_ms',0.)+value
            except Exception as error:self.note(error)
        self.pending.clear()
        for row in self.phases.values():
            row['remaining_wall_seconds']=row['wall_seconds']-row['first_wall_seconds']
            row['mean_remaining_wall_seconds']=row['remaining_wall_seconds']/max(1,row['calls']-1)
            if 'cuda_ms' in row:row['remaining_cuda_ms']=row['cuda_ms']-row['first_cuda_ms']
        return dict(format='moss-performance-v1',status=status,clock='host_perf_counter',
            wall_semantics='inclusive host spans; asynchronous CUDA dispatch is not device duration; nested spans overlap',
            cuda_events=self.events,cuda_semantics='current-stream event elapsed including launch gaps/waits; auxiliary streams require dependencies; not kernel-only time',
            collection_wall_seconds=perf_counter()-started,phases=self.phases,warnings=self.warnings)


@contextmanager
def phase(name,*,cuda=True):
    profile=_ACTIVE.get()
    if profile is None:yield
    else:
        with profile.phase(name,cuda=cuda):yield


def timed(name,*,component=None,cuda=True):
    def decorate(function):
        @wraps(function)
        def wrapped(*args,**kwargs):
            label=name if component is None else name+'.'+str(args[component] if len(args)>component else kwargs['name'])
            with phase(label,cuda=cuda):return function(*args,**kwargs)
        return wrapped
    return decorate


def role_argument(function):
    @wraps(function)
    def wrapped(role,*args,**kwargs):
        token=_ROLE.set(role)
        try:return function(role,*args,**kwargs)
        finally:_ROLE.reset(token)
    return wrapped


def watch(module,name):
    profile=_ACTIVE.get()
    if profile is not None:profile.watch(module,name)


def generation_profile(function):
    @wraps(function)
    def wrapped(owner,params,*args,**kwargs):
        profile=Profile(owner.device,_EVENTS.get());token=_ACTIVE.set(profile)
        previous=params.get('moss_image_actual');status='failed'
        try:
            with profile.phase('generation.total',cuda=False):
                result=function(owner,params,*args,**kwargs)
            status='completed'
            return result
        finally:
            _ACTIVE.reset(token)
            report=profile.finish(status)
            actual=params.get('moss_image_actual')
            if isinstance(actual,dict) and actual is not previous:
                actual['performance']=report
                from core.inference.generation_timing import generation_timer
                for source,target in [('text.encode','text_encode'),('denoise','denoise'),('vae.final_decode','vae_decode')]:
                    if source in report['phases']:generation_timer.add(target,report['phases'][source]['wall_seconds'])
    return wrapped
