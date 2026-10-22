"""Architecture leases cover one forward/backward attempt, before OOM recovery."""
from functools import wraps


def architecture_execution_context(function):
    @wraps(function)
    def execute(trainer,*args,**kwargs):
        context=getattr(getattr(trainer,'arch',None),'forward_backward_context',None)
        if context is None:return function(trainer,*args,**kwargs)
        with context(trainer):return function(trainer,*args,**kwargs)
    return execute
