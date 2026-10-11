"""Request-scoped block compilation keeps sampler and transfer ownership eager."""
from contextlib import contextmanager
from types import FunctionType,MethodType
import torch
from api.param_defaults import GENERATION_DEFAULTS
from core.training.compile_rng import capture,restore
from .training_memory import block_layers

_MISSING=object()


def validate(params):
    enabled=params.get("use_torch_compile",GENERATION_DEFAULTS["use_torch_compile"])
    if type(enabled) is not bool:raise ValueError("Iris use_torch_compile requires a boolean")
    return enabled


def isolated_forward(original):
    fn=original.__func__ if isinstance(original,MethodType) else original
    if not isinstance(fn,FunctionType):return original
    # Dynamo's shared-frame limit must not discard later blocks or requests.
    isolated=FunctionType(fn.__code__.replace(),fn.__globals__,fn.__name__,fn.__defaults__,fn.__closure__)
    isolated.__kwdefaults__=fn.__kwdefaults__
    isolated.__dict__.update(fn.__dict__)
    isolated.__qualname__=fn.__qualname__
    return MethodType(isolated,original.__self__) if isinstance(original,MethodType) else isolated


@contextmanager
def generation_compile(model,params,device,*,warn,cancelled=None):
    if not validate(params):
        yield
        return
    def check_cancel():
        if cancelled is not None and cancelled():
            from .runtime import IrisCancelled
            raise IrisCancelled("Iris generation cancelled")
    snapshots=[]
    disabled=False
    def fallback(error):
        nonlocal disabled
        if disabled:return
        disabled=True
        warn(f"Iris block compilation failed ({type(error).__name__}: {str(error)[:200]}). Sampling continues eager for this request.",
            "iris_compile_fallback")
    try:
        for block in block_layers(model):
            check_cancel()
            previous=block.__dict__.get("forward",_MISSING)
            original=block.forward
            saved=capture(device)
            try:
                # Transfer slots and scheduled adapters may reuse storage between calls.
                compiled=torch.compile(isolated_forward(original),dynamic=None,options={"triton.cudagraphs":False})
            except Exception as error:
                check_cancel()
                fallback(error)
                break
            finally:restore(saved,device)
            def forward(*args,_original=original,_compiled=compiled,**kwargs):
                check_cancel()
                if disabled:return _original(*args,**kwargs)
                saved=capture(device)
                try:
                    result=_compiled(*args,**kwargs)
                    check_cancel()
                    return result
                except Exception as error:
                    if not isinstance(error,torch._dynamo.exc.TorchDynamoException):raise
                    restore(saved,device)
                    check_cancel()
                    fallback(error)
                    return _original(*args,**kwargs)
            snapshots.append((block,previous))
            block.forward=forward
        yield
    finally:
        for block,previous in reversed(snapshots):
            if previous is _MISSING:block.__dict__.pop("forward",None)
            else:block.forward=previous
