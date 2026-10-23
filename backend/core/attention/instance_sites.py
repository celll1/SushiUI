"""Temporary per-instance declarations for stock LTX video processors."""
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
from types import FunctionType, MethodType

from .contracts import AttentionMode
from .sparse import try_sparse

_PREFIX = ContextVar("sparse_joint_prefix", default=None)
_PREFIX_STACK = ContextVar("sparse_joint_prefix_stack", default=())


def joint_prefix():
    return _PREFIX.get()



class _VideoProcessor:
    def __init__(self, original, layer):
        self.original = original
        function = type(original).__call__
        dense = function.__globals__["dispatch_attention_fn"]
        def dispatch(q, k, v, **kwargs):
            if kwargs.get("parallel_config") is not None:
                return dense(q, k, v, **kwargs)
            output = try_sparse(q, k, v, site="spatial", exact=(0, 0), layer=layer,
                backend="native", mode=AttentionMode.INFERENCE, mask=kwargs.get("attn_mask"),
                causal=kwargs.get("is_causal", False), dropout=kwargs.get("dropout_p", 0),
                scale=kwargs.get("scale"))
            return dense(q, k, v, **kwargs) if output is None else output
        namespace = dict(function.__globals__, dispatch_attention_fn=dispatch)
        routed = FunctionType(function.__code__, namespace, function.__name__,
            function.__defaults__, function.__closure__)
        routed.__kwdefaults__ = function.__kwdefaults__
        self.routed = MethodType(routed, original)

    def __call__(self, *args, **kwargs):
        context = kwargs.get("encoder_hidden_states", args[2] if len(args) > 2 else None)
        return self.original(*args, **kwargs) if context is not None else self.routed(*args, **kwargs)


@contextmanager
def declared_instance_sites(owner, state):
    originals = []
    hooks = []
    try:
        if getattr(owner, "is_flux2_model", False):
            root = (getattr(owner, "flux2_components", None) or {}).get("transformer")
            if root is not None:
                signature = inspect.signature(root.forward)
                def before(module, args, kwargs):
                    try:
                        bound = signature.bind_partial(*args, **kwargs)
                        context = bound.arguments.get("encoder_hidden_states")
                    except TypeError:
                        context = None
                    length = None if context is None else context.shape[1]
                    token = _PREFIX.set(length)
                    _PREFIX_STACK.set((*_PREFIX_STACK.get(), token))
                def after(module, args, kwargs, result):
                    stack = _PREFIX_STACK.get()
                    if stack:
                        _PREFIX_STACK.set(stack[:-1])
                        _PREFIX.reset(stack[-1])
                hooks.append(root.register_forward_pre_hook(before, with_kwargs=True))
                hooks.append(root.register_forward_hook(after, with_kwargs=True, always_call=True))
        if getattr(owner, "is_ltx2_model", False):
            from diffusers.models.transformers.transformer_ltx2 import LTX2AudioVideoAttnProcessor
            root = owner._ltx2_lora_transformer()
            for layer, block in enumerate(getattr(root, "transformer_blocks", ())):
                module = block.attn1
                original = module.processor
                if type(original) is LTX2AudioVideoAttnProcessor:
                    proxy = _VideoProcessor(original, layer)
                    module.set_processor(proxy)
                    originals.append((module, original, proxy))
        yield
    finally:
        for hook in reversed(hooks):
            hook.remove()
        for module, original, proxy in reversed(originals):
            if module.processor is proxy:
                module.set_processor(original)
            else:
                state["calls"]["processor_replaced_during_request"] += 1
