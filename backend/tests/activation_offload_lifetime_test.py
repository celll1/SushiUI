"""Saved-copy ownership ends with autograd, independently of dedup-cache cycles."""
import gc
import weakref

import pytest
import torch

from core.memory_management import activation_dispatcher as offload


@pytest.mark.parametrize('backward_inside',[False,True])
def test_completed_offload_releases_cache_while_source_stays_live(monkeypatch,backward_inside):
    monkeypatch.setattr(offload,'_offload_eligible',lambda value,*args:value.is_floating_point() and not value.is_leaf)
    original_empty=torch.empty
    copies=[]
    def empty(*args,**kwargs):
        value=original_empty(*args,**kwargs)
        if kwargs.get('device')=='cpu':copies.append(weakref.ref(value))
        return value
    monkeypatch.setattr(torch,'empty',empty)
    source=torch.linspace(-.5,.5,32,requires_grad=True)
    retained=source.sin()
    was_enabled=gc.isenabled()
    gc.disable()
    try:
        with offload.offload_activations(True,threshold_bytes=1):
            loss=retained.square().sum()
            if backward_inside:loss.backward()
        if not backward_inside:loss.backward()
        del loss
        torch.testing.assert_close(source.grad,2*retained.detach()*source.detach().cos())
        assert copies and all(ref() is None for ref in copies)
        assert retained.grad_fn is not None
    finally:
        if was_enabled:gc.enable()
