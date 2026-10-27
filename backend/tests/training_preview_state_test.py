"""Preview state placement survives staged state replacement and failures."""
from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

from core.training.preview_state import preserve_preview_optimizer_devices


@pytest.mark.parametrize('fail', [False, True])
def test_restores_named_nested_state_devices_without_changing_values(fail):
    parameter=torch.nn.Parameter(torch.ones(1))
    Pair=namedtuple('Pair','moment size')
    state={'step':torch.tensor(2.),'nested':[Pair(torch.arange(3.),torch.Size([1,3]))]}
    trainer=SimpleNamespace(optimizer=SimpleNamespace(state={parameter:state}))
    @preserve_preview_optimizer_devices
    def sample(owner):
        owner.optimizer.state[parameter]={'step':state['step'].clone(),
            'nested':[Pair(state['nested'][0].moment.clone(),torch.Size([1,3]))]}
        if fail:raise ValueError('original preview error')
        return 'sample'
    if fail:
        with pytest.raises(ValueError,match='original preview error'):sample(trainer)
    else:assert sample(trainer)=='sample'
    actual=trainer.optimizer.state[parameter]
    assert actual['step'].device==state['step'].device
    assert torch.equal(actual['step'],state['step'])
    assert isinstance(actual['nested'][0],Pair)
    assert isinstance(actual['nested'][0].size,torch.Size)
    assert torch.equal(actual['nested'][0].moment,state['nested'][0].moment)


def test_changed_optimizer_owner_is_refused():
    parameter=torch.nn.Parameter(torch.ones(1))
    trainer=SimpleNamespace(optimizer=SimpleNamespace(state={parameter:{'step':torch.tensor(1.)}}))
    @preserve_preview_optimizer_devices
    def sample(owner):owner.optimizer.state.clear()
    with pytest.raises(RuntimeError,match='ownership'):sample(trainer)
