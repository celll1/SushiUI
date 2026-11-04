"""CNN fusion must preserve forward casts, native gradients and owner lifetime."""
from contextlib import nullcontext
from copy import deepcopy
import os

import pytest
import torch

from core.rewiring import pointwise as P


def inputs(kind, dtype, *, channels_last=False):
    generator = torch.Generator().manual_seed(915)
    shapes = {'condition': [(2, 5, 8, 12), (2, 5, 4, 6), (2, 5, 1, 1)],
              'detail': [(2, 5, 8, 12), (2, 5, 4, 6)],
              'difference': [(2, 5, 8, 12), (2, 5, 8, 12)]}[kind]
    values = [torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype) for shape in shapes]
    if channels_last:
        values = [value.contiguous(memory_format=torch.channels_last) for value in values]
    values = [value.requires_grad_() for value in values]
    tail = (.01,) if kind == 'condition' else (dtype,) if kind == 'difference' else ()
    return values, tail


def compare(kind, dtype, channels_last=False, *, physical=False):
    left, tail = inputs(kind, dtype, channels_last=channels_last)
    right = [value.detach().clone().requires_grad_() for value in left]
    expected = P.FUNCTIONS[kind](*left, *tail)
    record = {}
    with P.fusion_scope(record, device_types=('cpu',)):
        actual = P._dispatch(kind, *right, *tail)
    assert record.get('rewiring_calls') == 1 and not record.get('rewiring_failed'), record
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.stride() == expected.stride()
    gradient = torch.linspace(-1, 1, actual.numel()).reshape(actual.shape).to(dtype)
    actual.backward(gradient); expected.backward(gradient)
    for value, reference in zip(right, left):
        torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)
    return record


@pytest.mark.parametrize('kind', P.FUNCTIONS)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize('channels_last', [False, True])
def test_forward_rules_and_native_gradients(monkeypatch, kind, dtype, channels_last):
    monkeypatch.setattr(P, '_compiled', lambda kind: P.FUNCTIONS[kind])
    compare(kind, dtype, channels_last)


@pytest.mark.parametrize('kind', P.FUNCTIONS)
def test_backward_saves_no_tensor_storage(monkeypatch, kind):
    monkeypatch.setattr(P, '_compiled', lambda kind: P.FUNCTIONS[kind])
    values, tail = inputs(kind, torch.float32)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda value: saved.append(value) or value, lambda value: value), \
            P.fusion_scope({}, device_types=('cpu',)):
        result = P._dispatch(kind, *values, *tail)
    result.sum().backward()
    assert saved == []


def test_default_and_nested_scopes_do_not_leak(monkeypatch):
    monkeypatch.setattr(P, '_compiled', lambda kind: pytest.fail('inactive fusion compiled'))
    values, tail = inputs('condition', torch.float32)
    with P.fusion_scope({}):
        P.condition(*values, *tail)
    with P.fusion_scope({}, device_types=('cpu',)):
        with P.fusion_scope(None):
            P.condition(*values, *tail)
    P.condition(*values, *tail)
    assert P._ACTIVE.get() is None


def test_compiler_failure_is_sticky_but_cuda_errors_propagate(monkeypatch):
    calls = []
    def unavailable(kind):
        calls.append(kind)
        raise RuntimeError('compiler unavailable')
    monkeypatch.setattr(P, '_compiled', unavailable)
    values, tail = inputs('condition', torch.float32)
    record = {}
    with P.fusion_scope(record, device_types=('cpu',)):
        for _ in range(2):
            result = P.condition(*values, *tail)
            torch.testing.assert_close(result, P._condition(*values, *tail), rtol=0, atol=0)
    assert calls == ['condition'] and 'compiler unavailable' in record['rewiring_failed']['condition']
    def oom(kind): raise torch.OutOfMemoryError('CUDA out of memory')
    monkeypatch.setattr(P, '_compiled', oom)
    with P.fusion_scope({}, device_types=('cpu',)), pytest.raises(torch.OutOfMemoryError):
        P.condition(*values, *tail)


def test_existing_whole_module_compilers_keep_the_pure_math(monkeypatch):
    from core.rewiring.multiscale import FineResNet
    monkeypatch.setattr(P, '_compiled', lambda kind: pytest.fail('nested compiler'))
    torch.manual_seed(49)
    reference = FineResNet(12, 8)
    current = deepcopy(reference)
    arguments = (torch.randn(2, 8, 8, 12), torch.randn(2, 12, 4, 6), torch.randn(2, 12))
    execute = torch.compile(current, backend='aot_eager', fullgraph=True)
    actual, expected = execute(*arguments), reference(*arguments)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward(); expected.square().mean().backward()
    for value, original in zip(current.parameters(), reference.parameters()):
        torch.testing.assert_close(value.grad, original.grad, rtol=0, atol=0)


@pytest.mark.parametrize('checkpointed', [False, True])
def test_real_cnn_checkpoint_and_offload_preserve_all_gradients(monkeypatch, checkpointed):
    from core.rewiring.multiscale import DetailStage
    monkeypatch.setattr(P, '_compiled', lambda kind: P.FUNCTIONS[kind])
    torch.manual_seed(338)
    reference = DetailStage(dict(start_block=6, end_block=8), 12, 8)
    for name, value in reference.named_parameters():
        if name.endswith(('conv2.weight', 'feedback.weight')): torch.nn.init.normal_(value, std=.03)
    current = deepcopy(reference)
    source = torch.randn(2, 96, 12)
    hidden = torch.randn(2, 24, 12)
    condition = torch.randn(2, 12)
    outputs = []
    for module, record in ((reference, None), (current, {})):
        with P.fusion_scope(record, device_types=('cpu',)), torch.autograd.graph.save_on_cpu():
            fine = module.encode(source, hidden, 8, 12)
            initial = fine
            for index in (6, 7):
                hidden_step = module.down(index, hidden, fine, checkpoint=checkpointed)
                fine = module.step(index, fine, hidden_step, condition, checkpoint=checkpointed)
            result = module.decode(initial, fine)
            result.square().mean().backward()
        outputs.append(result)
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    assert list(current.state_dict()) == list(reference.state_dict())
    for (name, value), (_, expected) in zip(current.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(value.grad, expected.grad, rtol=0, atol=0, msg=name)


@pytest.mark.skipif(os.environ.get('SUSHIUI_ANIMA_CPU_INDUCTOR') != '1', reason='explicit CPU C++ compiler gate')
@pytest.mark.parametrize('kind,dtype', [
    (kind, dtype) if (kind, dtype) != ('condition', torch.bfloat16) else
    pytest.param(kind, dtype, marks=pytest.mark.xfail(
        condition=torch.__version__.startswith('2.10.'), raises=AssertionError, strict=True,
        reason='PyTorch 2.10 CPU BF16 scalar precision emulation differs; production dispatch is CUDA-only'))
    for kind in P.FUNCTIONS for dtype in (torch.float32, torch.bfloat16)
])
def test_physical_cpu_inductor(kind, dtype):
    from torch._inductor import config
    from torch._inductor import metrics
    before = metrics.generated_kernel_count
    # Installed 2.10 CPU vector codegen rejects BF16 precision-emulation casts.
    options = {'cpp.simdlen': 1} if dtype == torch.bfloat16 else {}
    with config.patch(options):
        compare(kind, dtype, physical=True)
    assert metrics.generated_kernel_count > before
