"""Original-source v3 generation across CPU-simulated streaming and real AOT."""
from copy import deepcopy
import numpy as np
import pytest
import torch
from core.models.moss_image.loader import load_components
from moss_image_relora_materialization_test import source
from moss_image_additive_materialization_test import owner
from moss_image_control_training_test import dataset, train
from moss_image_generation_offload_test import cpu_transfers, request, generate, assert_restored


@pytest.mark.parametrize('family', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('parent', [False, True])
@pytest.mark.parametrize('operation', ['txt', 'img', 'mask', 'out'])
@pytest.mark.parametrize('compiled', [False, True])
def test_v3_generation_streaming_compile_windows_and_restore(tmp_path, monkeypatch, family, parent, operation, compiled):
    cpu_transfers(monkeypatch)
    source(tmp_path, parent=parent)
    trainer = owner(tmp_path, tmp_path/'run', 'joint', family, decompose=True)
    train(trainer, dataset(tmp_path), total_steps=2, text_encoding_mode='onthefly_gpu')
    path = trainer.output_dir/'run_step_000002.safetensors'
    parts = load_components(tmp_path/'base', torch_dtype=torch.float32)
    from core.pipeline import DiffusionPipelineManager
    manager = DiffusionPipelineManager(); manager.device = 'cuda'
    manager._install_moss_image(parts, model_id='v3-streamed', source_type='checkpoint', source=str(tmp_path/'base'))
    model = parts['transformer']
    state = {label: deepcopy(parts[label].state_dict()) for label in ('transformer', 'text_encoder')}
    pointers = {label: {name: id(layer) for name, layer in parts[label].named_modules()} for label in state}
    hooks = [(len(layer._forward_pre_hooks), len(layer._forward_hooks)) for layer in model.layers]
    extra = dict(loras=[dict(path=str(path), strength=.7, step_range=[250, 750])], steps=4, seed=71, ancestral_seed=71)
    expected_steps = []; actual_steps = []
    expected = generate(manager, operation, request(operation, extra, enabled=False, pinned=False), progress_callback=lambda *event: expected_steps.append(event[2].cpu().clone()))
    graphs = []
    if compiled:
        from moss_image_compile_test import backend
        graphs, calls = backend(monkeypatch)
    values = request(operation, dict(extra, use_torch_compile=compiled), enabled=True, pinned=False)
    actual = generate(manager, operation, values, progress_callback=lambda *event: actual_steps.append(event[2].cpu().clone()))
    assert len(expected_steps) == len(actual_steps) and expected_steps
    for left, right in zip(expected_steps, actual_steps): torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
    for left, right in zip(expected, actual): assert np.abs(np.asarray(left, dtype=np.int16)-np.asarray(right, dtype=np.int16)).max() <= 1
    assert values['moss_image_actual']['block_swap']['transfers']['h2d_bytes'] > 0
    assert values['moss_image_actual']['adapter_materialization'][0]['format'] == 'owned-convrot-fp32-decomposed-v3'
    if compiled:
        report = values['moss_image_actual']['torch_compile']
        assert graphs and calls and report['applied']
        assert all(row['status'] == 'executed' for row in report['blocks'].values())
    assert_restored(manager, state['transformer'], hooks)
    for label, snapshot in state.items():
        assert pointers[label] == {name: id(layer) for name, layer in parts[label].named_modules()}
        for key, value in snapshot.items(): assert torch.equal(value, parts[label].state_dict()[key]), key
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('family', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('parent', [False, True])
def test_direction_storage_and_collection_after_compiled_generation(tmp_path, monkeypatch, family, parent):
    import gc, sys, weakref
    import core.memory_management.frozen_module_offload_conductor as offload
    import moss_image_compile_test as compiler
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.moss_image.decomposed_materialization import FloatingDirection
    from core.adapters.layers import DoRALinearLayer
    references = []; coverage = []; recorded_graphs = []
    initialize = FloatingDirection.__init__
    def created(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        references.extend((weakref.ref(self), weakref.ref(self.weight)))
    monkeypatch.setattr(FloatingDirection, '__init__', created)
    add = offload._FrozenBundleStore.add
    def captured(store, key, tensors):
        add(store, key, tensors)
        expected = {id(tensor) for owner, name, tensor in tensors}
        assert expected <= store.managed_tensor_ids
        directions = {id(tensor) for owner, name, tensor in tensors if isinstance(owner, FloatingDirection) and name == 'weight'}
        packed = {id(tensor) for owner, name, tensor in tensors if isinstance(owner, ConvRotInt8Linear) and name == 'weight'}
        magnitudes = {id(tensor) for owner, name, tensor in tensors if isinstance(owner, DoRALinearLayer) and name == 'dora_scale'}
        coverage.append((len(directions), len(packed), len(magnitudes)))
    monkeypatch.setattr(offload._FrozenBundleStore, 'add', captured)
    backend = compiler.backend
    def captured_backend(patch):
        graphs, calls = backend(patch)
        recorded_graphs.append(graphs)
        return graphs, calls
    monkeypatch.setattr(compiler, 'backend', captured_backend)
    if parent:
        native_load = load_components
        monkeypatch.setattr(sys.modules[__name__], 'load_components', lambda *a, **k: native_load(*a, **dict(k, torch_dtype=torch.bfloat16)))
    test_v3_generation_streaming_compile_windows_and_restore(tmp_path, monkeypatch, family, parent, 'txt', True)
    assert coverage and all(directions and packed and magnitudes for directions, packed, magnitudes in coverage)
    assert references
    for graphs in recorded_graphs: graphs.clear()
    gc.collect()
    assert all(reference() is None for reference in references)
