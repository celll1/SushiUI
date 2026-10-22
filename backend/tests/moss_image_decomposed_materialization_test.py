"""FP32 owned directions for DoRA/DoHa/DoKr over original packed MOSS sources."""
from copy import deepcopy
import json, shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from core.models.moss_image import relora_materialization as material
from moss_image_additive_materialization_test import owner, cold
from moss_image_relora_materialization_test import source, ROLES
from moss_image_control_training_test import dataset, train
from moss_image_schedule_free_test import same


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('role', list(ROLES))
@pytest.mark.parametrize('parent', [False, True])
@pytest.mark.parametrize('optimizer', ['adamw', 'adafactor'])
def test_owned_directions_update_exact_pending_resume_and_original_generation(tmp_path, algorithm, role, parent, optimizer):
    source(tmp_path, parent=parent)
    baseline = owner(tmp_path, tmp_path/'baseline'/'run', role, algorithm, optimizer=optimizer, decompose=True)
    record = baseline._moss_relora_materialization
    assert record['format'] == material.DECOMPOSED_FORMAT
    before = deepcopy(baseline.adapter.export_state_dict(baseline.lora_layers))
    frozen = {name: {key: value.clone() for key, value in getattr(baseline, name).state_dict().items()
                    if key not in {k for k, p in getattr(baseline, name).named_parameters() if p.requires_grad}}
              for name in ('transformer', 'text_encoder')}
    recipe = dict(total_steps=6, num_epochs=6, save_every_n_steps=2, multi_noise_timesteps=2,
                  gradient_accumulation_steps=3, optimizer_type=optimizer,
                  text_encoding_mode='onthefly_gpu' if ROLES[role][2] else 'swap_onthefly')
    data = dataset(tmp_path); train(baseline, data, **recipe)
    after = baseline.adapter.export_state_dict(baseline.lora_layers)
    assert any(not torch.equal(value, after[key]) for key, value in before.items() if key.endswith('dora_scale'))
    assert any(not torch.equal(value, after[key]) for key, value in before.items() if not key.endswith(('dora_scale', 'alpha')))
    for name, state in frozen.items():
        for key, value in state.items(): assert torch.equal(value, getattr(baseline, name).state_dict()[key]), key
    saved = baseline.output_dir/'run_step_000006.safetensors'
    same(load_file(str(saved)), after)
    with safe_open(str(saved), framework='pt', device='cpu') as handle: metadata = handle.metadata()
    assert material.read_record(metadata) == record and metadata['moss_relora_export'] == 'decomposed_fp32_v3'
    folder = tmp_path/'resumed'/'run'; folder.mkdir(parents=True)
    for path in baseline.output_dir.glob('run_step_000002*'): shutil.copy2(path, folder/path.name)
    resumed = owner(tmp_path, folder, role, algorithm, optimizer=optimizer, decompose=True, resume='latest')
    train(resumed, data, 'latest', **recipe)
    for name in ('transformer', 'text_encoder'): same(getattr(baseline, name).state_dict(), getattr(resumed, name).state_dict())
    same(baseline.optimizer.state_dict(), resumed.optimizer.state_dict()); same(baseline.ema_shadow, resumed.ema_shadow)
    cold(tmp_path, baseline, saved)


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('parent', [False, True])
def test_initializer_and_seed_independent_frozen_qwen_continuation(tmp_path, algorithm, parent):
    source(tmp_path, parent=parent); data = dataset(tmp_path)
    seed = owner(tmp_path, tmp_path/'seed', 'joint', algorithm, decompose=True)
    train(seed, data, total_steps=1, text_encoding_mode='onthefly_gpu')
    path = seed.output_dir/'seed_step_000001.safetensors'
    fresh = owner(tmp_path, tmp_path/'baseline'/'run', 'dit_bridge', algorithm, decompose=True, initial=path)
    frozen = deepcopy(fresh.text_encoder.state_dict()); assert fresh._moss_lora_frozen_text
    recipe = dict(total_steps=6, num_epochs=6, save_every_n_steps=2, multi_noise_timesteps=2, gradient_accumulation_steps=3)
    train(fresh, data, **recipe)
    folder = tmp_path/'resumed'/'run'; folder.mkdir(parents=True)
    for file in fresh.output_dir.glob('run_step_000002*'): shutil.copy2(file, folder/file.name)
    path.unlink()
    resumed = owner(tmp_path, folder, 'dit_bridge', algorithm, decompose=True, initial=path, resume='latest')
    train(resumed, data, 'latest', **recipe)
    same(frozen, resumed.text_encoder.state_dict())
    same(fresh.adapter.export_state_dict(fresh.lora_layers), resumed.adapter.export_state_dict(resumed.lora_layers))
    same(fresh.optimizer.state_dict(), resumed.optimizer.state_dict()); same(fresh.ema_shadow, resumed.ema_shadow)
    cold(tmp_path, resumed, resumed.output_dir/'run_step_000006.safetensors')


def session_parts(root, dtype=torch.float32):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.lora import component, make_session
    from core.models.moss_image.text_adapters import component as text_component
    parts = load_components(root/'base', torch_dtype=dtype)
    return parts, make_session(lambda value: value, lambda *a: None), component(parts['transformer']), text_component(parts['text_encoder'])


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('parent', [False, True])
def test_low_dtype_factors_windows_and_original_module_restore(tmp_path, algorithm, dtype, parent):
    from core.adapters.composite import CompositeAdapterLayer, count_adapter_wrapper_roots
    from core.models.moss_image.lora import flatten_to_key
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_materialized_generation_precision_test import run
    source(tmp_path, parent=parent)
    trainer = owner(tmp_path, tmp_path/'run', 'joint', algorithm, decompose=True)
    train(trainer, dataset(tmp_path), total_steps=2, text_encoding_mode='onthefly_gpu')
    path = trainer.output_dir/'run_step_000002.safetensors'; saved = load_file(str(path))
    parts, session, dit, text = session_parts(tmp_path, dtype)
    before = run(parts)
    state = {label: deepcopy(parts[label].state_dict()) for label in ('transformer', 'text_encoder')}
    pointers = {label: {name: id(module) for name, module in parts[label].named_modules()} for label in state}
    for strength in (1., -.5, 0.):
        try:
            load_session(session, [dict(path=str(path), strength=strength, step_range=[500, 1000])], parts['transformer'], dit, [text])
            for label in state:
                for name, layer in parts[label].named_modules():
                    if not isinstance(layer, CompositeAdapterLayer): continue
                    stem = flatten_to_key(('text_encoder.' if label == 'text_encoder' else '')+name)
                    for branch in layer.branches:
                        for key, value in branch.branch_tensors().items():
                            assert value.dtype == saved[stem+'.'+key].dtype and torch.equal(value, saved[stem+'.'+key])
            session.set_step(0, 4)
            for left, right in zip(before, run(parts)): assert torch.equal(left, right)
            session.set_step(3, 4)
            assert all(torch.isfinite(value).all() for value in run(parts))
        finally: session.release()
        for label, values in state.items():
            assert count_adapter_wrapper_roots(parts[label]) == 0
            assert pointers[label] == {name: id(module) for name, module in parts[label].named_modules()}
            same(values, parts[label].state_dict())
        for left, right in zip(before, run(parts)): assert torch.equal(left, right)


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('failure', ['legacy', 'additive', 'tag', 'merges', 'source', 'mixed', 'load', 'topology'])
def test_malformed_and_failed_generation_are_atomic(tmp_path, monkeypatch, algorithm, failure):
    from core.adapters import AdapterIncompatible
    from core.models.moss_image import topology_adapter
    source(tmp_path)
    trainer = owner(tmp_path, tmp_path/'run', 'joint', algorithm, decompose=True)
    path = tmp_path/'artifact.safetensors'; trainer.adapter.save_checkpoint(trainer.lora_layers, 0, 0, path)
    with safe_open(str(path), framework='pt', device='cpu') as handle: metadata = handle.metadata()
    values = load_file(str(path)); record = material.read_record(metadata)
    if failure in ('legacy', 'additive'):
        record['format'] = material.FORMAT if failure == 'legacy' else material.ADDITIVE_FORMAT
        metadata['moss_relora_export'] = material.export_tag(record)
    elif failure == 'tag': metadata['moss_relora_export'] = 'additive_fp32_v2'
    elif failure == 'merges': metadata['moss_relora_merges'] = '1'
    elif failure == 'source': record['source_sha256'] = '0'*64
    metadata['moss_relora_materialization'] = json.dumps(record)
    save_file(values, str(path), metadata=metadata)
    configs = [dict(path=str(path))]
    if failure == 'mixed':
        other = owner(tmp_path, tmp_path/'other', 'joint', algorithm)
        other_path = tmp_path/'other.safetensors'; other.adapter.save_checkpoint(other.lora_layers, 0, 0, other_path)
        configs.append(dict(path=str(other_path)))
    parts, session, dit, text = session_parts(tmp_path)
    before = {label: deepcopy(parts[label].state_dict()) for label in ('transformer', 'text_encoder')}
    pointers = {label: {name: id(module) for name, module in parts[label].named_modules()} for label in before}
    def failed(*a, **k): raise RuntimeError('injected generation failure')
    if failure == 'load': monkeypatch.setattr(session, 'load', failed)
    if failure == 'topology': monkeypatch.setattr(topology_adapter.TopologyTransaction, 'install', failed)
    with pytest.raises(RuntimeError if failure in ('load', 'topology') else AdapterIncompatible):
        topology_adapter.load_session(session, configs, parts['transformer'], dit, [text])
    session.release()
    for label, state in before.items():
        same(state, parts[label].state_dict())
        assert pointers[label] == {name: id(module) for name, module in parts[label].named_modules()}


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('role', ['bridge', 'text', 'joint'])
def test_public_create_edit_yaml(tmp_path, monkeypatch, algorithm, role):
    import moss_image_training_public_test as public
    source(tmp_path); monkeypatch.setattr(public, 'saved_components', lambda root: None)
    dit, bridge, text = ROLES[role]
    public.test_public_http_create_edit_and_yaml_preflight(tmp_path, monkeypatch, 'lora', algorithm=algorithm, decompose=True,
        extra_training_options=dict(weight_decompose=True, train_unet=dit, train_adapter=bridge, train_text_encoder=text,
            full_finetune_dequantize_int8_base=True, weight_dtype='fp32', training_dtype='fp32', lora_dtype='fp32', mixed_precision=False))


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('operation', ['txt2img', 'img2img', 'inpaint', 'outpaint'])
def test_production_operations_and_metadata(tmp_path, monkeypatch, algorithm, operation):
    import moss_image_materialized_generation_precision_test as shared
    source(tmp_path); trainer = owner(tmp_path, tmp_path/'run', 'joint', algorithm, decompose=True)
    train(trainer, dataset(tmp_path), total_steps=2, text_encoding_mode='onthefly_gpu')
    path = trainer.output_dir/'run_step_000002.safetensors'
    with safe_open(str(path), framework='pt', device='cpu') as handle: metadata = handle.metadata()
    monkeypatch.setattr(shared, 'trained', lambda *a: (path, metadata))
    shared.test_low_dtype_production_operations_and_context_windows(tmp_path, monkeypatch, 'lora', torch.bfloat16, operation)


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
def test_matching_stacks_reload_partial_unload_and_direction_collection(tmp_path, algorithm):
    import gc, weakref
    from core.models.moss_image.decomposed_materialization import FloatingDirection
    from core.models.moss_image.topology_adapter import load_session
    from moss_image_materialized_generation_precision_test import run
    source(tmp_path)
    trainer = owner(tmp_path, tmp_path/'run', 'joint', algorithm, decompose=True)
    train(trainer, dataset(tmp_path), total_steps=2, text_encoding_mode='onthefly_gpu')
    path = trainer.output_dir/'run_step_000002.safetensors'
    parts, session, dit, text = session_parts(tmp_path)
    before = {name: deepcopy(parts[name].state_dict()) for name in ('transformer', 'text_encoder')}
    load_session(session, [dict(path=str(path), strength=.1)], parts['transformer'], dit, [text])
    expected = run(parts)
    load_session(session, [dict(path=str(path), strength=.3), dict(path=str(path), strength=-.2)], parts['transformer'], dit, [text])
    references = [weakref.ref(module) for name in before for module in parts[name].modules() if isinstance(module, FloatingDirection)]
    assert references
    for left, right in zip(expected, run(parts)): torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
    session.unload([text]); same(before['text_encoder'], parts['text_encoder'].state_dict())
    assert any(isinstance(module, FloatingDirection) for module in parts['transformer'].modules())
    session.release()
    for name, state in before.items(): same(state, parts[name].state_dict())
    gc.collect(); assert all(reference() is None for reference in references)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_direction_dtype_moves_preserve_fp32_storage_and_scale(tmp_path, dtype):
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.decomposed_materialization import FloatingDirection
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    source(tmp_path)
    parts = load_components(tmp_path/'base', torch_dtype=torch.float32)
    packed = next(layer for layer in parts['transformer'].modules() if isinstance(layer, ConvRotInt8Linear))
    direction = FloatingDirection(packed, lambda: True)
    weight = direction.weight.detach().clone(); scale = packed.weight_scale.clone()
    direction.to(dtype=dtype)
    assert direction.weight.dtype == torch.float32 and torch.equal(weight, direction.weight)
    assert packed.weight_scale.dtype == torch.float32 and torch.equal(scale, packed.weight_scale)
    assert direction.bias is None or direction.bias.dtype == torch.float32
    value = torch.randn(2, packed.in_features, dtype=dtype)
    torch.testing.assert_close(direction(value), torch.nn.functional.linear(value.float(), weight, direction.bias).to(dtype), atol=0, rtol=0)


@pytest.mark.parametrize('algorithm', ['lora', 'loha', 'lokr'])
@pytest.mark.parametrize('failure', ['cancel', 'encode'])
def test_production_failure_restores_execution_and_directions(tmp_path, monkeypatch, algorithm, failure):
    import moss_image_materialized_generation_precision_test as shared
    source(tmp_path); trainer = owner(tmp_path, tmp_path/'run', 'text', algorithm, decompose=True)
    train(trainer, dataset(tmp_path), total_steps=2, text_encoding_mode='onthefly_gpu')
    path = trainer.output_dir/'run_step_000002.safetensors'
    with safe_open(str(path), framework='pt', device='cpu') as handle: metadata = handle.metadata()
    monkeypatch.setattr(shared, 'trained', lambda *a: (path, metadata))
    shared.test_low_dtype_failure_restores_execution_only_targets(tmp_path, monkeypatch, 'lora', torch.bfloat16, failure)


@pytest.mark.parametrize('parent', [False, True])
@pytest.mark.parametrize('both', [False, True])
def test_lokr_factorized_direction_options(tmp_path, parent, both):
    source(tmp_path, parent=parent)
    trainer = owner(tmp_path, tmp_path/'run', 'joint', 'lokr', decompose=True, options=dict(factor=4, decompose_both=both))
    train(trainer, dataset(tmp_path), total_steps=2, text_encoding_mode='onthefly_gpu')
    cold(tmp_path, trainer, trainer.output_dir/'run_step_000002.safetensors')
