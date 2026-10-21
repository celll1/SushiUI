"""Frozen Qwen inheritance over additive FP32 materialization."""
from copy import deepcopy
import shutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from core.models.moss_image.lora_frozen_text import UPDATE, PAYLOAD, validate
from core.models.moss_image.control_text import PREFIX
from moss_image_additive_materialization_test import owner, cold
from moss_image_relora_materialization_test import source
from moss_image_control_training_test import dataset, train
from moss_image_lora_frozen_text_test import encoded
from moss_image_schedule_free_test import same


def inherited(root, algorithm, parent):
    source(root, parent=parent)
    seed = owner(root, root/'seed', 'joint', algorithm)
    train(seed, dataset(root), total_steps=1, text_encoding_mode='onthefly_gpu')
    return seed.output_dir/f'{seed.run_name}_step_000001.safetensors'


@pytest.mark.parametrize('algorithm', ['loha', 'lokr'])
@pytest.mark.parametrize('parent', [False, True])
@pytest.mark.parametrize('mode', ['onthefly_gpu', 'swap_onthefly', 'cpu_prefetch', 'pre_encoded_cache'])
def test_additive_frozen_text_cache_ownership_and_original_generation(tmp_path, monkeypatch, algorithm, parent, mode):
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache, 'get_cache_base_dir', lambda: str(tmp_path/'cache'))
    path = inherited(tmp_path, algorithm, parent)
    fresh = owner(tmp_path, tmp_path/'new', 'dit_bridge', algorithm, initial=path)
    plain = owner(tmp_path, tmp_path/'plain', 'dit_bridge', algorithm)
    expected = encoded(fresh)
    assert not torch.equal(expected, encoded(plain))
    assert fresh._text_cache_key('a cat') != plain._text_cache_key('a cat')
    assert fresh._moss_lora_frozen_text and fresh._moss_frozen_text_materialized
    assert not fresh.train_text_encoder and not any(p.requires_grad for p in fresh.text_encoder.parameters())
    assert all(group['component'] != 'text_encoder' for group in fresh.setup_trainable_parameters())
    record = fresh._moss_relora_materialization
    assert any(key.startswith('text_encoder.') for key in record['targets'])
    frozen = deepcopy(fresh.text_encoder.state_dict())
    before = deepcopy(fresh.adapter.export_state_dict(fresh.lora_layers))
    train(fresh, dataset(tmp_path), total_steps=2, text_encoding_mode=mode)
    assert fresh._text_encoding_mode == mode
    assert any(not torch.equal(value, fresh.adapter.export_state_dict(fresh.lora_layers)[key])
               for key, value in before.items() if not key.startswith(PREFIX))
    for key, value in frozen.items(): assert torch.equal(value, fresh.text_encoder.state_dict()[key])
    torch.testing.assert_close(encoded(fresh), expected, atol=0, rtol=0)
    saved = fresh.output_dir/f'{fresh.run_name}_step_000002.safetensors'
    with safe_open(str(saved), framework='pt', device='cpu') as handle: metadata = handle.metadata()
    values = load_file(str(saved)); validate(values, metadata)
    assert metadata[UPDATE] == 'frozen' and metadata[PAYLOAD]
    original = load_file(str(path))
    assert all(torch.equal(value, original[key]) for key, value in values.items() if key.startswith(PREFIX))
    same(load_file(str(saved)), fresh.adapter.export_state_dict(fresh.lora_layers))
    cold(tmp_path, fresh, saved)
    if mode == 'pre_encoded_cache': assert any((tmp_path/'cache').rglob(fresh._text_cache_key('a cat')+'*.pt'))


@pytest.mark.parametrize('algorithm', ['loha', 'lokr'])
@pytest.mark.parametrize('parent', [False, True])
@pytest.mark.parametrize('optimizer', ['adamw', 'adafactor'])
def test_additive_frozen_pending_resume_without_initializer(tmp_path, algorithm, parent, optimizer):
    path = inherited(tmp_path, algorithm, parent)
    baseline = owner(tmp_path, tmp_path/'baseline'/'run', 'dit_bridge', algorithm, initial=path, optimizer=optimizer)
    signature = baseline._text_conditioner_cache_signature
    frozen = deepcopy(baseline.text_encoder.state_dict())
    recipe = dict(total_steps=6, num_epochs=6, save_every_n_steps=2, optimizer_type=optimizer,
                  multi_noise_timesteps=2, gradient_accumulation_steps=3)
    data = dataset(tmp_path); train(baseline, data, **recipe)
    folder = tmp_path/'resumed'/'run'; folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('run_step_000002*'): shutil.copy2(file, folder/file.name)
    path.unlink()
    resumed = owner(tmp_path, folder, 'dit_bridge', algorithm, initial=path, optimizer=optimizer, resume='latest')
    assert resumed._text_conditioner_cache_signature == signature
    assert resumed._moss_lora_frozen_text and resumed._moss_frozen_text_materialized
    train(resumed, data, 'latest', **recipe)
    assert baseline._optimizer_update_step == resumed._optimizer_update_step == 2
    for name in ('transformer', 'text_encoder'):
        same(getattr(baseline, name).state_dict(), getattr(resumed, name).state_dict())
    same(baseline.optimizer.state_dict(), resumed.optimizer.state_dict())
    same(baseline.ema_shadow, resumed.ema_shadow)
    for key, value in frozen.items(): assert torch.equal(value, resumed.text_encoder.state_dict()[key])
    saved = resumed.output_dir/f'{resumed.run_name}_step_000006.safetensors'
    same(load_file(str(saved)), resumed.adapter.export_state_dict(resumed.lora_layers))
    cold(tmp_path, resumed, saved)
