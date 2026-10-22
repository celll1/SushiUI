"""Real Full semantic state admission before RNG and optimizer restoration."""
from copy import deepcopy
import hashlib
import json
import random
from types import SimpleNamespace

import pytest
import torch

from iris_3b_full_vision_training_test import reference_package, construct, train, cpu_threads
from core.models.iris_3b.reference_resume import STATE_KEY, capture, validate


def _digest(recipe):
    raw = json.dumps(recipe, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def test_real_saved_receipt_external_owner_and_tamper_refusal(reference_package, tmp_path, monkeypatch):
    root, data = reference_package
    owner = construct(root, tmp_path / 'run')
    resumed = None
    try:
        train(owner, data, 2)
        checkpoint = owner.output_dir / 'run_step_000002.safetensors'
        state_path = checkpoint.with_name('run_step_000002_state.json')
        saved = json.loads(state_path.read_text())
        receipt = saved[STATE_KEY]
        assert receipt == capture(owner)
        assert receipt['recipe_sha256'] == _digest(receipt['recipe'])
        assert receipt['reference_enabled']
        assert all(name.startswith('vision.') for name, _ in receipt['trainable_parameters'])
        resumed = construct(root, tmp_path / 'external', resume=str(checkpoint))
        assert resumed.load_training_state(2)['global_step'] == 2
        assert capture(resumed) == receipt
        cases = []
        missing = deepcopy(saved); missing.pop(STATE_KEY); cases.append(missing)
        for key, value in [('schema_version', True), ('method', 'lora'),
                           ('reference_enabled', False), ('recipe_sha256', '0' * 64),
                           ('trainable_parameters', []), ('unknown', 1)]:
            mutated = deepcopy(saved); mutated[STATE_KEY][key] = value; cases.append(mutated)
        for key, value in [('max_reference_tokens', 9), ('order', 'reversed'),
                           ('null_policy', 'keep_images')]:
            mutated = deepcopy(saved); mutated[STATE_KEY]['recipe'][key] = value
            mutated[STATE_KEY]['recipe_sha256'] = _digest(mutated[STATE_KEY]['recipe'])
            cases.append(mutated)
        mutated = deepcopy(saved)
        mutated[STATE_KEY]['recipe']['image_processor']['image_mean'][0] += .1
        mutated[STATE_KEY]['recipe_sha256'] = _digest(mutated[STATE_KEY]['recipe'])
        cases.append(mutated)
        for state in cases:
            state_path.write_text(json.dumps(state))
            resumed._resume_scheduler_step = 'untouched'
            python_rng, torch_rng = random.getstate(), torch.get_rng_state().clone()
            with pytest.raises(ValueError, match='Iris'):
                resumed.load_training_state(2)
            assert resumed._resume_scheduler_step == 'untouched'
            assert random.getstate() == python_rng
            assert torch.equal(torch.get_rng_state(), torch_rng)
        invalid = deepcopy(saved)
        invalid[STATE_KEY]['recipe_sha256'] = '0' * 64
        state_path.write_text(json.dumps(invalid))
        resumed._resume_scheduler_step = None
        monkeypatch.setattr(resumed, 'load_optimizer_state',
            lambda *a, **k: pytest.fail('must reject before restoring optimizer'))
        with pytest.raises(ValueError, match='recipe receipt digest'):
            train(resumed, data, 4)
        assert not (resumed.output_dir / 'run_step_000004.safetensors').exists()
        state_path.unlink()
        with pytest.raises(ValueError, match='requires its semantic receipt'):
            resumed.load_training_state(2)
    finally:
        if resumed is not None: resumed.cleanup()
        owner.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change', ['budget', 'processor', 'vision_freeze', 'decoder_train', 'references_off', 'call_references_off'])
def test_current_conditioning_and_actual_ownership_changes_refused(reference_package, tmp_path, change):
    root, _ = reference_package
    owner = construct(root, tmp_path / change)
    try:
        saved = {STATE_KEY: capture(owner)}
        if change == 'budget': owner.iris_3b_encoder.max_reference_tokens += 1
        elif change == 'processor':
            processor = owner.iris_3b_encoder.processor.image_processor
            processor.image_mean = [processor.image_mean[0] + .1, *processor.image_mean[1:]]
        elif change == 'vision_freeze': owner.iris_3b_encoder.vision.requires_grad_(False)
        elif change == 'decoder_train': owner.iris_3b_encoder.decoder.requires_grad_(True)
        elif change == 'call_references_off': owner._iris_reference_enabled = False
        else: owner.config['use_reference_images'] = False
        with pytest.raises(ValueError, match='Iris reference Full'):
            validate(owner, saved)
    finally: owner.cleanup()


def test_native_legacy_state_allowed_but_reference_receipt_cannot_be_dropped(reference_package, tmp_path):
    root, _ = reference_package
    owner = construct(root, tmp_path / 'reference')
    native = SimpleNamespace(config={'training_method': 'full_finetune'}, iris_3b_encoder=None)
    try:
        validate(native, None)
        validate(native, {})
        assert capture(native) is None
        with pytest.raises(ValueError, match='reference-conditioned Full selection'):
            validate(native, {STATE_KEY: capture(owner)})
    finally: owner.cleanup()


@pytest.mark.parametrize('method',[[],{},None,1])
def test_native_owner_rejects_malformed_reference_method_without_type_error(method):
    native=SimpleNamespace(config={'training_method':'full_finetune'},iris_3b_encoder=None)
    with pytest.raises(ValueError,match='Iris reference Full'):
        validate(native,{STATE_KEY:{'method':method}})
