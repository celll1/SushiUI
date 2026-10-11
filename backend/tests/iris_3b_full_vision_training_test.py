"""Dense Iris Vision optimizer, EMA, pending gradients and shared continuation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from iris_3b_reference_artifacts_test import fixture
from iris_3b_full_trainer_test import cpu_threads
from core.training.full_parameter_trainer import FullParameterTrainer
from core.models.iris_3b.reference_encoder import IrisReferenceTextEncoder
from core.models.iris_3b.loader import save_model, load_reference_components


@pytest.fixture
def private_admission(tmp_path, monkeypatch):
    from core.models.iris_3b import loader, training_contract
    from core.training import latent_cache
    monkeypatch.setattr(latent_cache, 'get_cache_base_dir', lambda: str(tmp_path / 'cache'))
    model, cfg, _ = fixture(tmp_path)
    root = save_model(model, cfg, tmp_path / 'base.safetensors')
    guard = training_contract.validate_training_components
    def admitted(options):
        # Only public admission/selection is substituted; lifecycle and numerical code are real.
        guard(dict(options, train_vision_encoder=False, use_reference_images=False))
    monkeypatch.setattr(training_contract, 'validate_training_components', admitted)
    def load(path, *, dtype, **kwargs):
        from core.models.common.single_file_format import read_metadata
        _, weights, prefixed = loader.inspect_package(path)
        if prefixed and read_metadata(str(weights)).get('has_vision_encoder') == 'true':
            return load_reference_components(path, dtype=dtype, **kwargs)
        backbone, config = loader.load_model(path, dtype=dtype)
        encoder = IrisReferenceTextEncoder(config.text_encoder, max_reference_tokens=8)
        return dict(type='iris_3b', transformer=backbone, config=config, text_encoder=encoder,
                    tokenizer=encoder.tokenizer, vae=None, vae_type='none', vae_scale_factor=1)
    monkeypatch.setattr(loader, 'load_components', load)
    items = []
    for index, color in enumerate(('red', 'blue')):
        ref = tmp_path / f'ref_{index}.png'
        Image.new('RGB', (8, 8), color).save(ref)
        target = tmp_path / f'target_{index}.png'
        Image.new('RGB', (32, 32), (100 + 20 * index, 80, 60)).save(target)
        items.append(dict(image_path=str(target), caption=color + (' fox' if index == 0 else ' dog'),
                          width=32, height=32, reference_images=[str(ref)]))
    data = SimpleNamespace(unique_id='iris-vision', dataset_root=tmp_path, items=items,
                           reload_for_epoch=lambda **kwargs: None)
    return root, data


def construct(root, output, denoiser=False, decoder=False, rate=.0003, resume=None, **options):
    return FullParameterTrainer(model_path=root, output_dir=str(output), device='cpu',
        weight_dtype='fp32', training_dtype='fp32', mixed_precision=False, attention_backend='native',
        train_unet=denoiser, train_text_encoder=decoder, learning_rate=.0002, text_encoder_lr=None,
        resume_from_checkpoint=resume,
        train_config=dict(seed=17, cfg_uncond_drop_rate=0., train_vision_encoder=True,
                          use_reference_images=True, vision_encoder_lr=rate,
                          gradient_checkpointing=True, use_ema=True, ema_decay=.7) | options)


def train(owner, data, steps, mnt=1, gas=1, **options):
    owner.train([data], num_epochs=4, total_steps=steps, batch_size=2,
        optimizer_type='adamw', gradient_accumulation_steps=gas, multi_noise_timesteps=mnt,
        save_every_n_steps=2, sample_every_n_steps=2, sample_prompts=[dict(positive='red fox', negative='blue dog')],
        sample_width=32, sample_height=32, sample_steps=2, sample_guidance_scale=3., sample_seed=17,
        enable_bucketing=False, base_resolutions=[32], text_encoding_mode='cpu_prefetch',
        latent_encoding_mode='onthefly_gpu', use_reference_images=True, train_vision_encoder=True, **options)


@pytest.mark.parametrize('denoiser,decoder,mnt,gas', [(False, False, 1, 1), (False, False, 2, 2),
    (False, True, 2, 2), (True, False, 2, 1), (True, True, 1, 2)])
def test_real_full_vision_updates_ema_and_latest_rng_optimizer_continuation(private_admission, tmp_path, denoiser, decoder, mnt, gas):
    root, data = private_admission
    expected = construct(root, tmp_path / 'expected', denoiser, decoder)
    owner = resumed = None
    try:
        train(expected, data, 4, mnt, gas)
        rng = torch.get_rng_state().clone()
        owner = construct(root, tmp_path / 'run', denoiser, decoder)
        before = {name: deepcopy(module.state_dict()) for name, module in (
            ('vision', owner.iris_3b_vision), ('decoder', owner.text_encoder), ('dit', owner.transformer))}
        train(owner, data, 2, mnt, gas)
        assert owner._text_encoding_mode == 'onthefly_gpu'
        groups = {g['component']: g for g in owner.optimizer.param_groups}
        assert set(groups) == ({'vision_encoder'} | ({'unet'} if denoiser else set()) | ({'text_encoder_1'} if decoder else set()))
        assert groups['vision_encoder']['lr'] == pytest.approx(.0003)
        ids = [id(p) for group in groups.values() for p in group['params']]
        assert len(ids) == len(set(ids))
        for name, module, changed in (('vision', owner.iris_3b_vision, True), ('decoder', owner.text_encoder, decoder), ('dit', owner.transformer, denoiser)):
            assert any(not torch.equal(value, before[name][key]) for key, value in module.state_dict().items()) == changed
        assert owner.iris_3b_vision.training and owner.iris_3b_vision.is_gradient_checkpointing
        assert owner.text_encoder.training == decoder
        assert any(name.startswith('iris_3b_vision.') for name in owner.ema_shadow)
        ema = load_reference_components(tmp_path / 'run' / 'run_ema_step_000002.safetensors', dtype=torch.float32)
        for name, value in ema['text_encoder'].vision.named_parameters():
            assert torch.equal(value, owner.ema_shadow['iris_3b_vision.' + name])
        resumed = construct(root, tmp_path / 'run', denoiser, decoder, resume='latest')
        for source, target in ((owner.iris_3b_vision, resumed.iris_3b_vision), (owner.text_encoder, resumed.text_encoder)):
            for name, value in source.state_dict().items():
                assert torch.equal(value, target.state_dict()[name])
        train(resumed, data, 4, mnt, gas)
        assert torch.equal(rng, torch.get_rng_state())
        assert resumed._ema_step_counter == expected._ema_step_counter == 4 // gas
        for source, target in ((expected.iris_3b_vision, resumed.iris_3b_vision), (expected.text_encoder, resumed.text_encoder), (expected.transformer, resumed.transformer)):
            for name, value in source.state_dict().items():
                torch.testing.assert_close(value, target.state_dict()[name], rtol=2e-5, atol=1e-6)
        for name, value in expected.ema_shadow.items():
            torch.testing.assert_close(value, resumed.ema_shadow[name], rtol=2e-5, atol=1e-6)
        expected_state = expected.optimizer.state_dict()['state']
        restored_state = resumed.optimizer.state_dict()['state']
        assert expected_state.keys() == restored_state.keys()
        for index, saved in expected_state.items():
            assert saved.keys() == restored_state[index].keys()
            for key, value in saved.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, restored_state[index][key], rtol=2e-5, atol=1e-6)
                else:
                    assert value == restored_state[index][key]
        assert {float(item['step']) for item in resumed.optimizer.state.values()} == {float(4 // gas)}
        assert list((tmp_path / 'run').rglob('step_*_sample_*.png'))
    finally:
        for current in (resumed, owner, expected):
            if current is not None: current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('rate,call_rate', [(None, None), (0., None), (.001, 0.)])
def test_vision_lr_fallback_zero_and_shared_call_precedence(private_admission, tmp_path, rate, call_rate):
    root, data = private_admission
    owner = construct(root, tmp_path / 'rates', rate=rate)
    try:
        before = deepcopy(owner.iris_3b_vision.state_dict())
        train(owner, data, 2, vision_encoder_lr=call_rate)
        effective = call_rate if call_rate is not None else .0002 if rate is None else rate
        assert owner.optimizer.param_groups[0]['lr'] == pytest.approx(effective)
        assert any(not torch.equal(value, owner.iris_3b_vision.state_dict()[name]) for name, value in before.items()) == bool(effective)
    finally: owner.cleanup()


def test_vision_named_pending_gradients_and_full_capacity(private_admission, tmp_path):
    from core.models.iris_3b.runtime import training_loss
    from core.training.occurrence_checkpoint import save_pending, restore_pending, named_parameters
    root, data = private_admission
    owner = construct(root, tmp_path / 'run')
    target = None
    try:
        train(owner, data, 2)
        checkpoint = tmp_path / 'run' / 'run_step_000002.safetensors'
        target = construct(root, tmp_path / 'elsewhere', resume=str(checkpoint))
        target.optimizer = torch.optim.AdamW(target.adapter.arch_param_groups())
        owner._concept_multiplier_active = True
        owner._grad_accum_steps = target._grad_accum_steps = 2
        pixels = torch.zeros(1, 3, 8, 12)
        states, mask = owner.encode_caption('red fox', requires_grad=True, reference_image_paths=data.items[0]['reference_images'])
        loss = training_loss(owner.transformer, owner.iris_3b_config, pixels, states, mask[None],
            noise=torch.ones_like(pixels), timestep_idx=torch.tensor([500])).loss
        loss.backward()
        total, te, te1, te2, dit, vision = owner._calculate_grad_norms()
        assert vision > 0 and total > 0 and te == te1 == te2 == dit == 0
        reference = save_pending(owner, [owner.optimizer], 2)
        assert reference is not None
        restore_pending(target, [target.optimizer], reference)
        source_names = named_parameters(owner, [owner.optimizer])
        target_names = named_parameters(target, [target.optimizer])
        assert source_names.keys() == target_names.keys()
        assert all(name.startswith('iris_3b_vision.') for name in source_names)
        for name, parameter in source_names.items():
            assert parameter.grad is not None
            assert torch.equal(parameter.grad, target_names[name].grad)
        estimate = owner._estimate_checkpoint_set_bytes([])
        weights = sum(value.numel() * value.element_size() for module in
            (owner.transformer, owner.text_encoder, owner.iris_3b_vision) for value in module.state_dict().values())
        shadows = sum(value.numel() * value.element_size() for value in owner.ema_shadow.values())
        assert estimate >= 2 * weights + shadows
        pending = sum(p.grad.numel() * p.grad.element_size() for p in source_names.values() if p.grad is not None)
        assert owner._estimate_checkpoint_set_bytes([(100, 20), (50, 40)]) == 140 + pending
    finally:
        for current in (target, owner):
            if current is not None: current.cleanup()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('rate', [-1, True, float('nan'), float('inf'), '0.1'])
def test_invalid_vision_lr_refused_before_optimizer(private_admission, tmp_path, rate):
    root, _ = private_admission
    owner = construct(root, tmp_path / 'bad', rate=rate)
    try:
        with pytest.raises(ValueError, match='vision_encoder_lr'):
            owner.adapter.arch_param_groups()
    finally: owner.cleanup()


def test_vision_only_missing_reference_refused_before_training_noise(private_admission, tmp_path, monkeypatch):
    from core.training.ops import iris_3b_ops
    root, data = private_admission
    owner = construct(root, tmp_path / 'missing')
    for item in data.items:
        item['reference_images'] = []
    monkeypatch.setattr(iris_3b_ops, 'prepare_training_pair', lambda *a, **k: pytest.fail('must reject before flow noise'))
    try:
        with pytest.raises(ValueError, match='Vision-only training requires reference'):
            train(owner, data, 2)
        assert all(p.grad is None for p in owner.iris_3b_vision.parameters())
    finally: owner.cleanup()


def test_preview_cancel_restores_independent_vision_decoder_parent_modes(private_admission, tmp_path, monkeypatch):
    from core.training.arch.base_arch import SampleContext
    root, _ = private_admission
    owner = construct(root, tmp_path / 'cancel')
    encoder = owner.iris_3b_encoder
    modes = (encoder.reference_model.training, encoder.decoder.training, encoder.vision.training)
    def cancelled():
        raise RuntimeError('owner cancelled')
    monkeypatch.setattr(owner, '_check_stop_requested', cancelled)
    try:
        with pytest.raises(RuntimeError, match='owner cancelled'):
            owner.arch.sample(owner, SampleContext(prompt='red fox', width=32, height=32,
                num_inference_steps=2, guidance_scale=3., seed=17))
        assert modes == (encoder.reference_model.training, encoder.decoder.training, encoder.vision.training)
        assert all(p.requires_grad for p in encoder.vision.parameters())
        assert all(not p.requires_grad for p in encoder.decoder.parameters())
        assert all(p.device.type == 'cpu' for p in encoder.reference_model.parameters())
    finally: owner.cleanup()
