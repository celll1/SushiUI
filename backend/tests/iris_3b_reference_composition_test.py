"""Real ordered Qwen prefixes with dense Control, adapters and RGB references."""
from copy import deepcopy

import pytest
import torch
from PIL import Image

from iris_3b_full_trainer_test import cpu_threads
from iris_3b_reference_generation_loading_test import bundle
from iris_3b_encoder_override_test import owner
from iris_3b_generation_test import request
from iris_3b_control_text_artifacts_test import network, parameters, update
from iris_3b_style_generation_test import entry
from iris_3b_reference_guide_test import guide
from iris_3b_training_test import fixture as trainer_fixture
from core.extensions.controlnet_manager import ControlNetManager
from core.models.iris_3b.loader import load_components
from core.models.iris_3b.control_artifacts import save_control
from core.models.iris_3b.text_artifacts import decoder_artifact
from core.models.iris_3b.conditioning_contract import conditioning_contract
from core.models.iris_3b.control_generation import control_decoder
from core.models.iris_3b.lora import generation_adapters
from core.models.iris_3b.runtime import training_loss, IrisCancelled
from core.training.adapters.iris_3b_adapter import Iris3BLoRAAdapter


def setup(tmp_path):
    _, _, _, path = bundle(tmp_path)
    instance = owner()
    instance.iris_3b_components = load_components(path, dtype=torch.float32)
    parts = instance.iris_3b_components
    return instance, parts['transformer'], parts['config'], parts['text_encoder']


def state(module):
    return {key: value.clone() for key, value in module.state_dict().items()}


def unchanged(module, before):
    assert module.state_dict().keys() == before.keys()
    assert all(torch.equal(before[key], value) for key, value in module.state_dict().items())


def refs():
    return [Image.new('RGB', (8, 8), 'red'), Image.new('RGB', (8, 8), 'blue')]


@pytest.mark.parametrize('kind', ['standard', 'lllite'])
@pytest.mark.parametrize('sampler', ['euler', 'heun', 'dpmpp_2m'])
@pytest.mark.parametrize('failure', [None, 'cancel', 'forward'])
def test_prefix_dense_control_style_guide_ownership(tmp_path, monkeypatch, kind, sampler, failure):
    instance, model, cfg, encoder = setup(tmp_path)
    trained = deepcopy(encoder)
    trained.decoder.requires_grad_(True).train()
    control = network(model, kind)
    optim = torch.optim.AdamW(parameters(control, trained), lr=.001)
    update(model, cfg, trained, control, optim)
    trained.decoder.eval().requires_grad_(False)
    path = tmp_path / 'control.safetensors'
    save_control(control, model, path, step=1, epoch=1,
                 text_decoder=decoder_artifact(trained.decoder),
                 text_conditioning=conditioning_contract(trained))
    manager = ControlNetManager(str(tmp_path))
    monkeypatch.setattr('core.extensions.controlnet_manager.controlnet_manager', manager)
    loaded = manager.load_iris_control(path.name, model, dtype=torch.float32, device='cpu')
    before = [state(module) for module in (model, encoder.decoder, encoder.vision)]
    identities = (encoder._iris_decoder_checkpoint_identity, encoder._iris_vision_checkpoint_identity)
    with control_decoder(encoder, [loaded]):
        torch.testing.assert_close(encoder.encode(['red fox'], [refs()]).embeddings,
                                   trained.encode(['red fox'], [refs()]).embeddings, rtol=0, atol=0)
    params = request() | dict(steps=4, sampler=sampler, cfg_scale=3., ref_images=refs(),
        style_transfer=entry(), controlnets=[dict(model_path=path.name, image=Image.new('RGB', (8,12),'green'),
                                                strength=.8), guide()])
    def callback(index, total):
        if failure == 'cancel':
            instance.cancel_requested = True
    if failure == 'forward':
        monkeypatch.setattr(model, 'forward', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('composition forward')))
    if failure:
        with pytest.raises(IrisCancelled if failure == 'cancel' else RuntimeError):
            instance._generate_txt2img_iris_3b(params, step_callback=callback)
    else:
        active = instance._generate_txt2img_iris_3b(params)[0].tobytes()
        assert active == instance._generate_txt2img_iris_3b(params)[0].tobytes()
        plain = instance._generate_txt2img_iris_3b(params | dict(controlnets=[], style_transfer=None))[0].tobytes()
        assert active != plain
    for module, original in zip((model, encoder.decoder, encoder.vision), before):
        unchanged(module, original)
        assert next(module.parameters()).device.type == 'cpu'
    assert identities == (encoder._iris_decoder_checkpoint_identity, encoder._iris_vision_checkpoint_identity)
    assert not any(module._forward_pre_hooks for module in model.modules())
    assert not hasattr(model, '_iris_style_info')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('algorithm,decompose', [('lora',False), ('loha',False), ('lokr',False),
                                                 ('lora',True), ('loha',True), ('lokr',True)])
def test_prefix_adapter_oracle_schedule_and_cleanup(tmp_path, monkeypatch, algorithm, decompose):
    instance, model, cfg, encoder = setup(tmp_path)
    learned_model, learned_encoder = deepcopy(model), deepcopy(encoder)
    trainer, _, _, _ = trainer_fixture()
    trainer.transformer, trainer.iris_3b_config = learned_model, cfg
    trainer.text_encoder, trainer.iris_3b_encoder = learned_encoder.decoder, learned_encoder
    trainer.is_iris_3b = True
    trainer.train_unet = trainer.train_text_encoder = True
    trainer.config = dict(train_adapter=False, text_encoder_lr=.0003)
    trainer.text_encoder_lr = .0003
    trainer.adapter_algorithm, trainer.weight_decompose = algorithm, decompose
    trainer.output_dtype, trainer.lora_dropout = torch.float32, 0.
    trainer.gradient_checkpointing = False
    adapter = Iris3BLoRAAdapter(trainer, 4, 6, torch.float32)
    layers = {}
    adapter.apply_lora_to_unet(layers)
    adapter.apply_lora_to_text_encoders(layers)
    optim = torch.optim.AdamW(adapter.arch_param_groups(layers))
    # Native text training exports the adapter; image-prefix training admission is separate.
    encoded = learned_encoder.encode_training(['red fox', 'blue dog'])
    loss = training_loss(learned_model, cfg, torch.zeros(2,3,8,12), encoded.embeddings, encoded.mask,
                        noise=torch.ones(2,3,8,12), timestep_idx=torch.tensor([250,750])).loss
    loss.backward(); optim.step()
    learned_encoder.decoder.eval(); learned_model.eval()
    path = tmp_path / 'adapter.safetensors'
    adapter.save_checkpoint(layers, 1, 1, path)
    original = encoder.encode(['red fox'], [refs()]).embeddings
    expected = learned_encoder.encode(['red fox'], [refs()]).embeddings
    assert not torch.equal(original, expected)
    modules = dict(encoder.decoder.named_modules())
    before = [state(module) for module in (model, encoder.decoder, encoder.vision)]
    config = dict(path=str(path), strength=1., step_range=[500,1000])
    with generation_adapters(model, [config], decoder=encoder.decoder, resolve_path=lambda p:p) as session:
        session.set_step(0,4)
        torch.testing.assert_close(encoder.encode(['red fox'], [refs()]).embeddings, original, rtol=0, atol=0)
        session.set_step(2,4)
        torch.testing.assert_close(encoder.encode(['red fox'], [refs()]).embeddings, expected, rtol=2e-5, atol=2e-6)
    calls = []
    real = type(encoder).encode
    def record(self, prompts, rows=None, **kwargs):
        result = real(self, prompts, rows, **kwargs)
        if self is encoder and rows is not None:
            calls.append(result.embeddings.clone())
        return result
    monkeypatch.setattr(type(encoder), 'encode', record)
    params = request() | dict(steps=4, ref_images=refs(), cfg_scale=3., loras=[config],
                              style_transfer=entry(), controlnets=[guide()])
    instance._generate_txt2img_iris_3b(params)
    assert len(calls) == 2
    torch.testing.assert_close(calls[0], original, rtol=0, atol=0)
    torch.testing.assert_close(calls[1], expected, rtol=2e-5, atol=2e-6)
    def cancel(index, total):
        if index >= 2:
            instance.cancel_requested = True
    with pytest.raises(IrisCancelled):
        instance._generate_txt2img_iris_3b(params, step_callback=cancel)
    assert all(dict(encoder.decoder.named_modules())[name] is module for name, module in modules.items())
    for module, snapshot in zip((model, encoder.decoder, encoder.vision), before):
        unchanged(module, snapshot)
    assert not any(module._forward_pre_hooks for module in model.modules())
    assert not torch.cuda.is_initialized()
