"""Actual native CPU ConvRot runtime conversion and generation ownership."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest
import torch
from torch import nn
from transformers import Qwen3_5Model
from safetensors.torch import save_file

from core.models.moss_image import runtime_quantization as runtime
from core.models.common.convrot_int8_linear import ConvRotInt8Linear
from core.models.moss_image.conversion import sha256_file
from core.models.moss_image.model import MOSSImageTransformer, CONFIG_FIELDS
from core.models.moss_image.text import text_config
from moss_image_text_test import config as text_configuration
from moss_image_results_test import store

CONFIG = dict(dim=256, ffn_dim=256, freq_dim=8, latent_channels=8,
    num_heads=4, num_layers=1, rope_base=10000., text_dim=256)


def owner(dtype=torch.float32):
    torch.manual_seed(63)
    return SimpleNamespace(moss_image_components=dict(
        transformer=MOSSImageTransformer(**CONFIG).to(dtype=dtype).eval(),
        text_encoder=Qwen3_5Model(text_config(text_configuration())).to(dtype=dtype).eval(),
        vae=nn.Linear(1, 1).eval()), device='cpu')


def run(manager, values=None, **kwargs):
    warnings = []
    result = runtime.apply(manager, values or dict(unet_quantization='int8', text_encoder_quantization='int8'),
        warn=lambda message, code: warnings.append((message, code)), cancel=kwargs.pop('cancel', lambda: None), **kwargs)
    return result, warnings


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_actual_codes_bias_and_protected_weights_match_offline_rule(dtype):
    manager = owner(dtype)
    before = {name: deepcopy(module.state_dict()) for name, module in manager.moss_image_components.items()}
    rng = torch.get_rng_state().clone()
    result, warnings = run(manager)
    assert not warnings and torch.equal(rng, torch.get_rng_state())
    from core.models.common.convrot_export import rotate_and_quantize
    for name in runtime.COMPONENTS:
        module = manager.moss_image_components[name]
        rows = result['components'][name]['actual']['layers']
        assert result['components'][name]['status'] == 'complete' and rows
        assert result['components'][name]['layout'] == dict(convrot_linears=len(rows), decoded_convrot_linears=0,
            float8_linears=0, other_quantized_linears=0)
        assert sum(row['saved_bytes'] for row in rows) > 0
        targets = {row['name'] for row in rows}
        for path in targets:
            layer = module.get_submodule(path)
            codes, scale = rotate_and_quantize(before[name][path+'.weight'])
            assert isinstance(layer, ConvRotInt8Linear) and not layer._force_dequant
            assert torch.equal(layer.weight, codes) and torch.equal(layer.weight_scale, scale.flatten())
            assert layer.weight_scale.dtype == torch.float32 and layer.compute_dtype == dtype
            assert not layer.training
            if path+'.bias' in before[name]: assert torch.equal(layer.bias, before[name][path+'.bias'])
        for key, tensor in before[name].items():
            if key.removesuffix('.weight') not in targets:
                assert torch.equal(module.state_dict()[key], tensor), key
    assert not torch.cuda.is_initialized()


def test_qwen_preflight_failure_does_not_mutate_dit(monkeypatch):
    manager = owner(); original = manager.moss_image_components['transformer'].layers[0].proj['q']
    actual = runtime.lora_wrapped_count
    monkeypatch.setattr(runtime, 'lora_wrapped_count', lambda module:
        1 if module is manager.moss_image_components['text_encoder'] else actual(module))
    result, warnings = run(manager)
    assert manager.moss_image_components['transformer'].layers[0].proj['q'] is original
    assert all(row['status'] == 'refused' for row in result['components'].values())
    assert warnings[-1][1] == 'quantization_fallback'
    assert all(not hasattr(module, runtime.ATTRIBUTE) for module in manager.moss_image_components.values())


def test_live_leaf_hook_refuses_both_components_before_mutation():
    manager = owner(); te = manager.moss_image_components['text_encoder']
    path = next(iter(runtime._inventory(te, 'text_encoder')))
    handle = te.get_submodule(path).register_forward_pre_hook(lambda *args: None)
    result, warnings = run(manager)
    assert warnings and result['components']['transformer']['status'] == 'refused'
    assert not any(isinstance(layer, ConvRotInt8Linear) for layer in manager.moss_image_components['transformer'].modules())
    handle.remove()


@pytest.mark.parametrize('failure_at', [1, 2])
def test_partial_failure_is_visible_and_retry_continues(monkeypatch, failure_at):
    manager = owner(); actual = runtime._replacement; calls = []
    def replacement(*args):
        calls.append(1)
        if len(calls) == failure_at: raise ValueError('injected layer failure')
        return actual(*args)
    monkeypatch.setattr(runtime, '_replacement', replacement)
    first, warnings = run(manager)
    dit = first['components']['transformer']
    assert dit['converted_layers'] == failure_at-1
    assert dit['status'] == ('partial' if failure_at == 2 else 'failed')
    assert warnings[0][1] == ('quantization_partial' if failure_at == 2 else 'quantization_fallback')
    assert first['components']['text_encoder']['status'] == 'complete'
    retained = {row['name']: manager.moss_image_components['transformer'].get_submodule(row['name'])
                for row in dit['actual']['layers']}
    monkeypatch.setattr(runtime, '_replacement', actual)
    second, warnings = run(manager)
    assert not warnings and all(row['status'] == 'complete' for row in second['components'].values())
    for name, module in retained.items(): assert manager.moss_image_components['transformer'].get_submodule(name) is module
    assert second['components']['transformer']['actual']['error'] is None


def test_cancel_keeps_published_prefix_and_retry_is_possible():
    manager = owner(); calls = []
    def cancel():
        calls.append(1)
        if len(calls) == 4: raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'): run(manager, cancel=cancel)
    saved = getattr(manager.moss_image_components['transformer'], runtime.ATTRIBUTE)
    assert saved['status'] == 'partial' and len(saved['layers']) == 1
    assert not hasattr(manager.moss_image_components['text_encoder'], runtime.ATTRIBUTE)
    result, warnings = run(manager)
    assert not warnings and all(row['status'] == 'complete' for row in result['components'].values())


@pytest.mark.parametrize('name', ['transformer', 'text_encoder'])
@pytest.mark.parametrize('format', ['convrot', 'fp8'])
def test_checkpoint_owned_layout_remains_unchanged(name, format):
    manager = owner(); module = manager.moss_image_components[name]
    path = next(iter(runtime._inventory(module, name))); layer = module.get_submodule(path)
    if format == 'convrot':
        replacement, _ = runtime._replacement(layer, path); replacement._force_dequant = True
        parent, slot = path.rsplit('.', 1); setattr(module.get_submodule(parent), slot, replacement)
    else:
        layer.weight.data = layer.weight.data.to(torch.float8_e4m3fn)
    before = {key: tensor.clone() for key, tensor in module.state_dict().items()}
    result, warnings = run(manager, {runtime.COMPONENTS[name]: 'int8'})
    assert result['components'][name]['status'] == 'checkpoint_owned'
    assert result['components'][name]['layout'] == dict(convrot_linears=int(format=='convrot'),
        decoded_convrot_linears=int(format=='convrot'), float8_linears=int(format=='fp8'), other_quantized_linears=0)
    assert any(code == 'quantization_superseded' for _, code in warnings)
    assert not hasattr(module, runtime.ATTRIBUTE)
    for key, tensor in before.items(): assert torch.equal(module.state_dict()[key].view(torch.uint8), tensor.view(torch.uint8))
    if format == 'convrot': assert module.get_submodule(path)._force_dequant


@pytest.mark.parametrize('mode', [None, 'none', 'fp8_e4m3fn'])
def test_converted_components_persist_and_keep_hot_key_tracks_actual_state(mode):
    manager = owner(); run(manager)
    from core.models.moss_image.generation_residency import GenerationResidency
    first = GenerationResidency(manager, dict(unet_quantization='int8', text_encoder_quantization='int8'))
    result, warnings = run(manager, dict(unet_quantization=mode, text_encoder_quantization=mode))
    assert all(row['status'] == 'persistent' for row in result['components'].values())
    assert all(code == 'runtime_quantization_persistent' for _, code in warnings)
    second = GenerationResidency(manager, dict(unet_quantization=mode, text_encoder_quantization=mode))
    assert first.key == second.key
    fresh = owner()
    assert runtime.canonical_params(fresh.moss_image_components, dict(unet_quantization=None))['unet_quantization'] is None


def test_metadata_and_warning_callbacks_do_not_own_live_record():
    manager = owner()
    def incompatible_progress(*args): raise TypeError('old progress signature')
    result, warnings = run(manager, progress=incompatible_progress)
    assert not warnings
    result['components']['transformer']['actual']['layers'].clear()
    assert getattr(manager.moss_image_components['transformer'], runtime.ATTRIBUTE)['layers']


@pytest.fixture
def manager(tmp_path):
    from moss_image_loader_test import saved_components
    from core.pipeline import DiffusionPipelineManager
    parts = saved_components(tmp_path)
    parts['transformer'] = MOSSImageTransformer(**CONFIG).eval()
    root = tmp_path/'base/transformer'
    (root/'config.json').write_text(json.dumps(dict(CONFIG, _class_name='MOSSImageTransformer')))
    save_file(parts['transformer'].state_dict(), str(root/'diffusion_pytorch_model.safetensors'))
    result = DiffusionPipelineManager(); result.device = 'cpu'
    result._install_moss_image(parts, model_id='tiny', source_type='diffusers', source=str(tmp_path/'base'))
    return result


@pytest.mark.parametrize('operation', ['txt2img', 'img2img', 'inpaint', 'outpaint'])
def test_actual_generation_converts_before_adapter_session_and_saves_effective_receipt(manager, tmp_path, operation):
    from PIL import Image
    from api.param_defaults import GENERATION_DEFAULTS, IMG2IMG_DEFAULTS, INPAINT_DEFAULTS, OUTPAINT_DEFAULTS
    from moss_image_generation_backend_test import params
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    defaults = dict(txt2img=GENERATION_DEFAULTS, img2img=IMG2IMG_DEFAULTS, inpaint=INPAINT_DEFAULTS, outpaint=OUTPAINT_DEFAULTS)[operation]
    values = params(defaults, width=32, height=32, steps=1, unet_quantization='int8', text_encoder_quantization='int8',
        moss_image_options={**MOSS_IMAGE_OPTIONS, 'uncond_skip_layers': []},
        denoising_strength=1., canvas_width=32, canvas_height=32, place_x=0, place_y=0, place_width=16, place_height=16,
        mask_blur=0, outpaint_paste_feather_px=0)
    paths = list(tmp_path.rglob('*.safetensors')); before = {str(path): sha256_file(path) for path in paths}
    args = [] if operation == 'txt2img' else [Image.new('RGB', (16, 16), 'red')]
    if operation == 'inpaint': args.append(Image.new('L', (16, 16), 255))
    images, _, _ = getattr(manager, 'generate_'+operation)(values, *args)
    assert images[0].size == (32, 32)
    receipt = values['moss_image_actual']['runtime_quantization']
    assert all(row['status'] == 'complete' and row['converted_layers'] for row in receipt['components'].values())
    for name in runtime.COMPONENTS:
        for row in receipt['components'][name]['actual']['layers']:
            assert isinstance(manager.moss_image_components[name].get_submodule(row['name']), ConvRotInt8Linear)
    assert {str(path): sha256_file(path) for path in paths} == before
    assert not torch.cuda.is_initialized()


def test_passthrough_does_not_convert(manager):
    from PIL import Image
    from api.param_defaults import IMG2IMG_DEFAULTS, MOSS_IMAGE_OPTIONS
    from moss_image_generation_backend_test import params
    values = params(IMG2IMG_DEFAULTS, unet_quantization='int8', text_encoder_quantization='int8', denoising_strength=0.,
        moss_image_options={**MOSS_IMAGE_OPTIONS, 'uncond_skip_layers': []})
    manager.generate_img2img(values, Image.new('RGB', (16, 16)))
    assert all(row['status'] == 'not_applied' for row in values['moss_image_actual']['runtime_quantization']['components'].values())
    assert not hasattr(manager.moss_image_components['transformer'], runtime.ATTRIBUTE)


@pytest.mark.parametrize('operation', ['txt2img', 'img2img', 'inpaint', 'outpaint'])
def test_public_routes_png_and_db_keep_actual_runtime_receipt(manager, store, monkeypatch, operation):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    from pathlib import Path
    from PIL import Image
    test_real_routes_save_every_image(manager, store, monkeypatch, operation, False,
        guidance_override=dict(unet_quantization='int8', text_encoder_quantization='int8'), moss_options_omitted=True)
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:
            full = json.loads(image.text['sushi_parameters'])
        assert full['unet_quantization'] == full['text_encoder_quantization'] == 'int8'
        record = full['moss_image_actual']['runtime_quantization']
        assert all(value['status'] == 'complete' and value['converted_layers'] for value in record['components'].values())
        assert row.parameters['moss_image_actual']['runtime_quantization'] == record


@pytest.mark.parametrize('streamed', [False, True])
@pytest.mark.parametrize('topology', ['native', 'gated'])
def test_incoming_lora_control_and_streamed_generation_use_quantized_base(manager, tmp_path, monkeypatch, streamed, topology):
    from moss_image_generation_offload_test import adapters, cpu_transfers
    from moss_image_generation_backend_test import params
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    model = MOSSImageTransformer(**dict(CONFIG, num_layers=4)).eval()
    manager.moss_image_components['transformer'] = model
    if topology == 'gated':
        from moss_image_training_public_test import topology as specification
        from core.models.moss_image.residual_unet import restore_topology
        restore_topology(model, specification(model))
    extra = adapters(tmp_path, model)
    if streamed:
        cpu_transfers(monkeypatch); manager.device = 'cuda'
    values = params(width=64,unet_quantization='int8', text_encoder_quantization='int8', steps=2,
        enable_block_swap=streamed, blocks_to_swap=3, use_pinned_memory=False,
        block_swap_ring_size=2, moss_image_options={**MOSS_IMAGE_OPTIONS, 'uncond_skip_layers': [1]}, **extra)
    images, _, _ = manager.generate_txt2img(values)
    assert images[0].size == (64, 32)
    assert values['moss_image_actual']['controls']
    assert values['moss_image_actual']['block_swap']['enabled'] == streamed
    assert all(row['status'] == 'complete' for row in values['moss_image_actual']['runtime_quantization']['components'].values())
    from core.models.common.int8_runtime_quantize import lora_wrapped_count
    assert not lora_wrapped_count(model)
    assert isinstance(model.layers[2].proj['q'], ConvRotInt8Linear)
    assert not torch.cuda.is_initialized()


def test_public_capabilities_keep_native_convrot_separate_from_mixed_and_gemm():
    import asyncio
    from api.schema_routes import get_arch_capabilities
    from api.arch_capabilities import ARCH_SUPPORTED_VALUES, ARCH_UNSUPPORTED
    from core.models.common.int8_runtime_quantize import RUNTIME_INT8_ARCHS, QUANTIZED_LINEAR_ARCHS
    served = asyncio.run(get_arch_capabilities())
    assert 'moss_image' in served['runtime_int8_archs']
    assert 'moss_image' not in RUNTIME_INT8_ARCHS and 'moss_image' not in QUANTIZED_LINEAR_ARCHS
    for key in runtime.COMPONENTS.values():
        assert ARCH_SUPPORTED_VALUES['moss_image'][key] == ['int8']
    assert 'fixed' in ARCH_UNSUPPORTED['moss_image']['quantized_gemm']


def test_qwen_override_owns_independent_runtime_state_and_restore_keeps_original(manager, tmp_path):
    from core.models.moss_image.text_override import apply as override
    original = manager.moss_image_components['text_encoder']
    run(manager)
    saved = getattr(original, runtime.ATTRIBUTE)
    directory = tmp_path/'replacement-qwen'
    fresh = Qwen3_5Model(text_config(text_configuration())).eval()
    fresh.save_pretrained(directory)
    override(manager, str(directory))
    replacement = manager.moss_image_components['text_encoder']
    assert replacement is not original and not hasattr(replacement, runtime.ATTRIBUTE)
    result, warnings = run(manager, dict(text_encoder_quantization='int8'))
    assert result['components']['text_encoder']['status'] == 'complete'
    assert getattr(replacement, runtime.ATTRIBUTE) is not saved
    override(manager, None)
    assert manager.moss_image_components['text_encoder'] is original
    assert getattr(original, runtime.ATTRIBUTE) is saved
    assert runtime.canonical_params(manager.moss_image_components, dict(text_encoder_quantization=None))['text_encoder_quantization'] == 'int8'


@pytest.mark.parametrize('state', ['partial', 'persistent', 'checkpoint_owned'])
def test_public_saved_receipt_and_warnings_describe_effective_layout(manager, store, monkeypatch, state):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    if state in ('persistent', 'checkpoint_owned'):
        run(manager)
    if state == 'checkpoint_owned':
        for name in runtime.COMPONENTS: delattr(manager.moss_image_components[name], runtime.ATTRIBUTE)
    if state == 'partial':
        original = runtime._replacement; calls = []
        def candidate(*args):
            calls.append(1)
            if len(calls) == 2: raise ValueError('injected CPU conversion interruption')
            return original(*args)
        monkeypatch.setattr(runtime, '_replacement', candidate)
    flags = None if state == 'persistent' else dict(unet_quantization='int8', text_encoder_quantization='int8')
    test_real_routes_save_every_image(manager, store, monkeypatch, 'txt2img', False,
        guidance_override=flags, moss_options_omitted=True)
    expected = dict(partial='quantization_partial', persistent='runtime_quantization_persistent', checkpoint_owned='quantization_superseded')[state]
    for row in store.query(GeneratedImage).all():
        full = row.parameters
        assert full['moss_image_actual']['runtime_quantization']['components']['transformer']['status'] == state
        assert any(item['code'] == expected for item in full['effective_warnings'])


def test_invalid_equipped_unet_grid_refuses_before_persistent_conversion(manager):
    from moss_image_training_public_test import topology
    from core.models.moss_image.residual_unet import restore_topology
    from moss_image_generation_backend_test import params
    from api.error_handlers import ValidationError
    model = MOSSImageTransformer(**dict(CONFIG, num_layers=4)).eval()
    manager.moss_image_components['transformer'] = model
    restore_topology(model, topology(model))
    with pytest.raises(ValidationError, match='not divisible'):
        manager.generate_txt2img(params(width=48, unet_quantization='int8', text_encoder_quantization='int8'))
    assert all(not hasattr(manager.moss_image_components[name], runtime.ATTRIBUTE) for name in runtime.COMPONENTS)
