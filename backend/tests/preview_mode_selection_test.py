"""The preview checkbox selects its tensor without changing the sampling trajectory."""
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from api.generation_utils import preview_arch_kwargs, create_progress_callback_factory
from api.param_defaults import GENERATION_DEFAULTS


ARCHITECTURES = ['anima', 'zimage', 'flux2', 'lens', 'ideogram4', 'minit2i',
    'krea2', 'qwen_image_21', 'ming_image_01', 'iris_3b', 'moss_image', 'sensenova', 'sd15', 'sdxl']


def owner(architecture, **info):
    return SimpleNamespace(current_model_info={'type': architecture, **info},
        minit2i_components={}, ming_image_01_components={'ming_native': SimpleNamespace(vae=object())})


@pytest.mark.parametrize('architecture', ARCHITECTURES)
def test_omitted_and_explicit_preview_modes_match_the_checkbox(architecture):
    manager = owner(architecture)
    assert GENERATION_DEFAULTS['preview_predicted_x0'] is False
    assert preview_arch_kwargs(manager, None)['preview_predicted_x0'] is False
    for selected in (False, True):
        assert preview_arch_kwargs(manager, None, selected)['preview_predicted_x0'] is selected


@pytest.mark.parametrize('selected', [False, True])
def test_codec_override_does_not_override_the_preview_selection(selected):
    manager = owner('anima', vae_identity_native=False, vae_type='sdxl', latent_channels=4)
    options = preview_arch_kwargs(manager, None, selected)
    assert options['vae_preview_kind'] == 'taesdxl'
    assert options['preview_predicted_x0'] is selected


class Decoder:
    def __init__(self): self.inputs = []
    def decode_latent(self, latent, **kwargs):
        self.inputs.append(latent.clone())
        return Image.new('RGB', (8, 8), 'gray')


class Transport:
    def __init__(self): self.calls = []
    def send_progress_sync(self, *args, **kwargs): self.calls.append((args, kwargs))


@pytest.mark.parametrize('selected', [False, True])
def test_factory_decodes_the_selected_tensor_and_keeps_x0_fallback(monkeypatch, selected):
    monkeypatch.setattr('api.generation_status.update_progress', lambda *a, **k: None)
    decoder, transport = Decoder(), Transport()
    callback = create_progress_callback_factory(decoder, transport, **preview_arch_kwargs(owner('anima'), None, selected))
    current, clean = torch.randn(1, 16, 1, 4, 6), torch.ones(1, 16, 1, 4, 6)
    before, rng = current.clone(), torch.get_rng_state().clone()
    callback(0, 2, current, pred_original_sample=clean)
    assert torch.equal(decoder.inputs[0], clean if selected else current)
    assert callback.wants_predicted_x0(0, 2) is selected
    callback(1, 2, current)
    assert torch.equal(decoder.inputs[1], current)
    assert torch.equal(current, before) and torch.equal(rng, torch.get_rng_state())


def test_anima_actual_sampler_preview_modes_preserve_gaussian_start_and_final_latents(monkeypatch):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    monkeypatch.setattr('api.generation_status.update_progress', lambda *a, **k: None)
    seed, shape = 731, (1, 16, 1, 4, 6)
    expected_noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    clean = torch.full(shape, 2.)
    condition = dict(prompt_embeds=torch.zeros(1, 1, 1), t5_input_ids=None, t5_attn_mask=None, source_mask=None)

    class Denoiser:
        in_channels, patch_spatial = 16, 2
        def __init__(self): self.first = None
        def __call__(self, *, x, timesteps, padding_mask, **kwargs):
            assert not padding_mask.any()
            if self.first is None: self.first = x.clone()
            return (x-clean) / timesteps.reshape(-1, 1, 1, 1, 1)

    outputs, previews = [], []
    for selected in (False, True, None):
        model, decoder, transport = Denoiser(), Decoder(), Transport()
        callback = None if selected is None else create_progress_callback_factory(
            decoder, transport, **preview_arch_kwargs(owner('anima'), None, selected))
        output = ops.sample_txt2img(transformer=model, scheduler=AnimaFlowMatchScheduler(),
            cond_embeds=condition, uncond_embeds=None, height=32, width=48,
            num_inference_steps=20, guidance_scale=1., generator=torch.Generator().manual_seed(seed),
            device='cpu', dtype=torch.float32, step_callback=callback,
            spectrum_params={'anima_cfg_batch': False, 'anima_fuse_pointwise': False})
        assert torch.equal(model.first, expected_noise)
        if selected is not None:
            assert transport.calls[0][0][0] == 1
            previews.append(decoder.inputs[0])
        outputs.append(output)
    assert torch.equal(outputs[0], outputs[1]) and torch.equal(outputs[0], outputs[2])
    torch.testing.assert_close(outputs[0], clean, rtol=0, atol=2e-6)
    torch.testing.assert_close(previews[1], clean, rtol=0, atol=2e-6)
    assert not torch.equal(previews[0], previews[1])
    assert not torch.cuda.is_initialized()
