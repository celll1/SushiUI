"""Changing the clean/noise decomposition must not change a T2I prediction."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from backend.tests.vae_swap_noise_leak_test import _declaration, _estimated_pair
from core.models.components.latent_adapter import uses_exposure_noise, validate_declaration


def test_legacy_patch_noise_is_not_a_trainable_x_t_only_contract():
    from core.models.components.patch_noise_alignment import POLICY, PatchNoiseAlignment

    declaration = _declaration(2, 4, noise=False)
    declaration['patch_noise'] = dict(policy=POLICY, channels=4, bridge_channels=4,
                                     hidden_channels=3, patch_size=2)
    validate_declaration(declaration)
    correction = PatchNoiseAlignment(declaration['patch_noise'])
    correction.white.fill_(.1)
    correction._ready = True
    image = torch.zeros(1, 4, 8, 8)
    output = torch.zeros(1, 3, 4, 4)
    sigma = torch.tensor([.5])
    assert not torch.equal(correction.correct(output, torch.zeros_like(image), sigma),
                           correction.correct(output, torch.ones_like(image), sigma))
    assert uses_exposure_noise(declaration)
    declaration['patch_noise_estimate'] = 'wiener_radial_v1'
    validate_declaration(declaration)
    assert not uses_exposure_noise(declaration)


@pytest.mark.parametrize('structure', ['flat', 'low_n_unet', 'low_n_replay', 'nd_flat',
                                      'nd_unet', 'nd_sdxl', 'nd_shared_unet'])
@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('channel_layout', ['legacy', 'target'])
def test_real_training_prediction_is_independent_of_clean_target_decomposition(structure, checkpointing, dtype, channel_layout):
    with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)), \
            patch.object(torch.cuda, '_lazy_init'), patch.object(torch._C, '_cuda_init'):
        from core.models.anima.anima_models import Anima
        from core.models.anima.residual_unet import native_config, restore_topology
        from core.rewiring.spec import build_spec, OPERATORS
        from core.rewiring.hybrid_spec import default_hybrid_spec
        from core.models.components.parent_grid import ParentGrid
        from core.training.ops.anima_ops import train_step

        torch.manual_seed(519)
        model = Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=6, out_channels=6,
            model_channels=24, num_blocks=6, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
            use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
        model.vae_latent_bridge = _estimated_pair(2, 4)
        if channel_layout == 'target':
            from core.models.anima.target_channel_io import fuse
            fuse(model,model.vae_latent_bridge)
        if structure != 'flat':
            regions = [] if structure == 'nd_flat' else [dict(id='middle', stream='main', parent=None,
                start_block=1, end_block=5, down_factor=[2, 2],
                **dict(OPERATORS, up='nearest', position_policy='parent_average'))]
            shared = structure == 'nd_shared_unet'
            spec = build_spec('anima', [dict(name='main', block_count=6)], regions, native_config(model),
                token_lift='anima_parent_2x2_v1' if structure.startswith('nd_') and not shared else None,
                parent_grid=ParentGrid(16, 32).declaration() if shared else None,
                preserve_output='gated_teacher_v1' if structure == 'low_n_replay' else None)
            if structure == 'nd_sdxl':
                spec = default_hybrid_spec(spec, {'main': 24})
            restore_topology(model, spec)
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim >= 2:
                    parameter.normal_(0, .02)
            if structure == 'low_n_replay':
                model.rewiring_preservation.regions['middle'].gate.fill_(.3)
        model.train()
        if checkpointing:
            model.enable_gradient_checkpointing()

        class TextOnly(torch.nn.Module):
            def forward(self, source_hidden_states, target_input_ids=None, **kwargs):
                return source_hidden_states.clone()

        model.llm_adapter = TextOnly()
        trainer = SimpleNamespace(transformer=model, transformer_original=model, device=torch.device('cpu'),
            training_dtype=dtype, mixed_precision=dtype != torch.float32, timestep_sampler=None, repa_enable=False,
            reconstruction_loss_weight=0., config=dict(guidance_loss_weight=0., crop_decode_loss_enable=False))
        clean = torch.randint(-4, 5, (2, 4, 8, 12)).float() / 8
        noise = torch.randint(-4, 5, clean.shape).float() / 8
        delta = torch.ones_like(clean) / 8
        sigma = torch.tensor([.25, .5])
        level = sigma[:, None, None, None]
        other_clean = clean + delta
        other_noise = noise - (1-level)/level*delta
        noisy = (1-level)*clean + level*noise
        assert torch.equal(noisy, (1-level)*other_clean + level*other_noise)
        assert not torch.equal(noise-clean, other_noise-other_clean)
        text = torch.randn(2, 3, 12)
        aux = dict(source_mask=torch.ones(2, 3, dtype=torch.bool),
            t5_input_ids=torch.ones(2, 3, dtype=torch.long), t5_attn_mask=torch.ones(2, 3, dtype=torch.bool))
        inputs, predictions, losses = [], [], []
        def capture(_, args, kwargs, result):
            inputs.append({key: value.detach().clone() for key, value in kwargs.items()})
            predictions.append(result.detach().clone())
        hook = model.register_forward_hook(capture, with_kwargs=True)
        try:
            for x0, eps in ((clean, noise), (other_clean, other_noise)):
                trainer._active_mnt_noise = eps
                model.zero_grad(set_to_none=True)
                loss, _, _ = train_step(trainer, x0, text, aux, timesteps=sigma)
                assert torch.isfinite(loss)
                losses.append(float(loss.detach()))
                loss.backward()
                assert model.final_layer.linear.weight.grad.abs().sum() > 0
        finally:
            hook.remove()
        assert len(predictions) == 2
        assert losses[0] != losses[1]
        assert inputs[0].keys() == inputs[1].keys()
        assert not {'alignment_noise', 'clean', 'teacher', 'target'} & inputs[0].keys()
        for key in inputs[0]:
            torch.testing.assert_close(inputs[0][key], inputs[1][key], rtol=0, atol=0)
        torch.testing.assert_close(predictions[0], predictions[1], rtol=0, atol=0)
        assert not torch.cuda.is_initialized()
