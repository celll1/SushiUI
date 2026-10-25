"""Native LTX routing exposed by metadata keeps full video/audio outputs."""

from types import SimpleNamespace

import torch
from diffusers import LTX2VideoTransformer3DModel
from core.training.ops.ltx2_ops import setup_wrapper


def test_native_tread_routes_video_only_and_sampling_restores_full_path():
    torch.manual_seed(127)
    inner = LTX2VideoTransformer3DModel(in_channels=8, out_channels=8,
        num_attention_heads=2, attention_head_dim=16, cross_attention_dim=32,
        audio_in_channels=4, audio_out_channels=4, audio_num_attention_heads=2,
        audio_attention_head_dim=8, audio_cross_attention_dim=16, num_layers=3,
        use_prompt_embeddings=False, cross_attn_mod=True, audio_cross_attn_mod=True,
        gated_attn=True, audio_gated_attn=True)
    owner = SimpleNamespace(is_ltx2=True, transformer=inner, transformer_original=inner,
        tread_config=dict(drop_ratio=0.5, start_block=0, end_block=2), blockskip_config=None,
        log_prefix="[cpu-routing]")
    setup_wrapper(owner)
    wrapper = owner.ltx2_block_loop_wrapper
    wrapper.train()
    wrapper.attach_tread(owner.tread_config)
    observed = []
    handles = [block.register_forward_pre_hook(lambda module, args, kwargs:
        observed.append((kwargs['hidden_states'].shape[1], kwargs['audio_hidden_states'].shape[1])),
        with_kwargs=True) for block in inner.transformer_blocks]
    inputs = dict(hidden_states=torch.randn(1, 32, 8, requires_grad=True),
        audio_hidden_states=torch.randn(1, 3, 4, requires_grad=True),
        encoder_hidden_states=torch.randn(1, 3, 32), audio_encoder_hidden_states=torch.randn(1, 3, 16),
        timestep=torch.tensor([500.]), audio_timestep=torch.tensor([500.]),
        sigma=torch.tensor([0.5]), audio_sigma=torch.tensor([0.5]),
        encoder_attention_mask=torch.ones(1, 3), audio_encoder_attention_mask=torch.ones(1, 3),
        num_frames=2, height=4, width=4, fps=24., audio_num_frames=3,
        isolate_modalities=True, return_dict=False)
    try:
        video, audio = wrapper(**inputs)
        assert observed == [(16, 3), (16, 3), (32, 3)]
        assert video.shape == inputs['hidden_states'].shape
        assert audio.shape == inputs['audio_hidden_states'].shape
        (video.square().mean() + audio.square().mean()).backward()
        assert torch.isfinite(inputs['hidden_states'].grad).all()
        assert torch.count_nonzero(inputs['hidden_states'].grad)
        assert torch.isfinite(inputs['audio_hidden_states'].grad).all()
        wrapper.attach_tread(None)
        observed.clear()
        wrapper.eval()
        with torch.no_grad():
            actual = wrapper(**inputs)
            expected = inner(**inputs)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
        assert all(row == (32, 3) for row in observed)
        assert owner.transformer_original is inner
    finally:
        wrapper.attach_tread(None)
        for handle in handles:
            handle.remove()
    assert not torch.cuda.is_initialized()
