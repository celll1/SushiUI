"""New training architectures must explicitly declare codec alignment."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training.arch import ARCH_REGISTRY
from core.training.vae_swap import VAE_SWAP_ALIGNMENT, initialization_mode


def test_registry_has_no_implicit_zero_alignment():
    assert set(VAE_SWAP_ALIGNMENT) == set(ARCH_REGISTRY)
    for arch, alignment in VAE_SWAP_ALIGNMENT.items():
        if alignment is not None:
            assert initialization_mode({}, arch) == alignment


def test_target_channels_are_selectable_for_every_declared_codec_port():
    for arch,alignment in VAE_SWAP_ALIGNMENT.items():
        if alignment is not None:
            assert initialization_mode({'vae_swap_channel_policy':'target'},arch)==alignment


@pytest.mark.parametrize("mode", ["auto", "zero", "paired_spatial"])
def test_undeclared_architecture_cannot_silently_initialize(mode):
    with pytest.raises(ValueError, match="no declared VAE swap alignment"):
        initialization_mode({"vae_swap_new_channel_init": mode}, "future_arch")


def test_planner_training_has_no_codec_alignment():
    with pytest.raises(ValueError, match="no trainable codec path"):
        initialization_mode({}, "yue2")


def test_moss_codec_swap_declares_paired_alignment():
    assert initialization_mode({},'moss_image')=='paired_spatial'
    from api.arch_capabilities import training_feature_unsupported_reason,training_feature_advisories
    from core.models.moss_image.training_options import preflight_training
    assert training_feature_unsupported_reason('moss_image','vae_swap','full_finetune') is None
    assert training_feature_advisories('moss_image','full_finetune')['vae_swap']['level']=='experimental'
    for method in ('lora','relora','controlnet'):
        assert training_feature_unsupported_reason('moss_image','vae_swap',method)
        with pytest.raises(ValueError,match='Full training'):
            preflight_training(dict(vae_swap_source='registry:sdxl',weight_dtype='fp32',lora_dtype='fp32',
                mixed_precision=False,controlnet_type='lllite',bucket_strategy='resize',crop_augment_enable=False,
                condition_cache_mode='on_the_fly',conditioning_mode='preprocessor',latent_encoding_mode='swap_onthefly'),method=method)
    with pytest.raises(ValueError,match='train_unet'):
        preflight_training({'vae_swap_source':'registry:sdxl','train_unet':False},method='full_finetune')
    with pytest.raises(ValueError,match='paired_spatial'):
        preflight_training({'vae_swap_source':'registry:sdxl','vae_swap_new_channel_init':'zero'},method='full_finetune')
