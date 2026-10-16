"""Production forward, artifact and update-scope integration for the Anima port."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from core.models.components.local_refiner import (
    METADATA_KEY, MODULE_NAME, create_refiner, manifest_entry, metadata_for,
)
from core.models.anima.local_refiner import make_spec, prepare_training
from backend.tests.vae_swap_noise_leak_test import _estimated_pair


def tiny(dtype=torch.float32):
    from core.models.anima.anima_models import Anima
    model = Anima(max_img_h=32, max_img_w=32, max_frames=1, in_channels=6, out_channels=6,
        model_channels=24, num_blocks=2, num_heads=2, mlp_ratio=1., crossattn_emb_channels=12,
        use_adaln_lora=True, adaln_lora_dim=8, use_llm_adapter=False)
    model.add_module("vae_latent_bridge", _estimated_pair(2, 4,
        codec_identities=dict(source_identity="synthetic-source", target_identity="synthetic-target")))
    return model.to(dtype=dtype)


def equip(model, mode="joint"):
    from core.models.anima.residual_unet import native_config
    spec = make_spec(native_config(model), model.vae_latent_bridge.declaration, "image_p2_k128_l4")
    model.add_module(MODULE_NAME, create_refiner(spec, seed=17))
    model.local_refiner_manifest = dict(version=1, minimum_reader="sushi_local_refiner_v1",
        entries=[manifest_entry(spec, prefix=MODULE_NAME+".", seed=17)])
    model.local_refiner_training_mode = mode
    return model


def call(model, x, t, text, **kwargs):
    return model(x, t.to(x.dtype), text, padding_mask=x.new_zeros(x.shape[0], 1, *x.shape[-2:]), **kwargs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_forward_identity_leak_guard_and_post_output_bridge_gradients(dtype):
    model = tiny(dtype)
    x, t, text = torch.randn(2, 4, 1, 8, 12, dtype=dtype), torch.tensor([.2, .8]), torch.randn(2, 3, 12, dtype=dtype)
    baseline = call(model, x, t, text)
    equip(model)
    assert torch.equal(baseline, call(model, x, t, text, alignment_noise=torch.randn_like(x)))
    torch.nn.init.normal_(model.latent_detail_refiner.out.weight, std=.01)
    first = call(model, x, t, text, alignment_noise=torch.randn_like(x))
    second = call(model, x, t, text, alignment_noise=torch.randn_like(x)*7)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert not torch.equal(first, baseline)
    first.float().square().mean().backward()
    assert model.latent_detail_refiner.context_proj.weight.grad.abs().sum() > 0
    assert model.vae_latent_bridge.output.projection.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["joint", "refiner_only", "base_only"])
def test_three_modes_and_shared_forward_autograd(mode):
    model = equip(tiny(), mode)
    model.requires_grad_(True).train()
    prepare_training(model)
    x, t, text = torch.randn(2, 4, 1, 8, 8), torch.tensor([.3, .8]), torch.randn(2, 3, 12)
    torch.nn.init.normal_(model.latent_detail_refiner.out.weight, std=.01)
    call(model, x, t, text).square().mean().backward()
    assert (model.latent_detail_refiner.out.weight.grad is not None) == (mode != "base_only")
    assert (model.final_layer.linear.weight.grad is not None) == (mode != "refiner_only")
    assert (model.latent_detail_refiner.context_proj.weight.grad is not None) == (mode != "base_only")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sharded", [False, True])
def test_native_loader_strict_round_trip_and_missing_branch_refusal(tmp_path, dtype, sharded):
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.residual_unet import native_config
    from core.models.components.spatial_swap import artifact_metadata
    from safetensors.torch import save_file
    model = equip(tiny(dtype)).eval().requires_grad_(False)
    metadata = dict(artifact_metadata(model), **metadata_for(model), transformer_config=json.dumps(native_config(model)))
    state = {"net."+name: value.contiguous() for name, value in model.state_dict().items()}
    path = tmp_path / "equipped.safetensors"
    save_file(state, str(path), metadata=metadata)
    if sharded:
        from core.models.common.single_file_format import save_single_file_state
        load_path = save_single_file_state(state, metadata, str(tmp_path / "sharded.safetensors"), max_shard_bytes=2**20)
    else:
        load_path = str(path)
    restored = load_anima_dit(load_path, dtype=dtype, device="cpu")
    assert all(p.dtype == torch.float32 for p in restored.latent_detail_refiner.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    x, t, text = torch.randn(2, 4, 1, 8, 8, dtype=dtype), torch.tensor([.3, .8]), torch.randn(2, 3, 12, dtype=dtype)
    # State equality is exact above; the CPU forward allows normal FP32 roundoff.
    torch.testing.assert_close(call(model, x, t, text), call(restored, x, t, text))
    bad = dict(state)
    bad.pop("net.latent_detail_refiner.out.weight")
    save_file(bad, str(path), metadata=metadata)
    with pytest.raises(ValueError, match="missing or unexpected"):
        load_anima_dit(str(path), dtype=dtype, device="cpu")


def test_real_partition_remains_refused_for_initial_profile():
    from core.training.partition import PartitionBox
    model = equip(tiny())
    with pytest.raises(ValueError, match="full-grid"):
        model(torch.randn(1, 4, 1, 8, 8), torch.tensor([.5]), torch.randn(1, 3, 12), partition_box=PartitionBox(0, 0, 4, 4))


@pytest.mark.parametrize("route", ["txt2img", "img2img", "inpaint"])
def test_public_sampling_routes_refine_both_cfg_sides_on_each_evaluation(route):
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    model = equip(tiny()).eval()
    seen = []
    model.latent_detail_refiner.register_forward_pre_hook(lambda _module, args: seen.append(args[2].detach().clone()))
    cond = dict(prompt_embeds=torch.randn(1, 3, 12), t5_input_ids=None, t5_attn_mask=None, source_mask=None)
    uncond = dict(cond, prompt_embeds=torch.zeros(1, 3, 12))
    kwargs = dict(transformer=model, scheduler=AnimaFlowMatchScheduler(), cond_embeds=cond,
        uncond_embeds=uncond, num_inference_steps=2, guidance_scale=3.,
        generator=torch.Generator().manual_seed(9), device="cpu", dtype=torch.float32, spectrum_params={})
    if route == "txt2img":
        kwargs.update(height=128, width=128)
    else:
        kwargs.update(init_latents=torch.zeros(1, 4, 1, 8, 8), denoising_strength=1.)
    if route == "inpaint":
        kwargs["mask_latents"] = torch.ones(1, 1, 1, 8, 8)
    result = getattr(ops, "sample_"+route)(**kwargs)
    assert torch.isfinite(result).all() and result.shape == (1, 4, 1, 8, 8)
    assert len(seen) == 4
    assert not torch.equal(seen[0], seen[1])


def test_inference_and_planned_partition_capabilities_are_explicit():
    from core.models.anima.local_refiner import validate_buckets, validate_inference
    from core.training.bucketing import BucketResolution
    model = equip(tiny())
    for option in (dict(spectrum_enable=True), dict(fbcache_enable=True), dict(use_torch_compile=True)):
        with pytest.raises(ValueError, match="not supported|does not support"):
            validate_inference(model, option)
    trainer = SimpleNamespace(transformer=model, config=dict(dit_partition_training_enabled=True,
        dit_partition_mode="token_threshold", dit_partition_full_frame_max_tokens=64))
    validate_buckets(trainer, SimpleNamespace(buckets={BucketResolution(256, 256): []}))
    with pytest.raises(ValueError, match="partition execution"):
        validate_buckets(trainer, SimpleNamespace(buckets={BucketResolution(512, 256): []}))


def test_training_attach_uses_the_trainer_method_channel_and_preserves_rng():
    from core.models.anima.local_refiner import configure_training
    trainer = SimpleNamespace(transformer=tiny(), config=dict(latent_refiner="attach",
        latent_refiner_profile="image_p2_k128_l4", latent_refiner_training_mode="refiner_only"),
        trains_base_weights=True, train_unet=True, model_path="test", seed=17)
    rng = torch.get_rng_state()
    configure_training(trainer)
    assert torch.equal(rng, torch.get_rng_state())
    assert trainer.local_refiner_newly_attached
    assert trainer.transformer.local_refiner_training_mode == "refiner_only"


def test_missing_codec_identity_cannot_be_replaced_by_channel_geometry():
    from core.models.anima.residual_unet import native_config
    model = tiny()
    model.vae_latent_bridge.declaration.pop("target_identity")
    with pytest.raises(ValueError, match="codec identities"):
        make_spec(native_config(model), model.vae_latent_bridge.declaration, "image_p2_k128_l4")
