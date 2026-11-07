"""Physical canvas budgets and global-summary generation, without CUDA."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from core.models.anima.partition_generation import partition_geometry, resolve_model_partition_plan, AnimaPartitionExecutor
from hybrid_anima_test import native


def cnn28_model():
    from core.rewiring.spec import OPERATORS, build_spec
    from core.rewiring.hybrid_spec import build_hybrid_spec
    base = build_spec('anima', [dict(name='main', block_count=28)], [
        dict(id='middle', stream='main', parent=None, start_block=6, end_block=22,
             down_factor=[2, 2], **OPERATORS)], dict(synthetic='cnn28'))
    base['multiscale_regions'] = [dict(region='middle', width=256)]
    spec = build_hybrid_spec(base, stream_widths=dict(main=2048), boundaries=[
        dict(id='downup_middle', region='middle', rank=64, kernel=3)],
        refiners=[dict(id=f'local_main_{i}', stream='main', after_block=i, rank=64, kernel=3)
                  for i in range(0, 28, 4)],
        skips=[dict(id=f'skip_main_{i}_{27-i}', stream='main', source_after=i,
                    destination_before=27-i, rank=64) for i in range(0, 14, 2)])
    return SimpleNamespace(_residual_unet_spec=spec, patch_spatial=2, in_channels=16,
                           anima_partition_global_adapter=object())


def test_cnn_depth_does_not_widen_inputs_to_the_full_canvas():
    model = cnn28_model()
    geometry = partition_geometry(model)
    assert geometry == dict(pixel_token_stride=16, grid_multiple=2,
                            minimum_halo_tokens=0, token_multiplier=1, global_adapter=True,
                            execution='local')
    config = dict(mode='auto', halo_tokens=16, max_target_tokens=4096)
    before = deepcopy(config)
    plan = resolve_model_partition_plan(model, config, 92, 52)
    assert config == before
    assert len(plan.cores) >= 2 and all(box.tokens <= 4096 for box in plan.inputs)
    plan = resolve_model_partition_plan(model, dict(mode='manual', halo_tokens=16,
        layout=dict(axis='y', ratio=.5, first=None, second=None)), 92, 52)
    assert len(plan.cores) == 2 and all(box.tokens == (46+16)*52 for box in plan.inputs)


def test_preflight_refuses_before_any_gpu_or_text_work(monkeypatch):
    from core.pipeline_backends.anima import AnimaMixin
    from api.error_handlers import ValidationError
    model = cnn28_model()
    model.patch_temporal = 1
    mixin = AnimaMixin()
    mixin.anima_components = dict(transformer=model)
    monkeypatch.setattr(mixin, '_anima_move', lambda *a, **k: pytest.fail('GPU staging'))
    config = dict(prompt='a lantern', width=832, height=1472,
                  anima_partition=dict(mode='auto', halo_tokens=16, max_target_tokens=1024))
    with pytest.raises(ValidationError, match='Anima Auto') as error:
        mixin._generate_txt2img_anima(config)
    assert error.value.status_code == 400


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_native_hybrid_global_adapter_generation_uses_saved_summaries(native, dtype):
    from core.models.anima.partition_global import install
    from core.training.partition import PartitionBox
    model, _ = native
    model.eval().to(dtype)
    adapter = install(model, dict(schema_version=1, algorithm='anima_partition_global', latent_channels=4,
        hidden_dim=24, rank=6, summary_tokens=4, target_patch_size=2,
        coordinate_axes=['height', 'width']), dtype=dtype)
    torch.nn.init.normal_(adapter.out.weight, std=.1)
    x, t, text = torch.randn(1, 4, 1, 16, 24).to(dtype), torch.tensor([.4]).to(dtype), torch.randn(1, 3, 12).to(dtype)
    mask = torch.zeros(1, 1, 16, 24).to(dtype)
    options = {}
    config = dict(mode='manual', halo_tokens=0, layout=dict(axis='x', ratio=.5, first=None, second=None))
    plan = resolve_model_partition_plan(model, config, 8, 12)
    with torch.no_grad():
        expected = torch.empty_like(x)
        for core, box in zip(plan.cores, plan.inputs, strict=True):
            tile = model(x[..., 2*box.top:2*box.bottom, 2*box.left:2*box.right], t, text,
                         padding_mask=mask[..., 2*box.top:2*box.bottom, 2*box.left:2*box.right],
                         partition_full_latents=x, partition_box=PartitionBox(box.top, box.left, box.bottom, box.right))
            expected[..., 2*core.top:2*core.bottom, 2*core.left:2*core.right] = tile[...,
                2*(core.top-box.top):2*(core.bottom-box.top), 2*(core.left-box.left):2*(core.right-box.left)]
        output = AnimaPartitionExecutor(model, config, options=options)(x, t, text, padding_mask=mask)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert options['anima_partition_actual']['global_adapter'] is True
        assert len(options['anima_partition_actual']['regions']) == 2
        adapter.out.weight.zero_()
        without = AnimaPartitionExecutor(model, config)(x, t, text, padding_mask=mask)
        assert not torch.equal(without, output)


@pytest.mark.parametrize('height,width,count', [(128, 80, 2), (78, 114, 2), (96, 96, 2), (128, 128, 4)])
def test_cnn28_training_inputs_stay_below_the_full_canvas(height, width, count):
    from core.models.anima.partition_training import training_plan
    trainer = SimpleNamespace(config=dict(dit_partition_training_enabled=True, dit_partition_mode='token_threshold',
        dit_partition_full_frame_max_tokens=4096, dit_partition_halo_tokens=0), transformer=cnn28_model())
    plan = training_plan(trainer, torch.zeros(1, 16, 2*height, 2*width))
    assert len(plan.regions) == count
    assert max(region.input.tokens for region in plan.regions) < height*width
