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


def test_reported_canvas_is_impossible_with_4096_and_does_not_change_settings():
    model = cnn28_model()
    geometry = partition_geometry(model)
    assert geometry == dict(pixel_token_stride=16, grid_multiple=2,
                            minimum_halo_tokens=80, token_multiplier=1, global_adapter=True)
    config = dict(mode='auto', halo_tokens=16, max_target_tokens=4096)
    before = deepcopy(config)
    with pytest.raises(ValueError, match=r'Anima Auto.*4096.*halo 80.*4784'):
        resolve_model_partition_plan(model, config, 92, 52)
    assert config == before
    assert resolve_model_partition_plan(model, dict(config, max_target_tokens=4784), 92, 52) is None
    plan = resolve_model_partition_plan(model, dict(mode='manual', halo_tokens=16,
        layout=dict(axis='y', ratio=.5, first=None, second=None)), 92, 52)
    assert len(plan.cores) == 2 and all(box.tokens == 4784 for box in plan.inputs)


def test_preflight_refuses_before_any_gpu_or_text_work(monkeypatch):
    from core.pipeline_backends.anima import AnimaMixin
    from api.error_handlers import ValidationError
    model = cnn28_model()
    model.patch_temporal = 1
    mixin = AnimaMixin()
    mixin.anima_components = dict(transformer=model)
    monkeypatch.setattr(mixin, '_anima_move', lambda *a, **k: pytest.fail('GPU staging'))
    config = dict(prompt='a lantern', width=832, height=1472,
                  anima_partition=dict(mode='auto', halo_tokens=16, max_target_tokens=4096))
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
    with torch.no_grad():
        expected = model(x, t, text, padding_mask=mask, partition_full_latents=x,
                         partition_box=PartitionBox(0, 0, 8, 12))
        output = AnimaPartitionExecutor(model, config, options=options)(x, t, text, padding_mask=mask)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert options['anima_partition_actual']['global_adapter'] is True
        assert len(options['anima_partition_actual']['regions']) == 2
        adapter.out.weight.zero_()
        without = AnimaPartitionExecutor(model, config)(x, t, text, padding_mask=mask)
        assert not torch.equal(without, output)
