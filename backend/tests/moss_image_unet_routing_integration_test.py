"""Public and actual trainer integration for resolution-aware MOSS U-Net TREAD."""
import pytest
from moss_image_unet_routing_test import options


def config(kind='combined'):
    return dict(options(kind,'down'),repa_enable=False)


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid_recompute','parent_hybrid'])
@pytest.mark.parametrize('method',['full','lora','relora'])
@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('kind',['tread','combined'])
def test_actual_qwen_pending_optimizer_ema_and_generation(tmp_path,monkeypatch,profile,method,packed,kind):
    import moss_image_unet_stochastic_test as shared
    monkeypatch.setattr(shared,'OPTIONS',config(kind))
    shared.test_actual_pending_qwen_optimizer_and_native_reload(tmp_path,profile,method,packed)


@pytest.mark.parametrize('profile',['gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('method',['full','lora','relora'])
def test_fullframe_pending_continuation(tmp_path,monkeypatch,profile,method):
    import moss_image_unet_stochastic_test as shared
    monkeypatch.setattr(shared,'OPTIONS',config())
    shared.test_actual_pending_qwen_optimizer_and_native_reload(tmp_path,profile,method,False,partitioned=False)


@pytest.mark.parametrize('profile',['residual','gated','parent','hybrid_recompute'])
@pytest.mark.parametrize('method',['full_finetune','lora','relora'])
def test_public_inherited_route_create_edit_yaml(tmp_path,monkeypatch,profile,method):
    import moss_image_unet_stochastic_test as shared
    monkeypatch.setattr(shared,'OPTIONS',config())
    shared.test_public_inherited_unet_stochastic_create_edit_yaml(tmp_path,monkeypatch,profile,method)


@pytest.mark.parametrize('aligned',[False,True])
@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_refiner_codec_qwen_ema_png_generation(tmp_path,aligned,mode):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,aligned,mode,extra=config())


@pytest.mark.parametrize('partitioned',[False,True])
def test_fresh_preserve_nd_codec_pending_continuation(tmp_path,monkeypatch,partitioned):
    import moss_image_unet_stochastic_test as shared
    monkeypatch.setattr(shared,'OPTIONS',config())
    shared.test_fresh_preserve_nd_codec_stochastic_pending_continuation(tmp_path,monkeypatch,partitioned)


@pytest.mark.parametrize('profile',['gated','parent_hybrid'])
@pytest.mark.parametrize('method',['full','lora','relora'])
def test_repa_projector_and_optimizer_pending_continuation(tmp_path,monkeypatch,profile,method):
    import moss_image_unet_stochastic_repa_test as shared
    monkeypatch.setattr(shared,'OPTIONS',config())
    shared.test_stochastic_unet_repa_projector_and_optimizer_continue(tmp_path,monkeypatch,profile,method)
