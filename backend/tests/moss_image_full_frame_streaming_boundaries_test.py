"""Full-frame CPU optimizer, calibrated codecs and ordinary previews."""
import pytest


def test_full_canvas_adafactor_complete_update_and_pending_resume(tmp_path,monkeypatch):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,'full','native',False,
        optimizer='adafactor',partitioned=False)


@pytest.mark.parametrize('method',['full','relora'])
def test_full_canvas_native_png_preview_and_resume(tmp_path,monkeypatch,method):
    from moss_image_partition_streaming_test import test_pending_qwen_optimizer_merge_and_generation
    test_pending_qwen_optimizer_merge_and_generation(tmp_path,monkeypatch,method,'native',False,
        preview=True,partitioned=False)


@pytest.mark.parametrize('mode',['joint','refiner_only','base_only'])
def test_full_canvas_calibrated_codec_refiner_streaming(tmp_path,monkeypatch,mode):
    import moss_image_partition_refiner_test as shared
    from moss_image_full_frame_streaming_test import test_full_canvas_refiner_pending_qwen_ema_preview_reload
    import moss_image_codec_partition_test as codecs
    from core.training.full_parameter_trainer import FullParameterTrainer
    source=codecs.aligned_source;source_init=FullParameterTrainer.__init__
    def prepare_source(*args,**kwargs):
        with monkeypatch.context() as context:
            context.setattr(FullParameterTrainer,'__init__',source_init)
            return source(*args,**kwargs)
    monkeypatch.setattr(codecs,'aligned_source',prepare_source)
    original=shared.test_actual_qwen_ema_preview_generation_and_mode_continuation
    def calibrated(root,aligned,update_mode,**kwargs):
        assert not aligned
        return original(root,True,update_mode,global_summary=True,**kwargs)
    monkeypatch.setattr(shared,'test_actual_qwen_ema_preview_generation_and_mode_continuation',calibrated)
    test_full_canvas_refiner_pending_qwen_ema_preview_reload(tmp_path,monkeypatch,mode,'combined')
