"""Explicit Full materialization precedes inherited packed-refiner validation."""
import pytest


@pytest.mark.parametrize('aligned',[False,True])
def test_packed_refiner_inherit_folded_qwen_ema_and_pending_resume(tmp_path,aligned):
    from moss_image_partition_refiner_test import test_actual_qwen_ema_preview_generation_and_mode_continuation
    from moss_image_unet_folded_integration_test import OPTIONS
    test_actual_qwen_ema_preview_generation_and_mode_continuation(tmp_path,aligned,'joint',extra=OPTIONS,packed_inherit=True)
