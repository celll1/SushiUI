"""Frozen streaming preserves preview residency and strict runtime policy."""
import pytest


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_ema_png_previews_and_pending_continuation(tmp_path,monkeypatch,method):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,method,'native',False,True,preview=True)


def test_corrupt_frozen_ownership_recipe_refuses_before_update(tmp_path,monkeypatch):
    from moss_image_frozen_swap_integration_test import test_real_ema_qwen_optimizer_pending_resume
    test_real_ema_qwen_optimizer_pending_resume(monkeypatch,tmp_path,'lora','native',False,True,corrupt_recipe=True)
