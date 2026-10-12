"""Patch-only Iris continuation under the actual default CPU SDPA selection."""
import pytest
from iris_3b_full_trainer_test import cpu_threads


@pytest.mark.parametrize('method',['full_finetune','lora'])
@pytest.mark.parametrize('profile,swap,folded',[('native',False,False),('residual',False,False),
    ('hybrid',False,False),('hybrid',True,False),('native',True,False),('residual',True,False),('native',True,True)])
def test_default_attention_patch_only_update_resume_and_samplers(tmp_path,monkeypatch,method,profile,swap,folded):
    from iris_3b_patch_only_training_test import test_patch_only_region_crop_regularization_save_resume_and_rgb_samplers as actual
    actual(tmp_path,monkeypatch,method,profile,swap,folded)
