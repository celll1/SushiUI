"""Owned journals keep REPA pixels; ephemeral buffers retain their real warning."""
import pytest
import torch
from core.training.repa import INJECTED_BATCH_SKIP_CODE,injected_batch_skip_notice


@pytest.mark.parametrize('persistent',[False,True])
def test_skip_notice_follows_source_lifetime(persistent):
    value=injected_batch_skip_notice('swap_onthefly',True,True,2,3,persistent_sources=persistent)
    assert (value is None)==persistent


def test_ephemeral_repa_swap_run_emits_warning_without_local_shadow(tmp_path,monkeypatch,*,outpaint=False):
    from core.training import base_trainer,danbooru_image_augment
    from core.training.ops import moss_image_ops as ops
    from moss_image_frozen_caption_relora_test import source
    from moss_image_learning_rates_test import make_owner
    from moss_image_crop_augmentation_test import dataset
    from moss_image_control_training_test import train
    from moss_image_online_crop_test import fake_collector
    from moss_image_repa_test import OPTIONS,stub_teacher
    source(tmp_path,'parent_hybrid',packed=True);fake_collector(monkeypatch);stub_teacher(monkeypatch)
    collector=danbooru_image_augment.DanbooruImageCollector
    class ReadyCollector(collector):
        def drain_batch(self,n):
            values=super().drain_batch(n)
            for value in values:value.bucket_w=64;value.bucket_h=64
            return values
    monkeypatch.setattr(danbooru_image_augment,'DanbooruImageCollector',ReadyCollector)
    codes=[];native=base_trainer.emit_training_warning;rows=[];step=ops.train_step
    def warning(*args,**kwargs):codes.append(kwargs.get('code'));return native(*args,**kwargs)
    def observed(owner,ctx):rows.append(ctx.repa_pixels is not None);return step(owner,ctx)
    monkeypatch.setattr(base_trainer,'emit_training_warning',warning);monkeypatch.setattr(ops,'train_step',observed)
    config=dict(OPTIONS,danbooru_aug_enable=True,danbooru_aug_queries='cat',danbooru_aug_injection_interval=1,
        danbooru_aug_deficiency_enable=False,latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu',bucket_strategy='resize')
    constructor=dict(conditioning_mode='outpaint') if outpaint else {}
    config.update(constructor)
    owner=make_owner(tmp_path,tmp_path/'run','controlnet' if outpaint else 'lora',extra=config,constructor_options=constructor)
    train(owner,dataset(tmp_path),total_steps=6,num_epochs=6,base_resolutions=[64],text_encoding_mode='onthefly_gpu',latent_encoding_mode='swap_onthefly')
    assert codes.count(INJECTED_BATCH_SKIP_CODE)==(0 if outpaint else 1)
    assert owner._optimizer_update_step==6 and len(rows)==6 and any(rows)
    assert all(rows)==outpaint
    assert not torch.cuda.is_initialized()


def test_retained_outpaint_pixels_receive_repa_without_skip_warning(tmp_path,monkeypatch):
    test_ephemeral_repa_swap_run_emits_warning_without_local_shadow(tmp_path,monkeypatch,outpaint=True)
