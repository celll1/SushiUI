"""Owned online media must preserve exact Control REPA pixels through resume."""
import pytest
from moss_image_online_concept_test import test_actual_online_concept_pending_resume as actual_combined


def combined(tmp_path,monkeypatch,*args,**kwargs):
    from core.training import base_trainer
    from core.training.repa import INJECTED_BATCH_SKIP_CODE
    native=base_trainer.emit_training_warning;codes=[]
    def warning(*values,**options):
        codes.append(options.get('code'));return native(*values,**options)
    with monkeypatch.context() as local:
        local.setattr(base_trainer,'emit_training_warning',warning)
        actual_combined(tmp_path,monkeypatch,*args,**kwargs)
    assert INJECTED_BATCH_SKIP_CODE not in codes


@pytest.mark.parametrize('strategy',['resize','crop','random_crop'])
@pytest.mark.parametrize('mode',['onthefly_gpu','swap_onthefly'])
@pytest.mark.parametrize('generated',[False,True])
def test_owned_online_repa_pixels_and_pending_window_resume(tmp_path,monkeypatch,strategy,mode,generated):
    combined(tmp_path,monkeypatch,'controlnet',True,regular_mode='random',latent_mode=mode,
        pixel_strategy=strategy,control_preprocess=generated,repa=True,
        checkpoint='window' if mode=='swap_onthefly' else 2,
        randomized=strategy=='random_crop',seed=-1 if strategy=='random_crop' else 17)


@pytest.mark.parametrize('generated',[False,True])
def test_online_repa_second_epoch_continuation(tmp_path,monkeypatch,generated):
    combined(tmp_path,monkeypatch,'controlnet',True,regular_mode='none',latent_mode='swap_onthefly',
        pixel_strategy='random_crop',control_preprocess=generated,repa=True,epoch_based=True,checkpoint='late')


def test_transport_mocked_collector_thread_with_online_repa(tmp_path,monkeypatch):
    combined(tmp_path,monkeypatch,'controlnet',True,regular_mode='random',latent_mode='swap_onthefly',
        pixel_strategy='random_crop',control_preprocess=True,repa=True,checkpoint='window',real_worker=True)


def test_public_online_concept_repa_worker(tmp_path,monkeypatch):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch as worker
    from moss_image_repa_test import OPTIONS,stub_teacher
    stub_teacher(monkeypatch)
    worker(tmp_path,monkeypatch,'controlnet',True,'concept',pixel_strategy='random_crop',
        latent_mode='swap_onthefly',extra_options=OPTIONS)
