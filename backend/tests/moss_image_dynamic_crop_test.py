"""Dynamic Control pixels and saved latent windows must share exact crops."""
import pytest
from moss_image_online_concept_test import test_actual_online_concept_pending_resume as run_combined


@pytest.mark.parametrize('latent_mode',['onthefly_gpu','swap_onthefly'])
@pytest.mark.parametrize('mode',['random','none'])
@pytest.mark.parametrize('preprocess',[False,True])
def test_actual_dynamic_control_pixels_and_moved_pending_resume(tmp_path,monkeypatch,latent_mode,mode,preprocess):
    run_combined(tmp_path,monkeypatch,'controlnet',True,regular_mode=mode,pixel_strategy='random_crop',
        latent_mode=latent_mode,control_preprocess=preprocess,checkpoint='window' if latent_mode=='swap_onthefly' else 2)


def test_public_dynamic_crop_worker(tmp_path,monkeypatch):
    from moss_image_online_runner_test import test_public_geometry_reaches_worker_dispatch as worker
    worker(tmp_path,monkeypatch,'controlnet',True,'concept',pixel_strategy='random_crop')
