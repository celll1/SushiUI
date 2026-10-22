"""Standalone acceptance uses the production manager's shared generation helpers."""
from pathlib import Path

import pytest
import torch

from moss_image_loader_test import saved_components
from moss_image_generation_backend_test import params


@pytest.mark.parametrize('tiling',[False,True])
def test_probe_owner_runs_actual_sampling_and_decode(tmp_path,monkeypatch,tiling):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    from probe_moss_image_gpu import create_owner
    from core.pipeline import DiffusionPipelineManager
    owner=create_owner('cpu')
    assert type(owner) is DiffusionPipelineManager
    components=saved_components(tmp_path)
    owner._install_moss_image(components,model_id='probe',source_type='diffusers',source=str(tmp_path/'base'))
    values=params(vae_tiling=tiling)
    progress=[]
    images,seed,_=owner._generate_txt2img_moss_image(values,progress_callback=lambda *args:progress.append(args))
    assert len(images)==1 and images[0].size==(48,32) and seed==14
    assert [event[0] for event in progress]==[1,2]
    actual=values['moss_image_actual']['vae_tiling']
    assert actual['configured'] and actual['restored']
    assert actual['targets'][0]['successful_decodes']==1
    assert all(parameter.device.type=='cpu' for key in ('transformer','text_encoder','vae')
               for parameter in components[key].parameters())
    assert not torch.cuda.is_initialized()
