"""Same spatial compression also retains learned target Parent coordinates."""
import json
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.native_io_conversion import export_checkpoint
from moss_image_native_io_target_checkpoint_test import target_checkpoint
from moss_image_native_io_hidden_grid_test import manifest


@pytest.mark.parametrize('policy',['target_native','preserve_nd'])
@pytest.mark.parametrize('calibrated',[False,True])
def test_same_scale_target_global_refiner_conversion(tmp_path,policy,calibrated):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    saved,_=target_checkpoint(tmp_path,8,policy,'hybrid_refiner',True)
    options={}
    if calibrated:
        path=manifest(tmp_path);data=json.loads(path.read_text(encoding='utf-8'));data.update(width=128,height=128)
        path.write_text(json.dumps(data),encoding='utf-8');options=dict(calibration_manifest=path,ridge=.01)
    output,report=export_checkpoint(saved,tmp_path/'plain',**options)
    parts=load_components(output,torch_dtype=torch.float32);model=parts['transformer']
    assert model.config.latent_channels==12 and model.moss_partition_global_adapter.projection_bias
    if policy=='preserve_nd':
        grid=model._residual_unet_spec['parent_grid'];assert grid['source_stride']==grid['target_stride']==16
        assert report['structure']['parent_io']['factor']==1
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='target-plain-same-scale',source_type='checkpoint',source=str(output))
    images,_,_=manager.generate_txt2img(params(width=64,height=64,cfg_scale=1.))
    assert images[0].size==(64,64) and not torch.cuda.is_initialized()
