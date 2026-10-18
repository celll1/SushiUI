"""A trained target-width codec keeps its layout in effective and PNG metadata."""
import json
from PIL import Image
import torch


def test_target_layout_is_saved_with_actual_generation_and_png(tmp_path,monkeypatch):
    from moss_image_vae_swap_test import test_full_swap_train_save_restore_and_resume
    from core.models.moss_image.loader import load_components
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from utils import image_utils
    test_full_swap_train_save_restore_and_resume(tmp_path,16,3,True)
    artifact=tmp_path/'run'/'run_step_000002.safetensors'
    parts=load_components(artifact,torch_dtype=torch.float32)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='target-codec',source_type='checkpoint',source=str(artifact))
    values=params(width=64,height=32,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(values)
    expected=dict(format='target_channels_v1',vae_channels=3,backbone_channels=3,packed_channels=12,vae_scale_factor=16,dit_pixel_stride=32)
    assert values['moss_image_actual']['codec_layout']==expected
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],values,model_info=manager.current_model_info,output_filename='target.png')
    with Image.open(tmp_path/name) as saved:
        assert json.loads(saved.info['moss_image_actual'])['codec_layout']==expected
    assert not torch.cuda.is_initialized()
