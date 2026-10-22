"""Inherited adapters and real INT8 export over the spatial Parent input port."""
import json
import pytest
import torch
from moss_image_clean_io_parent_spatial_checkpoint_test import converted


@pytest.mark.parametrize('method',['lora','relora','controlnet'])
def test_parent_spatial_adapters_pending_resume_and_generation(tmp_path,method):
    from moss_image_clean_io_adapters_test import test_clean_adapters_control_pending_resume_reload_unload_and_generation as acceptance
    _,path,_=converted(tmp_path,2,'hybrid')
    acceptance((tmp_path,path),tmp_path,method,'lora',False)


def test_parent_spatial_actual_convrot_retains_port_and_generates(tmp_path,monkeypatch):
    import moss_image_training_public_test as public
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.residual_unet import native_config
    from safetensors.torch import save_file
    original=public.package
    def wide(root):
        model=MOSSImageTransformer(**dict(native_config(original(root)),dim=256,ffn_dim=256,num_heads=4))
        directory=root/'base'/'transformer'
        (directory/'config.json').write_text(json.dumps(dict(native_config(model),_class_name='MOSSImageTransformer')))
        save_file(model.state_dict(),str(directory/'diffusion_pytorch_model.safetensors'))
        return model
    monkeypatch.setattr(public,'package',wide)
    _,path,_=converted(tmp_path)
    from core.models.moss_image.loader import load_components
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.adapters import count_quantized_linears
    before=load_components(path,torch_dtype=torch.float32)['transformer']
    packed=export_moss_full_checkpoint(path,path.parent)
    parts=load_components(packed,torch_dtype=torch.float32);model=parts['transformer']
    assert count_quantized_linears(model)>0
    for name,value in before.vae_latent_bridge.state_dict().items():
        torch.testing.assert_close(model.vae_latent_bridge.state_dict()[name],value,rtol=0,atol=0)
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='spatial-parent-packed',source_type='checkpoint',source=str(packed))
    images,_,_=manager.generate_txt2img(params(width=32,height=32,cfg_scale=1.,steps=2))
    assert images[0].size==(32,32)
