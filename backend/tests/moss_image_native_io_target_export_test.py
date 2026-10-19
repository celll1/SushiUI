"""Plain biased summaries retain exact FP32 state through INT8 ConvRot export."""
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.native_io_conversion import export_checkpoint
from moss_image_native_io_target_checkpoint_test import target_checkpoint


@pytest.mark.parametrize('scale',[2,16])
def test_target_plain_convrot_export_preserves_biased_summary_and_parent(tmp_path,scale):
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.adapters import count_quantized_linears
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    saved,_=target_checkpoint(tmp_path,scale,'preserve_nd','hybrid_refiner',True,wide=True)
    plain,_=export_checkpoint(saved,tmp_path/'plain')
    source=load_components(plain,torch_dtype=torch.float32)['transformer']
    packed=export_moss_full_checkpoint(plain,tmp_path/'plain')
    parts=load_components(packed,torch_dtype=torch.float32);model=parts['transformer']
    assert count_quantized_linears(model)>0 and model.moss_partition_global_adapter.projection_bias
    for key,value in source.moss_partition_global_adapter.state_dict().items():
        actual=model.moss_partition_global_adapter.state_dict()[key]
        assert actual.dtype==torch.float32 and torch.equal(value,actual)
    for key,value in source.parent_token_io.state_dict().items():assert torch.equal(value,model.parent_token_io.state_dict()[key])
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='target-plain-convrot',source_type='checkpoint',source=str(packed))
    request=params(width=64,height=64,cfg_scale=1.)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,64)
    assert request['moss_image_actual']['provenance']['native_codec_io']['source_channel_io']=='target_channels_v1'
    assert not torch.cuda.is_initialized()
