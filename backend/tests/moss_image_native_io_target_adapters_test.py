"""Biased plain summaries survive inherited adapters and retired output-noise sources."""
import json
import pytest
import torch
from core.models.moss_image.native_io_conversion import export_checkpoint
from core.models.moss_image.loader import load_components
from moss_image_native_io_target_checkpoint_test import target_checkpoint


@pytest.mark.parametrize('scale',[2,16])
@pytest.mark.parametrize('method,algorithm,dora',[('lora','lora',False),('relora','lora',False),('controlnet','lora',False),('lora','loha',False),('lora','lokr',False),('lora','lora',True)])
def test_target_plain_global_adapter_continuation_and_generation(tmp_path,monkeypatch,scale,method,algorithm,dora):
    import moss_image_native_io_training_test as acceptance
    saved,_=target_checkpoint(tmp_path/'source',scale,'preserve_nd','hybrid',True)
    artifact,_=export_checkpoint(saved,tmp_path/'plain')
    monkeypatch.setattr(acceptance,'source',lambda *args,**kwargs:artifact)
    acceptance.test_actual_adapter_pending_continuation_and_generation(tmp_path,method,scale,1 if scale==2 else 3,'hybrid',algorithm=algorithm,dora=dora,summary=True)


@pytest.mark.parametrize('policy',['target_native','preserve_nd'])
def test_target_retired_output_noise_and_refiner_history_convert(tmp_path,policy):
    from core.models.moss_image.target_channel_io import retire_output_noise
    saved,owner=target_checkpoint(tmp_path,16,policy,'hybrid_refiner',True)
    parts=load_components(saved,torch_dtype=torch.float32);model=parts['transformer']
    with torch.no_grad():model.vae_latent_bridge.output_noise.zero_()
    model.vae_latent_bridge.output_noise.requires_grad_(False)
    retire_output_noise(model)
    before=json.loads(json.dumps(model.local_refiner_manifest))
    assert before['resizes'] and not hasattr(model.vae_latent_bridge,'output_noise')
    owner.transformer=model
    source=owner.adapter.write_checkpoint(2,0,tmp_path/'retired.safetensors')
    output,report=export_checkpoint(source,tmp_path/'retired_plain')
    loaded=load_components(output,torch_dtype=torch.float32)['transformer']
    assert report['structure']['source_refiner']==before and not loaded.local_refiner_manifest.get('resizes')
    assert loaded.moss_partition_global_adapter.projection_bias and not hasattr(loaded,'vae_latent_bridge')
    assert not torch.cuda.is_initialized()
