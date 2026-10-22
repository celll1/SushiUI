"""Real legacy Parent clean packages, training continuation and CPU worker."""
import asyncio
import hashlib
import json
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.native_io_conversion import export_checkpoint
from moss_image_native_io_hidden_grid_test import legacy
from moss_image_native_io_pixel_residency_test import plan
from moss_image_native_io_api_test import api,wait


def converted(root,scale=2,layout='flat'):
    source,_=legacy(root,scale,layout)
    manifest,_=plan(root);document=json.loads(manifest.read_text());document.update(width=128,height=128)
    manifest.write_text(json.dumps(document))
    output,report=export_checkpoint(source,root/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
    return source,output,report


@pytest.mark.parametrize('scale',[2,16])
@pytest.mark.parametrize('layout',['flat','hybrid'])
def test_legacy_parent_clean_save_restore_generation_and_full_update(tmp_path,scale,layout):
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_vae_swap_test import dataset
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    source,path,report=converted(tmp_path,scale,layout)
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    parts=load_components(path,torch_dtype=torch.float32);model=parts['transformer']
    assert model.vae_latent_bridge.declaration['moss_parent_input']=='spatial_v1'
    assert report['source_input_conversion']['parent_input']=='spatial_v1'
    assert parts['provenance']['clean_codec_io']['source_input_conversion']['parent_input']=='spatial_v1'
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='parent-spatial-clean',source_type='checkpoint',source=str(path))
    images,_,_=manager.generate_txt2img(params(width=128,height=128,cfg_scale=1.,steps=2))
    assert images[0].size==(128,128)
    trainer=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'full'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=231,bundle_vae=True))
    prior=trainer.transformer.vae_latent_bridge.parent_input_halo.detach().clone()
    trainer.train([dataset(tmp_path)],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[128],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    assert not torch.equal(trainer.transformer.vae_latent_bridge.parent_input_halo,prior)
    restored=load_components(tmp_path/'full'/'full_step_000002.safetensors',torch_dtype=torch.float32)
    torch.testing.assert_close(restored['transformer'].vae_latent_bridge.parent_input_halo,trainer.transformer.vae_latent_bridge.parent_input_halo,rtol=0,atol=0)
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before


def test_parent_clean_pending_full_continuation(tmp_path,monkeypatch):
    import moss_image_clean_io_checkpoint_test as acceptance
    monkeypatch.setattr(acceptance,'converted',converted)
    acceptance.test_real_clean_checkpoint_restore_generation_metadata_and_full_resume(tmp_path,monkeypatch)


def test_public_parent_clean_worker(tmp_path,api):
    request,_=api;source,_=legacy(tmp_path,2);manifest,_=plan(tmp_path)
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    async def exercise():
        response=await request('POST','/training/runs/1810/native-io',json=dict(output_prediction='sample',calibration_manifest=str(manifest),ridge=.01))
        assert response.status_code==202,response.text
        result=await wait(request)
        assert result['state']=='completed',result
        assert result['cuda_initialized'] is False
        return result
    result=asyncio.run(exercise());parts=load_components(result['path'],torch_dtype=torch.float32)
    assert parts['transformer'].vae_latent_bridge.declaration['moss_parent_input']=='spatial_v1'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
