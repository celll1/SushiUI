"""Legacy spatial clean migration through real save, generation and CPU API."""
from copy import deepcopy
import asyncio
import hashlib
import json
import pytest
import torch
from core.models.moss_image.loader import load_components
from core.models.moss_image.native_io_conversion import export_checkpoint
from core.models.components.target_channel_io import predicts_clean
from moss_image_native_io_api_test import api, legacy, wait
from moss_image_native_io_structure_test import equipped
from moss_image_native_io_pixel_residency_test import plan


@pytest.mark.parametrize('layout',['flat','residual','gated','hybrid'])
def test_saved_legacy_clean_structure_generation_and_full_training(tmp_path,layout):
    from core.pipeline import DiffusionPipelineManager
    from core.training.full_parameter_trainer import FullParameterTrainer
    from moss_image_generation_backend_test import params
    from moss_image_vae_swap_test import dataset
    source=equipped(tmp_path,layout,False)
    original=load_components(source,torch_dtype=torch.float32)['transformer']
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    manifest,_=plan(tmp_path)
    document=json.loads(manifest.read_text());document.update(width=64,height=64)
    manifest.write_text(json.dumps(document))
    path,report=export_checkpoint(source,tmp_path/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
    parts=load_components(path,torch_dtype=torch.float32);model=parts['transformer']
    assert predicts_clean(model) and model.vae_latent_bridge.ready
    record=report['source_input_conversion']
    assert record['input_width']==2 and record['output_channels']==1
    assert parts['provenance']['clean_codec_io']['source_input_conversion']==record
    for name,value in original.state_dict().items():
        if name.startswith(('layers.','rewiring_')):torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)
    if layout!='flat':
        from core.rewiring.spec import rebase_spec
        assert model._residual_unet_spec==rebase_spec(original._residual_unet_spec,record['target_config'])
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='legacy-clean',source_type='checkpoint',source=str(path))
    request=params(width=64,height=64,cfg_scale=1.,steps=2)
    images,_,_=manager.generate_txt2img(request)
    assert images[0].size==(64,64)
    assert request['moss_image_actual']['provenance']['clean_codec_io']['source_input_conversion']==record
    trainer=FullParameterTrainer(model_path=str(path),output_dir=str(tmp_path/'full'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=97,bundle_vae=True,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    assert trainer.arch.prediction_target=='sample'
    initial=trainer.transformer.vae_latent_bridge.output_time.detach().clone()
    trainer.train([dataset(tmp_path)],num_epochs=2,total_steps=2,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[64],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    assert not torch.equal(initial,trainer.transformer.vae_latent_bridge.output_time)
    saved=load_components(tmp_path/'full'/'full_step_000002.safetensors',torch_dtype=torch.float32)
    assert saved['provenance']['clean_codec_io']['source_input_conversion']==record
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before
    assert not torch.cuda.is_initialized()


def test_public_cpu_worker_accepts_legacy_sample(tmp_path,api):
    request,_=api;source=legacy(tmp_path);manifest,_=plan(tmp_path)
    before=hashlib.sha256(source.read_bytes()).hexdigest()
    async def exercise():
        response=await request('POST','/training/runs/1810/native-io',json=dict(output_prediction='sample',calibration_manifest=str(manifest),ridge=.01))
        assert response.status_code==202,response.text
        result=await wait(request)
        assert result['state']=='completed',result
        assert result['cuda_initialized'] is False
        return result
    result=asyncio.run(exercise())
    parts=load_components(result['path'],torch_dtype=torch.float32)
    assert predicts_clean(parts['transformer'])
    assert parts['provenance']['clean_codec_io']['source_input_conversion']['input_operator']=='full-spatial-estimated-noise-fold'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==before


@pytest.mark.parametrize('mutation',['width','channels','config','topology','bias'])
def test_legacy_receipt_corruption_rejected(mutation):
    from moss_image_clean_io_legacy_test import model
    from core.models.moss_image.clean_io_legacy import target_input,read
    value=model(3,5,False,'hybrid',True,True)
    with target_input(value) as receipt:record=deepcopy(receipt)
    if mutation=='width':record['input_width']+=1
    elif mutation=='channels':record['output_channels']+=1
    elif mutation=='config':record['target_config']['dim']+=1
    elif mutation=='topology':record['target_topology']=None
    else:record['global_projection_bias']=1
    with pytest.raises(ValueError):read(record)


def test_saved_legacy_global_constant_and_clean_bias_restore(tmp_path,monkeypatch):
    import moss_image_training_public_test as public
    from core.models.moss_image.model import MOSSImageTransformer
    from core.models.moss_image.residual_unet import native_config
    from safetensors.torch import save_file
    original_package=public.package
    def wide_package(root):
        base=original_package(root)
        wide=MOSSImageTransformer(**dict(native_config(base),dim=256,ffn_dim=256,num_heads=4))
        directory=root/'base'/'transformer'
        (directory/'config.json').write_text(json.dumps(dict(native_config(wide),_class_name='MOSSImageTransformer')))
        save_file(wide.state_dict(),str(directory/'diffusion_pytorch_model.safetensors'))
        return wide
    monkeypatch.setattr(public,'package',wide_package)
    from core.training.full_parameter_trainer import FullParameterTrainer
    from core.models.moss_image.partition_global import MossPartitionGlobalAdapter
    from core.models.moss_image.native_io_calibration import prediction
    from moss_image_native_io_structure_test import cases
    source=legacy(tmp_path)
    owner=FullParameterTrainer(model_path=str(source),output_dir=str(tmp_path/'summary'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=98,bundle_vae=True))
    model=owner.transformer
    model.moss_partition_global_adapter=MossPartitionGlobalAdapter(model.config.latent_channels,model.config.dim,4,3,projection_bias=True)
    with torch.no_grad():
        model.moss_partition_global_adapter.out.weight.normal_(std=.1)
        for name in ('key','value','query'):getattr(model.moss_partition_global_adapter,name).bias.normal_(std=.2)
    model.eval();model.zero_grad(set_to_none=True)
    source=owner.adapter.write_checkpoint(2,0,tmp_path/'summary.safetensors')
    manifest,_=plan(tmp_path)
    path,report=export_checkpoint(source,tmp_path/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
    assert report['source_input_conversion']['global_projection_bias'] is True
    restored=load_components(path,torch_dtype=torch.float32)['transformer']
    summary=restored.moss_partition_global_adapter
    assert summary.projection_bias and summary.channel_io=='target_channels_v1'
    for name in ('key','value','query'):
        torch.testing.assert_close(getattr(summary,name).bias,getattr(model.moss_partition_global_adapter,name).bias,rtol=0,atol=0)
    from core.models.moss_image.clean_io_legacy import target_input
    with target_input(model):pass
    item=cases(restored,981)[0];item['timestep'].fill_(1000.)
    for name,value in summary.state_dict().items():
        torch.testing.assert_close(value,model.moss_partition_global_adapter.state_dict()[name],rtol=0,atol=0)
    assert torch.isfinite(prediction(restored,item)).all()
    from core.training.moss_full_export import export_moss_full_checkpoint
    from core.adapters import count_quantized_linears
    packed=export_moss_full_checkpoint(path,path.parent)
    parts=load_components(packed,torch_dtype=torch.float32);quantized=parts['transformer']
    assert count_quantized_linears(quantized)>0
    torch.testing.assert_close(quantized.vae_latent_bridge.output_time,restored.vae_latent_bridge.output_time,rtol=0,atol=0)
    for name,value in summary.state_dict().items():
        torch.testing.assert_close(quantized.moss_partition_global_adapter.state_dict()[name],value,rtol=0,atol=0)
    assert parts['provenance']['clean_codec_io']['source_input_conversion']==report['source_input_conversion']
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(parts,model_id='legacy-clean-packed',source_type='checkpoint',source=str(packed))
    images,_,_=manager.generate_txt2img(params(width=32,height=32,cfg_scale=1.,steps=2))
    assert images[0].size==(32,32)


@pytest.mark.parametrize('boundary',['parent','refiner'])
def test_public_clean_legacy_unsupported_input_refused_before_worker(tmp_path,api,monkeypatch,boundary):
    from api import moss_native_io_job as job
    from core.models.common.single_file_format import read_metadata
    request,_=api;path=legacy(tmp_path);manifest,_=plan(tmp_path)
    metadata=read_metadata(str(path))
    monkeypatch.setattr('core.models.common.single_file_format.read_metadata',lambda _:metadata)
    if boundary=='refiner':metadata['sushi.latent_refiner']='{}'
    else:
        monkeypatch.setattr('core.rewiring.spec.read_checkpoint_metadata',lambda _:dict(parent_grid={'required':True}))
    def forbidden(*a,**k):raise AssertionError('unsupported source must not launch worker')
    monkeypatch.setattr(job.subprocess,'Popen',forbidden)
    async def exercise():
        response=await request('POST','/training/runs/1810/native-io',json=dict(output_prediction='sample',calibration_manifest=str(manifest),ridge=.01))
        assert response.status_code==400,response.text
        assert ('fine-input' if boundary=='parent' else 'refiner') in response.text
    asyncio.run(exercise())


def test_legacy_clean_full_pending_gradient_continuation(tmp_path,monkeypatch):
    import moss_image_clean_io_checkpoint_test as acceptance
    def migrated(root):
        source=legacy(root);manifest,_=plan(root)
        output,report=export_checkpoint(source,root/'clean',output_prediction='sample',calibration_manifest=manifest,ridge=.01)
        return source,output,report
    monkeypatch.setattr(acceptance,'converted',migrated)
    acceptance.test_real_clean_checkpoint_restore_generation_metadata_and_full_resume(tmp_path,monkeypatch)
