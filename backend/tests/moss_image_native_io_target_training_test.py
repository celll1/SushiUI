"""Target-channel migration public workers and seeded global/refiner continuation."""
import asyncio
import hashlib
import json
import shutil
import pytest
import torch
from core.models.moss_image.native_io_conversion import export_checkpoint
from core.models.moss_image.loader import load_components
from moss_image_native_io_target_checkpoint_test import target_checkpoint
from moss_image_native_io_hidden_grid_test import manifest
from moss_image_native_io_api_test import api,wait


def plan(root):
    path=manifest(root);data=json.loads(path.read_text(encoding='utf-8'));data.update(width=128,height=128)
    path.write_text(json.dumps(data),encoding='utf-8');return path


@pytest.mark.parametrize('scale,calibrated,shared',[(2,False,True),(16,True,False)])
def test_actual_target_public_cpu_worker(tmp_path,api,scale,calibrated,shared):
    from database.models import TrainingRun
    saved,_=target_checkpoint(tmp_path,scale,'preserve_nd','hybrid_refiner',True)
    before=hashlib.sha256(saved.read_bytes()).hexdigest();request,factory=api
    with factory() as db:
        row=db.query(TrainingRun).filter_by(id=1810).one();row.output_dir=str(saved.parent);db.commit()
    body=dict(checkpoint=saved.name,cpu_threads=1,optimizer_state='shared' if shared else 'fresh')
    if calibrated:body.update(calibration_manifest=str(plan(tmp_path)),ridge=.01)
    async def execute():
        response=await request('POST','/training/runs/1810/native-io',json=body)
        assert response.status_code==202,response.text
        return await wait(request)
    result=asyncio.run(execute());assert result['state']=='completed',result
    assert result['cuda_initialized'] is False and hashlib.sha256(saved.read_bytes()).hexdigest()==before
    assert bool(result.get('optimizer_seed_path'))==shared
    parts=load_components(result['path'],torch_dtype=torch.float32)
    assert parts['transformer'].moss_partition_global_adapter.projection_bias
    assert parts['provenance']['native_codec_io']['source_channel_io']=='target_channels_v1'


@pytest.mark.parametrize('algorithm',['adamw','adafactor'])
def test_target_seeded_qwen_ema_global_refiner_pending_resume(tmp_path,algorithm):
    from core.models.moss_image.optimizer_warmstart import FILENAME,ATTR
    from moss_image_optimizer_warmstart_test import owner
    from moss_image_native_io_training_test import train,compare_state
    from moss_image_codec_partition_test import dataset
    from moss_image_partition_global_test import OPTIONS
    from core.training.checkpoint_runtime import RUNTIME_KEY
    saved,_=target_checkpoint(tmp_path/'source',16,'preserve_nd','hybrid_refiner',True,algorithm=algorithm,updates=4,mnt=2,gas=3)
    path,report=export_checkpoint(saved,tmp_path/'plain',optimizer_state='shared');seed=path.parent/FILENAME
    payload=torch.load(seed,map_location='cpu',weights_only=True)
    assert payload['discarded_pending_gradients']>0
    assert any(k.startswith('transformer.moss_partition_global_adapter.out.') for k in payload['entries'])
    assert not any(k.startswith('transformer.moss_partition_global_adapter.key.') or k.startswith('transformer.parent_token_io.') for k in payload['entries'])
    extra=dict(OPTIONS,use_ema=True,ema_decay=.7,ema_update_every=1)
    data=dataset(tmp_path/'data');baseline=owner(path,tmp_path/'baseline'/'run',seed,algorithm,extra=extra)
    train(baseline,data,total=6,mnt=2,gas=3,text_encoding_mode='onthefly_gpu',optimizer_type=algorithm)
    runtime=torch.load(baseline.output_dir/'run_step_000002_optimizer.pt',map_location='cpu',weights_only=True)[RUNTIME_KEY]
    assert runtime['gradients'] and runtime['recipe']['optimizer_warmstart']['kept_records']>0
    folder=tmp_path/'restored'/'run';folder.mkdir(parents=True)
    for file in baseline.output_dir.glob('*step_000002*'):shutil.copy2(file,folder/file.name)
    seed.unlink()
    restored=owner(path,folder,seed,algorithm,resume='latest',extra=extra)
    train(restored,data,total=6,resume='latest',mnt=2,gas=3,text_encoding_mode='onthefly_gpu',optimizer_type=algorithm)
    for field in ('transformer','text_encoder','vae'):compare_state(getattr(baseline,field).state_dict(),getattr(restored,field).state_dict())
    compare_state(baseline.optimizer.state_dict()['state'],restored.optimizer.state_dict()['state'])
    compare_state(baseline.ema_shadow,restored.ema_shadow)
    result=load_components(folder/'run_step_000006.safetensors',torch_dtype=torch.float32)
    assert result['transformer'].moss_partition_global_adapter.projection_bias
    assert result['provenance']['optimizer_warmstart']==getattr(restored.transformer,ATTR)
    assert result['provenance']['native_codec_io']['source_channel_io']=='target_channels_v1'
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('scale',[2,16])
def test_target_real_summary_refiner_cancel_and_retry(tmp_path,scale):
    from core.models.moss_image.native_io_calibration import prepare_cases,calibrate,prediction
    from core.rewiring.parent_grid import _calls
    saved,_=target_checkpoint(tmp_path,scale,'preserve_nd','hybrid_refiner',True)
    parts=load_components(saved,torch_dtype=torch.float32);model=parts['transformer']
    training,validation,_=prepare_cases(parts,plan(tmp_path))
    parameters=dict(model.named_parameters());values={k:v.clone() for k,v in model.state_dict().items()}
    source=model.moss_partition_global_adapter;config=model._internal_dict;spec=model._residual_unet_spec
    refiner=model.latent_detail_refiner.spec;manifest_before=model.local_refiner_manifest
    def stop(event):
        if event['phase']=='validation_fitted':raise RuntimeError('cancel actual target')
    with pytest.raises(RuntimeError,match='cancel actual target'):calibrate(model,training,validation,ridge=.01,progress=stop)
    assert model.moss_partition_global_adapter is source and model._internal_dict is config and model._residual_unet_spec is spec
    assert model.latent_detail_refiner.spec is refiner and model.local_refiner_manifest is manifest_before
    assert all(dict(model.named_parameters())[k] is v for k,v in parameters.items())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in values.items()) and not _calls.get()
    assert torch.isfinite(prediction(model,validation[0])).all()
    calibrate(model,training,validation,ridge=.01)
    assert model.moss_partition_global_adapter.projection_bias and not _calls.get()
