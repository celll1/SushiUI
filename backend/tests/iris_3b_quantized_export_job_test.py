"""Native Iris exports through the shared job and preserves packed/bundle state."""
import asyncio
from dataclasses import asdict
from types import SimpleNamespace
import threading
import time
import pytest
import torch
import httpx
from fastapi import FastAPI
from iris_3b_full_trainer_test import cpu_threads


def manager(tmp_path,format,profile,summary=False):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.vendor.models import IrisDiT
    from core.models.iris_3b.residual_unet import streams,restore_topology,stream_widths
    from core.rewiring.spec import build_spec
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.loader import save_model
    _,cfg,spec=fixture();cfg.model.hidden_size=256;cfg.model.num_heads=8;cfg.model.num_kv_heads=2
    model=IrisDiT(cfg.model);torch.nn.init.normal_(model.final_layer.linear.weight,std=.03)
    if summary:
        from core.models.iris_3b.partition_global import install,declaration
        adapter=install(model,declaration(model,rank=256,summary_tokens=2))
        torch.nn.init.normal_(adapter.out.weight,std=.002)
    if profile!='native':
        spec=build_spec('iris_3b',streams(cfg.model),spec['regions'],asdict(cfg.model))
        if profile=='hybrid':
            from core.rewiring.hybrid_spec import default_hybrid_spec
            spec=default_hybrid_spec(spec,stream_widths(cfg.model))
        restore_topology(model,spec)
        if profile=='hybrid':
            for parameter in model.rewiring_modules.parameters():
                if parameter.ndim>=2:torch.nn.init.normal_(parameter,std=.01)
    assert convert_model(model,format)['converted']>0
    (tmp_path/'source').mkdir()
    source=save_model(model,cfg,tmp_path/'source'/'base.safetensors')
    return SimpleNamespace(current_model_info=dict(type='iris_3b',source=str(source)),
        iris_3b_components=dict(transformer=model.eval(),config=cfg,text_encoder=SimpleNamespace(cfg=cfg.text_encoder)),
        _load_model_lock=threading.RLock())


def wait(job):
    deadline=time.monotonic()+30
    while job.job_is_running() and time.monotonic()<deadline:time.sleep(.01)
    status=job._job_snapshot()
    assert status['state']=='completed',status
    return status['result']


@pytest.mark.parametrize('format',['int8','int8_convrot','fp8','fp8_e5m2'])
@pytest.mark.parametrize('profile',['native','residual','hybrid'])
@pytest.mark.parametrize('summary',[False,True])
def test_public_job_loaded_packed_state_roundtrip(tmp_path,monkeypatch,record_property,format,profile,summary):
    import api.routes as routes
    from api import quantized_export_job as job
    from core.models.iris_3b.loader import load_model
    monkeypatch.setattr(job,'_job',None)
    loaded=manager(tmp_path,format,profile,summary);monkeypatch.setattr(routes,'pipeline_manager',loaded)
    monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:None)
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    target=tmp_path/'export'/'model.safetensors'
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            status=await client.get('/api/v1/models/export-quantized');assert status.status_code==200
            data=status.json();assert data['exportable'] and data['arch']=='iris_3b'
            if format=='fp8_e5m2':assert data['inventory']['e5m2']>0 and data['inventory']['e4m3']==0
            if format=='int8_convrot':assert data['inventory']['int8']>0
            response=await client.post('/api/v1/models/export-quantized',json=dict(output_path=str(target),link_siblings=False))
            assert response.status_code==200,response.text
    before={key:value.detach().clone() for key,value in loaded.iris_3b_components['transformer'].state_dict().items()}
    asyncio.run(request());result=wait(job)
    restored,cfg=load_model(result['output_path'],dtype=torch.float32)
    for key,value in restored.state_dict().items():
        assert torch.equal(value.reshape(-1).view(torch.uint8),before[key].reshape(-1).view(torch.uint8)),key
    assert cfg.text_encoder.pretrained==loaded.iris_3b_components['config'].text_encoder.pretrained
    assert getattr(restored,'_residual_unet_spec',None)==getattr(loaded.iris_3b_components['transformer'],'_residual_unet_spec',None)
    assert result['linked_siblings']==[]
    from core.models.iris_3b.partition_global import metadata,base_identity
    model=loaded.iris_3b_components['transformer'];restored.eval()
    for layer in restored.modules():
        if isinstance(layer,torch.nn.Linear):
            assert layer.weight.data_ptr()%64==0
            if layer.bias is not None:assert layer.bias.data_ptr()%64==0
    assert metadata(restored)==metadata(model)
    if summary:assert base_identity(restored)==base_identity(model)
    # Actual RGB sampling must survive restoration of nonzero learned topology.
    from core.models.iris_3b.runtime import sample
    positive=SimpleNamespace(embeddings=torch.randn(1,8,2,32),mask=torch.tensor([[1]*6+[0]*2]))
    negative=SimpleNamespace(embeddings=torch.randn(1,8,2,32),mask=torch.ones(1,8,dtype=torch.long))
    for sampler in ('euler','heun','dpmpp_2m'):
        options=dict(height=16,width=16,steps=2,cfg_scale=3.,seed=71,device='cpu',sampler=sampler)
        expected=sample(model,cfg,positive,negative,**options)
        actual=sample(restored,cfg,positive,negative,**options)
        assert torch.isfinite(actual).all()
        record_property(sampler+'_max_abs_error',float((actual-expected).abs().max()))
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    assert not torch.cuda.is_initialized()


def test_new_destination_and_publication_failure_leave_model_and_existing_files_unchanged(tmp_path,monkeypatch):
    from api import quantized_export_job as job
    from core.models.iris_3b.quantized_export import export_loaded
    import core.models.iris_3b.quantized_export as export
    monkeypatch.setattr(job,'_job',None);loaded=manager(tmp_path,'int8_convrot','native')
    with pytest.raises(job.ExportUnavailableError,match='own directory'):job.start_export(loaded,str(tmp_path/'source'/'bad.safetensors'))
    target=tmp_path/'export'/'model.safetensors';target.parent.mkdir();target.write_bytes(b'existing')
    with pytest.raises(job.ExportUnavailableError,match='new destination'):job.start_export(loaded,str(target))
    assert target.read_bytes()==b'existing';target.unlink()
    link=export.os.link;calls=[]
    def fail(source,target):
        calls.append(target)
        if len(calls)==2:raise OSError('Injected publication failure')
        return link(source,target)
    monkeypatch.setattr(export.os,'link',fail)
    with pytest.raises(OSError,match='Injected'):export_loaded(loaded.iris_3b_components,str(target),None,'no audit',lambda *args:None)
    assert list(target.parent.iterdir())==[]


@pytest.mark.parametrize('reference',[False,True])
def test_export_preserves_owned_real_qwen_bundle(tmp_path,monkeypatch,reference):
    from api import quantized_export_job as job
    from core.models.iris_3b.loader import save_model,load_components
    from core.models.iris_3b.quantization import convert_model
    if reference:
        from iris_3b_reference_artifacts_test import fixture
        model,cfg,encoder=fixture(tmp_path)
        (tmp_path/'source').mkdir();source=save_model(model,cfg,tmp_path/'source'/'base.safetensors',reference_encoder=encoder)
    else:
        from iris_3b_text_artifacts_test import fixture
        from core.models.iris_3b.text_artifacts import decoder_artifact
        model,cfg,encoder=fixture(tmp_path)
        (tmp_path/'source').mkdir();source=save_model(model,cfg,tmp_path/'source'/'base.safetensors',text_decoder=decoder_artifact(encoder.decoder))
    components=load_components(source,dtype=torch.float32)
    assert convert_model(components['transformer'],'int8')['converted']>0
    loaded=SimpleNamespace(current_model_info=dict(type='iris_3b',source=str(source)),iris_3b_components=components,_load_model_lock=threading.RLock())
    monkeypatch.setattr(job,'_job',None)
    job.start_export(loaded,str(tmp_path/'export'/'model.safetensors'),link_siblings=False)
    result=wait(job);restored=load_components(result['output_path'],dtype=torch.float32)
    for key,value in components['text_encoder'].decoder.state_dict().items():torch.testing.assert_close(value,restored['text_encoder'].decoder.state_dict()[key],rtol=0,atol=0)
    if reference:
        for key,value in components['text_encoder'].vision.state_dict().items():torch.testing.assert_close(value,restored['text_encoder'].vision.state_dict()[key],rtol=0,atol=0)


def test_sharded_native_publication_and_component_identity_wait(tmp_path,monkeypatch):
    from api import quantized_export_job as job
    from core.models.iris_3b.loader import load_model
    import core.models.common.quantized_export as common
    loaded=manager(tmp_path,'int8_convrot','native')
    monkeypatch.setattr(common,'DEFAULT_EXPORT_SHARD_BYTES',300000)
    monkeypatch.setattr(job,'_job',None)
    target=tmp_path/'export'/'model.safetensors'
    job.start_export(loaded,str(target),link_siblings=False)
    result=wait(job);assert result['output_path'].endswith('.index.json')
    restored,_=load_model(result['output_path'],dtype=torch.float32)
    assert set(restored.state_dict())==set(loaded.iris_3b_components['transformer'].state_dict())
    monkeypatch.setattr(job,'_job',None)
    loaded._load_model_lock=threading.Lock();loaded._load_model_lock.acquire()
    try:
        job.start_export(loaded,str(tmp_path/'changed'/'model.safetensors'),link_siblings=False)
        loaded.iris_3b_components['text_encoder'].decoder=object()
    finally:loaded._load_model_lock.release()
    deadline=time.monotonic()+30
    while job.job_is_running() and time.monotonic()<deadline:time.sleep(.01)
    status=job._job_snapshot()
    assert status['state']=='failed' and 'components changed' in status['error']
    assert not (tmp_path/'changed').exists()


def test_public_busy_guard_does_not_start_an_iris_export(tmp_path,monkeypatch):
    import api.routes as routes
    from api import quantized_export_job as job
    loaded=manager(tmp_path,'int8','native');monkeypatch.setattr(routes,'pipeline_manager',loaded)
    monkeypatch.setattr(job,'_job',None)
    monkeypatch.setattr(routes,'_fp8_scaled_mm_busy_reason',lambda:'owner training is active')
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/models/export-quantized',json={'output_path':str(tmp_path/'export'/'model.safetensors')})
    response=asyncio.run(request())
    assert response.status_code==409 and job._job_snapshot()['state']=='idle'


@pytest.mark.parametrize('reference',[False,True])
@pytest.mark.parametrize('selection',['fp8_e4m3fn','fp8_e5m2'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_owned_runtime_fp8_decoder_exports_effective_weights_without_live_mutation(tmp_path,monkeypatch,reference,selection,dtype):
    import json
    from api import quantized_export_job as job
    from core.models.iris_3b.loader import load_components,save_model
    from core.models.iris_3b.generation_quantization import apply_runtime
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.text_artifacts import decoder_artifact
    if reference:
        from iris_3b_reference_artifacts_test import fixture
    else:
        from iris_3b_text_artifacts_test import fixture
    model,cfg,encoder=fixture(tmp_path)
    (tmp_path/'source').mkdir()
    kwargs=dict(reference_encoder=encoder) if reference else dict(text_decoder=decoder_artifact(encoder.decoder))
    source=save_model(model,cfg,tmp_path/'source'/'base.safetensors',**kwargs)
    components=load_components(source,dtype=dtype)
    encoder=components['text_encoder'];encoder.decoder.to(dtype).eval()
    convert_model(components['transformer'],'int8')
    report=apply_runtime(encoder.decoder,selection,component='text_encoder',cancelled=lambda:False,warn=lambda *a:None)
    assert report['converted']>0
    before={key:value.detach().cpu().clone() for key,value in encoder.decoder.state_dict().items()}
    modules=tuple(encoder.decoder.modules())
    # Decoder output is compared independently of Iris and Vision sampling.
    ids=torch.tensor([[1,2,3]])
    with torch.no_grad():expected=encoder.decoder(input_ids=ids).last_hidden_state
    loaded=SimpleNamespace(current_model_info=dict(type='iris_3b',source=str(source)),iris_3b_components=components,_load_model_lock=threading.RLock())
    monkeypatch.setattr(job,'_job',None)
    job.start_export(loaded,str(tmp_path/'export'/'model.safetensors'),link_siblings=False)
    result=wait(job);restored=load_components(result['output_path'],dtype=dtype)
    restored['text_encoder'].decoder.to(dtype).eval()
    with torch.no_grad():actual=restored['text_encoder'].decoder(input_ids=ids).last_hidden_state
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert tuple(encoder.decoder.modules())==modules
    for key,value in encoder.decoder.state_dict().items():
        assert torch.equal(value.detach().cpu().reshape(-1).view(torch.uint8),before[key].reshape(-1).view(torch.uint8)),key
    audit=json.loads(open(result['quantization_metadata_path'],encoding='utf-8').read())
    assert len(audit['decoder_materialization'])==report['converted']
    assert all(row['dtype']==str(dtype) for row in audit['decoder_materialization'])
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('fault',['scaled_mm','negative_scale','nan_scale'])
def test_decoder_snapshot_failure_does_not_publish_or_mutate(tmp_path,fault):
    from iris_3b_text_artifacts_test import fixture
    from core.models.iris_3b.quantization import convert_model
    from core.models.iris_3b.training_quantization import pin_dequantized
    from core.models.iris_3b.quantized_export import export_loaded
    from core.models.ideogram4.vendor.fp8_linear import Fp8Linear
    model,cfg,encoder=fixture(tmp_path)
    convert_model(model,'int8');convert_model(encoder.decoder,'fp8',component='text_encoder');pin_dequantized(encoder.decoder)
    model._iris_has_bundled_text_decoder=True
    layer=next(module for module in encoder.decoder.modules() if isinstance(module,Fp8Linear))
    if fault=='scaled_mm':layer._allow_scaled_mm=True
    elif fault=='negative_scale':layer.weight_scale[0]=-1
    else:layer.weight_scale[0]=float('nan')
    before=layer.weight.detach().clone()
    components=dict(transformer=model,config=cfg,text_encoder=encoder)
    target=tmp_path/'export'/'model.safetensors'
    with pytest.raises(ValueError,match='dequantized runtime policy|FP8 scales'):
        export_loaded(components,str(target),None,None,lambda *args:None)
    assert not target.parent.exists()
    assert torch.equal(before.view(torch.uint8),layer.weight.view(torch.uint8))
