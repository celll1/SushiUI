"""Proven decoder-only adapter publication preserves learned deltas and Control."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
from moss_offline_job_test_support import isolated_moss_jobs

pytestmark=pytest.mark.usefixtures("isolated_moss_jobs")
import torch
from safetensors import safe_open

from core.models.moss_image.decoder_rebind import export_checkpoint
from core.models.moss_image.decoder_adapter_rebind import export_adapter,_latent
from core.models.moss_image.model import load_transformer
from core.models.moss_image.lora import make_session,component
from core.models.moss_image.topology_adapter import load_session
from core.models.moss_image.vae_alignment import codec_contract
from core.models.moss_image.control import MossImageControl
from core.training.adapters.moss_image_adapter import MossImageLoRAAdapter
from moss_image_decoder_rebind_test import source,trained,tensors


def lora(tmp_path,checkpoint,algorithm='lora',decompose=False):
    model=load_transformer(checkpoint,dtype=torch.float32).requires_grad_(False)
    owner=SimpleNamespace(transformer=model,train_unet=True,train_text_encoder=False,
        unet_lr=.01,config={},adapter_algorithm=algorithm,adapter_config={},weight_decompose=decompose,
        vae_latent_channels=_latent(checkpoint).latent_channels)
    identity=_latent(checkpoint)
    if not identity.identity_native:
        owner.vae_identity=SimpleNamespace(latent_channels=identity.latent_channels,family=identity.vae_type,
            latent_hash=identity.vae_hash,struct_native=identity.struct_native,identity_native=False)
    from core.models.moss_image.partition_global import NAME,identity as global_identity
    if hasattr(model,NAME):model._moss_global_source_identity=global_identity(getattr(model,NAME))
    adapter=MossImageLoRAAdapter(owner,lora_rank=2,lora_alpha=2,lora_dtype=torch.float32)
    layers={};adapter.apply_lora_to_unet(layers)
    from core.rewiring.training_adapters import register_hybrid_payload
    from core.models.moss_image.topology_adapter import register_gates
    register_hybrid_payload(adapter,layers);register_gates(adapter,layers);owner.adapter=adapter
    for layer in layers.values():
        with torch.no_grad():
            for name,value in layer.branch_tensors().items():
                if value.is_floating_point() and name not in layer.spec_constants():value.add_(torch.randn_like(value)*.01)
    path=tmp_path/'adapter.safetensors';adapter.save_checkpoint(layers,step=1,epoch=0,output_path=path)
    return path


def controlled(tmp_path,checkpoint,mode='preprocessor'):
    model=load_transformer(checkpoint,dtype=torch.float32)
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,
        topology=getattr(model,'_residual_unet_spec',None),codec_geometry=codec_contract(model),
        conditioning_mode=mode,input_channels=4 if mode=='outpaint' else 3)
    for block in control.blocks:torch.nn.init.normal_(block.up.weight,std=.01)
    from core.models.moss_image.partition_global import NAME,identity as global_identity,codec_identity
    if hasattr(model,NAME):
        from copy import deepcopy
        control.add_module(NAME,deepcopy(getattr(model,NAME)))
        control._moss_global_source=global_identity(getattr(model,NAME));control._moss_global_codec=codec_identity(model)
        with torch.no_grad():getattr(control,NAME).out.weight.add_(.01)
    path=tmp_path/'control.safetensors';control.save(path,step=1)
    return path


def output(checkpoint,adapter,x,text,time,kind):
    model=load_transformer(checkpoint,dtype=torch.float32).eval()
    from core.models.moss_image.full_text import align_cpu_storage
    align_cpu_storage(model)
    if kind=='lora':
        session=make_session(lambda value:value,lambda *a:None,base_latent=lambda:_latent(checkpoint))
        try:
            load_session(session,[dict(path=str(adapter))],model,component(model))
            return model(x,time,text).sample.detach()
        finally:session.release()
    control=MossImageControl.load(adapter,model.config,codec_geometry=codec_contract(model),topology=getattr(model,'_residual_unet_spec',None))
    from core.models.moss_image.vae_alignment import latent_geometry
    stride=latent_geometry(model)[1];height=x.shape[-2]*stride;width=x.shape[-1]*stride
    pixels=torch.linspace(0,1,control.input_channels*height*width).reshape(1,control.input_channels,height,width)
    return model(x,time,text,control=control,control_images=pixels).sample.detach()


@pytest.mark.parametrize('kind',['lora','loha','lokr','dora','control','outpaint'])
def test_native_adapter_is_rebound_without_changing_tensor_bytes_or_outputs(tmp_path,kind):
    checkpoint,_=source(tmp_path)
    export,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    adapter=controlled(tmp_path,checkpoint,'outpaint' if kind=='outpaint' else 'preprocessor') if kind in ('control','outpaint') else lora(tmp_path,checkpoint,'lora' if kind=='dora' else kind,kind=='dora')
    result,report=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    assert report['kind']==('control' if kind in ('control','outpaint') else 'lora')
    for name,value in tensors(adapter).items():assert torch.equal(value,tensors(result)[name])
    with safe_open(str(result),framework='pt',device='cpu') as handle:
        metadata=handle.metadata()
    assert 'moss_decoder_adapter_rebind' in metadata
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    actual_kind=report['kind']
    torch.testing.assert_close(output(checkpoint,adapter,x,text,time,actual_kind),output(target,result,x,text,time,actual_kind),rtol=1e-5,atol=1e-6)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('layout',['legacy','target','plain','clean'])
@pytest.mark.parametrize('kind',['lora','control'])
def test_inherited_codec_parent_and_clean_paths(tmp_path,layout,kind):
    if layout=='legacy':
        from moss_image_native_io_api_test import legacy
        checkpoint=legacy(tmp_path)
    elif layout in ('target','plain'):
        from moss_image_native_io_target_checkpoint_test import target_checkpoint
        checkpoint,_=target_checkpoint(tmp_path,2,'preserve_nd','hybrid',False,True,updates=1)
        if layout=='plain':
            from core.models.moss_image.native_io_conversion import export_checkpoint as convert
            checkpoint,_=convert(checkpoint,tmp_path/'plain')
    else:
        from moss_image_clean_io_parent_spatial_checkpoint_test import converted
        _,checkpoint,_=converted(tmp_path,2,'hybrid')
    export,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,export,tmp_path/'target-rebind')
    adapter=lora(tmp_path,checkpoint) if kind=='lora' else controlled(tmp_path,checkpoint)
    if kind=='control' or layout=='plain':
        with pytest.raises((ValueError,RuntimeError)):
            output(target,adapter,torch.randn(1,8,4,4),torch.randn(1,5,256),torch.tensor([400.]),kind)
    result,report=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    from core.models.moss_image.vae_alignment import latent_geometry
    channels,stride=latent_geometry(load_transformer(checkpoint,dtype=torch.float32))
    side=128//stride
    x=torch.randn(1,channels,side,side);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,adapter,x,text,time,kind),output(target,result,x,text,time,kind),rtol=1e-5,atol=1e-6)
    for name,value in tensors(adapter).items():assert torch.equal(value,tensors(result)[name])


@pytest.mark.parametrize('kind',['lora','control'])
def test_convrot_shared_execution_and_codes_remain_unchanged(tmp_path,kind):
    checkpoint,_=source(tmp_path,packed=True)
    export,_=trained(tmp_path,checkpoint);target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    adapter=lora(tmp_path,checkpoint) if kind=='lora' else controlled(tmp_path,checkpoint)
    result,_=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,adapter,x,text,time,kind),output(target,result,x,text,time,kind),rtol=1e-5,atol=1e-6)


@pytest.mark.parametrize('kind',['joint','text_only','control','control_frozen','control_bridge'])
def test_actual_trained_qwen_payload_keeps_generation_and_updates_file_identity(tmp_path,kind):
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from moss_image_control_training_test import dataset,train
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.conditioning import encode_prompts
    from core.models.moss_image.text_adapters import component as text_component
    from core.models.moss_image.control_text import KEY as TEXT_KEY
    from core.models.common.single_file_format import read_metadata
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    options=dict(model_path=str(checkpoint),output_dir=str(tmp_path/'run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_text_encoder=True,
        train_config=dict(seed=17,train_adapter=kind in ('joint','control_bridge'),latent_encoding_mode='swap_onthefly',text_encoding_mode='onthefly_gpu'))
    if kind.startswith('control'):
        options['train_config'].update(controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
        owner=ControlNetTrainer(**options,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    else:owner=LoRATrainer(**options,train_unet=kind=='joint',lora_rank=2,lora_alpha=2)
    train(owner,dataset(tmp_path),total_steps=1,text_encoding_mode='onthefly_gpu')
    adapter=next(owner.output_dir.glob('*step_000001.safetensors'))
    if kind=='control_frozen':
        import hashlib
        from safetensors.torch import save_file
        from core.models.moss_image.control_text import split,payload_digest,PAYLOAD,UPDATE,CONDITIONER
        from api.param_defaults import MOSS_IMAGE_OPTIONS
        metadata=read_metadata(str(adapter));values=tensors(adapter);_,text=split(values,metadata)
        payload=payload_digest(text,metadata)
        signature=hashlib.sha256(json.dumps([payload,metadata['moss_text_base_sha256'],MOSS_IMAGE_OPTIONS['max_sequence_length'],str(owner.weight_dtype)],sort_keys=True).encode()).hexdigest()
        metadata.update({PAYLOAD:payload,UPDATE:'frozen',CONDITIONER:signature});save_file(values,str(adapter),metadata=metadata)
    result,report=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    assert read_metadata(str(result))['moss_text_base_sha256']!=read_metadata(str(adapter))['moss_text_base_sha256']
    before=load_components(checkpoint,torch_dtype=torch.float32)
    after=load_components(target,torch_dtype=torch.float32)
    def generate(parts,path):
        session=make_session(lambda value:value,lambda *a:None)
        try:
            load_session(session,[dict(path=str(path))],parts['transformer'],component(parts['transformer']),[text_component(parts['text_encoder'])])
            return encode_prompts(parts['text_encoder'],parts['tokenizer'],['a cat'],device='cpu',max_sequence_length=32)[0]
        finally:session.release()
    torch.testing.assert_close(generate(before,adapter),generate(after,result),rtol=1e-5,atol=1e-6)
    if kind=='control_bridge':
        def velocity(parts,path):
            session=make_session(lambda value:value,lambda *a:None)
            try:
                model=parts['transformer']
                load_session(session,[dict(path=str(path))],model,component(model),[text_component(parts['text_encoder'])])
                x=torch.linspace(-1,1,32).reshape(1,8,2,2)
                text=torch.linspace(-1,1,5*model.config.text_dim).reshape(1,5,model.config.text_dim)
                control=MossImageControl.load(path,model.config,codec_geometry=codec_contract(model))
                from core.models.moss_image.vae_alignment import latent_geometry
                side=2*latent_geometry(model)[1]
                return model(x,torch.tensor([400.]),text,control=control,control_images=torch.zeros(1,3,side,side)).sample.detach()
            finally:session.release()
        torch.testing.assert_close(velocity(before,adapter),velocity(after,result),rtol=1e-5,atol=1e-6)
    assert (TEXT_KEY in read_metadata(str(result)))==kind.startswith('control')
    for name,value in tensors(adapter).items():assert torch.equal(value,tensors(result)[name])


@pytest.mark.parametrize('kind',['lora','control'])
def test_global_summary_identity_is_rebound_and_payload_unchanged(tmp_path,kind):
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.partition_global import configure_training,metadata_for,NAME
    from moss_image_partition_global_test import OPTIONS
    checkpoint,_=source(tmp_path)
    model=load_transformer(checkpoint,dtype=torch.float32)
    configure_training(SimpleNamespace(transformer=model,config=OPTIONS))
    metadata=read_metadata(str(checkpoint));metadata.update(metadata_for(model))
    values=tensors(checkpoint);values.update({NAME+'.'+k:v for k,v in getattr(model,NAME).state_dict().items()})
    save_file(values,str(checkpoint),metadata=metadata)
    export,_=trained(tmp_path,checkpoint);target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    adapter=lora(tmp_path,checkpoint) if kind=='lora' else controlled(tmp_path,checkpoint)
    result,_=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,adapter,x,text,time,kind),output(target,result,x,text,time,kind),rtol=1e-5,atol=1e-6)
    for name,value in tensors(adapter).items():assert torch.equal(value,tensors(result)[name])


@pytest.fixture
def prepared(tmp_path):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    adapter=lora(tmp_path,checkpoint)
    return checkpoint,target,adapter


@pytest.mark.parametrize('change',['nan','shape','identity','missing_identity','parent_hash','shared_weight','text_component','tokenizer','existing_destination','training_y'])
def test_invalid_source_contract_cannot_publish(prepared,tmp_path,change):
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    checkpoint,target,adapter=prepared
    if change in ('nan','shape','identity','missing_identity','parent_hash'):
        values=tensors(adapter);metadata=read_metadata(str(adapter))
        key=next(key for key in values if key.endswith('lora_down.weight'))
        if change=='nan':values[key].reshape(-1)[0]=float('nan')
        elif change=='shape':values[key]=values[key][:,:1].contiguous()
        elif change=='identity':metadata['sushi.base.latent_channels']='999'
        elif change=='missing_identity':metadata={k:v for k,v in metadata.items() if not k.startswith('sushi.base.')}
        else:metadata['moss_parent_lora_base_sha256']='0'*64
        save_file(values,str(adapter),metadata=metadata)
    elif change=='shared_weight':
        values=tensors(target);metadata=read_metadata(str(target));values['video_embedder.weight'].add_(.01)
        save_file(values,str(target),metadata=metadata)
    elif change in ('text_component','tokenizer'):
        import shutil
        sidecar=target.with_name(target.name+'.components.json');locators=json.loads(sidecar.read_text())
        kind='text_encoder' if change=='text_component' else 'tokenizer'
        copied=tmp_path/'different';shutil.copytree(locators[kind],copied)
        file=copied/('config.json' if kind=='text_encoder' else 'tokenizer_config.json')
        data=json.loads(file.read_text());data['changed_for_test']=True;file.write_text(json.dumps(data))
        locators[kind]=str(copied);sidecar.write_text(json.dumps(locators))
    elif change=='training_y':
        from core.models.moss_image.schedule_free_export import KEY,FORMAT
        values=tensors(adapter);metadata=read_metadata(str(adapter))
        metadata[KEY]=json.dumps(dict(format=FORMAT,weight_mode='training_y',policy={}))
        save_file(values,str(adapter),metadata=metadata)
    else:(tmp_path/'refused').mkdir()
    with pytest.raises((ValueError,RuntimeError,OSError)):
        export_adapter(checkpoint,target,adapter,tmp_path/'refused')
    assert not (tmp_path/'refused/moss_image_adapter.safetensors').exists()
    assert not list(tmp_path.glob('.refused-*'))


@pytest.mark.parametrize('phase',['verifying_codec_pair','validating_source_adapter','validating_target_adapter'])
def test_cancellation_preserves_inputs_and_removes_stage(prepared,tmp_path,phase):
    from core.models.moss_image.decoder_rebind import Cancelled
    from core.models.moss_image.relora import file_digest
    checkpoint,target,adapter=prepared
    hashes={path:file_digest(path) for path in prepared}
    def progress(value):
        if value['phase']==phase:raise Cancelled('cancelled')
    with pytest.raises(Cancelled):export_adapter(checkpoint,target,adapter,tmp_path/'cancelled',progress=progress)
    assert not (tmp_path/'cancelled').exists() and not list(tmp_path.glob('.cancelled-*'))
    assert hashes=={path:file_digest(path) for path in prepared}


def test_actual_rest_api_completion_conflict_cancel_and_schema(prepared,tmp_path,monkeypatch):
    import asyncio,threading
    import httpx,yaml
    from fastapi import FastAPI
    from api import routes,moss_decoder_adapter_rebind_job as job
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    async def request(verb,path,**kwargs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.request(verb,'/api/v1'+path,**kwargs)
    endpoint='/models/moss-image/vae-decoder/rebind-adapter'
    checkpoint,target,adapter=prepared
    body=dict(source_path=str(checkpoint),target_path=str(target),adapter_path=str(adapter),output_directory=str(tmp_path/'http'))
    response=asyncio.run(request('POST',endpoint,json=body));assert response.status_code==202,response.text
    job._thread.join(60);assert not job._thread.is_alive()
    status=asyncio.run(request('GET',endpoint)).json()
    assert status['state']=='completed',status
    assert status['request']=={key:str(Path(value).resolve()) for key,value in body.items()}
    assert Path(status['path']).is_file() and status['report']['kind']=='lora'
    copy=job.status();copy['report']['kind']='changed';assert job.status()['report']['kind']=='lora'
    assert asyncio.run(request('POST',endpoint,json=body)).status_code==409
    assert asyncio.run(request('DELETE',endpoint+'/obsolete')).status_code==409
    assert asyncio.run(request('POST',endpoint,json=dict(body,extra=True))).status_code==422
    assert asyncio.run(request('POST',endpoint,json={})).status_code==422
    entered=threading.Event();release=threading.Event()
    import core.models.moss_image.decoder_adapter_rebind as core
    actual=core.export_adapter
    def blocked(*a,**k):entered.set();assert release.wait(30);return actual(*a,**k)
    monkeypatch.setattr(core,'export_adapter',blocked)
    body['output_directory']=str(tmp_path/'http-cancel')
    response=asyncio.run(request('POST',endpoint,json=body));assert response.status_code==202
    assert entered.wait(10)
    try:
        assert asyncio.run(request('POST',endpoint,json=body)).status_code==409
        assert asyncio.run(request('DELETE',endpoint+'/'+response.json()['job_id'])).json()['state']=='cancelling'
    finally:release.set();job._thread.join(60)
    assert not job._thread.is_alive() and job.status()['state']=='cancelled'
    assert not (tmp_path/'http-cancel').exists()
    spec=yaml.safe_load((Path(__file__).resolve().parents[2]/'openapi.yaml').read_text(encoding='utf-8'))
    assert set(spec['paths'][endpoint])=={'get','post'}
    schema=spec['components']['schemas']['MossDecoderAdapterRebindRequest']
    assert set(schema['required'])==set(body)==set(schema['properties'])


def test_cli_cpu_publication(prepared,tmp_path):
    import subprocess,sys
    root=Path(__file__).resolve().parents[2]
    command=[sys.executable,str(root/'tools/rebind_moss_image_decoder_adapter.py')]
    for key,value in dict(zip(('source-path','target-path','adapter-path'),prepared),**{'output-directory':tmp_path/'cli'}).items():
        command.extend(['--'+key,str(value)])
    result=subprocess.run(command,cwd=root,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert '"cuda_initialized": false' in result.stdout
    assert (tmp_path/'cli/adapter_rebind.json').is_file()


@pytest.mark.parametrize('packed',[False,True])
def test_actual_cumulative_relora_generation_and_materialization_receipt(tmp_path,packed):
    from core.training.relora_trainer import ReLoRATrainer
    from moss_image_control_training_test import dataset,train
    from core.models.common.single_file_format import read_metadata
    from core.models.moss_image.relora import resume_path
    checkpoint,_=source(tmp_path,packed=packed)
    export,_=trained(tmp_path,checkpoint);target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    owner=ReLoRATrainer(model_path=str(checkpoint),output_dir=str(tmp_path/'run'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        lora_rank=2,lora_alpha=2,relora_merge_every=2,restart_warmup_steps=1,
        train_config=dict(seed=17,full_finetune_dequantize_int8_base=packed))
    train(owner,dataset(tmp_path),total_steps=3)
    adapter=next(owner.output_dir.glob('*step_000003.safetensors'))
    result,report=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    metadata=read_metadata(str(result))
    assert metadata['moss_relora_merges']=='1'
    assert resume_path(adapter).is_file() and not resume_path(result).exists()
    assert ('moss_relora_materialization' in metadata)==packed
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,adapter,x,text,time,'lora'),output(target,result,x,text,time,'lora'),rtol=1e-5,atol=1e-6)
    for name,value in tensors(adapter).items():assert torch.equal(value,tensors(result)[name])


@pytest.mark.parametrize('method',['lora','controlnet'])
def test_fp8_source_function_survives_rebinding(tmp_path,method):
    from core.training.lora_trainer import LoRATrainer
    from core.training.controlnet_trainer import ControlNetTrainer
    from moss_image_control_training_test import dataset,train
    checkpoint,_=source(tmp_path)
    export,_=trained(tmp_path,checkpoint);target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    options=dict(model_path=str(checkpoint),output_dir=str(tmp_path/'run'),device='cpu',weight_dtype='fp32',
        training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config=dict(seed=17,fp8_base_dtype='fp8_e4m3fn'))
    if method=='controlnet':
        owner=ControlNetTrainer(**options,controlnet_type='lllite',lllite_rank=2,lllite_conditioning_channels=4)
    else:owner=LoRATrainer(**options,lora_rank=2,lora_alpha=2)
    train(owner,dataset(tmp_path),total_steps=1)
    adapter=next(owner.output_dir.glob('*step_000001.safetensors'))
    result,_=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    for name,value in tensors(adapter).items():assert torch.equal(value,tensors(result)[name])


@pytest.mark.parametrize('member',['source','target','adapter'])
def test_concurrent_input_mutation_prevents_publication(prepared,tmp_path,member):
    import os
    checkpoint,target,adapter=prepared
    def progress(value):
        if value['phase']=='validating_target_adapter':
            path=dict(source=checkpoint,target=target,adapter=adapter)[member]
            stamp=path.stat();os.utime(path,ns=(stamp.st_atime_ns,stamp.st_mtime_ns+1000000))
    with pytest.raises(ValueError,match='changed during conversion'):
        export_adapter(checkpoint,target,adapter,tmp_path/'changed',progress=progress)
    assert not (tmp_path/'changed').exists() and not list(tmp_path.glob('.changed-*'))


def test_corrupted_output_cannot_publish(prepared,tmp_path,monkeypatch):
    import core.models.moss_image.decoder_adapter_rebind as core
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    actual=core.save_file
    def corrupt(values,path,**options):
        actual(values,path,**options)
        saved=tensors(Path(path));key=next(key for key in saved if key.endswith('lora_up.weight'))
        saved[key].add_(.1);save_file(saved,path,metadata=read_metadata(path))
    monkeypatch.setattr(core,'save_file',corrupt)
    with pytest.raises(ValueError,match='tensor bytes differ'):
        export_adapter(*prepared,tmp_path/'corrupt')
    assert not (tmp_path/'corrupt').exists() and not list(tmp_path.glob('.corrupt-*'))


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float16])
def test_parent_fingerprint_retains_its_source_precision(tmp_path,dtype):
    from moss_image_native_io_target_checkpoint_test import target_checkpoint
    from core.models.moss_image.relora import parent_source_digest
    from core.models.common.single_file_format import read_metadata
    from safetensors.torch import save_file
    checkpoint,_=target_checkpoint(tmp_path,2,'preserve_nd','hybrid',False,True,updates=1)
    export,_=trained(tmp_path,checkpoint);target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    adapter=lora(tmp_path,checkpoint)
    metadata=read_metadata(str(adapter));metadata['moss_parent_lora_base_sha256']=parent_source_digest(load_transformer(checkpoint,dtype=dtype))
    save_file(tensors(adapter),str(adapter),metadata=metadata)
    result,_=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    assert read_metadata(str(result))['moss_parent_lora_base_sha256']==parent_source_digest(load_transformer(target,dtype=dtype))


@pytest.mark.parametrize('kind',['lora','control'])
def test_native_external_component_source_without_codec_metadata(tmp_path,kind):
    from safetensors.torch import save_file
    from core.models.common.single_file_format import read_metadata
    checkpoint,_=source(tmp_path)
    metadata={key:value for key,value in read_metadata(str(checkpoint)).items() if not key.startswith('component.vae.')}
    save_file({key:value for key,value in tensors(checkpoint).items() if not key.startswith('vae.')},str(checkpoint),metadata=metadata)
    export,_=trained(tmp_path,checkpoint);target,_=export_checkpoint(checkpoint,export,tmp_path/'target')
    adapter=lora(tmp_path,checkpoint) if kind=='lora' else controlled(tmp_path,checkpoint)
    result,_=export_adapter(checkpoint,target,adapter,tmp_path/'converted')
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    torch.testing.assert_close(output(checkpoint,adapter,x,text,time,kind),output(target,result,x,text,time,kind),rtol=1e-5,atol=1e-6)
