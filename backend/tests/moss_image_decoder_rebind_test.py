"""Decoder-only publication preserves the exact latent producer and shared weights."""
import hashlib
import json
from pathlib import Path
import threading

import pytest
from moss_offline_job_test_support import isolated_moss_jobs

pytestmark=pytest.mark.usefixtures("isolated_moss_jobs")
import torch

from core.models.moss_image.decoder_rebind import export_checkpoint,Cancelled
from core.models.moss_image.loader import load_components
from core.models.moss_image.model import CONFIG_FIELDS
from core.models.common.single_file_format import read_metadata
from moss_image_loader_test import saved_components
from moss_image_vae_decoder_test import trainer,update


def source(tmp_path,sharded=False,refiner=False,packed=False,fp8_kind=None):
    from core.models.moss_image.codec_artifact import native_metadata
    from core.models.common.quantized_export import ShardWriter
    parts=saved_components(tmp_path)
    if packed:
        from core.models.moss_image.model import MOSSImageTransformer
        parts['transformer']=MOSSImageTransformer(dim=256,ffn_dim=256,freq_dim=8,latent_channels=8,
            num_heads=4,num_layers=2,rope_base=10000.,text_dim=256)
    metadata=dict(model_type='moss_image',moss_image_config=json.dumps({key:parts['transformer'].config[key] for key in CONFIG_FIELDS}),
        step='0',epoch='0',moss_full_dequantized_from_int8='false',**native_metadata(parts['vae']))
    if refiner:
        from moss_image_local_refiner_test import attach
        from core.models.common.vae_source import read_vae_declaration
        from core.models.components.local_refiner import metadata_for
        module=attach(parts['transformer'],read_vae_declaration(metadata))
        if refiner=='resized':
            from dataclasses import asdict
            from core.models.components.local_refiner_resize import resize_refiner
            from core.models.components.local_refiner import make_manifest,manifest_entry,canonical_digest
            from core.models.moss_image.local_refiner import PREFIX
            grown=resize_refiner(module,8,seed=31)
            parts['transformer'].add_module('latent_detail_refiner',grown)
            lineage=dict(stream='image',from_width=6,to_width=8,policy='preserve',seed=31,step=0,parent='source',
                source_spec=canonical_digest(asdict(module.spec)),target_spec=canonical_digest(asdict(grown.spec)))
            parts['transformer'].local_refiner_manifest=make_manifest([manifest_entry(grown.spec,prefix=PREFIX,seed=31)],resizes=[lineage])
        metadata.update(metadata_for(parts['transformer']))
    if fp8_kind is not None:
        from types import SimpleNamespace
        from core.models.moss_image import fp8_base,fp8_full
        own=SimpleNamespace(transformer=parts['transformer'],weight_dtype=torch.float32,train_unet=False,
            config=dict(fp8_base_dtype=fp8_kind,training_method='full',train_unet=False,train_adapter=True))
        fp8_base.configure_training(own)
        metadata.update(fp8_full.metadata(own));state_items=fp8_full.state_items(own)
    else:state_items=parts['transformer'].state_dict().items()
    writer=ShardWriter(str(tmp_path/'full.safetensors'),metadata,8192 if sharded else 2**30)
    for key,value in state_items:writer.add(key,value)
    for key,value in parts['vae'].state_dict().items():writer.add('vae.'+key,value)
    checkpoint=Path(writer.close())
    checkpoint.with_name(checkpoint.name+'.components.json').write_text(json.dumps(dict(format='moss-components-v2',
        **{key:parts['component_paths'][key] for key in ('text_encoder','tokenizer','vae')})),encoding='utf-8')
    if packed:
        from core.training.moss_full_export import export_moss_full_checkpoint
        checkpoint=export_moss_full_checkpoint(checkpoint,tmp_path)
    return checkpoint,parts


def trained(tmp_path,checkpoint):
    owner=trainer(tmp_path/'vae_run',checkpoint)
    assert update(owner,torch.rand(1,owner._image_contract["pixel_channels"],64,64)*2-1)>0
    return owner.save_diffusers_vae(1),owner


def tensors(path):
    from core.training.moss_full_export import inventory
    from safetensors import safe_open
    _,locations,_=inventory(path)
    result={}
    for file in set(locations.values()):
        with safe_open(str(file),framework='pt',device='cpu') as handle:
            result.update({name:handle.get_tensor(name) for name in handle.keys()})
    return result


@pytest.mark.parametrize('sharded',[False,True])
def test_native_codec_rebind_preserves_latents_and_generation_weights(tmp_path,sharded):
    checkpoint,parts=source(tmp_path,sharded)
    export,owner=trained(tmp_path,checkpoint)
    from core.training.moss_full_export import inventory
    _,locations,_=inventory(checkpoint)
    members=set(locations.values())|{checkpoint,checkpoint.with_name(checkpoint.name+'.components.json')}
    original_hashes={str(file):hashlib.sha256(file.read_bytes()).hexdigest() for file in members}
    before=tensors(checkpoint)
    result,report=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    after=tensors(result)
    for key,value in before.items():
        if not key.startswith('vae.'):torch.testing.assert_close(after[key],value,rtol=0,atol=0)
    for key,value in owner.vae.state_dict().items():torch.testing.assert_close(after['vae.'+key],value,rtol=0,atol=0)
    restored=load_components(result,torch_dtype=torch.float32)
    assert restored['provenance']['vae_decoder_rebind']['frozen_sha256']==report['frozen_sha256']
    metadata=read_metadata(str(result))
    assert metadata['component.vae.identity_native']=='0'
    assert 'component.vae.native_io' in metadata
    from core.models.moss_image.conditioning import encode_images,decode_latents,unpack_latents
    pixels=torch.rand(1,3,32,32)*2-1
    with torch.no_grad():
        old_latent=encode_images(parts['vae'],pixels,sample=False)
        new_latent=encode_images(restored['vae'],pixels,sample=False)
        expected=owner.vae.decode(unpack_latents(old_latent,parts['vae'])).sample
        actual=decode_latents(restored['vae'],old_latent)
    torch.testing.assert_close(new_latent,old_latent,rtol=1e-6,atol=1e-6)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
    x=torch.randn(1,8,2,2);text=torch.randn(1,5,256);time=torch.tensor([400.])
    with torch.no_grad():torch.testing.assert_close(restored['transformer'](x,time,text).sample,parts['transformer'](x,time,text).sample,rtol=1e-5,atol=1e-6)
    assert original_hashes=={str(file):hashlib.sha256(file.read_bytes()).hexdigest() for file in members}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('change',['encoder','bn','config','encoder_export','unchanged'])
def test_latent_producer_changes_refused_without_output(tmp_path,change):
    checkpoint,parts=source(tmp_path)
    export,owner=trained(tmp_path,checkpoint)
    if change=='encoder':
        with torch.no_grad():next(owner.vae.encoder.parameters()).add_(.01)
    elif change=='bn':owner.vae.bn.running_mean.add_(.1)
    elif change=='config':owner.vae.register_to_config(batch_norm_eps=.003)
    elif change=='encoder_export':
        info=json.loads((export/'sushi_vae_training.json').read_text(encoding='utf-8'));info['encoder_trained']=True
        (export/'sushi_vae_training.json').write_text(json.dumps(info),encoding='utf-8')
    elif change=='unchanged':owner.vae.load_state_dict(parts['vae'].state_dict())
    owner.vae.save_pretrained(export)
    with pytest.raises(ValueError):export_checkpoint(checkpoint,export,tmp_path/'refused')
    assert not (tmp_path/'refused').exists()
    assert not list(tmp_path.glob('.refused-*'))


def test_cancellation_during_shared_copy_rolls_back_only_owned_stage(tmp_path):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    def progress(value):
        if value['phase']=='copying_shared':raise Cancelled('cancelled')
    sentinel=tmp_path/'sentinel.txt';sentinel.write_text('keep')
    with pytest.raises(Cancelled):export_checkpoint(checkpoint,export,tmp_path/'cancelled',progress=progress)
    assert sentinel.read_text()=='keep' and not (tmp_path/'cancelled').exists()
    assert not list(tmp_path.glob('.cancelled-*'))


def test_rebound_full_can_start_fresh_training_and_resave_identity(tmp_path):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    result,_=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    from core.training.full_parameter_trainer import FullParameterTrainer
    owner=FullParameterTrainer(model_path=str(result),output_dir=str(tmp_path/'train'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,train_config={'seed':17,'bundle_vae':True})
    saved=owner.adapter.write_checkpoint(1,0,tmp_path/'resaved.safetensors')
    restored=load_components(saved,torch_dtype=torch.float32)
    assert restored['provenance']['vae_decoder_rebind']['target_codec_hash']==read_metadata(str(result))['component.vae.hash']


@pytest.mark.parametrize('packed',[False,True])
def test_refiner_and_convrot_payload_survive_decoder_rebind(tmp_path,packed):
    checkpoint,_=source(tmp_path,refiner=True,packed=packed)
    export,_=trained(tmp_path,checkpoint)
    before=tensors(checkpoint)
    output,report=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    after=tensors(output)
    for name,value in before.items():
        if not name.startswith('vae.'):torch.testing.assert_close(after[name],value,rtol=0,atol=0)
    if packed:assert any(name.endswith('.comfy_quant') for name in after)
    restored=load_components(output,torch_dtype=torch.float32)
    assert restored['transformer'].latent_detail_refiner is not None
    assert report['refiner']['weights']=='unchanged'
    assert report['refiner']['source']!=report['refiner']['target']


@pytest.mark.parametrize('kind',['legacy','target','plain','clean_parent'])
def test_calibrated_bridge_parent_and_clean_codec_rebinding(tmp_path,kind):
    if kind=='legacy':
        from moss_image_native_io_api_test import legacy
        checkpoint=legacy(tmp_path)
    elif kind=='target':
        from moss_image_native_io_target_checkpoint_test import target_checkpoint
        checkpoint,_=target_checkpoint(tmp_path,2,'preserve_nd','hybrid',False,True,updates=1)
    elif kind=='plain':
        from moss_image_native_io_target_checkpoint_test import target_checkpoint
        from core.models.moss_image.native_io_conversion import export_checkpoint as convert
        checkpoint,_=target_checkpoint(tmp_path,2,'preserve_nd','hybrid',False,True,updates=1)
        checkpoint,_=convert(checkpoint,tmp_path/'plain')
    else:
        from moss_image_clean_io_parent_spatial_checkpoint_test import converted
        _,checkpoint,_=converted(tmp_path,2,'hybrid')
    export,_=trained(tmp_path,checkpoint)
    before=tensors(checkpoint)
    output,report=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    changed=set(report['identity_buffers_rebound'])
    for name,value in tensors(output).items():
        if not name.startswith('vae.') and name not in changed:torch.testing.assert_close(value,before[name],rtol=0,atol=0)
    restored=load_components(output,torch_dtype=torch.float32)
    assert restored['provenance']['vae_decoder_rebind']['target_codec_hash']==report['target_codec_hash']
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(restored,model_id='rebound',source_type='checkpoint',source=str(output))
    images,_,_=manager.generate_txt2img(params(width=128,height=128,steps=2,cfg_scale=1.))
    assert images[0].size==(128,128)


def test_actual_rest_job_completion_conflict_and_cancel(tmp_path,monkeypatch):
    import asyncio
    import httpx
    from fastapi import FastAPI
    from api import routes,moss_decoder_rebind_job as job
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    async def request(verb,path,**kwargs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.request(verb,'/api/v1'+path,**kwargs)
    endpoint='/models/moss-image/vae-decoder/rebind'
    body=dict(source_path=str(checkpoint),vae_path=str(export),output_directory=str(tmp_path/'http'))
    response=asyncio.run(request('POST',endpoint,json=body));assert response.status_code==202,response.text
    job._thread.join(30);assert not job._thread.is_alive()
    result=asyncio.run(request('GET',endpoint)).json()
    assert result['request']==dict(source_path=str(checkpoint.resolve()),vae_path=str(export.resolve()),output_directory=str((tmp_path/'http').resolve()))
    mutated=job.status();mutated['request']['source_path']='changed-client-copy'
    assert job.status()['request']==result['request']
    assert result['state']=='completed',result
    assert Path(result['path']).is_file()
    assert asyncio.run(request('POST',endpoint,json=body)).status_code==409
    assert asyncio.run(request('DELETE',endpoint+'/obsolete')).status_code==409
    entered=threading.Event();release=threading.Event()
    import core.models.moss_image.decoder_rebind as core
    actual=core.export_checkpoint
    def blocked(*args,**kwargs):
        entered.set();assert release.wait(30)
        return actual(*args,**kwargs)
    monkeypatch.setattr(core,'export_checkpoint',blocked)
    body['output_directory']=str(tmp_path/'cancelled_http')
    response=asyncio.run(request('POST',endpoint,json=body));assert response.status_code==202
    assert entered.wait(10)
    try:
        assert asyncio.run(request('POST',endpoint,json=body)).status_code==409
        response=asyncio.run(request('DELETE',endpoint+'/'+response.json()['job_id']))
        assert response.status_code==200 and response.json()['state']=='cancelling'
    finally:release.set();job._thread.join(30)
    assert not job._thread.is_alive()
    assert asyncio.run(request('GET',endpoint)).json()['state']=='cancelled'
    assert not (tmp_path/'cancelled_http').exists()
    assert not torch.cuda.is_initialized()



def test_rebind_does_not_load_backbones(tmp_path,monkeypatch):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    from moss_image_vae_decoder_test import deny_backbones
    deny_backbones(monkeypatch)
    output,_=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    assert output.is_file()


def test_changed_source_during_codec_proof_cannot_publish(tmp_path):
    import os
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    def progress(value):
        if value['phase']=='codec_proof':
            stat=checkpoint.stat();os.utime(checkpoint,ns=(stat.st_atime_ns,stat.st_mtime_ns+1000000))
    with pytest.raises(ValueError,match='changed during decoder rebind'):
        export_checkpoint(checkpoint,export,tmp_path/'refused',progress=progress)
    assert not (tmp_path/'refused').exists() and not list(tmp_path.glob('.refused-*'))


def test_cli_uses_cpu_and_publishes_decoder_artifact(tmp_path):
    import subprocess,sys
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([sys.executable,str(root/'tools/rebind_moss_image_vae_decoder.py'),
        '--source-path',str(checkpoint),'--vae-path',str(export),'--output-directory',str(tmp_path/'cli')],
        cwd=root,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert '"cuda_initialized": false' in result.stdout
    assert (tmp_path/'cli/decoder_rebind.json').is_file()


def test_repeated_rebind_keeps_prior_receipt_and_semantic_identity(tmp_path):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    first,receipt=export_checkpoint(checkpoint,export,tmp_path/'first')
    replacement,owner=trained(tmp_path/'next',first)
    second,report=export_checkpoint(first,replacement,tmp_path/'second')
    assert report['previous_rebind']['target_codec_hash']==receipt['target_codec_hash']
    assert load_components(second,torch_dtype=torch.float32)['provenance']['vae_decoder_rebind']['target_codec_hash']==report['target_codec_hash']



def test_sharded_output_and_resized_refiner_history_are_preserved(tmp_path,monkeypatch):
    checkpoint,_=source(tmp_path,refiner='resized');export,_=trained(tmp_path,checkpoint)
    import core.models.common.quantized_export as quant
    monkeypatch.setattr(quant,'DEFAULT_EXPORT_SHARD_BYTES',8192)
    output,report=export_checkpoint(checkpoint,export,tmp_path/'sharded')
    assert output.name.endswith('.index.json')
    assert report['refiner']['source']['resizes'][0]['to_width']==8
    assert 'resizes' not in report['refiner']['target']
    restored=load_components(output,torch_dtype=torch.float32)
    assert restored['transformer'].latent_detail_refiner.spec.width==8


def test_rebound_metadata_reaches_png_receipt(tmp_path,monkeypatch):
    from PIL import Image
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    from utils import image_utils
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    output,report=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(load_components(output,torch_dtype=torch.float32),model_id='rebound',source_type='checkpoint',source=str(output))
    values=params();images,_,_=manager.generate_txt2img(values)
    assert values['moss_image_actual']['provenance']['vae_decoder_rebind']['target_codec_hash']==report['target_codec_hash']
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],values,model_info=manager.current_model_info,output_filename='rebound.png')
    with Image.open(tmp_path/name) as saved:
        actual=json.loads(saved.info['moss_image_actual'])
        assert actual['provenance']['vae_decoder_rebind']['frozen_sha256']==report['frozen_sha256']


def test_actual_calibrated_moss_qwen21_full_rebind(tmp_path):
    from moss_image_training_public_test import package
    from moss_image_vae_frame_training_test import codec
    from moss_image_vae_swap_test import dataset
    from core.training.full_parameter_trainer import FullParameterTrainer
    package(tmp_path);directory=tmp_path/'qwen_vae';codec('qwen21').save_pretrained(directory)
    owner=FullParameterTrainer(model_path=str(tmp_path/'base'),output_dir=str(tmp_path/'full'),device='cpu',
        weight_dtype='fp32',training_dtype='fp32',vae_dtype='fp32',mixed_precision=False,
        train_config=dict(seed=17,bundle_vae=True,vae_swap_source='file:'+str(directory),vae_swap_calibration_samples=2,
            vae_swap_calibration_resolution=128,latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly'))
    owner.train([dataset(tmp_path)],num_epochs=2,total_steps=1,batch_size=1,save_every_n_steps=1,sample_every_n_steps=0,
        enable_bucketing=False,base_resolutions=[64],latent_encoding_mode='swap_onthefly',text_encoding_mode='swap_onthefly')
    checkpoint=tmp_path/'full/full_step_000001.safetensors'
    export,vae=trained(tmp_path,checkpoint)
    output,report=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    restored=load_components(output,torch_dtype=torch.float32)
    assert restored['vae'].inner.config.in_channels==4
    assert restored['provenance']['vae_decoder_rebind']['target_codec_hash']==report['target_codec_hash']
    from core.models.moss_image.conditioning import encode_images,decode_latents
    with torch.no_grad():
        latent=encode_images(restored['vae'],torch.rand(1,3,64,64)*2-1,sample=False)
        rgb=decode_latents(restored['vae'],latent)
    assert rgb.shape==(1,3,64,64) and torch.isfinite(rgb).all()



@pytest.mark.parametrize('kind',['fp8_e4m3fn','fp8_e5m2'])
def test_frozen_fp8_full_codes_and_scales_survive_decoder_rebind(tmp_path,kind):
    checkpoint,parts=source(tmp_path,fp8_kind=kind);export,_=trained(tmp_path,checkpoint)
    before=tensors(checkpoint)
    output,_=export_checkpoint(checkpoint,export,tmp_path/'rebound')
    for name,value in tensors(output).items():
        if not name.startswith('vae.'):torch.testing.assert_close(value,before[name],rtol=0,atol=0)
    restored=load_components(output,torch_dtype=torch.float32)['transformer']
    from core.models.moss_image.fp8_base import FrozenFP8Linear
    found=0
    for name,module in parts['transformer'].named_modules():
        if isinstance(module,FrozenFP8Linear):
            actual=restored.get_submodule(name)
            assert torch.equal(module.weight.view(torch.uint8),actual.weight.view(torch.uint8))
            assert torch.equal(module.weight_scale,actual.weight_scale);found+=1
    assert found>0


def test_external_default_device_cannot_change_cpu_export(tmp_path):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    with torch.device('meta'):output,_=export_checkpoint(checkpoint,export,tmp_path/'cpu')
    assert output.is_file() and not torch.cuda.is_initialized()


def test_cancelled_readback_leaves_no_published_artifact(tmp_path):
    checkpoint,_=source(tmp_path);export,_=trained(tmp_path,checkpoint)
    def progress(value):
        if value['phase']=='verifying':raise Cancelled('cancelled during readback')
    with pytest.raises(Cancelled):export_checkpoint(checkpoint,export,tmp_path/'cancelled',progress=progress)
    assert not (tmp_path/'cancelled').exists() and not list(tmp_path.glob('.cancelled-*'))



def test_cancel_between_initial_check_and_running_status_stays_cancelling(monkeypatch,tmp_path):
    from api import moss_decoder_rebind_job as job
    import core.models.moss_image.decoder_rebind as core
    class CancelAfterCheck(threading.Event):
        first=True
        def is_set(self):
            if self.first:
                self.first=False;self.set();return False
            return super().is_set()
    monkeypatch.setattr(job,'_cancel',CancelAfterCheck())
    monkeypatch.setattr(job,'_job',dict(state='queued',job_id='a'*32,request={key:str(tmp_path/key) for key in ('source_path','vae_path','output_directory')}))
    observed=[]
    def export(**kwargs):
        observed.append(job.status()['state'])
        kwargs['cancel_check']()
        raise AssertionError('cancelled worker continued')
    monkeypatch.setattr(core,'export_checkpoint',export)
    from types import SimpleNamespace
    with monkeypatch.context() as live:
        live.setattr(job,'_thread',SimpleNamespace(is_alive=lambda:True))
        job._run({})
    assert observed==['cancelling'] and job.status()['state']=='cancelled'
