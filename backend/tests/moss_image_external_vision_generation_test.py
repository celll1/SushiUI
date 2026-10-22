"""Resident SigLIP2 reaches MOSS production image operations and PNG receipts."""
from copy import deepcopy
import json
import pytest
import torch
from PIL import Image
from transformers import AutoProcessor
from moss_image_loader_test import saved_components
from moss_image_reference_generation_test import manager_for
from moss_image_generation_backend_test import params
from vision_encoder_portable_processor_test import fixture as vision_fixture


def equipped(root,monkeypatch):
    parts=saved_components(root)
    path,_=vision_fixture(root,monkeypatch)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    manager=manager_for(parts,root)
    manager.load_vision_encoder(str(path))
    return manager,parts,path


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('cfg,nag',[(1.,False),(3.,True)])
def test_external_references_reach_production_all_operations(tmp_path,monkeypatch,operation,cfg,nag):
    from api.param_defaults import IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
    from core.models.moss_image.external_vision import encode_reference_prompts
    from api.generation_utils import extract_vision_encoder_info
    import core.models.moss_image.external_vision as module
    manager,parts,path=equipped(tmp_path,monkeypatch)
    before={key:deepcopy(parts[key].state_dict()) for key in ('transformer','text_encoder','vae')}
    refs=[Image.new('RGB',(8,8),'red'),Image.new('RGB',(8,8),'blue')]
    calls=[];original=module.encode_reference_prompts
    def observe(*args,**kwargs):
        result=original(*args,**kwargs);calls.append(result[0].clone());return result
    monkeypatch.setattr(module,'encode_reference_prompts',observe)
    values=params(ref_images=refs,cfg_scale=cfg,nag_enable=nag,nag_scale=2.,nag_alpha=.2,batch_size=2,
        moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    image=Image.new('RGB',(48,32),(50,80,100))
    if operation=='txt2img':result=manager.generate_txt2img(values)
    elif operation=='img2img':
        values={**IMG2IMG_DEFAULTS,**values,'denoising_strength':.6};result=manager.generate_img2img(values,image)
    elif operation=='inpaint':
        values={**INPAINT_DEFAULTS,**values,'denoising_strength':.6};result=manager.generate_inpaint(values,image,Image.new('L',image.size,255))
    else:
        values={**OUTPAINT_DEFAULTS,**values,'canvas_width':64,'canvas_height':32,'place_x':16,'place_y':0,'place_width':48,'place_height':32};result=manager.generate_outpaint(values,image)
    assert len(result[0])==2 and all(isinstance(value,Image.Image) for value in result[0])
    expected,mask=encode_reference_prompts(parts['text_encoder'],parts['tokenizer'],[values['prompt']]*2,
        [refs,refs],manager.vision_encoder,device='cpu',max_sequence_length=64)
    assert len(calls)==1
    torch.testing.assert_close(calls[0],expected,atol=0,rtol=0)
    actual=values['moss_image_actual'];receipt=actual['external_references']
    assert 'native_references' not in actual and receipt['encoded'] and receipt['branches']==['positive']
    assert len(receipt['images'])==2 and receipt['processor']['hidden_size']==32
    assert actual['text_conditioning']['reference_images']=={'positive':[2,2]}
    assert extract_vision_encoder_info(manager)==(path.name,receipt['processor']['state_sha256'])
    for key,state in before.items():
        assert all(torch.equal(value,parts[key].state_dict()[name]) for name,value in state.items())
    assert all(parameter.device.type=='cpu' for parameter in manager.vision_encoder.parameters())
    assert not torch.cuda.is_initialized()


def test_external_png_receipt_and_text_only_sticky_noop(tmp_path,monkeypatch):
    from utils import image_utils
    manager,_,path=equipped(tmp_path,monkeypatch)
    baseline=manager.generate_txt2img(params())[0][0].tobytes()
    values=params(ref_images=[Image.new('RGB',(8,8),'red')],moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    images,_,_=manager.generate_txt2img(values)
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path/'outputs'))
    name=image_utils.save_image_with_metadata(images[0],values,model_info=manager.current_model_info,
        output_filename='external.png')
    with Image.open(tmp_path/'outputs'/name) as saved:
        actual=json.loads(saved.info['moss_image_actual'])
        assert actual['external_references']['encoded']
        assert saved.info['vision_encoder_name']==path.name
        assert saved.info['vision_encoder_hash']==actual['external_references']['processor']['state_sha256']
    plain=params();assert manager.generate_txt2img(plain)[0][0].tobytes()==baseline
    assert 'external_references' not in plain['moss_image_actual'] and 'vision_encoder_name' not in plain
    values['ref_images']=[]
    manager.generate_txt2img(values)
    assert 'external_references' not in values['moss_image_actual']
    assert 'vision_encoder_name' not in values and 'vision_encoder_hash' not in values


@pytest.mark.parametrize('failure',['budget','cancel','encode'])
def test_external_failure_cleanup_and_retry(tmp_path,monkeypatch,failure):
    manager,parts,path=equipped(tmp_path,monkeypatch)
    values=params(ref_images=[Image.new('RGB',(8,8),'red')],moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=8 if failure=='budget' else 64))
    original=manager.vision_encoder.encode
    if failure=='encode':
        monkeypatch.setattr(manager.vision_encoder,'encode',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('encoder failed')))
    def cancel(*args):manager.cancel_requested=True
    with pytest.raises(Exception):manager.generate_txt2img(values,progress_callback=cancel if failure=='cancel' else None)
    manager.cancel_requested=False;monkeypatch.setattr(manager.vision_encoder,'encode',original)
    assert all(parameter.device.type=='cpu' for parameter in manager.vision_encoder.parameters())
    assert manager.generate_txt2img(params())[0]


def test_selected_source_reuse_reload_and_legacy_local_refusal(tmp_path,monkeypatch):
    from safetensors.torch import load_file,save_file
    manager,_,path=equipped(tmp_path,monkeypatch)
    before=manager.vision_encoder;manager.load_vision_encoder(str(path));assert manager.vision_encoder is before
    state=load_file(str(path));state['header_token']=torch.ones(1,1,32)
    save_file(state,str(path),metadata=before.artifact_metadata())
    manager.load_vision_encoder(str(path));assert manager.vision_encoder is not before
    assert torch.equal(manager.vision_encoder.header_token,torch.ones(1,1,32))
    legacy=tmp_path/'legacy.safetensors';save_file(state,str(legacy))
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:(_ for _ in ()).throw(OSError('not cached')))
    with pytest.raises(ValueError,match='Matching local'):manager.load_vision_encoder(str(legacy))
    assert manager.vision_encoder is None and manager._vision_encoder_path is None


def test_native_reference_artifact_refuses_external_provider(tmp_path,monkeypatch):
    manager,parts,_=equipped(tmp_path,monkeypatch)
    from core.models.moss_image.reference_training import FORMAT
    parts['reference_training_recipe']=dict(format=FORMAT,processor_sha256='0'*64,effective_sha256='1'*64,
        null_policy='drop-caption-and-references-v1',reference_policy='native-full-image-v1')
    with pytest.raises(Exception,match='processor used'):
        manager.generate_txt2img(params(ref_images=[Image.new('RGB',(8,8),'red')]))


@pytest.mark.parametrize('sharded',[False,True])
def test_explicit_embedded_ve_source_generation(tmp_path,monkeypatch,sharded):
    from safetensors.torch import save_file
    from core.models.common.quantized_export import ShardWriter
    from core.models.moss_image.external_vision import artifact_payload
    manager,_,_=equipped(tmp_path,monkeypatch)
    state,metadata=artifact_payload(manager.vision_encoder,target_dim=256,source_sha256='1'*64)
    state['unrelated.dit']=torch.zeros(3,3)
    if sharded:
        writer=ShardWriter(str(tmp_path/'embedded.safetensors'),metadata,10000)
        for key,value in state.items():writer.add(key,value)
        path=writer.close()
    else:
        path=tmp_path/'embedded.safetensors';save_file(state,str(path),metadata=metadata)
    manager.load_vision_encoder(str(path))
    before=manager.vision_encoder;manager.load_vision_encoder(str(path));assert manager.vision_encoder is before
    values=params(ref_images=[Image.new('RGB',(8,8),'red')],moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    assert manager.generate_txt2img(values)[0]
    assert values['moss_image_actual']['external_references']['processor']['source_sha256']=='1'*64
    if sharded:
        from pathlib import Path
        from safetensors import safe_open
        from safetensors.torch import load_file
        from core.models.moss_image.external_vision import PREFIX
        index=json.loads(Path(path).read_text(encoding='utf-8'))
        shard=Path(path).parent/index['weight_map'][PREFIX+'header_token']
        with safe_open(str(shard),framework='pt') as handle:meta=handle.metadata()
        values=load_file(str(shard));values[PREFIX+'header_token'].add_(1)
        save_file(values,str(shard),metadata=meta)
        with pytest.raises(ValueError,match='identity'):manager.load_vision_encoder(str(path))
        assert manager.vision_encoder is None


def test_moss_resident_catalog_switch_and_clear(tmp_path,monkeypatch):
    from core.models.components.component_catalog import build_catalog,build_response
    from core.models.components.component_switcher import switch_component
    manager,parts,path=equipped(tmp_path,monkeypatch)
    import shutil
    alternate=tmp_path/'alternate.safetensors';shutil.copyfile(path,alternate)
    candidates=[dict(path=str(alternate),name='tiny',compatibility_verified=True,hidden_size=32),
        dict(path=str(path)+'-wide',name='wide',compatibility_verified=True,hidden_size=512)]
    catalog=build_catalog(manager,vision_encoders=candidates)
    slot=next(slot for slot in build_response(manager,catalog)['slots'] if slot['slot']=='vision_encoder')
    assert slot['visible']
    byname={entry['display_name']:entry for entry in slot['candidates']}
    assert byname['tiny']['switchable'] and not byname['wide']['switchable']
    assert byname['wide']['compatibility']=='incompatible'
    selected=next(entry for entry in catalog['vision_encoder'] if entry['display_name']=='tiny')
    switch_component(manager,'vision_encoder',selected,manager.model_revision,manager.component_revision)
    assert manager._vision_encoder_path==str(alternate)
    clear=next(entry for entry in catalog['vision_encoder'] if entry['origin']=='unused')
    switch_component(manager,'vision_encoder',clear,manager.model_revision,manager.component_revision)
    assert manager.vision_encoder is None and manager._vision_encoder_path is None


@pytest.mark.parametrize('packed',[False,True])
def test_external_generation_with_actual_qwen_adapter_windows(tmp_path,monkeypatch,packed):
    from moss_image_text_timeline_test import trained
    import core.models.moss_image.external_vision as module
    parts,adapter=trained(tmp_path,packed=packed)
    source,_=vision_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(AutoProcessor,'from_pretrained',lambda *a,**k:pytest.fail('unexpected processor lookup'))
    manager=manager_for(parts,tmp_path);manager.load_vision_encoder(str(source))
    seen=[];original=module.encode_reference_prompts
    def observe(*args,**kwargs):
        result=original(*args,**kwargs);seen.append(result[0].clone());return result
    monkeypatch.setattr(module,'encode_reference_prompts',observe)
    values=params(steps=4,cfg_scale=1.,ref_images=[Image.new('RGB',(8,8),'red')],
        loras=[dict(path=str(adapter),step_range=[500,1000])],
        moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    assert manager.generate_txt2img(values)[0] and len(seen)==2
    assert not torch.equal(seen[0],seen[1])
    assert values['moss_image_actual']['text_conditioning']['step_profiles']==[0,0,1,1]


def test_external_generation_with_native_control(tmp_path,monkeypatch):
    from core.models.moss_image.control import MossImageControl
    manager,parts,_=equipped(tmp_path,monkeypatch)
    control=MossImageControl(parts['transformer'].config,rank=2,conditioning_channels=4)
    for block in control.blocks:torch.nn.init.normal_(block.up.weight,std=.2)
    path=tmp_path/'control.safetensors';control.save(path)
    config=dict(model_path=str(path),strength=1.,start_step=0,end_step=1000,is_lllite=True)
    values=params(ref_images=[Image.new('RGB',(8,8),'red')],controlnets=[config],
        controlnet_images=[dict(config,image=Image.new('RGB',(48,32),(80,100,120)))],
        moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    assert manager.generate_txt2img(values)[0]
    assert values['moss_image_actual']['controls'] and values['moss_image_actual']['external_references']['encoded']


def test_external_bfloat16_features_with_fp32_vision(tmp_path,monkeypatch):
    manager,parts,_=equipped(tmp_path,monkeypatch)
    parts['text_encoder'].to(torch.bfloat16);parts['transformer'].to(torch.bfloat16)
    values=params(ref_images=[Image.new('RGB',(8,8),'red')],moss_image_options=dict(uncond_skip_layers=[1],max_sequence_length=64))
    assert manager.generate_txt2img(values)[0]
    assert all(parameter.dtype==torch.float32 for parameter in manager.vision_encoder.parameters())


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
def test_public_multipart_api_runs_external_ve_and_saves_receipt(tmp_path,monkeypatch,operation):
    import asyncio,io
    import httpx
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from fastapi import FastAPI
    from api import routes
    import core.gpu_coordinator as coordinator
    manager,_,path=equipped(tmp_path,monkeypatch)
    manager.unload_vision_encoder()
    monkeypatch.setattr(routes,'pipeline_manager',manager)
    monkeypatch.setattr(routes.settings,'outputs_dir',str(tmp_path/'outputs'))
    monkeypatch.setattr(routes,'create_progress_callback_factory',lambda *a,**k:None)
    @asynccontextmanager
    async def cpu_slot(**kwargs):yield
    monkeypatch.setattr(coordinator,'gpu_coordinator',SimpleNamespace(generation_slot=cpu_slot))
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_gallery_db]=lambda:None
    def png(image):
        stream=io.BytesIO();image.save(stream,format='PNG');return stream.getvalue()
    files=[('ref_images',('reference.png',png(Image.new('RGB',(8,8),'red')),'image/png'))]
    if operation!='txt2img':files.append(('image',('image.png',png(Image.new('RGB',(48,32),'gray')),'image/png')))
    if operation=='inpaint':files.append(('mask',('mask.png',png(Image.new('L',(48,32),255)),'image/png')))
    data=dict(prompt='a cat',width='48',height='32',steps='2',cfg_scale='1',seed='14',
        sampler='euler',schedule_type='uniform',skip_gallery='true',vision_encoder_path=str(path),
        moss_image_options=json.dumps(dict(uncond_skip_layers=[1],max_sequence_length=64)))
    if operation in ('img2img','inpaint'):data['denoising_strength']='0.6'
    if operation=='outpaint':data.update(canvas_width='64',canvas_height='32',place_x='16',place_y='0',place_width='48',place_height='32')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/generate/'+operation,data=data,files=files)
    response=asyncio.run(request())
    assert response.status_code==200,response.text
    value=response.json();assert value['success'] and value['filenames']
    with Image.open(tmp_path/'outputs'/value['filenames'][0]) as saved:
        actual=json.loads(saved.info['moss_image_actual'])
        assert actual['external_references']['encoded']
        assert saved.info['vision_encoder_name']==path.name
        assert saved.info['vision_encoder_hash']==actual['external_references']['processor']['state_sha256']
    assert not torch.cuda.is_initialized()


def test_zero_strength_edit_does_not_execute_external_encoder(tmp_path,monkeypatch):
    from api.param_defaults import IMG2IMG_DEFAULTS
    manager,_,_=equipped(tmp_path,monkeypatch)
    monkeypatch.setattr(manager.vision_encoder,'encode',lambda *a,**k:pytest.fail('zero-strength VE execution'))
    image=Image.new('RGB',(48,32),'gray')
    values=params(IMG2IMG_DEFAULTS,ref_images=[Image.new('RGB',(8,8),'red')],denoising_strength=0.)
    assert manager.generate_img2img(values,image)[0][0].tobytes()==image.tobytes()
    assert values['moss_image_actual']['external_references']['encoded'] is False
    assert 'vision_encoder_name' not in values
