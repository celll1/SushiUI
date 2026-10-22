"""Native MOSS VAE overrides reach actual generation, restore and refuse bound codecs."""
from copy import deepcopy
import json
import numpy as np
from pathlib import Path
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from api import generation_overrides as go
from api.error_handlers import ValidationError
from api.param_defaults import GENERATION_DEFAULTS,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from core.pipeline import DiffusionPipelineManager
from moss_image_loader_test import saved_components
from moss_image_generation_backend_test import params
from moss_image_native_io_training_test import compare_state
from moss_image_results_test import store


@pytest.fixture
def environment(tmp_path):
    torch.manual_seed(77);components=saved_components(tmp_path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    original=components['vae'];a=deepcopy(original);b=deepcopy(original)
    with torch.no_grad():a.decoder.conv_out.bias.add_(.2);b.decoder.conv_out.bias.sub_(.15)
    directory=tmp_path/'candidate';a.save_pretrained(directory)
    file=directory/'selected-b.safetensors';save_file(b.state_dict(),str(file))
    return manager,original,a,b,directory,file


def test_native_capability_and_exact_selected_file(environment):
    from api.arch_capabilities import arch_supports_feature
    manager,original,a,b,directory,file=environment
    assert arch_supports_feature('moss_image','vae_override')
    plan=go.plan_overrides(manager,str(file),None);assert plan['vae']==str(file)
    rng=torch.get_rng_state().clone();go.apply_overrides(manager,plan)
    assert torch.equal(rng,torch.get_rng_state())
    assert manager.moss_image_components['vae'] is not original
    compare_state(b.state_dict(),manager.moss_image_components['vae'].state_dict())
    assert all(p.dtype==torch.float32 and p.device.type=='cpu' for p in manager.moss_image_components['vae'].parameters())
    current=manager.moss_image_components['vae'];go.apply_overrides(manager,plan)
    assert manager.moss_image_components['vae'] is current
    go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    assert manager.moss_image_components['vae'] is original and manager._original_vae is None


@pytest.mark.parametrize('operation',['txt2img','img2img','inpaint','outpaint'])
@pytest.mark.parametrize('selected',['directory','file'])
def test_real_generation_matches_direct_component_and_restores(environment,operation,selected,tmp_path,monkeypatch):
    from utils import image_utils
    manager,original,a,b,directory,file=environment;path=directory if selected=='directory' else file
    chosen=a if selected=='directory' else b
    oracle=DiffusionPipelineManager();oracle.device='cpu'
    components=deepcopy(manager.moss_image_components);components['vae']=deepcopy(chosen).requires_grad_(False).eval()
    oracle._install_moss_image(components,model_id='tiny',source_type='diffusers',source=manager.current_model_info['source'])
    from core.models.moss_image import conditioning
    decoded={};inputs={};decode=conditioning.decode_latents
    def capture(vae,*args,**kwargs):
        inputs[id(vae)]=args[0].detach().clone()
        result=decode(vae,*args,**kwargs);decoded[id(vae)]=result.detach().clone();return result
    monkeypatch.setattr(conditioning,'decode_latents',capture)
    image=Image.new('RGB',(48,32),(20,90,160));mask=Image.new('L',image.size,255)
    defaults=dict(txt2img=GENERATION_DEFAULTS,img2img=IMG2IMG_DEFAULTS,inpaint=INPAINT_DEFAULTS,outpaint=OUTPAINT_DEFAULTS)[operation]
    def values(path=None):
        extra=dict(vae_path=None if path is None else str(path))
        if operation=='outpaint':extra.update(canvas_width=64,canvas_height=32,place_x=8,place_y=0,place_width=48,place_height=32,outpaint_paste_feather_px=0)
        return params(defaults,**extra)
    def render(owner,v):
        if operation=='txt2img':return owner.generate_txt2img(v)[0][0]
        if operation=='img2img':return owner.generate_img2img(v,image)[0][0]
        if operation=='inpaint':return owner.generate_inpaint(v,image,mask)[0][0]
        return owner.generate_outpaint(v,image)[0][0]
    baseline=render(manager,values());expected=render(oracle,values())
    go.apply_overrides(manager,go.plan_overrides(manager,str(path),None));request=values(path);actual=render(manager,request)
    active=manager.moss_image_components['vae']
    assert all(torch.equal(v,active.state_dict()[k]) for k,v in chosen.state_dict().items())
    with torch.no_grad():same_input=decode(components['vae'],inputs[id(active)])
    # Equal FP32 weights first diverge by 6e-8 in CPU attention's output Linear.
    torch.testing.assert_close(decoded[id(active)],same_input,atol=1e-5,rtol=1e-5)
    delta=np.abs(np.asarray(actual).astype(np.int16)-np.asarray(expected).astype(np.int16))
    assert delta.max()<=1 and actual.tobytes()!=baseline.tobytes()
    receipt=request['moss_image_actual']['vae_override']
    assert receipt['applied'] is True and Path(receipt['active_path'])==path.resolve()
    assert receipt['requested_path']==str(path) and receipt['precision']=='torch.float32'
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(actual,request,model_info=manager.current_model_info,output_filename='override.png')
    with Image.open(tmp_path/name) as png:assert json.loads(png.info['moss_image_actual'])['vae_override']==receipt
    go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    assert manager.moss_image_components['vae'] is original
    assert render(manager,values()).tobytes()==baseline.tobytes() and not torch.cuda.is_initialized()


@pytest.mark.parametrize('kind',['identity','declared','bridge','refiner','native_io'])
def test_bound_codec_refuses_before_candidate_load(environment,kind,monkeypatch):
    from diffusers import AutoencoderKLFlux2
    manager,original,a,b,directory,file=environment;components=manager.moss_image_components;model=components['transformer']
    if kind=='identity':components['codec_identity']={}
    elif kind=='declared':components['declared_vae']={}
    elif kind=='bridge':model.vae_latent_bridge=object()
    elif kind=='refiner':model.latent_detail_refiner=torch.nn.Identity()
    else:model._native_codec_io={}
    monkeypatch.setattr(AutoencoderKLFlux2,'from_pretrained',lambda *a,**k:pytest.fail('Loaded an incompatible candidate'))
    with pytest.raises(ValidationError,match='saved codec/refiner'):go.plan_overrides(manager,str(directory),None)
    assert components['vae'] is original and manager._override_vae_path is None


@pytest.mark.parametrize('kind',['channels','scale','class','rgb','malformed_blocks','decoder_scale','down_blocks','up_blocks'])
def test_header_mismatch_refuses_before_load(environment,kind):
    manager,original,a,b,directory,file=environment;path=directory/'config.json';config=json.loads(path.read_text())
    if kind=='channels':config['latent_channels']=3
    elif kind=='scale':config['block_out_channels']=[8,8,8]
    elif kind=='class':config['_class_name']='AutoencoderKL'
    elif kind=='malformed_blocks':config['block_out_channels']=4
    elif kind=='decoder_scale':config['decoder_block_out_channels']=[8,8,8]
    elif kind=='down_blocks':config['down_block_types']=['DownEncoderBlock2D']*3
    elif kind=='up_blocks':config['up_block_types']=['UpDecoderBlock2D']*3
    else:config['in_channels']=4
    path.write_text(json.dumps(config))
    with pytest.raises(ValidationError):go.plan_overrides(manager,str(directory),None)
    assert manager.moss_image_components['vae'] is original


@pytest.mark.parametrize('kind',['missing','state','normalization'])
def test_failed_second_override_restores_original_and_reports_actual(environment,tmp_path,kind):
    manager,original,a,b,directory,file=environment
    go.apply_overrides(manager,go.plan_overrides(manager,str(directory),None))
    bad=directory/'bad.safetensors'
    if kind=='state':save_file({'wrong.weight':torch.ones(2)},str(bad))
    elif kind=='normalization':
        damaged=deepcopy(b);damaged.bn.running_var.fill_(-1);save_file(damaged.state_dict(),str(bad))
    warnings=[]
    with go._capture_warnings(warnings):go.apply_overrides(manager,dict(vae=str(bad),te=None,vae_kind='autoencoder'))
    assert any(w['code']=='vae_override_error' for w in warnings)
    assert manager.moss_image_components['vae'] is original and manager._override_vae_path is None
    request=params(vae_path=str(bad));manager.generate_txt2img(request)
    assert request['moss_image_actual']['vae_override']['applied'] is False
    assert request['moss_image_actual']['vae_override']['requested_path']==str(bad)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_http_png_db_use_effective_override(environment,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    manager,original,a,b,directory,file=environment
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override={'vae_path':str(file)})
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as image:receipt=json.loads(image.text['sushi_parameters'])['moss_image_actual']['vae_override']
        record=json.loads(row.parameters) if isinstance(row.parameters,str) else row.parameters
        db_receipt=record['moss_image_actual']['vae_override']
        assert db_receipt['applied'] and Path(db_receipt['active_path'])==file.resolve()
        assert receipt['applied'] and receipt['active_path']==file.name
        assert {k:v for k,v in db_receipt.items() if k not in ('active_path','requested_path')}=={k:v for k,v in receipt.items() if k not in ('active_path','requested_path')}
        assert not any(w.get('code')=='unsupported_feature' for w in record.get('warnings',[]))


def test_encoder_training_provenance_warning_is_retained(environment,monkeypatch):
    manager,original,a,b,directory,file=environment
    monkeypatch.setattr(go,'read_vae_training_sidecar',lambda path:dict(run_name='encoder-probe',encoder_trained=True))
    plan=go.plan_overrides(manager,str(directory),None)
    assert any(w['code']=='vae_override_warning' and 'ENCODER' in w['message'] for w in plan['warnings'])


def test_bound_http_refuses_before_generation(environment,store,monkeypatch):
    import asyncio,httpx
    from fastapi import FastAPI
    from api import routes
    from database.models import GeneratedImage
    manager,original,a,b,directory,file=environment
    manager.moss_image_components['codec_identity']={}
    monkeypatch.setattr(routes,'pipeline_manager',manager)
    from api.error_handlers import register_error_handlers
    app=FastAPI();register_error_handlers(app);app.include_router(routes.router,prefix='/api/v1');app.dependency_overrides[routes.get_gallery_db]=lambda:store
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/generate/txt2img',data=dict(prompt='a cat',width=48,height=32,steps=2,vae_path=str(file)))
    result=asyncio.run(request());assert result.status_code==400,result.text
    assert store.query(GeneratedImage).count()==0 and manager.moss_image_components['vae'] is original


def test_successive_overrides_keep_the_original_restore_target(environment):
    manager,original,a,b,directory,file=environment
    go.apply_overrides(manager,go.plan_overrides(manager,str(directory),None))
    first=manager.moss_image_components['vae']
    go.apply_overrides(manager,go.plan_overrides(manager,str(file),None))
    assert manager.moss_image_components['vae'] is not first
    assert manager._original_vae is original
    compare_state(b.state_dict(),manager.moss_image_components['vae'].state_dict())
    go.apply_overrides(manager,go.plan_overrides(manager,None,None))
    assert manager.moss_image_components['vae'] is original


@pytest.mark.parametrize('side',['encoder','decoder'])
def test_runtime_stride_validation_catches_inconsistent_modules(environment,side):
    from core.models.moss_image.vae_override import validate_module
    manager,original,a,b,directory,file=environment
    if side=='encoder':a.encoder.down_blocks[0].downsamplers=None
    else:a.decoder.up_blocks[0].upsamplers=None
    with pytest.raises(ValueError,match='encoder/decoder stride'):
        validate_module(manager.moss_image_components['transformer'],a)
