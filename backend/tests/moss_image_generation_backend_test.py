"""Production manager dispatch, image operations, schema contracts and cleanup."""


def _shared_repo_path(relative):
    from pathlib import Path
    import subprocess
    checkout = next(parent for parent in Path(__file__).resolve().parents if (parent / ".git").exists())
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=checkout, text=True,
    ).strip()
    return str(Path(common).parent / relative)

import inspect
import json
from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image
from fastapi import FastAPI
import asyncio
import httpx

from api import routes
from api.error_handlers import ValidationError
from api.param_defaults import GENERATION_DEFAULTS,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS,MOSS_IMAGE_OPTIONS
from core.pipeline import DiffusionPipelineManager
from core.model_loader import ModelLoader
from core.models.moss_image.options import normalize_options
from moss_image_loader_test import saved_components


@pytest.fixture
def manager(tmp_path):
    components=saved_components(tmp_path)
    owner=DiffusionPipelineManager()
    owner.device='cpu'
    owner._install_moss_image(components,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    return owner


def params(defaults=GENERATION_DEFAULTS,**changes):
    return {**deepcopy(defaults),'prompt':'a cat','width':48,'height':32,'steps':2,'cfg_scale':3.,
        'seed':14,'batch_size':1,'moss_image_options':{**MOSS_IMAGE_OPTIONS,'uncond_skip_layers':[1]},**changes}


def test_production_manager_generation_repeat_batch_metadata_and_cleanup(manager):
    values=params(batch_size=2)
    calls=[]
    images,seed,ancestral=manager.generate_txt2img(values,progress_callback=lambda *event:calls.append(event))
    again,_,_=manager.generate_txt2img(params(batch_size=2))
    assert seed==ancestral==14 and len(images)==2
    assert all(image.size==(48,32) for image in images)
    assert all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(images,again))
    assert not np.array_equal(np.asarray(images[0]),np.asarray(images[1]))
    assert values['moss_image_actual']['batch_seeds']==[14,15]
    assert [event[0] for event in calls]==[1,2]
    assert calls[0][2].shape==(2,6,8)
    assert all(parameter.device.type=='cpu' for name in ('transformer','text_encoder','vae')
               for parameter in manager.moss_image_components[name].parameters())


def test_edit_zero_strength_black_mask_and_keep_pixels(manager):
    original=Image.new('RGB',(48,32),(10,80,200))
    images,_,_=manager.generate_img2img(params(IMG2IMG_DEFAULTS,denoising_strength=0.),original)
    assert images[0].tobytes()==original.tobytes()
    black=Image.new('L',original.size,0)
    images,_,_=manager.generate_inpaint(params(INPAINT_DEFAULTS,mask_blur=0),original,black)
    assert images[0].tobytes()==original.tobytes()
    mask=black.copy()
    mask.paste(255,(24,0,48,32))
    images,_,_=manager.generate_inpaint(params(INPAINT_DEFAULTS,mask_blur=0),original,mask)
    assert np.array_equal(np.asarray(images[0])[:,:24],np.asarray(original)[:,:24])
    assert not np.array_equal(np.asarray(images[0])[:,24:],np.asarray(original)[:,24:])


def test_outpaint_places_original_and_retains_actual_metadata(manager):
    original=Image.new('RGB',(16,16),(250,3,100))
    values=params(OUTPAINT_DEFAULTS,canvas_width=48,canvas_height=32,place_x=16,place_y=0,
                  place_width=16,place_height=16,mask_blur=0,outpaint_paste_feather_px=0)
    images,_,_=manager.generate_outpaint(values,original)
    assert images[0].size==(48,32)
    assert images[0].crop((16,0,32,16)).tobytes()==original.tobytes()
    assert values['moss_image_actual']['options']['uncond_skip_layers']==[1]


def test_cancel_releases_components(manager):
    def progress(*event):manager.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled'):
        manager.generate_txt2img(params(),progress_callback=progress)
    assert all(parameter.device.type=='cpu' for name in ('transformer','text_encoder','vae')
               for parameter in manager.moss_image_components[name].parameters())


def test_detection_schema_defaults_transport_and_sampler(manager,tmp_path,monkeypatch):
    root=manager.current_model_info['source']
    assert ModelLoader.detect_model_type(root)=='moss_image'
    assert ModelLoader._map_model_type_string('moss_image')=='moss_image'
    app=FastAPI(); app.include_router(routes.router,prefix='/api/v1')
    def get_json(path):
        async def get():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                response=await client.get(path)
                assert response.status_code==200,response.text
                return response.json()
        return asyncio.run(get())
    from api.arch_capabilities import ARCH_UNSUPPORTED
    for feature in ('block_swap','block_swap_pinned_memory','block_swap_ring_size'):
        assert feature not in ARCH_UNSUPPORTED.get('moss_image',{})
    defaults=get_json('/api/v1/schema/generation-defaults')
    assert defaults['image_arch_overlays']['moss_image']=={'steps':50,'cfg_scale':3.}
    for mode in ('txt2img','img2img','inpaint','outpaint'):
        assert defaults[mode]['moss_image_options']==MOSS_IMAGE_OPTIONS
    for function in (routes.generate_txt2img,routes.generate_img2img,routes.generate_inpaint,routes.generate_outpaint):
        assert json.loads(inspect.signature(function).parameters['moss_image_options'].default.default)==MOSS_IMAGE_OPTIONS
    monkeypatch.setattr(routes,'pipeline_manager',manager)
    result=get_json('/api/v1/samplers')
    from core.models.moss_image.sampling import SAMPLERS
    assert [item['id'] for item in result['samplers']]==list(SAMPLERS)
    assert result['is_flow_matching']
    assert routes._parse_moss_image_options({'shift':3.},arch='moss_image')['shift']==3.
    with pytest.raises(Exception,match='MOSS options require'):
        routes._parse_moss_image_options({'shift':3.},arch='sdxl')


@pytest.mark.parametrize('change',[{'shift':0},{'shift':float('nan')},{'slg_layers':[True]},
    {'slg_layers':[1,1]},{'max_sequence_length':0},{'slg_start':.9,'slg_stop':.1},{'bad':1}])
def test_invalid_native_options_refused(change):
    with pytest.raises(ValueError):normalize_options(change)


def test_frontend_callbacks_use_served_defaults_and_openapi(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import yaml
    from api.schema_routes import get_generation_defaults
    schema=asyncio.run(get_generation_defaults())
    fixture=tmp_path/'moss-defaults.json'
    fixture.write_text(json.dumps(schema['txt2img']['moss_image_options']))
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8-sig'))
    property_schema=spec['components']['schemas']['GenerationParams']['properties']['moss_image_options']
    assert property_schema['default']==MOSS_IMAGE_OPTIONS
    for key,value in MOSS_IMAGE_OPTIONS.items():assert property_schema['properties'][key]['default']==value
    environment=dict(os.environ,SUSHIUI_TEST_TYPESCRIPT_PATH=_shared_repo_path('frontend/node_modules/typescript'),
                     SUSHIUI_MOSS_DEFAULTS_JSON=str(fixture))
    result=subprocess.run(['C:/Program Files/nodejs/node.exe','--test','frontend/tests/moss-image-controls.test.cjs'],
        env=environment,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert '# fail 0' in result.stdout and '# skipped 0' in result.stdout


def test_edit_uses_current_vae_tiling_before_encode(manager,monkeypatch):
    from core.models.moss_image import conditioning
    vae=manager.moss_image_components['vae']
    original=conditioning.encode_images
    observed=[]
    def record(*args,**kwargs):
        observed.append(vae.use_tiling)
        return original(*args,**kwargs)
    monkeypatch.setattr(conditioning,'encode_images',record)
    image=Image.new('RGB',(48,32),(10,80,200))
    for enabled in (True,False):
        manager.generate_img2img(params(IMG2IMG_DEFAULTS,vae_tiling=enabled),image)
    assert observed==[True,False]


def test_training_methods_and_options_validated_before_any_run(manager):
    from pydantic import ValidationError
    for method in ('lora','full_finetune'):
        request=routes.TrainingRunCreateRequest(training_method=method,base_model_path=manager.current_model_info['source'])
        assert request.moss_image_max_sequence_length==4096
    for method in ('lora','full_finetune'):
        assert routes.TrainingRunCreateRequest(training_method=method,train_text_encoder=True,
            base_model_path=manager.current_model_info['source']).train_text_encoder
    for change in ({'training_method':'relora'},{'training_method':'controlnet'},
                   {'blocks_to_swap':1,'gradient_checkpointing':False},{'training_method':'relora','weight_dtype':'fp32','lora_dtype':'fp32','mixed_precision':False,'training_dtype':'bf16'},{'moss_image_max_sequence_length':True}):
        with pytest.raises(ValidationError):
            routes.TrainingRunCreateRequest(**(dict(training_method='lora',base_model_path=manager.current_model_info['source'])|change))


def test_saved_png_retains_moss_options_and_effective_metadata(manager,tmp_path,monkeypatch):
    from utils import image_utils
    values=params()
    images,_,_=manager.generate_txt2img(values)
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    name=image_utils.save_image_with_metadata(images[0],values,model_info=manager.current_model_info,
                                             output_filename='moss.png')
    with Image.open(tmp_path/name) as saved:
        assert json.loads(saved.info['moss_image_options'])==values['moss_image_options']
        assert json.loads(saved.info['moss_image_actual'])==values['moss_image_actual']
        replay=json.loads(saved.info['sushi_parameters'])
        assert replay['moss_image_options']==values['moss_image_options']
        assert replay['seed']==14 and replay['width']==48


def test_production_lora_strength_step_range_and_cancel_restoration(manager,tmp_path):
    from safetensors.torch import save_file
    from core.adapters import CompositeAdapterLayer,LoRALinearLayer
    from core.models.moss_image.lora import flatten_to_key
    target=manager.moss_image_components['transformer'].layers[0].proj['q']
    stem=flatten_to_key('layers.0.proj.q')
    file=tmp_path/'probe.safetensors'
    torch.manual_seed(8)
    save_file({stem+'.lora_down.weight':torch.randn(4,target.in_features),
               stem+'.lora_up.weight':torch.randn(target.out_features,4),
               stem+'.alpha':torch.tensor(4.)},str(file),metadata={'model_type':'moss_image'})
    original,_,_=manager.generate_txt2img(params())
    off,_,_=manager.generate_txt2img(params(loras=[{'path':str(file),'strength':0.}]))
    on,_,_=manager.generate_txt2img(params(loras=[{'path':str(file),'strength':.8}]))
    weighted,_,_=manager.generate_txt2img(params(loras=[{'path':str(file),'strength':.8,'unet_layer_weights':{'MMB00':0.}}]))
    ranged,_,_=manager.generate_txt2img(params(loras=[{'path':str(file),'strength':.8,'step_range':[1000,1000]}]))
    assert original[0].tobytes()==off[0].tobytes()==ranged[0].tobytes()==weighted[0].tobytes()
    assert original[0].tobytes()!=on[0].tobytes()
    def progress(*event):manager.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancelled'):
        manager.generate_txt2img(params(loras=[{'path':str(file),'strength':.8}]),progress_callback=progress)
    assert not any(isinstance(layer,(CompositeAdapterLayer,LoRALinearLayer))
                   for layer in manager.moss_image_components['transformer'].modules())

def test_native_control_production_generation_metadata_and_cleanup(manager,tmp_path):
    from core.models.moss_image.control import MossImageControl
    from core.extensions.controlnet_manager import controlnet_manager
    model=manager.moss_image_components['transformer']
    control=MossImageControl(model.config,rank=2,conditioning_channels=4)
    for block in control.blocks:torch.nn.init.normal_(block.up.weight,std=.2)
    path=tmp_path/'native-control.safetensors';control.save(path)
    assert controlnet_manager._is_valid_controlnet_file(path)
    assert controlnet_manager.is_lllite_model(str(path))
    assert controlnet_manager.get_controlnet_layers(str(path))==['MMB00','MMB01']
    image=Image.new('RGB',(48,32),(40,100,180))
    def configured(**changes):
        config=dict(model_path=str(path),strength=1.,start_step=0,end_step=1000,is_lllite=True,**changes)
        return params(controlnets=[config],controlnet_images=[dict(config,image=image)])
    baseline=manager.generate_txt2img(params())[0][0].tobytes()
    zero=configured();zero['controlnet_images'][0]['strength']=0.
    assert manager.generate_txt2img(zero)[0][0].tobytes()==baseline
    off=configured();off['controlnet_images'][0]['end_step']=0
    assert manager.generate_txt2img(off)[0][0].tobytes()==baseline
    disabled=configured(layer_weights={'MMB00':0.,'MMB01':0.})
    assert manager.generate_txt2img(disabled)[0][0].tobytes()==baseline
    values=configured()
    changed=manager.generate_txt2img(values)[0][0].tobytes()
    assert changed!=baseline
    actual=values['moss_image_actual']['controls'][0]
    assert actual['format']=='moss-image-control-v1' and len(actual['sha256'])==64
    multiple=configured()
    multiple['controlnets']*=2;multiple['controlnet_images']*=2
    manager.generate_txt2img(multiple)
    assert len(multiple['moss_image_actual']['controls'])==2
    def cancel(*args):raise RuntimeError('control cancel')
    with pytest.raises(RuntimeError,match='control cancel'):manager.generate_txt2img(configured(),step_callback=cancel)
    assert manager.generate_txt2img(params())[0][0].tobytes()==baseline
    for changes in (dict(layer_weights={'IN00':1.}),dict(prompt='separate'),dict(start_step=-1),dict(strength=float('nan'))):
        values=configured();values['controlnet_images'][0].update(changes)
        with pytest.raises(ValidationError):manager.generate_txt2img(values)
    with pytest.raises(ValidationError):manager.generate_txt2img(params(controlnets=[{'model_path':str(path)}]))


def test_control_item_defaults_and_decoder_follow_schema():
    import base64,io
    from api.schema_routes import get_generation_defaults
    from api.param_defaults import CONTROLNET_ITEM_DEFAULTS
    from api.generation_utils import process_controlnet_configs
    defaults=routes.ControlNetConfig(model_path='control.safetensors').model_dump(exclude={'model_path'})
    assert defaults==CONTROLNET_ITEM_DEFAULTS
    assert asyncio.run(get_generation_defaults())['controlnet_item']==CONTROLNET_ITEM_DEFAULTS
    buffer=io.BytesIO();Image.new('RGB',(32,32)).save(buffer,format='PNG')
    records,*_=process_controlnet_configs([dict(model_path='control.safetensors',image_base64=base64.b64encode(buffer.getvalue()).decode())])
    assert records[0]['start_step']==0 and records[0]['end_step']==1000


@pytest.mark.parametrize('changes,expected', [
    ({'fbcache_enable':True,'fbcache_threshold':.12},True),
    ({'fbcache_enable':True,'fbcache_threshold':0.},False),
    ({'fbcache_enable':True,'fbcache_threshold':.12,'spectrum_enable':True},False),
])
def test_fbcache_quality_warning_respects_effective_mode(manager,monkeypatch,changes,expected):
    warnings=[]
    monkeypatch.setattr('api.generation_status.add_warning',lambda message,code=None: warnings.append((message,code)))
    manager.generate_txt2img(params(**changes))
    quality=[message for message,code in warnings if code=='moss_fbcache_quality_unverified']
    assert bool(quality) is expected
    if expected:assert '50-step SFT' in quality[0] and 'Other settings' in quality[0]
