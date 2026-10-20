"""Native MOSS edge Control, physical-codec corner pins and API receipts."""
import hashlib
from types import ModuleType
import sys
import numpy as np
import pytest
import torch
from PIL import Image,ImageDraw
from api.param_defaults import OUTPAINT_DEFAULTS as D
from core.models.moss_image.control import MossImageControl
from core.models.moss_image.control_outpaint import canvas_condition
from core.inference.outpaint_control import build_outpaint_control_image
from moss_image_loader_test import saved_components
from moss_image_results_test import store


def source_image():
    image=Image.new('RGB',(128,128),'white');draw=ImageDraw.Draw(image)
    draw.rectangle((48,0,64,127),fill='black');draw.rectangle((0,80,127,96),fill='black')
    return image


def canvas(source,fill='gray'):
    image=Image.new('RGB',(256,192),fill);image.paste(source,(64,32))
    return image,(64,32,192,160)


@pytest.fixture
def components_and_control(tmp_path):
    components=saved_components(tmp_path);model=components['transformer']
    control=MossImageControl(model.config,rank=2,conditioning_channels=4)
    with torch.no_grad():
        for block in control.blocks:block.up.weight.normal_(std=.2)
    path=tmp_path/'rgb.safetensors';control.save(path)
    return components,control,path


def values(path,**changes):
    return dict(D,outpaint_controlnet_enable=True,outpaint_controlnet_mode='edge_extrapolate',
        outpaint_controlnet_model=str(path),**changes)


def test_conditions_and_confidence_match_shared_builder(components_and_control):
    components,control,path=components_and_control
    image,rect=canvas(source_image());params=values(path)
    expected,gate=build_outpaint_control_image(source_image(),rect,image.size,detector=params['outpaint_controlnet_detector'],
        depth_px=params['outpaint_controlnet_depth'],taper_power=params['outpaint_controlnet_taper'])
    record,receipt=canvas_condition(components['transformer'],params,image,rect)
    np.testing.assert_array_equal(record['image'],np.asarray(expected,dtype=np.float32)/255)
    np.testing.assert_array_equal(record['spatial_gate'],gate)
    assert gate.max()>0 and np.count_nonzero(gate[32:160,64:192])==0
    assert receipt['crossings']>0 and receipt['actual_detector']=='canny'
    assert receipt['gate_sha256']==hashlib.sha256(gate.tobytes()).hexdigest()
    other,_=canvas(source_image(),'magenta')
    changed,actual=canvas_condition(components['transformer'],params,other,rect)
    np.testing.assert_array_equal(record['image'],changed['image']);assert receipt==actual
    altered,_=canvas_condition(components['transformer'],{**params,'outpaint_controlnet_taper':4.},image,rect)
    assert not np.array_equal(altered['spatial_gate'],gate)
    absent,why=canvas_condition(components['transformer'],{**params,'outpaint_controlnet_depth':0},image,rect)
    assert absent is None and why['status']=='skipped_no_crossings'


@pytest.mark.parametrize('unavailable',[False,True])
@pytest.mark.parametrize('detector',['lineart','lineart_anime'])
def test_detector_fallback_receipt_is_observable(components_and_control,monkeypatch,unavailable,detector):
    from core.inference.outpaint_control import _run_detector
    components,control,path=components_and_control
    source=source_image();expected=_run_detector(np.asarray(source),'canny')
    observed=[]
    class Detector:
        @classmethod
        def from_pretrained(cls,*args):
            if unavailable:raise OSError('test offline')
            return cls()
        def __call__(self,image):
            observed.append(np.asarray(image))
            return Image.fromarray(255-expected)
    module=ModuleType('controlnet_aux');module.LineartDetector=Detector;module.LineartAnimeDetector=Detector
    monkeypatch.setitem(sys.modules,'controlnet_aux',module)
    image,rect=canvas(source)
    record,receipt=canvas_condition(components['transformer'],values(path,outpaint_controlnet_detector=detector),image,rect)
    assert record is not None
    assert receipt['requested_detector']==detector and receipt['actual_detector']==('canny' if unavailable else detector)
    if unavailable:assert receipt['detector_fallback_reason']=='OSError'
    else:np.testing.assert_array_equal(observed[0],np.asarray(source))
    assert not torch.cuda.is_initialized()


def test_no_crossing_is_exact_generation_noop_and_retains_user_control(components_and_control):
    from core.pipeline import DiffusionPipelineManager
    from moss_image_generation_backend_test import params
    components,control,path=components_and_control
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='tiny',source_type='diffusers',source='test')
    original=Image.new('RGB',(16,16),'white')
    common=params(D,canvas_width=48,canvas_height=32,place_x=16,place_y=0,place_width=16,place_height=16,mask_blur=0)
    disabled,_,_=manager.generate_outpaint(common,original)
    enabled={**common,**values(path),**{key:common[key] for key in ('prompt','width','height','steps','cfg_scale','seed','batch_size','moss_image_options','canvas_width','canvas_height','place_x','place_y','place_width','place_height','mask_blur')}}
    output,_,_=manager.generate_outpaint(enabled,original)
    assert output[0].tobytes()==disabled[0].tobytes()
    assert enabled['moss_image_actual']['outpaint_control']['status']=='skipped_no_crossings'
    assert not enabled['moss_image_actual'].get('controls')
    paired=dict(model_path=str(path),image=Image.new('RGB',(48,32),'black'))
    common.update(controlnet_images=[paired],controlnets=[{}])
    expected,_,_=manager.generate_outpaint(common,original)
    enabled.update(controlnet_images=[paired],controlnets=[{}])
    actual,_,_=manager.generate_outpaint(enabled,original)
    assert expected[0].tobytes()==actual[0].tobytes()
    assert len(enabled['moss_image_actual']['controls'])==1


@pytest.mark.parametrize('change',[{'outpaint_controlnet_detector':'missing'},{'outpaint_controlnet_depth':True},
    {'outpaint_controlnet_depth':-1},{'outpaint_controlnet_taper':float('nan')},{'outpaint_controlnet_taper':-1.},
    {'outpaint_controlnet_scale':float('inf')},{'outpaint_controlnet_guidance_start':.8,'outpaint_controlnet_guidance_end':.2}])
def test_edge_configuration_fails_before_detection(components_and_control,change):
    components,control,path=components_and_control;image,rect=canvas(source_image())
    with pytest.raises(ValueError):canvas_condition(components['transformer'],{**values(path),**change},image,rect)


@pytest.mark.parametrize('profile',['native','unet','parent'])
def test_manager_edge_control_effect_windows_and_cleanup(tmp_path,profile):
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.loader import load_components
    from moss_image_generation_backend_test import params
    if profile=='native':components=saved_components(tmp_path)
    else:
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=profile=='parent')
        components=load_components(tmp_path/'base',torch_dtype=torch.float32)
    model=components['transformer']
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=getattr(model,'_residual_unet_spec',None))
    with torch.no_grad():
        for block in control.blocks:block.up.weight.normal_(std=.3)
    path=tmp_path/'edge.safetensors';control.save(path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='tiny',source_type='diffusers',source=str(tmp_path/'base'))
    original=source_image()
    common=params(D,width=256,height=192,canvas_width=256,canvas_height=192,place_x=64,place_y=32,
        place_width=128,place_height=128,mask_blur=0,outpaint_paste_feather_px=0)
    baseline,_,_=manager.generate_outpaint(dict(common),original)
    active={**common,'outpaint_controlnet_enable':True,'outpaint_controlnet_mode':'edge_extrapolate',
        'outpaint_controlnet_model':str(path),'outpaint_controlnet_scale':1.5}
    first,_,_=manager.generate_outpaint(active,original)
    repeated,_,_=manager.generate_outpaint(dict(active),original)
    assert first[0].tobytes()==repeated[0].tobytes()!=baseline[0].tobytes()
    assert first[0].crop((64,32,192,160)).tobytes()==original.tobytes()
    actual=active['moss_image_actual'];receipt=actual['outpaint_control']
    assert receipt['crossings']>0 and receipt['status']=='condition_ready'
    assert actual['controls'][0]['conditioning_mode']=='preprocessor'
    for change in ({'outpaint_controlnet_scale':0.},{'outpaint_controlnet_guidance_end':0.}):
        inactive,_,_=manager.generate_outpaint({**active,**change},original)
        assert inactive[0].tobytes()==baseline[0].tobytes()
    after,_,_=manager.generate_outpaint(dict(common),original)
    assert after[0].tobytes()==baseline[0].tobytes()
    def cancel(*args):manager.cancel_requested=True
    with pytest.raises(RuntimeError,match='cancel'):
        manager.generate_outpaint(dict(active),original,progress_callback=cancel)
    assert all(parameter.device.type=='cpu' for name in ('transformer','text_encoder','vae')
        for parameter in components[name].parameters())
    manager.cancel_requested=False
    final,_,_=manager.generate_outpaint(dict(common),original)
    assert final[0].tobytes()==baseline[0].tobytes()


def test_legacy_shared_builder_call_signature_remains_usable(monkeypatch):
    import core.inference.outpaint_control as shared
    original=shared._run_detector;calls=[]
    def two_arguments(image,detector):
        calls.append(detector)
        return original(image,detector)
    monkeypatch.setattr(shared,'_run_detector',two_arguments)
    source=source_image();image,rect=canvas(source)
    assert shared.build_outpaint_control_image(source,rect,image.size) is not None
    assert calls==['canny']


def test_pin_relaxation_matches_independent_codec_phase_oracle():
    from core.models.moss_image.control_outpaint import relax_pin_mask,pin_relaxation
    field=np.arange(96,dtype=np.float32).reshape(8,12)/95
    source=torch.zeros(2,12,2,3);mask=torch.full((2,1,2,3),.25)
    actual=relax_pin_mask(mask,source,field,(12,8))
    expected=torch.empty_like(source)
    for batch in range(2):
        for channel in range(12):
            py,px=divmod(channel%4,2)
            for y in range(2):
                for x in range(3):
                    ry,rx=2*y+py,2*x+px
                    coverage=field[2*ry:2*ry+2,2*rx:2*rx+2].mean()
                    expected[batch,channel,y,x]=float(1-.75*coverage)
    torch.testing.assert_close(actual,expected)
    assert relax_pin_mask(mask,source,None,(12,8)) is mask
    inactive,receipt=pin_relaxation({},(12,8),(2,2,10,6))
    assert inactive is None and not receipt['enabled']


@pytest.mark.parametrize('change',[{'outpaint_pin_corner_relax_radius_px':-1.},
    {'outpaint_pin_corner_relax_min':float('nan')},{'outpaint_pin_corner_relax_min':1.1},
    {'outpaint_pin_corner_relax_radius_px':True}])
def test_pin_relaxation_rejects_bad_options(change):
    from core.models.moss_image.control_outpaint import pin_relaxation
    with pytest.raises(ValueError):pin_relaxation(change,(256,192),(64,32,192,160))


@pytest.mark.parametrize('profile',['native','unet','parent','swap2','swap16'])
def test_manager_crop_pin_relaxation_effect_and_exact_paste(tmp_path,profile):
    from core.pipeline import DiffusionPipelineManager
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.vae_alignment import codec_contract
    from moss_image_generation_backend_test import params
    if profile=='native':components=saved_components(tmp_path)
    elif profile.startswith('swap'):
        from moss_image_vae_swap_test import test_full_swap_train_save_restore_and_resume
        scale=int(profile.removeprefix('swap'))
        test_full_swap_train_save_restore_and_resume(tmp_path,scale,1 if scale==2 else 3,True)
        components=load_components(tmp_path/'run'/'run_step_000002.safetensors',torch_dtype=torch.float32)
    else:
        from moss_image_control_training_test import equip_unet
        equip_unet(tmp_path,parent=profile=='parent')
        components=load_components(tmp_path/'base',torch_dtype=torch.float32)
    model=components['transformer']
    control=MossImageControl(model.config,rank=2,conditioning_channels=4,topology=getattr(model,'_residual_unet_spec',None),
        codec_geometry=codec_contract(model),input_channels=4,conditioning_mode='outpaint')
    path=tmp_path/'crop.safetensors';control.save(path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='tiny',source_type='diffusers',source='test')
    smaller=profile=='swap2'
    width,height,side,x,y=(128,96,64,32,16) if smaller else (256,192,128,64,32)
    original=source_image().resize((side,side))
    common=params(D,width=width,height=height,canvas_width=width,canvas_height=height,place_x=x,place_y=y,
        place_width=side,place_height=side,mask_blur=0,outpaint_paste_feather_px=0,outpaint_controlnet_enable=True,
        outpaint_controlnet_mode='crop_mask',outpaint_controlnet_model=str(path))
    baseline,_,_=manager.generate_outpaint(dict(common),original)
    enabled={**common,'outpaint_pin_corner_relax_radius_px':12. if smaller else 24.,'outpaint_pin_corner_relax_min':0.}
    actual,_,_=manager.generate_outpaint(enabled,original)
    assert actual[0].tobytes()!=baseline[0].tobytes()
    assert actual[0].crop((x,y,x+side,y+side)).tobytes()==original.tobytes()
    assert enabled['moss_image_actual']['outpaint_control']['pin_relax']['applied']
    inactive,_,_=manager.generate_outpaint({**enabled,'outpaint_pin_corner_relax_min':1.},original)
    assert inactive[0].tobytes()==baseline[0].tobytes()


@pytest.mark.parametrize('mutation',['config','topology','codec','rank','rgb_contract'])
def test_no_crossing_still_refuses_incompatible_artifact_header(components_and_control,monkeypatch,mutation):
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    import core.inference.outpaint_control as shared
    components,control,path=components_and_control
    with safe_open(str(path),framework='pt') as file:metadata=file.metadata()
    if mutation=='config':
        config=json.loads(metadata['moss_control_config']);config['dim']+=1
        metadata['moss_control_config']=json.dumps(config)
    elif mutation=='topology':metadata['moss_control_topology']='{}'
    elif mutation=='codec':metadata['moss_control_codec']='{}'
    elif mutation=='rank':metadata['rank']='0'
    else:metadata['conditioning_mode']='outpaint'
    tensors=load_file(str(path));save_file(tensors,str(path),metadata=metadata)
    def unexpected(*args,**kwargs):raise AssertionError('detector reached before incompatible header refusal')
    monkeypatch.setattr(shared,'build_outpaint_control_image',unexpected)
    image,rect=canvas(Image.new('RGB',(128,128),'white'))
    with pytest.raises(ValueError):canvas_condition(components['transformer'],values(path),image,rect)


@pytest.mark.parametrize('malformed',[np.full((8,12),np.nan),np.ones((8,12))*1.1,np.ones((7,12))])
def test_bad_pin_fields_fail_before_sampling(malformed):
    from core.models.moss_image.control_outpaint import relax_pin_mask
    with pytest.raises(ValueError):relax_pin_mask(torch.zeros(1,1,2,3),torch.zeros(1,8,2,3),malformed,(12,8))




@pytest.mark.parametrize('mode',['edge_extrapolate','crop_mask'])
def test_public_outpaint_api_persists_actual_control_receipts(tmp_path,components_and_control,store,monkeypatch,mode):
    import asyncio,json
    from contextlib import asynccontextmanager
    from pathlib import Path
    import httpx
    from fastapi import FastAPI
    from api import routes
    from config.settings import settings
    from database.models import GeneratedImage
    from core.pipeline import DiffusionPipelineManager
    from core.gpu_coordinator import gpu_coordinator
    from moss_image_results_test import png
    components,control,path=components_and_control
    if mode=='crop_mask':
        control=MossImageControl(components['transformer'].config,rank=2,conditioning_channels=4,input_channels=4,conditioning_mode='outpaint')
        path=tmp_path/'crop.safetensors';control.save(path)
    manager=DiffusionPipelineManager();manager.device='cpu'
    manager._install_moss_image(components,model_id='tiny',source_type='diffusers',source='test')
    monkeypatch.setattr(routes,'pipeline_manager',manager)
    @asynccontextmanager
    async def slot(**kwargs):yield
    monkeypatch.setattr(gpu_coordinator,'generation_slot',slot)
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    app.dependency_overrides[routes.get_gallery_db]=lambda:store
    data=dict(prompt='a cat',width='256',height='192',canvas_width='256',canvas_height='192',
        place_x='64',place_y='32',place_width='128',place_height='128',steps='2',seed='14',cfg_scale='3',
        attention_type='normal',denoising_strength='0.8',mask_blur='0',outpaint_controlnet_enable='true',
        outpaint_controlnet_mode=mode,outpaint_controlnet_model=str(path),outpaint_pin_corner_relax_radius_px='24',
        outpaint_pin_corner_relax_min='0',outpaint_paste_feather_px='0',moss_image_options=json.dumps(dict(uncond_skip_layers=[1])))
    source=source_image()
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            return await client.post('/api/v1/generate/outpaint',data=data,files={'image':('source.png',png(source),'image/png')})
    response=asyncio.run(request());assert response.status_code==200,response.text
    row=store.query(GeneratedImage).one()
    with Image.open(Path(settings.outputs_dir)/row.filename) as image:
        metadata=json.loads(image.text['sushi_parameters']);actual=metadata['moss_image_actual']
        receipt=actual['outpaint_control']
        assert receipt['mode']==mode and len(receipt['condition_sha256'])==64
        assert actual['controls'][0]['sha256']
        if mode=='crop_mask':assert receipt['pin_relax']['applied']
        else:assert receipt['actual_detector']=='canny' and receipt['crossings']>0
        assert image.crop((64,32,192,160)).tobytes()==source.tobytes()
        assert '_moss_outpaint_pin_relax' not in metadata
