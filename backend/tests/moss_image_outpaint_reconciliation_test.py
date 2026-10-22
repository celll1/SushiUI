"""Outpaint shared pixel policy, true codec HF restoration and persisted status."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from PIL import Image
from api.param_defaults import OUTPAINT_DEFAULTS
from core.models.moss_image.outpaint_reconciliation import settings,describe,finish,HighFrequency,raw_canvas,KEYS
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store


def strict(**changes):return settings(dict(outpaint_seam_fix=False,outpaint_paste_feather_px=0,**changes))


def arrays():
    yy,xx=np.mgrid[:80,:96];raw=np.stack((xx*2,yy*3,(xx+yy)%256),-1).clip(0,255).astype('uint8')
    return Image.fromarray(raw),Image.new('RGB',(64,64),(80,120,160)),(0,8,64,72)


@pytest.mark.parametrize('feature',['off','exposure','membrane','tone','offset','all','feather'])
@pytest.mark.parametrize('mode',['exact','vae_reconstruct','vae_reconstruct_hf'])
def test_finish_matches_shared_policy_and_keeps_expected_pixels(feature,mode):
    from core.inference.outpaint_utils import reconcile_and_paste
    raw,placed,rect=arrays();changes={}
    if feature in ('exposure','all'):changes['outpaint_seam_fix']=True
    if feature in ('membrane','all'):changes.update(outpaint_seam_membrane=True,outpaint_seam_membrane_band=16)
    if feature in ('tone','all'):changes.update(outpaint_seam_tone_strength=.4,outpaint_seam_tone_band=12)
    if feature in ('offset','all'):changes['outpaint_seam_offset_prop']=.4
    if feature=='feather':changes['outpaint_paste_feather_px']=8
    options=settings(dict(outpaint_seam_fix=False,outpaint_paste_feather_px=0,outpaint_preserve_mode=mode)|changes)
    record=describe(options);boundary={};warnings=[]
    actual=finish([raw],placed,rect,raw.size,options,record,mask_blur=0,boundary=boundary,bdr_masks=[],stride=16,passthrough=False,warn=lambda *a:warnings.append(a),cancel=lambda:None)[0]
    expected=reconcile_and_paste(raw,placed,rect,raw.size,mask_blur=0,outpaint_seam_fix=options[KEYS[0]],
        seam_membrane=options[KEYS[1]],seam_membrane_band=options[KEYS[2]],seam_tone_strength=options[KEYS[3]],
        seam_tone_band=options[KEYS[4]],seam_offset_prop=options[KEYS[5]],paste_feather_px=options[KEYS[6]],outpaint_preserve_mode=mode)
    assert actual.tobytes()==expected.tobytes() and record['items'][0]['batch_index']==0
    if mode=='exact' and feature!='feather':assert actual.crop(rect).tobytes()==placed.tobytes()
    if mode!='exact':assert actual.tobytes()==raw.tobytes()


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('dc',[False,True])
def test_hf_rgb_matches_independent_numpy_taper_and_keeps_generated_alpha(dtype,dc):
    h,w=64,80;rect=(0,8,64,56);rng=np.random.default_rng(37)
    source=rng.uniform(.1,.8,(1,3,h,w)).astype('float32');ref=np.concatenate((source+.06,np.full((1,1,h,w),.6,dtype='float32')),1)
    reference=torch.tensor(ref*2-1,dtype=dtype);decoded=torch.tensor(np.repeat(ref,2,0)*2-1,dtype=torch.float32)
    bias=torch.tensor([.02,.03,.01]).reshape(1,3,1,1) if dc else None
    record={};restore=HighFrequency(torch.tensor(source*2-1),reference,rect,0,bias,record)
    actual=restore.to_uint8(decoded)
    yy,xx=np.mgrid[:h,:w];keep=(xx<64)&(yy>=8)&(yy<56)
    distance=np.minimum.reduce((np.where(xx<64,63-xx,0),yy-8,55-yy));distance=np.maximum(distance,0)
    weight=.5*(1-np.cos(np.pi*np.minimum(distance,15)/15))*keep
    rb=(reference.float().numpy()[:,:3]+1)*.5;image=(decoded.numpy()[:,:3]+1)*.5
    if dc:rb=np.clip(rb-bias.numpy(),0,1);image=np.clip(image-bias.numpy(),0,1)
    rgb=np.clip(image+(source-rb)*weight[None,None],0,1)
    expected=np.concatenate((rgb*255,(decoded.numpy()[:,3:]+1)*127.5),1).round().astype('uint8').transpose(0,2,3,1)
    np.testing.assert_array_equal(actual,expected)
    assert record['applied'] and record['taper_pixels']==16
    np.testing.assert_array_equal(actual[...,3],expected[...,3])


@pytest.mark.parametrize('mode,dc,flatten,decodes',[('exact',False,0,1),('vae_reconstruct',False,0,1),('vae_reconstruct_hf',False,0,2),('vae_reconstruct_hf',True,0,2),('vae_reconstruct_hf',True,30,2)])
def test_actual_codec_hf_and_drift_share_reference_decode(manager,monkeypatch,mode,dc,flatten,decodes):
    import core.models.moss_image.conditioning as codec
    original_encode,original_decode=codec.encode_images,codec.decode_latents;seen=[]
    def encode(*a,**k):seen.append('encode');return original_encode(*a,**k)
    def decode(*a,**k):seen.append('decode');return original_decode(*a,**k)
    monkeypatch.setattr(codec,'encode_images',encode);monkeypatch.setattr(codec,'decode_latents',decode)
    image=Image.new('RGB',(48,32),(60,90,130))
    request=params(OUTPAINT_DEFAULTS,canvas_width=80,canvas_height=48,place_x=16,place_y=0,outpaint_preserve_mode=mode,
        outpaint_seam_fix=False,outpaint_paste_feather_px=0,vae_drift_correction=dc,color_flatten_strength=flatten)
    result=manager.generate_outpaint(request,image)[0][0];record=request['moss_image_actual']['outpaint_reconciliation']
    assert seen.count('encode')==1 and seen.count('decode')==decodes
    assert record['effective_preserve_mode']==mode
    if mode=='exact':assert result.crop((16,0,64,32)).tobytes()==image.tobytes()
    if mode.endswith('_hf'):assert record['hf']['reference_decodes']==1 and record['hf']['shared_with_drift']==dc


def test_defaults_activate_shared_24_pixel_feather_and_keep_deep_interior(manager):
    image=Image.new('RGB',(128,128),(40,80,120))
    request=params(OUTPAINT_DEFAULTS,canvas_width=192,canvas_height=192,place_x=32,place_y=32)
    result=manager.generate_outpaint(request,image)[0][0];record=request['moss_image_actual']['outpaint_reconciliation']
    assert record['options']['outpaint_paste_feather_px']==24 and record['items'][0]['paste_policy']=='paste_feather'
    assert result.crop((64,64,128,128)).tobytes()==image.crop((32,32,96,96)).tobytes()


def test_passthrough_hf_and_membranes_do_not_encode_or_decode(manager,monkeypatch):
    import core.models.moss_image.conditioning as codec
    def fail(*a,**k):raise AssertionError('passthrough codec')
    monkeypatch.setattr(codec,'encode_images',fail);monkeypatch.setattr(codec,'decode_latents',fail)
    request=params(OUTPAINT_DEFAULTS,canvas_width=80,canvas_height=48,place_x=16,place_y=0,denoising_strength=0,
        outpaint_preserve_mode='vae_reconstruct_hf',outpaint_seam_membrane=True)
    image=Image.new('RGB',(48,32),(40,80,120));result=manager.generate_outpaint(request,image)[0][0]
    assert result.crop((16,0,64,32)).tobytes()==image.tobytes()
    record=request['moss_image_actual']['outpaint_reconciliation'];assert not record['applied'] and record['reason']=='passthrough'


@pytest.mark.parametrize('key,value',[(KEYS[0],1),(KEYS[1],'true'),(KEYS[2],-1),(KEYS[3],3),(KEYS[4],1.5),(KEYS[5],float('nan')),(KEYS[6],True),(KEYS[7],'invalid')])
def test_bad_settings_refuse_before_codec(manager,monkeypatch,key,value):
    monkeypatch.setattr('core.models.moss_image.conditioning.encode_images',lambda *a,**k:pytest.fail('codec ran'))
    with pytest.raises(Exception,match='MOSS outpaint_'):
        manager.generate_outpaint(params(OUTPAINT_DEFAULTS,**{key:value}),Image.new('RGB',(48,32)))


def test_public_png_db_reconciliation_receipt(manager,store,monkeypatch):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings as app
    test_real_routes_save_every_image(manager,store,monkeypatch,'outpaint',False,guidance_override=dict(outpaint_seam_fix=False,outpaint_paste_feather_px=8,outpaint_preserve_mode='vae_reconstruct_hf'))
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(app.outputs_dir)/row.filename) as image:saved=json.loads(image.text['sushi_parameters'])
        record=saved['moss_image_actual']['outpaint_reconciliation'];assert record['applied'] and record['image_index']==0 and record['hf']['reference_decodes']==1
        assert row.to_dict()['parameters']['moss_image_actual']['outpaint_reconciliation']==record


def test_reference_failure_is_reported_as_uniform_decode_fallback(manager,monkeypatch):
    import core.models.moss_image.conditioning as codec
    source=Image.new('RGB',(48,32),(40,80,120));request=params(OUTPAINT_DEFAULTS,canvas_width=80,canvas_height=48,place_x=16,place_y=0,outpaint_preserve_mode='vae_reconstruct_hf')
    original=codec.decode_latents;calls=[];warnings=[]
    def fail_reference(*a,**k):
        calls.append(1)
        if len(calls)==1:raise ValueError('reference failure')
        return original(*a,**k)
    monkeypatch.setattr(codec,'decode_latents',fail_reference);monkeypatch.setattr('api.generation_status.add_warning',lambda message,code:warnings.append(code))
    actual=manager.generate_outpaint(request,source)[0][0];record=request['moss_image_actual']['outpaint_reconciliation']
    assert record['effective_preserve_mode']=='vae_reconstruct' and record['hf']['reason']=='reference_unavailable'
    assert 'outpaint_hf_reference_failed' in warnings
    monkeypatch.setattr(codec,'decode_latents',original)
    expected=manager.generate_outpaint(dict(request,outpaint_preserve_mode='vae_reconstruct'),source)[0][0]
    assert actual.tobytes()==expected.tobytes()


@pytest.mark.parametrize('failure',['error','cancel'])
def test_postprocess_failure_has_clean_components_and_recovers(manager,monkeypatch,failure):
    import core.inference.outpaint_utils as shared
    original=shared.reconcile_and_paste
    def fail(*a,**k):
        if failure=='error':raise ValueError('pixel failure')
        result=original(*a,**k);manager.cancel_requested=True;return result
    monkeypatch.setattr(shared,'reconcile_and_paste',fail)
    request=params(OUTPAINT_DEFAULTS,canvas_width=80,canvas_height=48,place_x=16,place_y=0,outpaint_seam_membrane=True)
    source=Image.new('RGB',(48,32),(40,80,120))
    with pytest.raises((ValueError,RuntimeError),match='pixel failure|cancelled'):manager.generate_outpaint(deepcopy(request),source)
    assert all(p.device.type=='cpu' for key in ('transformer','text_encoder','vae') for p in manager.moss_image_components[key].parameters())
    manager.cancel_requested=False;monkeypatch.setattr(shared,'reconcile_and_paste',original)
    assert manager.generate_outpaint(request,source)[0]


def test_hf_metadata_distinguishes_clipped_batch_images():
    source=torch.full((1,3,40,40),-.6);reference=torch.full((1,3,40,40),-.4);record={}
    hf=HighFrequency(source,reference,(0,0,40,40),0,None,record)
    decoded=torch.cat((torch.full((1,3,40,40),-1.),torch.zeros(1,3,40,40)),0)
    hf.to_uint8(decoded)
    assert [item['applied'] for item in record['items']]==[False,True]


def test_capability_defaults_and_openapi_match():
    import yaml
    from core.models.moss_image.outpaint_reconciliation import KEYS
    from api.arch_capabilities import arch_supports_feature
    assert arch_supports_feature('moss_image','outpaint_reconciliation')
    assert not arch_supports_feature('ltx2','outpaint_reconciliation')
    assert settings({})=={key:OUTPAINT_DEFAULTS[key] for key in KEYS}
    properties=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))['components']['schemas']['OutpaintRequest']['allOf'][1]['properties']
    for key in KEYS:assert properties[key]['default']==OUTPAINT_DEFAULTS[key]


def test_crop_control_keeps_independent_feather_with_bdr_exact_override(tmp_path,monkeypatch):
    from moss_image_loader_test import saved_components
    from core.models.moss_image.loader import load_components
    from core.models.moss_image.control import MossImageControl
    from core.pipeline import DiffusionPipelineManager
    saved_components(tmp_path);parts=load_components(tmp_path/'base',torch_dtype=torch.float32)
    control=MossImageControl(parts['transformer'].config,rank=2,conditioning_channels=4,input_channels=4,conditioning_mode='outpaint')
    path=tmp_path/'crop.safetensors';control.save(path)
    manager=DiffusionPipelineManager();manager.device='cpu';manager._install_moss_image(parts,model_id='crop',source_type='test',source=str(tmp_path/'base'))
    source=Image.new('RGB',(32,32),(70,90,130))
    request=params(OUTPAINT_DEFAULTS,canvas_width=96,canvas_height=64,place_x=32,place_y=16,place_width=32,place_height=32,
        outpaint_controlnet_enable=True,outpaint_controlnet_mode='crop_mask',outpaint_controlnet_model=str(path),
        outpaint_paste_feather_px=8,boundary_relax_strength=.4,boundary_relax_paste='feather')
    result=manager.generate_outpaint(request,source)[0][0];actual=request['moss_image_actual']
    assert actual['boundary_relaxation']['effective_paste']=='exact' and actual['boundary_relaxation']['paste_overridden']
    assert actual['outpaint_reconciliation']['items'][0]['paste_policy']=='paste_feather'
    assert result.crop((40,24,56,40)).tobytes()==source.crop((8,8,24,24)).tobytes()
