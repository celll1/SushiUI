"""MOSS VAE round-trip DC correction and effective metadata."""
import json
import numpy as np
import pytest
import torch
from PIL import Image
from api.param_defaults import IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store
from moss_image_color_flatten_test import run


def test_moss_advertises_implemented_drift_correction():
    from api.arch_capabilities import arch_supports_feature,check_arch_capabilities
    assert arch_supports_feature('moss_image','vae_drift_correction')
    assert not check_arch_capabilities({'vae_drift_correction':True},'moss_image')


def test_measured_synthetic_rgb_drift_is_removed_from_final_decode(manager,monkeypatch):
    from core.models.moss_image import conditioning
    source=Image.new('RGB',(48,32),(64,96,128));calls=[]
    original=torch.from_numpy(np.array(source,dtype=np.float32)/127.5-1).permute(2,0,1)[None]
    def shifted(vae,latents):
        calls.append(tuple(latents.shape))
        return original.repeat(latents.shape[0],1,1,1)+torch.tensor([.2,-.1,.3])[None,:,None,None]
    monkeypatch.setattr(conditioning,'decode_latents',shifted)
    values=params(IMG2IMG_DEFAULTS,vae_drift_correction=True)
    images,_,_=manager.generate_img2img(values,source)
    assert images[0].tobytes()==source.tobytes()
    assert len(calls)==2
    assert values['moss_image_actual']['postprocessing']['vae_drift_correction']['applied']


def test_zero_strength_does_not_claim_drift_applied_in_png(manager,tmp_path,monkeypatch):
    from utils import image_utils
    values=params(IMG2IMG_DEFAULTS,vae_drift_correction=True,denoising_strength=0.)
    source=Image.new('RGB',(48,32),(64,96,128));images,_,_=manager.generate_img2img(values,source)
    monkeypatch.setattr(image_utils.settings,'outputs_dir',str(tmp_path))
    path=image_utils.save_image_with_metadata(images[0],values,output_filename='passthrough.png')
    with Image.open(tmp_path/path) as saved:
        assert 'vae_drift_correction' not in saved.text
        assert json.loads(saved.text['sushi_parameters'])['vae_drift_correction'] is True


def patterned(size=(64,32)):
    y,x=np.indices((size[1],size[0]))
    return Image.fromarray(np.stack(((x*17+y*23)%200+20,(x*7+y*19)%200+20,(x*11+y*5)%200+20),-1).astype('uint8'))


def pixel_oracle(owner,monkeypatch,mode,resize,batch,flatten):
    from core.models.moss_image import conditioning
    from core.inference.color_flatten import flatten_chroma
    from core.inference.outpaint_utils import build_outpaint_canvas,build_outpaint_mask
    decoded=[];encoded=[];decode=conditioning.decode_latents;encode=conditioning.encode_images
    def capture_decode(*args,**kwargs):
        value=decode(*args,**kwargs);decoded.append(value.detach().float().clone());return value
    def capture_encode(vae,pixels,**kwargs):
        encoded.append(pixels.detach().float().clone());return encode(vae,pixels,**kwargs)
    monkeypatch.setattr(conditioning,'decode_latents',capture_decode);monkeypatch.setattr(conditioning,'encode_images',capture_encode)
    source=patterned();mask=Image.new('L',source.size,0);mask.paste(255,(32,0,64,32))
    defaults={'img2img':IMG2IMG_DEFAULTS,'inpaint':INPAINT_DEFAULTS,'outpaint':OUTPAINT_DEFAULTS}[mode]
    values=params(defaults,width=64,height=32,batch_size=batch,mask_blur=0,resize_mode=resize,
        denoising_strength=.6,vae_drift_correction=True,color_flatten_strength=flatten)
    if mode=='outpaint':values.update(canvas_width=96,canvas_height=48,place_x=16,place_y=0,outpaint_seam_fix=False,outpaint_paste_feather_px=0)
    rng=torch.get_rng_state().clone();images,_,_=run(owner,mode,values,source,mask)
    assert len(encoded)==1 and len(decoded)==2 and decoded[0].shape[0]==1 and decoded[1].shape[0]==batch
    reference=(decoded[0][:,:3].numpy().astype(np.float64)/2+.5).clip(0,1)
    original=(encoded[0].numpy().astype(np.float64)/2+.5).clip(0,1)
    bias=reference.mean((0,2,3),keepdims=True)-original.mean((0,2,3),keepdims=True)
    actual=values['moss_image_actual']['postprocessing']['vae_drift_correction']
    np.testing.assert_allclose(actual['rgb_bias'],bias.reshape(-1),atol=2e-7,rtol=1e-5)
    assert actual['applied'] and actual['reference_decodes']==1 and actual['input_basis']=='prepared_target_rgb'
    rgb=(decoded[1].clamp(-1,1)[:,:3]+1)*.5
    if flatten:rgb=flatten_chroma(rgb,flatten).clamp(0,1)
    expected=(rgb.numpy().astype(np.float64)-bias).clip(0,1)
    expected=np.rint(expected*255).astype('uint8').transpose(0,2,3,1)
    prepared=Image.fromarray(np.rint(original[0].transpose(1,2,0)*255).astype('uint8'))
    if mode=='outpaint':
        _,placed,rect=build_outpaint_canvas(source,values,align=16);mask=build_outpaint_mask(prepared.size,rect,0)
    for image,pixels in zip(images,expected):
        wanted=Image.fromarray(pixels)
        if mode in ('inpaint','outpaint'):wanted=Image.composite(wanted,prepared,mask)
        if mode=='outpaint':wanted.paste(placed,rect[:2])
        assert np.abs(np.asarray(image).astype(int)-np.asarray(wanted).astype(int)).max()<=1
        if mode=='inpaint':assert np.array_equal(np.asarray(image)[:,:32],np.asarray(prepared)[:,:32])
        if mode=='outpaint':assert image.crop(rect).tobytes()==placed.tobytes()
    assert torch.equal(rng,torch.get_rng_state()) and not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['img2img','inpaint','outpaint'])
@pytest.mark.parametrize('resize',['image','latent'])
@pytest.mark.parametrize('batch',[1,2])
@pytest.mark.parametrize('flatten',[0,65])
def test_real_codec_rgb_bias_and_operation_order(manager,monkeypatch,mode,resize,batch,flatten):
    pixel_oracle(manager,monkeypatch,mode,resize,batch,flatten)


@pytest.mark.parametrize('scale',[2,8,16])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_normalized_swapped_codec_uses_its_actual_roundtrip(manager,monkeypatch,scale,dtype):
    from moss_image_codec_boundary_test import equipped,codec
    parts=dict(manager.moss_image_components)
    parts['transformer']=equipped(scale,old=2,new=2,text_dim=parts['transformer'].config.text_dim)
    parts['vae']=codec(scale,channels=2).to(dtype=dtype)
    manager._install_moss_image(parts,model_id='swapped',source_type='test',source='test')
    pixel_oracle(manager,monkeypatch,'img2img','image',2,0)


@pytest.mark.parametrize('value',[1,-1,'true',None,[]])
def test_bad_flag_refuses_before_codec(manager,monkeypatch,value):
    from api.error_handlers import ValidationError
    def forbidden(*args,**kwargs):pytest.fail('invalid drift flag encoded')
    monkeypatch.setattr(manager.moss_image_components['vae'],'encode',forbidden)
    with pytest.raises(ValidationError,match='vae_drift_correction'):
        manager.generate_img2img(params(IMG2IMG_DEFAULTS,vae_drift_correction=value),patterned())


def test_disable_reset_preserves_previous_uint8_and_skips_reference_decode(manager,monkeypatch):
    from core.models.moss_image import conditioning
    original=conditioning.decode_latents;captured=[];outputs=[]
    def capture(*args,**kwargs):
        value=original(*args,**kwargs);captured.append(value.detach().float().clamp(-1,1));return value
    monkeypatch.setattr(conditioning,'decode_latents',capture)
    for enabled in (False,True,False):
        captured.clear();values=params(IMG2IMG_DEFAULTS,vae_drift_correction=enabled)
        images,_,_=manager.generate_img2img(values,patterned((48,32)));outputs.append(images[0].tobytes())
        assert len(captured)==(2 if enabled else 1)
        if not enabled:
            expected=((captured[0]+1)*127.5).round().byte().permute(0,2,3,1)[0].numpy()
            assert np.array_equal(np.asarray(images[0]),expected)
            assert values['moss_image_actual']['postprocessing']['vae_drift_correction']['reason']=='disabled'
    assert outputs[0]==outputs[2] and outputs[0]!=outputs[1]


def test_measured_bias_is_strength_independent(manager):
    biases=[]
    for strength in (.2,.8):
        values=params(IMG2IMG_DEFAULTS,vae_drift_correction=True,denoising_strength=strength)
        manager.generate_img2img(values,patterned((48,32)))
        biases.append(values['moss_image_actual']['postprocessing']['vae_drift_correction']['rgb_bias'])
    assert biases[0]==biases[1]


@pytest.mark.parametrize('mode',['img2img','inpaint'])
@pytest.mark.parametrize('resize',['image','latent'])
def test_passthrough_and_no_source_do_not_measure_or_apply(manager,monkeypatch,mode,resize):
    from core.models.moss_image import conditioning
    def forbidden(*args,**kwargs):pytest.fail('passthrough attempted reference decode')
    monkeypatch.setattr(conditioning,'decode_latents',forbidden)
    defaults=IMG2IMG_DEFAULTS if mode=='img2img' else INPAINT_DEFAULTS
    values=params(defaults,vae_drift_correction=True,resize_mode=resize,denoising_strength=0.,mask_blur=0)
    source=patterned((48,32));mask=Image.new('L',source.size,0)
    if mode=='inpaint':values['denoising_strength']=.6
    run(manager,mode,values,source,mask)
    actual=values['moss_image_actual']['postprocessing']['vae_drift_correction']
    assert not actual['applied'] and actual['reference_decodes']==0 and actual['rgb_bias'] is None


@pytest.mark.parametrize('failure',['exception','nonfinite','cancel'])
def test_reference_failure_and_cancel_release_components_and_recover(manager,monkeypatch,failure):
    from core.models.moss_image import conditioning
    decode=conditioning.decode_latents;calls=[]
    def broken(*args,**kwargs):
        calls.append(1)
        if failure=='exception':raise RuntimeError('drift reference failed')
        result=decode(*args,**kwargs)
        if failure=='cancel':manager.cancel_requested=True
        else:result[0,0,0,0]=float('nan')
        return result
    monkeypatch.setattr(conditioning,'decode_latents',broken)
    values=params(IMG2IMG_DEFAULTS,vae_drift_correction=True)
    with pytest.raises(RuntimeError):manager.generate_img2img(values,patterned((48,32)))
    assert len(calls)==1 and values['moss_image_actual']['postprocessing']['vae_drift_correction']['applied'] is False
    assert all(p.device.type=='cpu' for key in ('transformer','vae','text_encoder') for p in manager.moss_image_components[key].parameters())
    manager.cancel_requested=False;monkeypatch.setattr(conditioning,'decode_latents',decode)
    assert manager.generate_img2img(params(IMG2IMG_DEFAULTS,vae_drift_correction=False),patterned((48,32)))[0]


@pytest.mark.parametrize('flatten',[0,65])
def test_synthetic_rgba_postprocess_preserves_alpha_and_inputs(flatten):
    from core.models.moss_image.postprocessing import to_uint8
    decoded=torch.linspace(-.9,.9,4*16*32).reshape(1,4,16,32);before=decoded.clone()
    bias=torch.tensor([.12,-.07,.03])[None,:,None,None]
    actual=to_uint8(decoded,flatten,bias);legacy=to_uint8(decoded,flatten)
    assert np.array_equal(actual[...,3],legacy[...,3]) and not np.array_equal(actual[...,:3],legacy[...,:3])
    assert torch.equal(decoded,before)


@pytest.mark.parametrize('mode',['img2img','inpaint','outpaint'])
def test_http_json_png_and_gallery_keep_requested_and_effective_drift(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    from pathlib import Path
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,
        guidance_override={'vae_drift_correction':True})
    for row in store.query(GeneratedImage).all():
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            metadata=json.loads(picture.text['sushi_parameters']);assert picture.text['vae_drift_correction']=='true'
        actual=metadata['moss_image_actual']['postprocessing']['vae_drift_correction']
        assert metadata['vae_drift_correction'] is True and actual['applied'] and actual['reference_decodes']==1
        assert row.parameters['vae_drift_correction'] is True
        assert row.to_dict()['vae_drift_correction']=='True'


def test_current_tiling_flag_applies_to_reference_and_final_decode(manager,monkeypatch):
    vae=manager.moss_image_components['vae'];decode=vae.decode;seen=[]
    def capture(*args,**kwargs):seen.append(vae.use_tiling);return decode(*args,**kwargs)
    monkeypatch.setattr(vae,'decode',capture)
    for enabled in (True,False):
        manager.generate_img2img(params(IMG2IMG_DEFAULTS,vae_drift_correction=True,vae_tiling=enabled),patterned((48,32)))
    assert seen==[True,True,False,False]


def test_no_source_records_unapplied_request_without_extra_decode(manager,monkeypatch):
    from core.models.moss_image import conditioning
    decode=conditioning.decode_latents;seen=[]
    def capture(*args,**kwargs):seen.append(1);return decode(*args,**kwargs)
    monkeypatch.setattr(conditioning,'decode_latents',capture)
    values=params(vae_drift_correction=True);manager.generate_txt2img(values)
    actual=values['moss_image_actual']['postprocessing']['vae_drift_correction']
    assert len(seen)==1 and actual['reason']=='no_source' and not actual['applied'] and actual['reference_decodes']==0


def test_reference_mean_clips_rgb_and_ignores_alpha():
    from core.models.moss_image.postprocessing import measure_dc_bias
    reference=torch.linspace(-2.,2.,16).reshape(1,4,2,2);pixels=torch.linspace(-.8,.8,12).reshape(1,3,2,2)
    expected=np.clip(reference[:,:3].numpy().astype(np.float64)/2+.5,0,1).mean((0,2,3),keepdims=True)
    expected-=np.clip(pixels.numpy().astype(np.float64)/2+.5,0,1).mean((0,2,3),keepdims=True)
    first=measure_dc_bias(reference,pixels);reference[:,3]=.7
    assert torch.equal(first,measure_dc_bias(reference,pixels))
    np.testing.assert_allclose(first.numpy(),expected,atol=1e-7,rtol=1e-6)


def test_served_capability_and_three_schema_defaults_match():
    import asyncio,inspect,httpx,yaml
    from fastapi import FastAPI
    from api import routes
    from api.arch_capabilities import arch_supports_feature
    from pathlib import Path
    app=FastAPI();app.include_router(routes.router,prefix='/api/v1')
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
            response=await client.get('/api/v1/schema/arch-capabilities');assert response.status_code==200;return response.json()
    assert 'vae_drift_correction' not in asyncio.run(request())['unsupported']['moss_image']
    assert arch_supports_feature('sdxl','vae_drift_correction') and not arch_supports_feature('anima','vae_drift_correction')
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    for schema,handler,defaults in (('Img2ImgRequest',routes.generate_img2img,IMG2IMG_DEFAULTS),
        ('InpaintRequest',routes.generate_inpaint,INPAINT_DEFAULTS),('OutpaintRequest',routes.generate_outpaint,OUTPAINT_DEFAULTS)):
        field=spec['components']['schemas'][schema]['allOf'][1]['properties']['vae_drift_correction']
        assert field['default']==field['example']==defaults['vae_drift_correction']==inspect.signature(handler).parameters['vae_drift_correction'].default.default
        assert 'moss_image_actual.postprocessing.vae_drift_correction' in field['description']


@pytest.mark.parametrize('operation',['img','mask','out'])
@pytest.mark.parametrize('sampler',['euler','dpm2_a','pndm'])
def test_parent_hybrid_lora_control_and_cpu_streaming_keep_drift_outputs(tmp_path,monkeypatch,operation,sampler):
    import moss_image_generation_offload_test as offload
    generate=offload.generate;receipts=[]
    def capture(owner,operation,values,**kwargs):
        result=generate(owner,operation,values,**kwargs)
        receipts.append(dict(values['moss_image_actual']['postprocessing']['vae_drift_correction']))
        return result
    monkeypatch.setattr(offload,'generate',capture)
    offload.test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'parent_hybrid',operation,False,
        guidance_override=dict(vae_drift_correction=True,sampler=sampler,steps=3,ancestral_seed=71))
    assert len(receipts)==2 and all(row['applied'] and row['reference_decodes']==1 for row in receipts)
    assert receipts[0]['rgb_bias']==receipts[1]['rgb_bias']
