"""Native/normalized MOSS VAE tiling uses shared numerical kernels and restores state."""
from copy import deepcopy
from types import SimpleNamespace
import json
from pathlib import Path
import pytest
import torch
from PIL import Image
from diffusers import AutoencoderKLFlux2
from core.models.moss_image.generation_tiling import GenerationTiling,normalize,describe,tracked,leaves
from core.inference.context_tiled_decode import context_tiled_decode,resolve_geometry,DEFAULT_MARGIN_CELLS
from core.inference.global_group_norm import two_pass_global_group_norm_decode
from api.param_defaults import GENERATION_DEFAULTS,IMG2IMG_DEFAULTS,INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from moss_image_generation_backend_test import manager,params
from moss_image_results_test import store
from moss_image_keep_hot_test import simulated_cuda


def options(**changes):return normalize({**GENERATION_DEFAULTS,**changes})


def snapshot(vae):
    return [(target,{k:v for k,v in target.__dict__.items() if tracked(k)},
        len(getattr(target,'decoder',torch.nn.Identity())._forward_pre_hooks)) for target in leaves(vae)]


def assert_restored(before):
    for target,state,hooks in before:
        current={k:v for k,v in target.__dict__.items() if tracked(k)}
        assert current.keys()==state.keys()
        assert all(current[key] is value or current[key]==value for key,value in state.items())
        assert len(getattr(target,'decoder',torch.nn.Identity())._forward_pre_hooks)==hooks


def independent_decode(vae,z,mode,global_norm,threshold):
    vae.enable_slicing();scale=2**(len(vae.config.block_out_channels)-1)
    vae.tile_sample_min_size=threshold;vae.tile_latent_min_size=threshold//scale
    original=vae.decode
    if mode=='blend':vae.enable_tiling();decode=original
    else:
        vae.disable_tiling()
        def decode(z,return_dict=True,**kwargs):return context_tiled_decode(vae,z,original,threshold,return_dict=return_dict,log=False,**kwargs)
    if global_norm:return two_pass_global_group_norm_decode(vae,z,decode,threshold,mode=='context',return_dict=False)[0]
    return decode(z,return_dict=False)[0]


@pytest.mark.parametrize('mode',['blend','context'])
@pytest.mark.parametrize('global_norm',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_actual_native_tiles_match_shared_independent_oracles_and_counts(manager,mode,global_norm,dtype):
    vae=manager.moss_image_components['vae'].to(dtype=dtype)
    before=snapshot(vae);state=deepcopy(vae.state_dict())
    threshold=384 if mode=='context' else 128
    settings=options(vae_tiling=True,vae_tile_threshold=threshold,vae_tile_mode=mode,vae_tile_global_norm=global_norm)
    z=torch.randn(2,vae.config.latent_channels,*( (50,52) if mode=='context' else (24,32)),dtype=dtype)
    original={key:getattr(vae,key) for key in ('use_tiling','use_slicing','tile_sample_min_size','tile_latent_min_size')}
    # Keep storage alignment fixed so the oracle measures wrappers, not CPU reduction order.
    with torch.no_grad():expected=independent_decode(vae,z,mode,global_norm,threshold)
    for key,value in original.items():setattr(vae,key,value)
    record=describe(settings);policy=GenerationTiling(manager,vae,settings,record)
    try:
        with torch.no_grad():actual=vae.decode(z,return_dict=False)[0]
        torch.testing.assert_close(actual,expected,atol=1e-5 if dtype==torch.float32 else .016,rtol=1e-5 if dtype==torch.float32 else .016)
        entry=record['targets'][0]
        assert entry['tiled_decode_calls']==entry['decode_calls']==1
        assert entry['global_norm_calls']==int(global_norm) and entry['mode_counts'][mode]==1
        tiles=6 if mode=='blend' else 16
        assert entry['decoder_calls']==tiles*2*(2 if global_norm else 1)
        assert entry['native_blend_calls']==(2*(2 if global_norm else 1) if mode=='blend' else 0)
    finally:policy.close()
    assert record['restored'];assert_restored(before)
    assert all(torch.equal(value,vae.state_dict()[key]) for key,value in state.items())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('mode',['blend','context'])
@pytest.mark.parametrize('global_norm',[False,True])
def test_below_threshold_is_exact_and_never_doubles_decode(manager,mode,global_norm):
    vae=manager.moss_image_components['vae'];z=torch.randn(1,2,2,3)
    with torch.no_grad():expected=vae.decode(z,return_dict=False)[0]
    before=snapshot(vae);settings=options(vae_tiling=True,vae_tile_threshold=128,vae_tile_mode=mode,vae_tile_global_norm=global_norm)
    record=describe(settings);policy=GenerationTiling(manager,vae,settings,record)
    try:
        with torch.no_grad():actual=vae.decode(z,return_dict=False)[0]
        assert torch.equal(actual,expected)
        entry=record['targets'][0]
        assert entry['decoder_calls']==1 and entry['tiled_decode_calls']==entry['global_norm_calls']==0
        assert entry['mode_counts']==dict(whole=1,blend=0,context=0)
    finally:policy.close()
    assert_restored(before)


@pytest.mark.parametrize('mode',['blend','context'])
def test_encode_remains_natively_tiled_and_restores_decode_flags(manager,monkeypatch,mode):
    vae=manager.moss_image_components['vae'];reference=deepcopy(vae)
    settings=options(vae_tiling=True,vae_tile_threshold=128,vae_tile_mode=mode)
    record=describe(settings);before=snapshot(vae);policy=GenerationTiling(manager,vae,settings,record)
    seen=[];encode=vae.encoder.forward
    def observe(*args,**kwargs):seen.append(vae.use_tiling);return encode(*args,**kwargs)
    monkeypatch.setattr(vae.encoder,'forward',observe)
    pixels=torch.randn(1,3,160,192)
    try:
        with torch.no_grad():actual=vae.encode(pixels).latent_dist.mode()
        reference.tile_sample_min_size=128;reference.tile_latent_min_size=16;reference.enable_tiling()
        with torch.no_grad():expected=reference.encode(pixels).latent_dist.mode()
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
        assert len(seen)>1 and all(seen)
        assert vae.use_tiling==(mode=='blend') and record['targets'][0]['encode_calls']==1
    finally:policy.close()
    assert_restored(before)


@pytest.mark.parametrize('change',[
    {'vae_tiling':1},{'vae_tile_global_norm':'true'},{'vae_tile_threshold':-1},
    {'vae_tile_threshold':True},{'vae_tile_threshold':1.5},{'vae_tile_mode':'unknown'},
])
def test_invalid_settings_refuse_before_codec(manager,monkeypatch,change):
    vae=manager.moss_image_components['vae']
    monkeypatch.setattr(vae,'encode',lambda *a,**k:pytest.fail('encoded invalid settings'))
    monkeypatch.setattr(vae,'decode',lambda *a,**k:pytest.fail('decoded invalid settings'))
    with pytest.raises(Exception,match='MOSS VAE'):manager.generate_txt2img(params(**change))


@pytest.mark.parametrize('failure',['encode','decode','cancel'])
def test_failed_request_restores_all_codec_settings(manager,monkeypatch,failure):
    vae=manager.moss_image_components['vae'];before=snapshot(vae)
    values=params(IMG2IMG_DEFAULTS,vae_tiling=True,vae_tile_threshold=128,vae_tile_mode='context',vae_tile_global_norm=True)
    def fail(*args,**kwargs):raise RuntimeError('injected codec error')
    if failure=='encode':monkeypatch.setattr(vae.encoder,'forward',fail)
    elif failure=='decode':monkeypatch.setattr(vae.decoder,'forward',fail)
    def cancel(*args):manager.cancel_requested=True
    with pytest.raises(RuntimeError):manager.generate_img2img(values,Image.new('RGB',(48,32)),progress_callback=cancel if failure=='cancel' else None)
    assert_restored(before);assert values['moss_image_actual']['vae_tiling']['restored']
    manager.cancel_requested=False;monkeypatch.undo()
    assert manager.generate_txt2img(params())[0]


@pytest.mark.parametrize('mode',['txt','img','mask','out'])
@pytest.mark.parametrize('tile_mode',['blend','context'])
@pytest.mark.parametrize('global_norm',[False,True])
def test_all_real_operations_honor_large_decode_budget(manager,mode,tile_mode,global_norm):
    defaults=dict(txt=GENERATION_DEFAULTS,img=IMG2IMG_DEFAULTS,mask=INPAINT_DEFAULTS,out=OUTPAINT_DEFAULTS)[mode]
    width,height,threshold=(416,400,384) if tile_mode=='context' else (192,160,128)
    values=params(defaults,width=width,height=height,steps=1,cfg_scale=1.,vae_tiling=True,vae_tile_threshold=threshold,
        vae_tile_mode=tile_mode,vae_tile_global_norm=global_norm)
    image=Image.new('RGB',(width,height),(40,80,120));mask=Image.new('L',image.size,255)
    if mode=='out':values.update(canvas_width=width+32,canvas_height=height+32,place_x=16,place_y=16,place_width=width,place_height=height)
    vae=manager.moss_image_components['vae'];before=snapshot(vae)
    if mode=='txt':result=manager.generate_txt2img(values)
    elif mode=='img':result=manager.generate_img2img(values,image)
    elif mode=='mask':result=manager.generate_inpaint(values,image,mask)
    else:result=manager.generate_outpaint(values,image)
    assert result[0] and result[0][0].size==((width+32,height+32) if mode=='out' else image.size)
    record=values['moss_image_actual']['vae_tiling'];entry=record['targets'][0]
    assert record['configured'] and record['restored'] and entry['tiled_decode_calls']>0
    assert entry['mode_counts'][tile_mode]>0 and entry['global_norm_installed']==global_norm
    assert entry['global_norm_calls']==(entry['tiled_decode_calls'] if global_norm else 0)
    if mode!='txt':assert entry['encode_calls']>0
    assert_restored(before)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_http_png_db_persist_actual_tiling_and_restoration(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    from config.settings import settings
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(
        vae_tiling=True,vae_tile_threshold=128,vae_tile_mode='context',vae_tile_global_norm=True))
    for row in store.query(GeneratedImage).all():
        record=json.loads(row.parameters) if isinstance(row.parameters,str) else row.parameters
        receipt=record['moss_image_actual']['vae_tiling']
        assert receipt['configured'] and receipt['restored']
        assert receipt['requested']['vae_tile_threshold']==128 and receipt['targets'][0]['context_installed']
        with Image.open(Path(settings.outputs_dir)/row.filename) as picture:
            assert json.loads(picture.text['sushi_parameters'])['moss_image_actual']['vae_tiling']==receipt


def test_small_context_budget_reports_blend_fallback_and_does_not_leak_flags(manager,monkeypatch):
    from api import generation_status
    vae=manager.moss_image_components['vae'];before=snapshot(vae)
    settings=options(vae_tiling=True,vae_tile_threshold=128,vae_tile_mode='context',vae_tile_global_norm=True)
    record=describe(settings);policy=GenerationTiling(manager,vae,settings,record);warnings=[]
    monkeypatch.setattr(generation_status,'add_warning',lambda message,code=None:warnings.append(dict(message=message,code=code)))
    z=torch.randn(1,2,24,32)
    try:
        with torch.no_grad():
            for _ in range(2):
                assert torch.isfinite(vae.decode(z,return_dict=False)[0]).all()
                assert not vae.use_tiling
        entry=record['targets'][0]
        assert entry['context_fallback_calls']==entry['mode_counts']['blend']==2
        assert entry['global_norm_calls']==2 and entry['mode_counts']['context']==0
        assert any(row['code']=='vae_tile_budget_floored' for row in warnings)
    finally:policy.close()
    assert_restored(before)


@pytest.mark.parametrize('scale',[2,8,16])
@pytest.mark.parametrize('global_norm',[False,True])
def test_normalized_codecs_use_inner_geometry_and_restore_outer_boundary(manager,scale,global_norm):
    from moss_image_codec_boundary_test import codec
    from core.models.moss_image.conditioning import decode_latents
    vae=codec(scale,channels=2);reference=deepcopy(vae);before=snapshot(vae)
    settings=options(vae_tiling=True,vae_tile_threshold=scale*4,vae_tile_mode='blend',vae_tile_global_norm=global_norm)
    record=describe(settings);policy=GenerationTiling(manager,vae,settings,record)
    z=torch.randn(1,8,4,5)
    try:
        controller=SimpleNamespace(_vae_tile_threshold=scale*4,_vae_tile_mode='blend',_vae_tile_global_norm=global_norm)
        type(manager)._apply_vae_tiling(controller,reference.inner,True)
        with torch.no_grad():actual=decode_latents(vae,z);expected=decode_latents(reference,z)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
        assert actual.shape==(1,3,8*scale,10*scale)
        assert len(record['targets'])==1 and record['targets'][0]['spatial_scale']==scale
        assert record['targets'][0]['mode_counts']['blend']==1
    finally:policy.close()
    assert_restored(before);assert 'decode' not in vae.__dict__


def test_normalized_context_codec_preserves_denormalization(manager):
    from moss_image_codec_boundary_test import codec
    from core.models.moss_image.conditioning import decode_latents
    vae=codec(2,channels=2);reference=deepcopy(vae);before=snapshot(vae)
    settings=options(vae_tiling=True,vae_tile_threshold=96,vae_tile_mode='context',vae_tile_global_norm=True)
    record=describe(settings);policy=GenerationTiling(manager,vae,settings,record)
    z=torch.randn(1,8,25,26)
    try:
        controller=SimpleNamespace(_vae_tile_threshold=96,_vae_tile_mode='context',_vae_tile_global_norm=True)
        type(manager)._apply_vae_tiling(controller,reference.inner,True)
        with torch.no_grad():actual=decode_latents(vae,z);expected=decode_latents(reference,z)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
        assert actual.shape==(1,3,100,104) and record['targets'][0]['mode_counts']['context']==1
    finally:policy.close()
    assert_restored(before)


def test_actual_qwen_codec_without_groupnorm_stays_single_pass(manager):
    from diffusers import AutoencoderKLQwenImage
    from core.models.components.latent_adapter import NormalizedImageVAE
    from moss_image_codec_boundary_test import declaration
    from core.models.moss_image.conditioning import decode_latents
    raw=AutoencoderKLQwenImage(base_dim=4,z_dim=2,dim_mult=[1,1,1,1],num_res_blocks=1,
        temperal_downsample=[False,False,False],latents_mean=[0.]*2,latents_std=[1.]*2).eval()
    declared=declaration(8,new=2);declared.update(ndim=5,norm='per_channel')
    vae=NormalizedImageVAE(raw,declared);before=snapshot(vae);z=torch.randn(1,8,5,6)
    results=[];counts=[]
    for flag in (False,True):
        settings=options(vae_tiling=True,vae_tile_threshold=64,vae_tile_global_norm=flag)
        record=describe(settings);policy=GenerationTiling(manager,vae,settings,record)
        try:
            with torch.no_grad():results.append(decode_latents(vae,z))
            entry=record['targets'][0];counts.append(entry['decoder_calls'])
            assert not entry['global_norm_applicable'] and not entry['global_norm_installed']
            assert entry['global_norm_calls']==0 and entry['tiled_decode_calls']==1
        finally:policy.close()
        assert_restored(before)
    assert torch.equal(*results) and counts[0]==counts[1]


@pytest.mark.parametrize('threshold,effective',[(33,32),(47,32),(0,32)])
def test_square_budget_rounding_preserves_exact_output_shape(manager,threshold,effective):
    vae=manager.moss_image_components['vae'];before=snapshot(vae)
    settings=options(vae_tiling=True,vae_tile_threshold=threshold)
    record=describe(settings);policy=GenerationTiling(manager,vae,settings,record)
    try:
        with torch.no_grad():value=vae.decode(torch.randn(1,2,8,12),return_dict=False)[0]
        assert value.shape==(1,3,64,96) and record['targets'][0]['threshold_px']==effective
    finally:policy.close()
    assert_restored(before)


def test_impossibly_small_square_budget_refuses_without_running_codec(manager,monkeypatch):
    vae=manager.moss_image_components['vae'];before=snapshot(vae)
    monkeypatch.setattr(vae.decoder,'forward',lambda *a,**k:pytest.fail('decoded below minimum budget'))
    with pytest.raises(Exception,match='at least 32 pixels'):manager.generate_txt2img(params(vae_tiling=True,vae_tile_threshold=8))
    assert_restored(before)


@pytest.mark.parametrize('mode',['txt2img','img2img','inpaint','outpaint'])
def test_http_small_budget_records_actual_fallback_and_warning(manager,store,monkeypatch,mode):
    from moss_image_results_test import test_real_routes_save_every_image
    from database.models import GeneratedImage
    test_real_routes_save_every_image(manager,store,monkeypatch,mode,False,guidance_override=dict(
        vae_tiling=True,vae_tile_threshold=32,vae_tile_mode='context',vae_tile_global_norm=True))
    for row in store.query(GeneratedImage).all():
        record=json.loads(row.parameters) if isinstance(row.parameters,str) else row.parameters
        target=record['moss_image_actual']['vae_tiling']['targets'][0]
        assert target['context_fallback_calls']>0 and target['mode_counts']['blend']>0
        assert any(item['code']=='vae_tile_budget_floored' for item in record.get('effective_warnings',[]))


def test_preinstalled_context_and_global_norm_methods_restore_exactly(manager):
    from core.inference.global_group_norm import is_global_group_norm
    vae=manager.moss_image_components['vae']
    controller=SimpleNamespace(_vae_tile_threshold=384,_vae_tile_mode='context',_vae_tile_global_norm=True)
    type(manager)._apply_vae_tiling(controller,vae,True)
    before=snapshot(vae);z=torch.randn(1,2,4,6)
    with torch.no_grad():expected=vae.decode(z,return_dict=False)[0]
    settings=options(vae_tiling=True,vae_tile_threshold=32,vae_tile_mode='blend')
    record=describe(settings);policy=GenerationTiling(manager,vae,settings,record)
    try:
        with torch.no_grad():assert torch.isfinite(vae.decode(z,return_dict=False)[0]).all()
    finally:policy.close()
    assert_restored(before);assert is_global_group_norm(vae)
    with torch.no_grad():assert torch.equal(expected,vae.decode(z,return_dict=False)[0])


def test_drift_reference_and_final_decode_both_use_requested_global_tiles(manager):
    vae=manager.moss_image_components['vae'];before=snapshot(vae)
    values=params(IMG2IMG_DEFAULTS,width=192,height=160,steps=1,cfg_scale=1.,batch_size=2,
        vae_tiling=True,vae_tile_threshold=128,vae_tile_global_norm=True,vae_drift_correction=True)
    manager.generate_img2img(values,Image.new('RGB',(192,160),(40,80,120)))
    target=values['moss_image_actual']['vae_tiling']['targets'][0]
    assert target['encode_calls']==1 and target['successful_decodes']==target['decode_calls']==2
    assert target['tiled_decode_calls']==target['global_norm_calls']==2
    assert target['decoder_calls']==24
    assert values['moss_image_actual']['postprocessing']['vae_drift_correction']['reference_decodes']==1
    assert_restored(before)


@pytest.mark.parametrize('feature',['lora','control'])
def test_tiling_composes_with_actual_adapter_or_control_rollback(manager,simulated_cuda,tmp_path,monkeypatch,feature):
    import moss_image_keep_hot_test as acceptance
    original=acceptance.request
    def request(mode,**changes):return original(mode,**dict(vae_tiling=True,vae_tile_threshold=32,vae_tile_global_norm=True,**changes))
    monkeypatch.setattr(acceptance,'request',request)
    before=snapshot(manager.moss_image_components['vae'])
    acceptance.test_actual_adaptation_keeps_only_vae_and_restores_body(manager,simulated_cuda,tmp_path,feature)
    assert_restored(before)


def test_hot_vae_can_switch_tiling_modes_without_leaking_codec_state(manager,simulated_cuda):
    from core import keep_hot
    vae=manager.moss_image_components['vae'];before=snapshot(vae)
    first=params(keep_models_hot=True,vae_tiling=True,vae_tile_threshold=128)
    expected=manager.generate_txt2img(first)[0][0].tobytes();assert_restored(before)
    second=params(keep_models_hot=True,vae_tiling=True,vae_tile_threshold=384,vae_tile_mode='context',vae_tile_global_norm=True)
    assert manager.generate_txt2img(second)[0][0].tobytes()==expected;assert_restored(before)
    assert 'vae' in second['moss_image_actual']['keep_hot']['reused']
    manager.generate_txt2img(params(keep_models_hot=False,vae_tiling=False))
    assert not keep_hot.resident_components(manager);assert_restored(before)
