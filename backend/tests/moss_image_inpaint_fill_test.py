"""Masked content initialization in MOSS's active normalized latent coordinates."""
import numpy as np
import pytest
import torch
from PIL import Image
from api.param_defaults import INPAINT_DEFAULTS,OUTPAINT_DEFAULTS
from moss_image_generation_backend_test import manager,params
from moss_image_drift_correction_test import patterned
from moss_image_results_test import store


@pytest.mark.parametrize('mode',['noise','erase','blur'])
def test_masked_fill_changes_generated_content_and_keeps_source_pixels(manager,mode):
    source=patterned((64,32));mask=Image.new('L',source.size,0);mask.paste(255,(32,0,64,32))
    def generate(fill):
        values=params(INPAINT_DEFAULTS,width=64,height=32,steps=4,denoising_strength=.4,
            mask_blur=0,inpaint_fill_mode=fill,seed=14,ancestral_seed=71)
        images,_,_=manager.generate_inpaint(values,source,mask)
        return images[0]
    original=generate('original');filled=generate(mode)
    assert filled.tobytes()!=original.tobytes()
    assert np.array_equal(np.asarray(filled)[:,:32],np.asarray(source)[:,:32])


def test_capability_exposes_masked_initialization_fields():
    from api.arch_capabilities import FEATURE_PARAMS,arch_supports_feature
    assert FEATURE_PARAMS['inpaint_fill']==['inpaint_fill_mode','inpaint_fill_strength','inpaint_blur_strength']
    assert arch_supports_feature('moss_image','inpaint_fill')


def test_soft_mask_blends_and_seeded_noise_match_independent_values():
    import hashlib
    from core.models.moss_image.inpaint_fill import prepare,normalize
    source=torch.linspace(-.7,.9,2*8*2*4).reshape(2,8,2,4)
    mask=torch.tensor([0.,.25,.75,1.]).view(1,1,1,4).repeat(2,1,2,1)
    original=source.clone();rng=torch.get_rng_state().clone()
    for mode in ('noise','erase'):
        options=normalize(dict(inpaint_fill_mode=mode,inpaint_fill_strength=.6))
        actual,receipt=prepare(None,None,source,mask,options,sigma=.7,seed=14,cancel=lambda:None)
        if mode=='noise':
            seeds=[]
            for seed in (14,15):
                value=int.from_bytes(hashlib.sha256(f'moss-inpaint-fill-v1:{seed}:0'.encode()).digest()[:8],'big')%(2**63)
                seeds.append(value if value!=seed else (value+1)%(2**63))
            target=torch.cat([torch.randn((1,8,2,4),generator=torch.Generator().manual_seed(seed)) for seed in seeds])
            assert receipt['noise_seeds']==seeds and receipt['extra_encodes']==0
        else:target=torch.zeros_like(source)
        expected=source*(1-mask*.6)+target*(mask*.6)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        assert torch.equal(actual[...,0],source[...,0]) and torch.equal(source,original)
    assert torch.equal(rng,torch.get_rng_state())


@pytest.mark.parametrize('strength',[.1,1.,5.,1e100])
def test_pixel_blur_matches_independent_numpy_separable_gaussian(strength):
    from core.models.moss_image.inpaint_fill import blur_pixels
    image=torch.linspace(-.8,.8,3*16*32).reshape(1,3,16,32)
    actual,recipe=blur_pixels(image,strength,lambda:None)
    size=min(63,max(3,int(3*strength)|1)) if strength<21 else 63
    grid=np.arange(-(size//2),size//2+1,dtype=np.float64)
    weights=np.exp(-grid**2/(2*(size/3)**2));weights/=weights.sum()
    expected=image.numpy().astype(np.float64)
    def convolve(line):return np.convolve(np.pad(line,(size//2,size//2)),weights,mode='valid')
    passes=min(5,max(1,int(3*strength))) if strength<2 else 5
    for _ in range(passes):
        expected=np.apply_along_axis(convolve,-1,expected);expected=np.apply_along_axis(convolve,-2,expected)
    np.testing.assert_allclose(actual.numpy(),expected,atol=3e-7,rtol=3e-6)
    assert recipe['kernel_size']==size and recipe['passes']==passes and recipe['kernel_capped']==(strength>=64/3)


@pytest.mark.parametrize('sampler',['euler','heun','dpmpp_2m','unipc','lms','dpm2','ddim','pndm'])
@pytest.mark.parametrize('schedule',['uniform','karras','exponential'])
def test_initial_override_keeps_all_runtime_pins_on_the_original_source(sampler,schedule):
    from types import SimpleNamespace
    from core.models.moss_image.model import MOSSImageScheduler
    from core.models.moss_image.runtime import sample_latents
    class Zero(torch.nn.Module):
        def __init__(self):super().__init__();self.layers=[None];self.config=SimpleNamespace(latent_channels=8);self.calls=[]
        def forward(self,x,time,*a,**k):self.calls.append(x.clone());return SimpleNamespace(sample=torch.zeros_like(x))
    model=Zero();source=torch.full((1,8,2,3),.3);initial=torch.full_like(source,-.4)
    mask=torch.zeros(1,1,2,3);mask[...,1:]=1;receipt={};events=[]
    output=sample_latents(model,MOSSImageScheduler(),torch.zeros(1,1,1),None,negative=None,negative_mask=None,
        height=32,width=48,steps=4,cfg=1.,generator=torch.Generator().manual_seed(14),uncond_skip_layers=[],
        slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,source=source,strength=.4,mask=mask,initial_source=initial,
        sampler=sampler,schedule_type=schedule,receipt=receipt,cancel_check=lambda:None,
        progress=lambda i,n,x:events.append(x.clone()))
    sigma=receipt['sigmas'][receipt['start_index']]
    noise=torch.randn(source.shape,generator=torch.Generator().manual_seed(14))
    expected=(1-sigma)*initial+sigma*noise
    torch.testing.assert_close(output[...,1:],expected[...,1:],atol=2e-6,rtol=2e-6)
    assert torch.equal(output[...,0],source[...,0])
    assert all(torch.equal(x[...,0],source[...,0]) for x in events)
    assert torch.equal(source,torch.full_like(source,.3)) and torch.equal(initial,torch.full_like(initial,-.4))
    expected_first=(1-sigma)*source+sigma*noise
    assert torch.equal(model.calls[0][...,0],expected_first[...,0])


@pytest.mark.parametrize('mode',['original','blur','noise','erase'])
@pytest.mark.parametrize('reason',['pure_noise_start','zero_strength','passthrough'])
def test_inactive_fill_has_no_extra_encoder_or_seed_work(manager,monkeypatch,mode,reason):
    from core.models.moss_image import conditioning
    encode=conditioning.encode_images;count=[]
    def capture(*a,**k):count.append(1);return encode(*a,**k)
    monkeypatch.setattr(conditioning,'encode_images',capture)
    values=params(INPAINT_DEFAULTS,width=64,height=32,steps=4,mask_blur=0,inpaint_fill_mode=mode,
        denoising_strength=1. if reason=='pure_noise_start' else 0. if reason=='passthrough' else .4,
        inpaint_fill_strength=0. if reason=='zero_strength' else 1.)
    images,_,_=manager.generate_inpaint(values,patterned(),Image.new('L',(64,32),255))
    actual=values['moss_image_actual']['inpaint_fill']
    assert not actual['applied'] and actual['extra_encodes']==0 and actual['noise_seeds']==[]
    assert len(count)==(0 if reason=='passthrough' else 1)


@pytest.mark.parametrize('changes',[dict(inpaint_fill_mode='invalid'),dict(inpaint_fill_strength=-.1),
    dict(inpaint_fill_strength=1.1),dict(inpaint_fill_strength=True),dict(inpaint_blur_strength=-1),
    dict(inpaint_blur_strength=float('nan'))])
def test_bad_fill_options_refuse_before_codec(manager,monkeypatch,changes):
    from api.error_handlers import ValidationError
    monkeypatch.setattr(manager.moss_image_components['vae'],'encode',lambda *a,**k:pytest.fail('invalid fill encoded'))
    with pytest.raises(ValidationError,match='inpaint_'):
        manager.generate_inpaint(params(INPAINT_DEFAULTS,**changes),patterned(),Image.new('L',(64,32),255))


@pytest.mark.parametrize('mode',['blur','noise','erase'])
def test_real_vae_fill_inputs_extra_encoding_and_original_drift_reference(manager,monkeypatch,mode):
    from core.models.moss_image import conditioning,runtime
    encode=conditioning.encode_images;sample=runtime.sample_latents;encoded=[];work=[]
    def capture_encode(vae,pixels,**kwargs):
        output=encode(vae,pixels,**kwargs);encoded.append(output.detach().float().clone());return output
    def capture_sample(*args,**kwargs):work.append(kwargs);return sample(*args,**kwargs)
    monkeypatch.setattr(conditioning,'encode_images',capture_encode);monkeypatch.setattr(runtime,'sample_latents',capture_sample)
    source=patterned();mask=Image.new('L',source.size,0);mask.paste(255,(32,0,64,32))
    values=params(INPAINT_DEFAULTS,width=64,height=32,steps=4,denoising_strength=.4,mask_blur=0,batch_size=2,
        inpaint_fill_mode=mode,inpaint_fill_strength=.6,vae_drift_correction=True)
    manager.generate_inpaint(values,source,mask);actual=values['moss_image_actual']['inpaint_fill'];args=work[0]
    assert actual['applied'] and len(encoded)==(2 if mode=='blur' else 1)
    assert actual['extra_encodes']==(1 if mode=='blur' else 0)
    torch.testing.assert_close(args['source'],encoded[0].repeat(2,1,1,1),atol=0,rtol=0)
    if mode=='blur':target=encoded[1].repeat(2,1,1,1)
    elif mode=='erase':target=torch.zeros_like(args['source'])
    else:target=torch.cat([torch.randn((1,*args['source'].shape[1:]),generator=torch.Generator().manual_seed(seed)) for seed in actual['noise_seeds']])
    expected=args['source']*(1-args['mask']*.6)+target*(args['mask']*.6)
    torch.testing.assert_close(args['initial_source'],expected,atol=0,rtol=0)
    assert values['moss_image_actual']['postprocessing']['vae_drift_correction']['reference_decodes']==1


@pytest.mark.parametrize('mode',['blur','noise','erase'])
@pytest.mark.parametrize('operation',['inpaint','outpaint'])
def test_real_http_records_requested_and_actual_fill(manager,store,monkeypatch,mode,operation):
    import json
    from pathlib import Path
    from config.settings import settings
    from moss_image_results_test import test_real_routes_save_every_image
    test_real_routes_save_every_image(manager,store,monkeypatch,operation,False,guidance_override={
        'inpaint_fill_mode':mode,'inpaint_fill_strength':.6,'inpaint_blur_strength':1.,'steps':4,'denoising_strength':.4})
    for path in Path(settings.outputs_dir).glob('*.png'):
        with Image.open(path) as image:values=json.loads(image.text['sushi_parameters'])
        actual=values['moss_image_actual']['inpaint_fill']
        assert values['inpaint_fill_mode']==mode and actual['mode']==mode and actual['applied']
        assert actual['extra_encodes']==(1 if mode=='blur' else 0)


@pytest.mark.parametrize('sampler',['euler','euler_a','heun','dpmpp_2m','dpmpp_sde','unipc','lms','dpm2','dpm2_a','ddim','ddpm','pndm'])
@pytest.mark.parametrize('schedule',['uniform','karras','exponential'])
def test_all_solvers_recover_clean_target_with_masked_initial_override(sampler,schedule):
    from moss_image_sampling_test import Oracle
    from core.models.moss_image.runtime import sample_latents
    from core.models.moss_image.model import MOSSImageScheduler
    source=torch.full((2,8,2,3),.7);initial=torch.full_like(source,-.4);mask=torch.ones(2,1,2,3);mask[...,0]=0
    output=sample_latents(Oracle(),MOSSImageScheduler(),torch.zeros(2,3,16),None,negative=None,negative_mask=None,
        height=32,width=48,steps=4,cfg=1.,generator=[torch.Generator().manual_seed(i) for i in (14,15)],
        ancestral_generator=[torch.Generator().manual_seed(i) for i in (71,72)],uncond_skip_layers=[],
        slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,source=source,strength=.4,mask=mask,initial_source=initial,
        sampler=sampler,schedule_type=schedule,cancel_check=lambda:None)
    torch.testing.assert_close(output[...,1:],torch.full_like(output[...,1:],.3),atol=3e-5,rtol=0)
    assert torch.equal(output[...,0],source[...,0])


@pytest.mark.parametrize('mode',['blur','noise','erase'])
@pytest.mark.parametrize('scale,dtype',[(2,torch.float32),(8,torch.bfloat16),(16,torch.float32),(16,torch.bfloat16)])
def test_swapped_codecs_fill_on_their_actual_normalized_grid(manager,monkeypatch,mode,scale,dtype):
    from moss_image_codec_boundary_test import equipped,codec
    from core.models.moss_image import conditioning,runtime
    parts=dict(manager.moss_image_components);parts['transformer']=equipped(scale,old=2,new=2,text_dim=parts['transformer'].config.text_dim)
    parts['vae']=codec(scale,2).to(dtype=dtype);manager._install_moss_image(parts,model_id='swap',source_type='test',source='test')
    sample=runtime.sample_latents;seen=[]
    def capture(*args,**kwargs):seen.append(kwargs);return sample(*args,**kwargs)
    monkeypatch.setattr(runtime,'sample_latents',capture)
    image=patterned();mask=Image.new('L',image.size,0);mask.paste(255,(32,0,64,32))
    values=params(INPAINT_DEFAULTS,width=64,height=32,steps=4,mask_blur=0,denoising_strength=.4,
        inpaint_fill_mode=mode,vae_drift_correction=True)
    images,_,_=manager.generate_inpaint(values,image,mask);args=seen[0]
    assert args['source'].shape==(1,8,32//(2*scale),64//(2*scale)) and args['initial_source'].shape==args['source'].shape
    assert values['moss_image_actual']['inpaint_fill']['applied']
    assert np.array_equal(np.asarray(images[0])[:,:32],np.asarray(image)[:,:32])


def test_noise_stream_batch_prefix_and_ancestral_independence(manager,monkeypatch):
    from core.models.moss_image import runtime
    sample=runtime.sample_latents;seen=[]
    def capture(*args,**kwargs):seen.append(kwargs['initial_source'].clone());return sample(*args,**kwargs)
    monkeypatch.setattr(runtime,'sample_latents',capture)
    source=patterned();mask=Image.new('L',source.size,255);receipts=[]
    for batch,seed,ancestral in ((1,14,71),(2,14,71),(1,14,81),(1,15,71)):
        values=params(INPAINT_DEFAULTS,width=64,height=32,steps=4,denoising_strength=.4,mask_blur=0,
            inpaint_fill_mode='noise',batch_size=batch,seed=seed,ancestral_seed=ancestral,sampler='euler_a')
        manager.generate_inpaint(values,source,mask);receipts.append(values['moss_image_actual']['inpaint_fill'])
    assert torch.equal(seen[0],seen[1][:1]) and torch.equal(seen[0],seen[2]) and not torch.equal(seen[0],seen[3])
    assert receipts[0]['noise_seeds']==receipts[1]['noise_seeds'][:1]==receipts[2]['noise_seeds']


@pytest.mark.parametrize('mode',['blur','noise','erase'])
@pytest.mark.parametrize('operation',['mask','out'])
def test_parent_hybrid_lora_control_streaming_and_drift_compose(tmp_path,monkeypatch,mode,operation):
    import moss_image_generation_offload_test as offload
    generate=offload.generate;seen=[]
    def capture(owner,operation,values,**kwargs):
        result=generate(owner,operation,values,**kwargs);seen.append(values['moss_image_actual']);return result
    monkeypatch.setattr(offload,'generate',capture)
    offload.test_production_streaming_matches_resident_with_lora_control_and_cfg(tmp_path,monkeypatch,'parent_hybrid',operation,False,
        guidance_override=dict(inpaint_fill_mode=mode,vae_drift_correction=True,sampler='dpm2_a',steps=4,ancestral_seed=71))
    assert all(row['inpaint_fill']['applied'] and row['postprocessing']['vae_drift_correction']['applied'] for row in seen)
    assert seen[0]['inpaint_fill']['noise_seeds']==seen[1]['inpaint_fill']['noise_seeds']


def test_blur_failure_and_cancellation_recover_without_codec_or_adapter_leaks(manager,monkeypatch):
    from core.models.moss_image import inpaint_fill
    blur=inpaint_fill.blur_pixels
    image=patterned();mask=Image.new('L',image.size,255)
    for failure in ('error','cancel'):
        def stop(*args,**kwargs):
            if failure=='cancel':manager.cancel_requested=True;return blur(*args,**kwargs)
            raise RuntimeError('blur fill failed')
        monkeypatch.setattr(inpaint_fill,'blur_pixels',stop)
        values=params(INPAINT_DEFAULTS,width=64,height=32,steps=4,denoising_strength=.4,inpaint_fill_mode='blur')
        with pytest.raises(RuntimeError):manager.generate_inpaint(values,image,mask)
        assert all(p.device.type=='cpu' for key in ('transformer','vae','text_encoder') for p in manager.moss_image_components[key].parameters())
        manager.cancel_requested=False;monkeypatch.setattr(inpaint_fill,'blur_pixels',blur)
        assert manager.generate_inpaint(params(INPAINT_DEFAULTS,width=64,height=32),image,mask)[0]


def test_capability_warnings_require_an_active_fill_and_schema_defaults_match():
    import inspect,yaml
    from pathlib import Path
    from api import routes
    from api.arch_capabilities import check_arch_capabilities,arch_supports_feature
    for changes in ({'inpaint_fill_strength':.5},{'inpaint_fill_mode':'noise','inpaint_fill_strength':0.},
                    {'inpaint_fill_mode':'blur','inpaint_blur_strength':0.}):
        assert not check_arch_capabilities(changes,'anima')
    assert check_arch_capabilities({'inpaint_fill_mode':'noise'},'anima')
    assert arch_supports_feature('moss_image','inpaint_fill') and arch_supports_feature('sdxl','inpaint_fill')
    assert not arch_supports_feature('ming_image_01','inpaint_fill')
    spec=yaml.safe_load(Path('openapi.yaml').read_text(encoding='utf-8'))
    for schema,handler,defaults in (('InpaintRequest',routes.generate_inpaint,INPAINT_DEFAULTS),('OutpaintRequest',routes.generate_outpaint,OUTPAINT_DEFAULTS)):
        fields=spec['components']['schemas'][schema]['allOf'][1]['properties']
        for key in ('inpaint_fill_mode','inpaint_fill_strength','inpaint_blur_strength'):
            assert fields[key]['default']==defaults[key]==inspect.signature(handler).parameters[key].default.default
