"""Native RGB loop precision, cache ownership and real public chained requests."""
import io,json
import numpy as np
from PIL import Image
import pytest
import torch
from api.error_handlers import APIError
from core.models.iris_3b.loop_pixels import load_pixels,store_pixels,KIND
from core.inference import latent_cache
from iris_3b_generation_test import manager,request
from iris_3b_control_job_api_test import client,png
from database.models import GeneratedImage


@pytest.fixture(autouse=True)
def reset_cache():
    latent_cache.clear()
    yield
    latent_cache.clear()


def pixels(width=8,height=12):
    return torch.linspace(-.98,.97,3*width*height).reshape(1,3,height,width)


def test_float_precision_storage_and_load_own_independent_cpu_tensors():
    source=pixels();expected=source.clone();identity=store_pixels(source,seed=14)
    source.zero_()
    cached,meta=latent_cache.get_latent(identity)
    assert cached.device.type=="cpu" and cached.dtype==torch.float32 and not cached.requires_grad
    assert meta==dict(kind=KIND,arch="iris_3b",width=8,height=12,seed=14)
    actual=load_pixels(identity,width=8,height=12,resampling_method="lanczos")
    assert torch.equal(actual,expected) and actual.data_ptr()!=cached.data_ptr()
    actual.zero_();assert torch.equal(cached,expected)
    assert not torch.equal(expected,((expected+1)*127.5).round()/127.5-1)


@pytest.mark.parametrize("method",["nearest","bilinear","bicubic","lanczos"])
def test_resize_in_float_rgb_matches_independent_pil_float_oracle(method):
    original=pixels();identity=store_pixels(original,seed=14)
    filter=getattr(Image.Resampling,method.upper())
    expected=torch.tensor(np.stack([np.asarray(Image.fromarray(channel.numpy()).resize((16,20),filter)) for channel in original[0]]).copy()).unsqueeze(0).clamp(-1,1)
    actual=load_pixels(identity,width=16,height=20,resampling_method=method)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)


@pytest.mark.parametrize("damage",["missing","foreign","channels","nan","range","metadata","dtype"])
def test_bad_loop_inputs_refuse_before_model_mutation(damage):
    source=pixels();meta=dict(kind=KIND,arch="iris_3b",width=8,height=12)
    if damage=="foreign":meta={}
    elif damage=="channels":source=source[:,:2]
    elif damage=="nan":source[0,0,0,0]=float("nan")
    elif damage=="range":source[0,0,0,0]=2
    elif damage=="metadata":meta["width"]=9
    elif damage=="dtype":source=source.to(torch.uint8)
    identity="missing" if damage=="missing" else latent_cache.store_latent(source,meta)
    instance=manager();model=instance.iris_3b_components["transformer"]
    before={key:value.clone() for key,value in model.state_dict().items()}
    with pytest.raises(APIError) as error:instance._generate_img2img_iris_3b(request()|dict(input_latent_id=identity),None)
    assert error.value.status_code==422 and error.value.code=="iris_loop_invalid"
    assert all(torch.equal(before[key],value) for key,value in model.state_dict().items())
    assert instance.iris_3b_components["text_encoder"].moves==[]


def test_byte_and_entry_lru_bounds_and_oversize_rejection(monkeypatch):
    monkeypatch.setattr(latent_cache,"_MAX_BYTES",96);monkeypatch.setattr(latent_cache,"_MAX_ENTRIES",2)
    first=latent_cache.store_latent(torch.zeros(12))
    second=latent_cache.store_latent(torch.zeros(12))
    latent_cache.get_latent(first)
    third=latent_cache.store_latent(torch.zeros(12))
    assert latent_cache.size()==2 and latent_cache.get_latent(second) is None
    assert latent_cache.get_latent(first) is not None and latent_cache.get_latent(third) is not None
    with pytest.raises(ValueError):latent_cache.store_latent(torch.zeros(25))
    with pytest.raises(APIError):store_pixels(pixels(),seed=14)
    assert latent_cache.size()==2


@pytest.mark.parametrize("sampler",["euler","heun","dpmpp_2m"])
def test_real_generation_chain_keeps_float_rgb_zero_strength_exact_and_final_decode(sampler):
    instance=manager();params=request()|dict(sampler=sampler,loop_decode="none")
    tensor,seed,_=instance._generate_txt2img_iris_3b(params)
    assert tensor.shape==(1,3,12,8) and seed==14
    identity=store_pixels(tensor,seed=seed)
    result=instance._generate_img2img_iris_3b(params|dict(input_latent_id=identity,denoising_strength=0),None)[0]
    assert torch.equal(tensor,result)
    final=instance._generate_img2img_iris_3b(params|dict(input_latent_id=identity,loop_decode="full",denoising_strength=.6),None)[0]
    cheap=instance._generate_img2img_iris_3b(params|dict(input_latent_id=identity,loop_decode="cheap",denoising_strength=.6),None)[0]
    assert isinstance(final,Image.Image) and final.tobytes()==cheap.tobytes()


def test_actual_public_chain_none_to_none_to_image_gallery_and_no_intermediate_files(client):
    connection,sessions,pipeline,controls=client
    data=dict(prompt="fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",loop_decode="none")
    first=connection.request("POST","/api/v1/generate/txt2img",data=data)
    assert first.status_code==200,first.text
    body=first.json();assert body["success"] and body["latent_id"] and "image" not in body
    with sessions() as db:assert db.query(GeneratedImage).count()==0
    from config.settings import settings
    from pathlib import Path
    assert not list(Path(settings.outputs_dir).iterdir())
    cached,_=latent_cache.get_latent(body["latent_id"]);before=cached.clone()
    second=connection.request("POST","/api/v1/generate/img2img",data=data|dict(input_latent_id=body["latent_id"],denoising_strength=0))
    assert second.status_code==200,second.text
    again,_=latent_cache.get_latent(second.json()["latent_id"])
    assert torch.equal(again,before) and not list(Path(settings.outputs_dir).iterdir())
    final=connection.request("POST","/api/v1/generate/img2img",data=data|dict(input_latent_id=second.json()["latent_id"],denoising_strength=.6,loop_decode="full"))
    assert final.status_code==200,final.text
    assert final.json()["image"]["generation_type"]=="img2img" and "latent_id" not in final.json()
    with sessions() as db:assert db.query(GeneratedImage).count()==1
    assert torch.equal(cached,before) and not torch.cuda.is_initialized()


@pytest.mark.parametrize("kind",["standard","lllite"])
@pytest.mark.parametrize("channels",[3,4])
def test_public_input_reuse_control_guide_style_composes_with_cached_rgb(tmp_path,client,kind,channels):
    import base64
    from iris_3b_style_generation_test import trained,entry
    connection,_,pipeline,_=client;trained(pipeline)
    from iris_3b_control_job_api_test import artifact
    control=artifact(tmp_path,pipeline,kind,channels)
    first=connection.request("POST","/api/v1/generate/txt2img",data=dict(prompt="fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",loop_decode="none"))
    assert first.status_code==200,first.text
    control_config=dict(model_path=control,strength=.4,enable_preprocessor=False)
    if channels==3:control_config["use_input_image"]=True
    else:control_config["image_base64"]=base64.b64encode(png(Image.new("RGBA",(13,19),(80,120,30,180)))).decode()
    configs=[control_config,dict(model_path="__reference_guide__",is_reference_guide=True,use_input_image=True,strength=.2,enable_preprocessor=False),
        dict(model_path="__style_transfer__",is_style_transfer=True,image_base64=base64.b64encode(png(entry()["image"])).decode(),style_blocks="0-1")]
    result=connection.request("POST","/api/v1/generate/img2img",data=dict(prompt="fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",input_latent_id=first.json()["latent_id"],denoising_strength=.5,controlnets=json.dumps(configs)))
    assert result.status_code==200,result.text
    assert result.json()["image"]["parameters"]["controlnet_images"][1]["use_input_image"]


@pytest.mark.parametrize("damage",["missing","foreign","both"])
def test_public_bad_cache_or_image_conflict_never_publishes(client,damage):
    connection,sessions,_,_=client
    identity="missing" if damage=="missing" else latent_cache.store_latent(pixels(),{})
    files=[("image",("input.png",png(Image.new("RGB",(32,32))),"image/png"))] if damage=="both" else []
    response=connection.request("POST","/api/v1/generate/img2img",data=dict(prompt="fox",width=32,height=32,steps=2,seed=14,attention_type="native",preview_enabled="false",input_latent_id=identity),files=files)
    assert response.status_code==(400 if damage=="both" else 422),response.text
    if damage!="both":assert response.json()["code"]=="iris_loop_invalid"
    with sessions() as db:assert db.query(GeneratedImage).count()==0


def test_legacy_vae_model_rejects_rgb_cache_before_pipeline_creation(client):
    connection,_,pipeline,_=client
    pipeline.is_iris_3b_model=False
    identity=store_pixels(pixels(),seed=14)
    with pytest.raises(APIError,match="Iris RGB loop input"):
        pipeline.generate_img2img(request()|dict(input_latent_id=identity),None)
    assert pipeline.img2img_pipeline is None


def test_oversize_none_refuses_before_encoding_or_model_calls(monkeypatch):
    monkeypatch.setattr(latent_cache,"_MAX_BYTES",100)
    instance=manager()
    with pytest.raises(APIError) as error:instance._generate_txt2img_iris_3b(request()|dict(loop_decode="none"))
    assert error.value.status_code==422 and error.value.code=="iris_loop_invalid"
    assert instance.iris_3b_components["text_encoder"].moves==[] and latent_cache.size()==0


@pytest.mark.parametrize("topology",["native","residual","hybrid"])
@pytest.mark.parametrize("format",[None,"int8","int8_convrot","fp8","fp8_e5m2"])
def test_float_rgb_chain_preserves_packed_and_rewired_storage(topology,format):
    from iris_3b_rewiring_test import fixture
    from core.models.iris_3b.residual_unet import restore_topology,stream_widths
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.models.iris_3b.quantization import convert_model
    model,cfg,spec=fixture()
    if topology!="native":
        if topology=="hybrid":spec=default_hybrid_spec(spec,stream_widths(cfg.model))
        restore_topology(model,spec)
    if format is not None:convert_model(model,format)
    instance=manager();instance.iris_3b_components.update(transformer=model,config=cfg)
    before={key:value.view(torch.uint8).clone() for key,value in model.state_dict().items()}
    params=request()|dict(width=16,height=16,loop_decode="none")
    source=instance._generate_txt2img_iris_3b(params)[0];identity=store_pixels(source,seed=14)
    chained=instance._generate_img2img_iris_3b(params|dict(input_latent_id=identity,denoising_strength=.5),None)[0]
    again=instance._generate_img2img_iris_3b(params|dict(input_latent_id=identity,denoising_strength=.5),None)[0]
    assert torch.equal(chained,again)
    assert all(torch.equal(before[key],value.view(torch.uint8)) for key,value in model.state_dict().items())


from iris_3b_generation_memory_test import cpu_transport,settings as swap_settings


def test_float_loop_with_style_nag_and_real_cpu_swap_matches_full_resident(cpu_transport):
    from iris_3b_style_generation_test import trained,entry
    instance=trained(manager());params=request()|dict(loop_decode="none",style_transfer=entry(),nag_enable=True,nag_scale=4.,nag_tau=1.3,nag_alpha=.4,nag_sigma_end=0.)
    original=instance._generate_txt2img_iris_3b(params)[0];identity=store_pixels(original,seed=14)
    params=params|dict(input_latent_id=identity,denoising_strength=.5)
    expected=instance._generate_img2img_iris_3b(params,None)[0]
    actual=instance._generate_img2img_iris_3b(params|swap_settings(blocks_to_swap=2),None)[0]
    assert torch.equal(actual,expected) and all(c._closed for c in cpu_transport)


def test_cancellation_does_not_publish_or_mutate_existing_cache():
    from core.models.iris_3b.runtime import IrisCancelled
    instance=manager();identity=store_pixels(pixels(),seed=14);before=latent_cache.get_latent(identity)[0].clone()
    instance.cancel_requested=True
    with pytest.raises(IrisCancelled):instance._generate_img2img_iris_3b(request()|dict(loop_decode="none",input_latent_id=identity),None)
    assert latent_cache.size()==1 and torch.equal(latent_cache.get_latent(identity)[0],before)
