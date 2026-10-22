"""Actual Qwen3-VL runtime FP8 conditioning and generation contracts."""
import json
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_text_artifacts_test import fixture
from iris_3b_generation_test import manager, request
from core.models.iris_3b.generation_quantization import apply_runtime, TEXT_RUNTIME_FORMATS
from core.models.iris_3b.runtime import IrisCancelled
from core.models.iris_3b.conditioning import encode_conditioning
from core.models.iris_3b.guidance import resolve_guidance
from core.models.iris_3b.nag import resolve_nag


def owner(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    instance=manager()
    instance.iris_3b_components.update(transformer=model,config=cfg,text_encoder=encoder)
    return instance,model,cfg,encoder


def convert(decoder,selection,**kw):
    return apply_runtime(decoder,selection,component="text_encoder",cancelled=lambda:False,
                         warn=lambda *args:None,**kw)


@pytest.mark.parametrize("selection",list(TEXT_RUNTIME_FORMATS))
@pytest.mark.parametrize("operation",["txt2img","img2img","inpaint"])
def test_actual_qwen_and_native_image_operations(tmp_path,selection,operation):
    instance,model,cfg,encoder=owner(tmp_path)
    original=encoder.encode(["red fox"]).embeddings.clone()
    params=request()|{"text_encoder_quantization":selection,"negative_prompt":"blue dog"}
    source=Image.new("RGB",(8,12),(50,80,120))
    generate=lambda:instance._generate_txt2img_iris_3b(params)
    if operation=="img2img":generate=lambda:instance._generate_img2img_iris_3b(params,source)
    if operation=="inpaint":generate=lambda:instance._generate_inpaint_iris_3b(params,source,Image.new("L",source.size,255))
    image,seed,_=generate();repeat=generate()[0]
    assert image.size==(8,12) and seed==14 and image.tobytes()==repeat.tobytes()
    report=encoder.decoder._iris_runtime_quantization
    assert report["selection"]==selection and report["converted"]==14
    packed=encoder.encode(["red fox"]).embeddings
    assert torch.isfinite(packed).all() and not torch.equal(packed,original)
    assert (packed-original).square().mean().sqrt()<.15
    assert encoder.decoder.embed_tokens.weight.dtype==torch.float32
    assert all(not m._allow_scaled_mm for m in encoder.decoder.modules() if hasattr(m,"_allow_scaled_mm"))
    assert all(p.device.type=="cpu" for p in encoder.decoder.parameters())
    assert next(model.parameters()).device.type=="cpu"


@pytest.mark.parametrize("selection",list(TEXT_RUNTIME_FORMATS))
def test_warm_prompt_cache_recomputes_after_pack_and_none_keeps_format(tmp_path,selection,monkeypatch):
    instance,_,cfg,encoder=owner(tmp_path)
    params=instance._iris_3b_preflight(request()|{"negative_prompt":"blue dog"})
    guidance=resolve_guidance(params)|resolve_nag(params)
    calls=[];original=encoder.encode
    def counted(prompts):calls.append(tuple(prompts));return original(prompts)
    monkeypatch.setattr(encoder,"encode",counted)
    before=encode_conditioning(encoder,cfg.text_encoder,params,guidance,"cpu")
    first=len(calls)
    encode_conditioning(encoder,cfg.text_encoder,params,guidance,"cpu")
    assert len(calls)==first
    convert(encoder.decoder,selection)
    after=encode_conditioning(encoder,cfg.text_encoder,params,guidance,"cpu")
    assert len(calls)==first*2 and not torch.equal(before[0].embeddings,after[0].embeddings)
    notices=[]
    apply_runtime(encoder.decoder,None,component="text_encoder",cancelled=lambda:False,warn=lambda *a:notices.append(a))
    assert notices[-1][1]=="runtime_quantization_persistent"
    encode_conditioning(encoder,cfg.text_encoder,params,guidance,"cpu")
    assert len(calls)==first*2
    with pytest.raises(ValueError,match="Reload original"):
        convert(encoder.decoder,next(s for s in TEXT_RUNTIME_FORMATS if s!=selection))


@pytest.mark.parametrize("selection",list(TEXT_RUNTIME_FORMATS))
@pytest.mark.parametrize("fault",["cancel","publish","nonfinite"])
def test_decoder_failures_preserve_original_state_rng_and_parameter_identity(tmp_path,selection,fault,monkeypatch):
    from core.models.iris_3b import quantization
    _,_,_,encoder=owner(tmp_path);decoder=encoder.decoder
    state={k:v.clone() for k,v in decoder.state_dict().items()}
    identities={k:id(v) for k,v in decoder.named_parameters()}
    if fault=="nonfinite":
        decoder.norm.weight.data[0]=float("nan")
        state["norm.weight"]=decoder.norm.weight.clone()
    if fault=="publish":
        original=quantization.replace_linear;count=[0]
        def failed(*args):
            count[0]+=1;original(*args)
            if count[0]==5:raise RuntimeError("publish failure")
        monkeypatch.setattr(quantization,"replace_linear",failed)
    cancelled=[False]
    def progress(*args,**kwargs):cancelled[0]=True
    rng=torch.get_rng_state().clone()
    with pytest.raises((IrisCancelled,ValueError,RuntimeError)):
        apply_runtime(decoder,selection,component="text_encoder",cancelled=lambda:cancelled[0],
            warn=lambda *a:None,progress_callback=progress if fault=="cancel" else None)
    assert identities=={k:id(v) for k,v in decoder.named_parameters()}
    assert set(state)==set(decoder.state_dict())
    for key,value in state.items():assert torch.equal(value.view(torch.uint8),decoder.state_dict()[key].view(torch.uint8))
    assert torch.equal(rng,torch.get_rng_state()) and not hasattr(decoder,"_iris_runtime_quantization")


@pytest.mark.parametrize("selection",list(TEXT_RUNTIME_FORMATS))
def test_actual_text_lora_session_on_packed_qwen_restores_slots_and_bypasses_cache(tmp_path,selection):
    from core.models.iris_3b.text_artifacts import decoder_config
    from core.models.iris_3b.lora import TEXT_ADAPTER_CONFIG
    instance,_,_,encoder=owner(tmp_path)
    path=tmp_path/"text_lora.safetensors"
    save_file({"lora_te1_layers__0__self_attn__v_proj.lora_down.weight":torch.randn(4,32)*.5,
               "lora_te1_layers__0__self_attn__v_proj.lora_up.weight":torch.randn(32,4)*.5,
               "lora_te1_layers__0__self_attn__v_proj.alpha":torch.tensor(4.)},str(path),
        metadata={"model_type":"iris_3b",TEXT_ADAPTER_CONFIG:json.dumps(decoder_config(encoder.decoder.config))})
    params=request()|{"text_encoder_quantization":selection,"negative_prompt":"blue dog"}
    base=instance._generate_txt2img_iris_3b(params)[0]
    packed=encoder.decoder.layers[0].self_attn.v_proj
    adapted=instance._generate_txt2img_iris_3b(params|{"loras":[{"path":str(path),"strength":1.,"apply_to_text_encoder":True}]})[0]
    assert encoder.decoder.layers[0].self_attn.v_proj is packed
    assert not hasattr(packed,"branch_tensors")
    assert adapted.tobytes()!=base.tobytes()
    assert instance._generate_txt2img_iris_3b(params)[0].tobytes()==base.tobytes()


def test_public_capabilities_and_invalid_text_format_preflight():
    from api.arch_capabilities import arch_supports_feature
    instance=manager()
    for selection in TEXT_RUNTIME_FORMATS:assert arch_supports_feature("iris_3b","text_encoder_quantization",selection)
    for selection in ("int8","nf4","fp8","bad"):
        assert not arch_supports_feature("iris_3b","text_encoder_quantization",selection)
        with pytest.raises(ValueError,match="text_encoder runtime quantization"):
            instance._iris_3b_preflight(request()|{"text_encoder_quantization":selection})


@pytest.mark.parametrize("selection",list(TEXT_RUNTIME_FORMATS))
@pytest.mark.parametrize("denoiser",["int8","fp8_e4m3fn"])
def test_simultaneous_dit_and_text_conversion_keeps_separate_contracts(tmp_path,selection,denoiser):
    instance,model,_,encoder=owner(tmp_path)
    result=instance._generate_txt2img_iris_3b(request()|{"unet_quantization":denoiser,"text_encoder_quantization":selection})
    assert result[0].size==(8,12)
    assert model._iris_runtime_quantization["selection"]==denoiser
    assert encoder.decoder._iris_runtime_quantization["selection"]==selection
    assert encoder.decoder.embed_tokens.weight.dtype==torch.float32


@pytest.mark.parametrize("selection",list(TEXT_RUNTIME_FORMATS))
def test_shared_outpaint_and_preserved_pixels_with_text_fp8(tmp_path,selection):
    from core.pipeline import DiffusionPipelineManager
    from api.param_defaults import OUTPAINT_DEFAULTS,image_defaults_for_arch
    instance,_,_,encoder=owner(tmp_path)
    instance.is_ming_image_01_model=False
    instance._validate_ming_partition_arch=lambda params:None
    instance.generate_inpaint=instance._generate_inpaint_iris_3b
    source=Image.new("RGB",(16,16),(41,79,123))
    params=OUTPAINT_DEFAULTS|image_defaults_for_arch("iris_3b")|request()|{
        "text_encoder_quantization":selection,"canvas_width":32,"canvas_height":32,
        "place_x":8,"place_y":8,"place_width":16,"place_height":16,"denoising_strength":1.}
    image,seed,_=DiffusionPipelineManager.generate_outpaint(instance,params,source)
    assert image.size==(32,32) and seed==14
    assert np.array_equal(np.asarray(image.crop((8,8,24,24))),np.asarray(source))
    assert encoder.decoder._iris_runtime_quantization["selection"]==selection


@pytest.mark.parametrize("selection",list(TEXT_RUNTIME_FORMATS))
@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
def test_actual_qwen_half_precision_compute_remains_finite(tmp_path,selection,dtype):
    _,_,_,encoder=owner(tmp_path)
    encoder.decoder.to(dtype=dtype)
    original=encoder.encode(["red fox"]).embeddings.clone()
    convert(encoder.decoder,selection)
    packed=encoder.encode(["red fox"]).embeddings
    assert packed.dtype==dtype and torch.isfinite(packed).all()
    assert encoder.decoder.embed_tokens.weight.dtype==dtype
    assert (packed.float()-original.float()).square().mean().sqrt()<.2
