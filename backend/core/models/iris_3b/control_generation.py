"""Request-scoped native control loading, image fields and CPU residency cleanup."""
from contextlib import contextmanager
from dataclasses import replace
import numpy as np
from PIL import Image
import torch
from .control_network import IrisControlBundle


def preprocess_condition(image, name, options=None, processor=None):
    from api.controlnet_preprocessors import resolve_preprocessor_params
    from core.extensions.controlnet_preprocessor import ControlNetPreprocessor
    options = resolve_preprocessor_params(options)
    processor = processor or ControlNetPreprocessor(device="cpu")
    alpha = image.convert("RGBA").getchannel("A") if "A" in image.getbands() or "transparency" in image.info else None
    try:
        result = processor.preprocess(image.convert("RGB"), name, _strict=True, **options)
    except Exception as exc:
        raise ValueError(f"Iris control preprocessor failed: {name}") from exc
    if not isinstance(result, Image.Image):
        raise ValueError("Iris control preprocessor must return an image")
    if alpha is not None:
        result = result.convert("RGBA")
        result.putalpha(alpha.resize(result.size, Image.Resampling.BILINEAR))
    return result


def request_conditions(params, *, input_image=None, known_mask=None):
    configs=params.get("controlnets")
    images=params.get("controlnet_images")
    if configs is None:configs=[]
    if images is None:images=[]
    if not isinstance(configs,list) or not isinstance(images,list):
        raise ValueError("Iris controls require lists of configs and decoded images")
    from api.controlnet_inputs import resolve_controlnet_item
    configs=[resolve_controlnet_item(config,native=True) for config in configs]
    if any(config["is_style_transfer"] for config in configs):
        if not params.get("style_transfer") and not params.get("style_transfers"):
            raise ValueError("Iris style entries require decoded style references")
        configs=[config for config in configs if not config["is_style_transfer"]]
    if not configs:
        if images:raise ValueError("Iris control images require matching configs")
        return []
    if images and len(images)!=len(configs):
        raise ValueError("Iris controls require one decoded image per config")
    from core.extensions.controlnet_preprocessor import ControlNetPreprocessor
    processor=ControlNetPreprocessor(device="cpu")
    result=[]
    for index,config in enumerate(configs):
        image=config.get("image")
        if config["use_input_image"]:
            if not isinstance(input_image, Image.Image):
                raise ValueError("Iris control input reuse requires an input image")
            image=input_image.copy()
            if known_mask is not None:
                if known_mask.size != image.size:
                    raise ValueError("Iris control known mask must match the prepared input image")
                image=image.convert("RGBA")
                image.putalpha(known_mask.convert("L"))
        if image is None and images:
            decoded=images[index]
            if isinstance(decoded,dict):
                if decoded.get("model_path")!=config.get("model_path"):
                    raise ValueError("Iris decoded condition does not match its control config")
                image=decoded.get("image")
            else:image=decoded
        if image is None and config["image_base64"]:
            import base64
            from io import BytesIO
            try:
                image=Image.open(BytesIO(base64.b64decode(config["image_base64"],validate=True)))
                image.load()
            except Exception as exc:raise ValueError("Iris control condition cannot be decoded") from exc
        if not isinstance(image,Image.Image):raise ValueError("Iris control requires a decoded condition image")
        name=config["preprocessor"]
        if config["enable_preprocessor"] and not config["is_reference_guide"]:
            if name is None:name=processor.detect_preprocessor_from_model_name(config["model_path"])
            if name not in (None,"","none"):
                image=preprocess_condition(image,name,config["preprocessor_params"],processor)
        result.append(dict(config,image=image))
    return result


def request_controls(params,*,input_image=None,known_mask=None):
    conditions=request_conditions(params,input_image=input_image,known_mask=known_mask)
    if any(value["is_reference_guide"] for value in conditions):
        raise ValueError("Iris Reference Guides must be routed separately from control modules")
    return conditions


def condition_pixels(image,width,height,channels,device,dtype):
    if channels==4 and "A" not in image.getbands() and "transparency" not in image.info:
        raise ValueError("Iris mask control requires an explicit condition alpha/known-mask channel")
    rgb=image.convert("RGB").resize((width,height),Image.Resampling.LANCZOS)
    values=torch.from_numpy(np.asarray(rgb).copy()).permute(2,0,1).unsqueeze(0).float()/255
    if channels==4:
        alpha=image.convert("RGBA").getchannel("A").resize((width,height),Image.Resampling.LANCZOS)
        known=torch.from_numpy(np.asarray(alpha).copy()).unsqueeze(0).unsqueeze(0).float()/255
        # Unknown RGB is neutral gray, matching the training crop-mask contract.
        values=torch.cat((values*known+.5*(1-known),known),dim=1)
    return values.to(device=device,dtype=dtype)



def _packed_control_decoder(original,artifact,*,cancelled=None):
    from copy import deepcopy
    from types import SimpleNamespace
    from transformers import Qwen3VLTextModel
    from .generation_references import check_cancelled
    from .generation_quantization import apply_runtime
    from .text_artifacts import export_component,restore_component
    report=getattr(original,'_iris_runtime_quantization',None)
    if report is None:
        raise ValueError('Iris packed Control decoder requires its runtime quantization receipt')
    check_cancelled(cancelled)
    checked,_=export_component(artifact)
    with torch.random.fork_rng(devices=[]):
        with torch.device('meta'):decoder=Qwen3VLTextModel(deepcopy(original.config))
    owned={}
    for key,tensor in checked.items():
        check_cancelled(cancelled)
        owned[key.removeprefix('text_encoder.')]=tensor.clone()
    decoder.load_state_dict(owned,strict=True,assign=True)
    del owned
    proxy=SimpleNamespace(decoder=decoder)
    restore_component(proxy,artifact)
    from .training_quantization import packed_contract
    dtype=getattr(torch,packed_contract(original)['compute_dtype'])
    decoder.to(dtype=dtype)
    # Meta construction has no rotary values; retain the loaded decoder's buffers.
    for name,module in decoder.named_modules():
        for key in module._non_persistent_buffers_set:
            if module._buffers.get(key) is not None:
                source=original.get_buffer(f'{name}.{key}' if name else key)
                module._buffers[key]=source.detach().to('cpu',copy=True)
    decoder.eval().requires_grad_(False)
    apply_runtime(decoder,report['selection'],component='text_encoder',
        cancelled=cancelled or (lambda:False),warn=lambda *a:None)
    check_cancelled(cancelled)
    return decoder,proxy._iris_decoder_checkpoint_identity


@contextmanager
def control_decoder(encoder,modules,*,cancelled=None,image_prefix=True):
    modules=tuple(modules)
    from .conditioning_contract import validate_conditioning
    from .reference_adapters import validate_generation
    for module in modules:
        validate_conditioning(module,encoder)
        validate_generation(encoder,getattr(module,"_iris_reference_metadata",{}),image_prefix=image_prefix)
    artifacts=[getattr(module,'_iris_text_decoder_artifact',None) for module in modules]
    artifacts=[artifact for artifact in artifacts if artifact is not None]
    if not artifacts:
        yield
        return
    if encoder is None or getattr(encoder,'decoder',None) is None:
        raise ValueError('Iris control includes a trained text decoder; a matching encoder is required')
    artifact=artifacts[0]
    for other in artifacts[1:]:
        if (other[1]!=artifact[1] or other[0].keys()!=artifact[0].keys()
                or any(other[0][key].dtype!=value.dtype or not torch.equal(other[0][key],value)
                       for key,value in artifact[0].items())):
            raise ValueError('Iris controls cannot combine different trained text decoders')
    from .text_artifacts import decoder_config,restore_component
    if decoder_config(encoder.decoder.config)!=artifact[1]:
        raise ValueError('Iris control text decoder configuration disagrees with loaded encoder')
    from .training_quantization import packed_contract
    if packed_contract(encoder.decoder) is not None:
        original=encoder.decoder
        parent=getattr(encoder,'reference_model',None)
        if parent is not None and parent.language_model is not original:
            raise ValueError('Iris reference parent disagrees with the active decoder')
        temporary,temporary_identity=_packed_control_decoder(original,artifact,cancelled=cancelled)
        missing=object()
        identity=getattr(encoder,'_iris_decoder_checkpoint_identity',missing)
        try:
            encoder.decoder=temporary
            if parent is not None:parent.language_model=temporary
            encoder._iris_decoder_checkpoint_identity=temporary_identity
            yield
        finally:
            encoder.decoder=original
            if parent is not None:parent.language_model=original
            if identity is missing:encoder.__dict__.pop('_iris_decoder_checkpoint_identity',None)
            else:encoder._iris_decoder_checkpoint_identity=identity
        return
    from core.training.ema_stash import EmaParameterStash
    stash=EmaParameterStash(encoder.decoder.state_dict(keep_vars=True).items())
    missing=object()
    identity=getattr(encoder,'_iris_decoder_checkpoint_identity',missing)
    base_identity=getattr(encoder.decoder,'_iris_relora_base_sha256',missing)
    try:
        stash.capture();stash.mutating=True
        restore_component(encoder,artifact)
        encoder.decoder.__dict__.pop('_iris_relora_base_sha256',None)
        yield
    finally:
        try:
            if stash.mutating:
                stash.parameters=tuple(encoder.decoder.state_dict(keep_vars=True).items())
                stash.restore()
        finally:
            for owner,key,value in ((encoder,'_iris_decoder_checkpoint_identity',identity),
                                    (encoder.decoder,'_iris_relora_base_sha256',base_identity)):
                if value is missing:owner.__dict__.pop(key,None)
                else:setattr(owner,key,value)
            stash.close()


@contextmanager
def generation_controls(model,configs,*,width,height,device,manager,encoder=None,cancelled=None,image_prefix=True):
    if not configs:
        yield None
        return
    contexts=[];modules={};loaded={}
    dtype=next(model.parameters()).dtype
    try:
        with torch.no_grad():
            for config in configs:
                path=config["model_path"]
                if path not in loaded:loaded[path]=manager.load_iris_control(path,model,device="cpu",dtype=dtype)
                module=loaded[path]
                if id(module) not in modules:
                    modules[id(module)]=(module,next(module.parameters()).device)
                    module.to(device).eval()
                pixels=condition_pixels(config["image"],width,height,module.control_dimensions["input_channels"],device,dtype)
                context=module.context(pixels,strength=config["strength"])
                contexts.append(replace(context,layer_weights=dict(config["layer_weights"]) if config.get("layer_weights") is not None else None,
                    step_range=(config["start_step"],config["end_step"])))
            with control_decoder(encoder,(module for module,_ in modules.values()),cancelled=cancelled,image_prefix=image_prefix):
                yield IrisControlBundle(tuple(contexts))
    finally:
        for module,original in reversed(list(modules.values())):module.to(original)
