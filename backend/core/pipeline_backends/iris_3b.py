"""Iris image operations with staged conditioner and pixel-space previews."""

import random
import numpy as np
from PIL import Image, ImageFilter
import torch

from core.models.iris_3b.runtime import IrisCancelled, sample
from core.models.iris_3b.guidance import resolve_guidance
from core.models.iris_3b.nag import resolve_nag
from core.models.iris_3b.conditioning import encode_conditioning


def pixels_to_image(pixels):
    values = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).round()
    return Image.fromarray(values.permute(1, 2, 0).to('cpu', torch.uint8).numpy())


def source_pixels(image, width, height, mode, method):
    filters = {'lanczos': Image.Resampling.LANCZOS, 'bicubic': Image.Resampling.BICUBIC,
               'bilinear': Image.Resampling.BILINEAR, 'nearest': Image.Resampling.NEAREST}
    if mode not in ('image', 'latent') or method not in filters:
        raise ValueError("Iris resize requires image/latent mode and a supported resampling method")
    image = image.convert('RGB')
    if mode == 'image':
        array = np.asarray(image.resize((width,height),filters[method])).copy().astype(np.float32)
    else:
        raw = np.asarray(image).astype(np.float32)
        array = np.stack([np.asarray(Image.fromarray(raw[:,:,channel]).resize((width,height),filters[method]))
                          for channel in range(3)],axis=-1)
    return torch.from_numpy(array.copy()).permute(2,0,1).unsqueeze(0)/127.5-1


class Iris3BMixin:
    def _iris_3b_preflight(self, params):
        from api.param_defaults import image_defaults_for_arch

        if not self.iris_3b_components:
            raise RuntimeError("Iris-3B is not loaded")
        for key in ("vae_path",
                    "vae_tiling"):
            if params.get(key):
                raise ValueError(f"Iris-3B {key} integration is pending")
        if params.get("text_encoder_path"):
            from pathlib import Path
            from core.models.iris_3b.encoder_override import inspect_encoder
            cfg = self.iris_3b_components["config"].text_encoder
            selected = inspect_encoder(params["text_encoder_path"], cfg)
            if selected != str(Path(cfg.pretrained).resolve()):
                raise ValueError("Iris text encoder override must be applied before sampling")
        from core.models.iris_3b.attention import validate_selection
        resolved=image_defaults_for_arch("iris_3b") | params
        from core.models.iris_3b.generation_compile import validate as validate_compile
        validate_compile(resolved)
        from core.models.iris_3b.residual_unet import generation_dimension_multiples
        dimensions=generation_dimension_multiples(self.iris_3b_components["transformer"])
        if any(type(resolved[axis]) is not int or resolved[axis]<=0 or resolved[axis]%multiple for axis,multiple in dimensions.items()):
            from api.error_handlers import APIError
            raise APIError(f"Iris dimensions require width multiple {dimensions['width']} and height multiple {dimensions['height']}",
                status_code=422,code="iris_geometry_invalid")
        if resolved["loop_decode"] not in ("full","cheap","none"):
            raise ValueError("Iris loop_decode requires full, cheap or none")
        if resolved["loop_decode"]=="none":
            from core.inference.latent_cache import _MAX_BYTES
            from core.models.iris_3b.loop_pixels import invalid
            if int(resolved["width"])*int(resolved["height"])*3*4>_MAX_BYTES:
                raise invalid("Iris RGB loop output exceeds the CPU cache byte limit")
        from core.models.iris_3b.generation_quantization import runtime_selection
        resolved["unet_quantization"]=runtime_selection(resolved["unet_quantization"])
        resolved["text_encoder_quantization"]=runtime_selection(resolved["text_encoder_quantization"],component="text_encoder")
        from core.models.iris_3b.sampling_schedule import validate_schedule
        validate_schedule(resolved["schedule_type"])
        resolve_guidance(resolved)
        resolve_nag(resolved)
        from core.models.iris_3b.spectrum import resolve as resolve_spectrum
        resolve_spectrum(resolved)
        from core.models.iris_3b.fbcache import resolve as resolve_fbcache
        resolve_fbcache(resolved)
        from core.models.iris_3b.generation_memory import validate as validate_memory
        validate_memory(self.iris_3b_components["transformer"],resolved,self.device)
        from core.models.iris_3b.style_generation import normalize_styles
        styles,_=normalize_styles(self.iris_3b_components["transformer"],resolved)
        from core.inference.negative_attention import routed_negative_prompt
        from core.models.iris_3b.nag import enabled as nag_enabled
        if routed_negative_prompt(resolved) is not None:
            conflicts=[name for name,active in (("NAG",nag_enabled(resolve_nag(resolved))),("style transfer",bool(styles)),
                ("residual U-Net topology",getattr(self.iris_3b_components["transformer"],"_residual_unet_spec",None) is not None)) if active]
            if conflicts:
                from api.error_handlers import ValidationError
                raise ValidationError("Iris negative attention routing cannot be combined with "+", ".join(conflicts))
        validate_selection(resolved['attention_type'])
        if resolved['attention_impl']!='conduit':
            raise ValueError("Iris attention_impl requires conduit")
        return resolved

    def _iris_3b_runtime_int8(self,params,progress_callback=None):
        selection=params.get("unet_quantization")
        from core.models.iris_3b.generation_quantization import apply_runtime
        from api.generation_status import add_warning
        return apply_runtime(self.iris_3b_components['transformer'],selection,
            cancelled=lambda:getattr(self,"cancel_requested",False),
            warn=lambda message,code:add_warning(message,code=code),progress_callback=progress_callback)

    def _iris_3b_generate(self, params, source_image=None, mask_image=None,
                          progress_callback=None, step_callback=None, source_tensor=None):
        if params.get('vision_encoder_path') in (None, ''):
            return self._iris_3b_generate_selected(params, source_image, mask_image,
                progress_callback, step_callback, source_tensor)
        params = self._iris_3b_preflight(params)
        from core.models.iris_3b.generation_references import request_vision_source
        from core.models.iris_3b.reference_adapters import generation_budget
        from core.extensions.lora_manager import lora_manager
        from core.extensions.controlnet_manager import controlnet_manager
        try:
            budget = generation_budget(params.get('loras'), resolve_path=lora_manager._resolve_lora_path,
                controls=params.get('controlnets'), resolve_control_path=controlnet_manager._resolve_controlnet_path)
        except ValueError as exc:
            from api.error_handlers import APIError
            raise APIError(str(exc),status_code=422,code="iris_reference_invalid") from exc
        with request_vision_source(self, params['vision_encoder_path'], max_reference_tokens=budget,
                cancelled=lambda:self.cancel_requested):
            return self._iris_3b_generate_selected(params, source_image, mask_image,
                progress_callback, step_callback, source_tensor)

    def _iris_3b_generate_selected(self, params, source_image=None, mask_image=None,
                          progress_callback=None, step_callback=None, source_tensor=None):
        params = self._iris_3b_preflight(params)
        from core.models.iris_3b.generation_references import ordered_images,ensure_reference_encoder
        try:
            prefix_images=ordered_images(params.get("ref_images"))
            if prefix_images:
                from core.models.iris_3b.reference_adapters import generation_budget
                from core.extensions.lora_manager import lora_manager
                from core.extensions.controlnet_manager import controlnet_manager
                budget=generation_budget(params.get('loras'),resolve_path=lora_manager._resolve_lora_path,
                    controls=params.get('controlnets'),resolve_control_path=controlnet_manager._resolve_controlnet_path)
                ensure_reference_encoder(self,max_reference_tokens=budget,cancelled=lambda:self.cancel_requested)
        except ValueError as exc:
            from api.error_handlers import APIError
            raise APIError(str(exc),status_code=422,code="iris_reference_invalid") from exc
        from core.models.iris_3b.control_generation import request_conditions,generation_controls
        guidance = resolve_guidance(params) | resolve_nag(params)
        components = self.iris_3b_components
        components.pop('_quantized_gemm_path',None)
        model, cfg, encoder = components['transformer'], components['config'], components['text_encoder']
        width, height = int(params['width']), int(params['height'])
        if width <= 0 or height <= 0 or width % cfg.model.patch_size or height % cfg.model.patch_size:
            raise ValueError(f"Iris-3B width/height must be multiples of {cfg.model.patch_size}")
        if self.cancel_requested:
            raise IrisCancelled("Iris generation cancelled")
        seed = int(params['seed'])
        if seed < 0:
            seed = random.SystemRandom().randrange(2**32)
        source = mask = None
        if source_tensor is not None:
            if source_image is not None:raise ValueError("Iris requires exactly one image or cached RGB input")
            source=source_tensor
        if params.get("input_latent_id") and source_tensor is None:
            raise ValueError("Iris loop input is only supported by Img2Img")
        if mask_image is not None and params["loop_decode"]=="none":
            raise ValueError("Iris inpaint requires image publication")
        if source_image is not None:
            source = source_pixels(source_image,width,height,params['resize_mode'],params['resampling_method'])
        if mask_image is not None:
            image = mask_image.convert('L').resize((width,height),Image.Resampling.BILINEAR)
            if params['mask_blur']:
                image = image.filter(ImageFilter.GaussianBlur(float(params['mask_blur'])))
            mask = torch.from_numpy(np.asarray(image).copy()).unsqueeze(0).unsqueeze(0).float()/255
        prepared_input=pixels_to_image(source) if source is not None else None
        known_mask=Image.fromarray(((1-mask[0,0])*255).round().to('cpu',torch.uint8).numpy()) if mask is not None else None
        conditions=request_conditions(params,input_image=prepared_input,known_mask=known_mask)
        controls=[entry for entry in conditions if not entry["is_reference_guide"]]
        guides=[entry for entry in conditions if entry["is_reference_guide"]]
        from core.models.iris_3b.generation_quantization import apply_runtime
        from api.generation_status import add_warning
        decoder=getattr(encoder,"decoder",None)
        if decoder is not None:
            apply_runtime(decoder,params["text_encoder_quantization"],component="text_encoder",
                cancelled=lambda:self.cancel_requested, warn=lambda message,code:add_warning(message,code=code),
                progress_callback=progress_callback)
        elif params["text_encoder_quantization"] is not None:
            raise ValueError("Iris text encoder quantization requires the loaded Qwen3-VL decoder")
        self._iris_3b_runtime_int8(params,progress_callback=progress_callback)
        try:
            te_device = 'cpu' if params['cpu_text_encoding'] else self.device
            def progress(step, total, clean):
                if progress_callback is not None:
                    progress_callback(step-1, total, clean.detach(), None, clean.detach())
            from core.models.iris_3b.lora import generation_adapters
            from core.extensions.lora_manager import lora_manager
            from api.generation_status import add_warning
            from core.extensions.controlnet_manager import controlnet_manager
            from core.models.iris_3b.attention import attention_backend
            from core.models.iris_3b.generation_memory import ModelPlacement
            from core.models.iris_3b.style_generation import generation_styles
            from core.models.iris_3b.reference_guide import generation_guides
            with attention_backend(model,params['attention_type']), generation_controls(
                    model,controls,width=width,height=height,device=self.device,manager=controlnet_manager,
                    encoder=encoder,cancelled=lambda:self.cancel_requested,image_prefix=bool(prefix_images)) as control, generation_adapters(model,params.get("loras"),
                    decoder=getattr(encoder,"decoder",None),encoder=encoder,image_prefix=bool(prefix_images),
                    resolve_path=lora_manager._resolve_lora_path,
                    warn=lambda message,code:add_warning(message,code)) as adapters, ModelPlacement(model,params,self.device) as placement, generation_styles(model,params,width=width,height=height,seed=seed,
                    cancelled=lambda:self.cancel_requested) as styles, generation_guides(guides,width=width,height=height,
                    seed=seed,cancelled=lambda:self.cancel_requested) as references:
                last_state = object()
                last_conditioning = None
                def conditioning(index,total):
                    nonlocal last_state,last_conditioning
                    state = adapters.text_adapter_state(index,total)
                    if last_conditioning is None or state != last_state:
                        staged = te_device != 'cpu' and self.device != 'cpu'
                        was_staged=placement.suspend() if staged else False
                        if staged:torch.cuda.empty_cache()
                        try:
                            result = encode_conditioning(encoder,cfg.text_encoder,params,guidance,te_device,
                                getattr(self,"current_model",None),cache_enabled=not adapters.has_text_adapters,
                                reference_images=prefix_images or None,cancelled=lambda:self.cancel_requested)
                        except ValueError as exc:
                            if not prefix_images:raise
                            from api.error_handlers import APIError
                            raise APIError(str(exc),status_code=422,code="iris_reference_invalid") from exc
                        from core.models.iris_3b.vendor.text.base import TextEncoding
                        last_conditioning = tuple(None if value is None else TextEncoding(
                            value.embeddings.detach().to('cpu'),value.mask.detach().to('cpu')) for value in result)
                        last_state = state
                        if was_staged:placement.stage()
                    return last_conditioning
                adapters.set_step(0,int(params['steps']))
                positive,negative,nag_negative,routed_negative,routed_null = conditioning(0,int(params['steps']))
                from core.inference.negative_attention import routing_alpha
                negative_attention=None if routed_negative is None else dict(
                    alpha=routing_alpha(params),negative=routed_negative,null=routed_null)
                placement.stage()
                model.eval()
                def before_step(index,total):
                    adapters.set_step(index,total)
                    if step_callback is not None:step_callback(index,total)
                from core.models.iris_3b.generation_compile import generation_compile
                with generation_compile(model,params,self.device,cancelled=lambda:self.cancel_requested,
                        warn=lambda message,code:add_warning(message,code=code)):
                    pixels = sample(model,cfg,positive,negative,height=height,width=width,
                        steps=int(params['steps']),cfg_scale=float(params['cfg_scale']),seed=seed,
                        device=self.device,sampler=params['sampler'],source=source,mask=mask,
                        strength=float(params['denoising_strength']) if source is not None else 1.,
                        step_callback=progress,before_step=before_step,
                        cancelled=lambda: self.cancel_requested, guidance=guidance,
                        fix_steps=params["img2img_fix_steps"],
                        outpaint_noise_init=params.get("_outpaint_noise_init",False),
                        nag_negative=nag_negative,attention_type=params["attention_type"],
                        schedule_type=params["schedule_type"],control_context=control,
                        conditioning_provider=conditioning if adapters.has_text_adapters else None,
                        spectrum_params=params,forecast_identity=adapters.forecast_identity,style_executor=styles,guide_executor=references,
                        negative_attention=negative_attention)
                    from api.generation_utils import extract_fp8_gemm_info
                    # Adapter teardown restores execution flags before the API records metadata.
                    components['_quantized_gemm_path']=extract_fp8_gemm_info(self)
            return (pixels if params["loop_decode"]=="none" else pixels_to_image(pixels)), seed, 0
        finally:
            encoder.to('cpu')
            model.to('cpu')
            if self.device != 'cpu':
                torch.cuda.empty_cache()

    def _generate_txt2img_iris_3b(self, params, progress_callback=None, step_callback=None):
        return self._iris_3b_generate(params,progress_callback=progress_callback,step_callback=step_callback)

    def _generate_img2img_iris_3b(self, params, init_image, progress_callback=None, step_callback=None):
        cached=None
        if params.get("input_latent_id"):
            from core.models.iris_3b.loop_pixels import load_pixels,invalid
            if init_image is not None:raise invalid("Iris Img2Img requires exactly one image or cached RGB input")
            resolved=self._iris_3b_preflight(params)
            cached=load_pixels(params["input_latent_id"],width=resolved["width"],height=resolved["height"],
                resampling_method=resolved["resampling_method"])
        return self._iris_3b_generate(params,source_image=init_image,source_tensor=cached,
            progress_callback=progress_callback,step_callback=step_callback)

    def _generate_inpaint_iris_3b(self, params, init_image, mask_image, progress_callback=None, step_callback=None):
        return self._iris_3b_generate(params,source_image=init_image,mask_image=mask_image,
            progress_callback=progress_callback,step_callback=step_callback)
