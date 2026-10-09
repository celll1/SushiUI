"""Native Iris RGB preparation for transactional hybrid teacher fitting."""
import gc
import hashlib
from pathlib import Path

from PIL import Image, ImageOps
import numpy as np
import torch

from .fitting import FitExample, FitPhase, InitializationCancelled, fit_teacher_modules
from .provenance import RECIPE_FIELDS
from .spec import digest


def initialize_loaded_iris(components, source, spec, items, options, progress, cancelled):
    from core.models.iris_3b.attention import install_attention
    from core.models.iris_3b.residual_unet import restore_topology
    from core.models.iris_3b.runtime import sample,IrisCancelled
    from core.models.iris_3b.vendor.flow.transport import RectifiedFlow
    from core.models.iris_3b.vendor.text.base import TextEncoding
    from .iris_initialized_export import export_initialized_iris

    model, encoder, cfg = (components[key] for key in ("transformer", "text_encoder", "config"))
    decoder = encoder.decoder
    roots = (model, decoder)
    devices = [(root, next(root.parameters()).device) for root in roots]
    modes = [(module, module.training) for root in roots for module in root.modules()]
    flags = [(parameter, parameter.requires_grad) for root in roots for parameter in root.parameters()]
    original_encoder_device = encoder.device
    absent = object()
    names = ("forward", "config", "activation_checkpointing")
    attributes = [(module,name,module.__dict__.get(name,absent)) for module in model.modules() for name in names]
    pixels, conditioning, pairs, phases = [], [], [], []
    fit_count = len(items)-options["holdout_count"]
    device = next(model.parameters()).device
    if device.type == "cpu" and torch.cuda.is_available():
        device = torch.device("cuda")
    dtype = next(parameter.dtype for parameter in model.parameters() if parameter.dtype in (torch.float32,torch.float16,torch.bfloat16))
    flow = RectifiedFlow(cfg.flow,tokens=(options["resolution"]//cfg.model.patch_size)**2)

    def check_cancel():
        if cancelled():
            raise InitializationCancelled("Iris hybrid initialization cancelled")

    def report(stage,completed,total,units):
        check_cancel()
        progress(dict(stage=stage,completed=completed,total=total,units=units))

    def predict(network,args,kwargs):
        return network(*args,**kwargs).x

    def condition(index):
        encoded = conditioning[index]
        return TextEncoding(encoded.embeddings.to(device=device,dtype=dtype),encoded.mask.to(device))

    def inputs(x,time,index):
        encoded = condition(index)
        return (x,time,encoded.embeddings),dict(y_mask=encoded.mask)

    try:
        rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(options["seed"])
            source_hash = hashlib.sha256()
            completed = 0
            with Path(source).open("rb") as stream:
                while chunk := stream.read(8*1024*1024):
                    source_hash.update(chunk)
                    completed += len(chunk)
                    report("source_verification",completed,Path(source).stat().st_size,"bytes")
            selection = torch.Generator().manual_seed(options["seed"])
            noise_rng = torch.Generator(device=device).manual_seed(options["seed"])
            for root in roots:
                root.eval().requires_grad_(False)
            fingerprints = []
            for index,item in enumerate(items):
                report("encoding_pixels",index,len(items),"items")
                fingerprint = hashlib.sha256()
                with Path(item["image_path"]).open("rb") as stream:
                    while chunk := stream.read(8*1024*1024):
                        check_cancel()
                        fingerprint.update(chunk)
                with Image.open(item["image_path"]) as image:
                    image=ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"),
                        (options["resolution"],options["resolution"]),method=Image.Resampling.LANCZOS)
                    pixels.append(torch.from_numpy(np.array(image,copy=True)).permute(2,0,1).unsqueeze(0).float()/127.5-1.)
                fingerprints.append(dict(image_sha256=fingerprint.hexdigest(),
                    caption_sha256=hashlib.sha256(item["caption"].encode("utf-8")).hexdigest(),
                    role="fit" if index<fit_count else "held_out"))
            model.to("cpu")
            decoder.to(device)
            encoder.device=device
            for index,caption in enumerate([item["caption"] for item in items]+[""]):
                report("encoding_captions",index,len(items)+1,"items")
                with torch.no_grad():
                    encoded=encoder.encode([caption])
                conditioning.append(TextEncoding(encoded.embeddings.detach().cpu(),encoded.mask.detach().cpu()))
            decoder.to("cpu")
            encoder.device=torch.device("cpu")
            model.to(device)
            install_attention(model,options["attention_backend"])
            if any(phase["kind"]=="native_trajectory" for phase in options["phases"]):
                def capture(module,args,kwargs,output):
                    check_cancel()
                    pairs.append(FitExample(tuple(value.detach().cpu() for value in args[:3]),
                        dict(y_mask=kwargs["y_mask"].detach().cpu()),output.x.detach().cpu()))
                hook=model.register_forward_hook(capture,with_kwargs=True)
                try:
                    for index in range(fit_count):
                        report("teacher_trajectory",index,fit_count,"prompts")
                        try:
                            sample(model,cfg,condition(index),condition(len(items)),height=options["resolution"],
                                width=options["resolution"],steps=options["teacher_steps"],cfg_scale=options["teacher_cfg"],
                                seed=options["seed"]+index,device=device,sampler="dpmpp_2m",cancelled=cancelled)
                        except IrisCancelled as exc:
                            raise InitializationCancelled("Iris teacher trajectory cancelled") from exc
                finally:
                    hook.remove()
                if not pairs:
                    raise ValueError("Iris teacher trajectory produced no velocity targets")
            restore_topology(model,spec)
            model.activation_checkpointing="full"
            model.train()

            def examples(kind):
                while True:
                    check_cancel()
                    if kind=="data_noising":
                        index=int(torch.randint(fit_count,(1,),generator=selection))
                        clean=pixels[index].to(device=device,dtype=dtype)
                        noise=torch.randn(clean.shape,device=device,dtype=dtype,generator=noise_rng)
                        density=torch.sigmoid(torch.randn(1,device=device,generator=noise_rng))
                        grid=(density*cfg.flow.num_train_timesteps).long().clamp(max=cfg.flow.num_train_timesteps-1)
                        noisy,time=flow.schedule.add_noise(clean,noise,grid)
                        if float(torch.rand(1,generator=selection))<options["conditioning_dropout"]:
                            index=len(items)
                        args,kwargs=inputs(noisy,time,index)
                        yield FitExample(args,kwargs)
                    else:
                        pair=pairs[int(torch.randint(len(pairs),(1,),generator=selection))]
                        yield FitExample(tuple(value.to(device) for value in pair.args),
                            {key:value.to(device) for key,value in pair.kwargs.items()},pair.target.to(device))

            for phase in options["phases"]:
                phases.append(FitPhase(phase["kind"],phase["updates"],phase["learning_rate"],examples(phase["kind"])))

            def optimizer(parameters,lr):
                if options["optimizer"]=="adamw8bit":
                    import bitsandbytes as bnb
                    result=bnb.optim.AdamW8bit(parameters,lr=lr,weight_decay=options["weight_decay"])
                else:
                    result=torch.optim.AdamW(parameters,lr=lr,weight_decay=options["weight_decay"])
                if options["stochastic_rounding"]:
                    from core.training.optimizers.stochastic_rounding import attach_stochastic_rounding
                    if not attach_stochastic_rounding(result):
                        raise ValueError("Initialization optimizer cannot enable stochastic rounding")
                return result

            fit_teacher_modules(model,phases,predict,optimizer,source_sha256=source_hash.hexdigest(),
                calibration_sha256=digest(dict(items=fingerprints,resolution=options["resolution"])),
                sample_count=len(items),seed=options["seed"],clip_norm=options["clip_norm"],
                recipe=dict(schema_version=1,settings={key:options[key] for key in RECIPE_FIELDS}),
                progress=lambda event:progress(dict(event,stage="fitting",units="updates")),cancelled=cancelled)
            report("saving",0,1,"models")
            return export_initialized_iris(model,cfg,source,options["output_name"],cancelled=cancelled)
    finally:
        for phase in phases:
            phase.examples.close()
        phases.clear();pairs.clear();pixels.clear();conditioning.clear()
        restore_topology(model,None)
        for module,name,value in attributes:
            if value is absent:
                module.__dict__.pop(name,None)
            else:
                setattr(module,name,value)
        for parameter,flag in flags:
            parameter.requires_grad_(flag)
        for module,mode in modes:
            module.training=mode
        for root,original in devices:
            root.to(original)
        encoder.device=original_encoder_device
        gc.collect()
        if device.type=="cuda":
            torch.cuda.empty_cache()
