"""Native MOSS image/text preparation for exclusive Hybrid teacher fitting."""
from contextlib import nullcontext
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image,ImageOps
import torch

from .fitting import FitExample,FitPhase,InitializationCancelled,fit_teacher_modules
from .provenance import RECIPE_FIELDS
from .resolution_schedule import (ResolutionSchedule,calibration_identity,exposure_noise,
    initialization_resolutions,resolution_items,resolution_recipe_fields,timestep_generator)
from .spec import digest
from .moss_initialization_io import source_info,validate_source,validate_components,export_initialized_moss


def initialize_loaded_moss(components,source,spec,items,options,progress,cancelled,*,execution_device='cuda'):
    from api.param_defaults import MOSS_IMAGE_OPTIONS
    from core.models.moss_image.conditioning import encode_images,encode_prompts
    from core.models.moss_image.attention import install_attention,select_backend
    from core.models.moss_image.residual_unet import restore_topology
    from core.models.moss_image.execution import KEY,FORMAT,restore as restore_execution
    from core.models.moss_image.runtime import sample_latents
    model,te,vae=(components[key] for key in ('transformer','text_encoder','vae'))
    device=torch.device(execution_device);roots=(model,te,vae)
    if device.type=='cpu' and options['optimizer']=='adamw8bit':
        raise ValueError('MOSS CPU Hybrid initialization requires AdamW')
    if device.type=='cpu' and select_backend(options['attention_backend'],training=True)!='native':
        raise ValueError('MOSS CPU Hybrid initialization requires native attention')
    devices=[(root,next(root.parameters()).device) for root in roots]
    modes=[(module,module.training) for root in roots for module in root.modules()]
    flags=[(parameter,parameter.requires_grad) for root in roots for parameter in root.parameters()]
    absent=object();attributes=[(module,key,module.__dict__.get(key,absent)) for module in model.modules()
        for key in ('_attention_backend','_attention_query_chunk_tokens','_force_dequant')]
    attributes += [(model,key,model.__dict__.get(key,absent)) for key in
        ('_moss_dit_execution','_training_gradient_checkpointing_blocks')]
    checkpointing=model.gradient_checkpointing;attached=False
    dtype=next(model.parameters()).dtype
    latents={};conditioning=[];phases=[];pairs={side:[] for side in initialization_resolutions(options)}
    fit_count=len(items)-options['holdout_count']
    def check():
        if cancelled():raise InitializationCancelled('MOSS Hybrid initialization cancelled')
    def report(stage,completed,total,units):
        check();progress(dict(stage=stage,completed=completed,total=total,units=units))
    def flush():
        if device.type=='cuda':torch.cuda.empty_cache()
    def precision():
        return torch.autocast('cuda',dtype=dtype) if device.type=='cuda' and dtype in (torch.bfloat16,torch.float16) else nullcontext()
    def inputs(value,time,index):
        features,mask=conditioning[index]
        return dict(hidden_states=value,timestep=time,encoder_hidden_states=features.to(device),encoder_attention_mask=mask.to(device))
    def predict(network,args,kwargs):
        with precision():return network(*args,**kwargs).sample
    try:
        with torch.random.fork_rng(devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []):
            torch.random.default_generator.manual_seed(options['seed'])
            if device.type=='cuda':
                with torch.cuda.device(device):torch.cuda.manual_seed(options['seed'])
            info=source_info(source,cancelled=cancelled,progress=lambda n,total:report('source_verification',n,total,'bytes'))
            validate_components(components,info)
            packed=validate_source(model,info,cancelled=cancelled)
            if packed:restore_execution(model,{KEY:json.dumps(dict(format=FORMAT,targets=sorted(packed)))})
            selection=torch.Generator().manual_seed(options['seed'])
            noise_rng=torch.Generator(device=device).manual_seed(options['seed'])
            sigma_rng=timestep_generator(options,device)
            for root in roots:root.to('cpu').eval().requires_grad_(False)
            flush();fingerprints=[];vae.to(device)
            for completed,(side,index,item) in enumerate(resolution_items(items,options)):
                report('encoding_latents',completed,len(items)*len(pairs),'items')
                raw=Path(item['image_path']).read_bytes()
                with Image.open(BytesIO(raw)) as image:
                    image=ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'),(side,side),method=Image.Resampling.LANCZOS)
                    value=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()[None]/127.5-1
                    with torch.no_grad():latents[side,index]=encode_images(vae,value.to(device)).cpu()
                if side==options['resolution']:
                    fingerprints.append(dict(image_sha256=hashlib.sha256(raw).hexdigest(),
                        caption_sha256=hashlib.sha256(item['caption'].encode()).hexdigest(),role='fit' if index<fit_count else 'held_out'))
            vae.to('cpu');flush();te.to(device)
            for index,caption in enumerate([item['caption'] for item in items]+['']):
                report('encoding_captions',index,len(items)+1,'items')
                features,mask=encode_prompts(te,components['tokenizer'],[caption],device=device,
                    max_sequence_length=MOSS_IMAGE_OPTIONS['max_sequence_length'])
                conditioning.append((features.cpu(),mask.cpu()))
            te.to('cpu');flush();model.to(device)
            install_attention(model,options['attention_backend'],training=True)
            if any(phase['kind']=='native_trajectory' for phase in options['phases']):
                current={}
                def capture(module,args,kwargs,output):
                    check();value,time,features,mask=args[:4]
                    positive=conditioning[current['index']][0].to(features)
                    negative=conditioning[-1][0].to(features)
                    if torch.equal(features,positive):index=current['index']
                    elif torch.equal(features,negative):index=len(items)
                    else:raise ValueError('MOSS teacher conditioning was unexpectedly transformed')
                    pairs[current['side']].append(dict(x=value.detach().cpu(),time=time.detach().cpu(),index=index,target=output.sample.detach().cpu()))
                hook=model.register_forward_hook(capture,with_kwargs=True)
                try:
                    for completed,(side,index,_) in enumerate(resolution_items(items[:fit_count],options)):
                        report('teacher_trajectory',completed,fit_count*len(pairs),'prompts');current.update(side=side,index=index)
                        positive,mask=(value.to(device) for value in conditioning[index])
                        negative,negative_mask=(value.to(device) for value in conditioning[-1])
                        with precision():sample_latents(model,deepcopy(components['scheduler']),positive,mask,
                            negative=negative,negative_mask=negative_mask,height=side,width=side,steps=options['teacher_steps'],
                            cfg=options['teacher_cfg'],generator=torch.Generator(device=device).manual_seed(options['seed']+index),
                            uncond_skip_layers=[],slg_layers=[],slg_scale=0.,slg_start=0.,slg_stop=1.,
                            sampler='euler',schedule_type='uniform',cancel_check=check)
                finally:hook.remove()
                if any(not values for values in pairs.values()):raise ValueError('MOSS teacher produced no trajectory targets')
            attached=True;restore_topology(model,spec);model.enable_gradient_checkpointing();model.train()
            def examples(kind):
                schedule=ResolutionSchedule(options)
                while True:
                    check();side=schedule.next()
                    if kind=='data_noising':
                        index=int(torch.randint(fit_count,(1,),generator=selection));latent=latents[side,index].to(device)
                        noise,sigma=exposure_noise(latent,noise_rng,sigma_rng);scale=sigma.reshape(-1,1,1,1)
                        value=(1-scale)*latent+scale*noise
                        if float(torch.rand(1,generator=selection))<options['conditioning_dropout']:index=len(items)
                        yield FitExample((),inputs(value,sigma*1000,index))
                    else:
                        bucket=pairs[side];pair=bucket[int(torch.randint(len(bucket),(1,),generator=selection))]
                        yield FitExample((),inputs(pair['x'].to(device),pair['time'].to(device),pair['index']),pair['target'].to(device))
            for phase in options['phases']:
                phases.append(FitPhase(phase['kind'],phase['updates'],phase['learning_rate'],examples(phase['kind']),phase.get('skip_learning_rate_multiplier')))
            def optimizer(parameters,lr):
                from .moss_initialization_optimizer import create_optimizer
                return create_optimizer(parameters,lr,options)
            fit_teacher_modules(model,phases,predict,optimizer,source_sha256=info['sha256'],
                calibration_sha256=digest(calibration_identity(fingerprints,options)),sample_count=len(items),seed=options['seed'],
                clip_norm=options['clip_norm'],recipe=dict(schema_version=1,settings=dict({key:options[key] for key in RECIPE_FIELDS},**resolution_recipe_fields(options))),
                progress=lambda event:progress(dict(event,stage='fitting',units='updates')),cancelled=cancelled)
            report('saving',0,1,'models')
            return export_initialized_moss(model,source,Path(source).parent/options['output_name'],info,cancelled=cancelled)
    finally:
        for phase in phases:phase.examples.close()
        pairs.clear();latents.clear();conditioning.clear()
        if attached:restore_topology(model,None)
        model.gradient_checkpointing=checkpointing
        for module,key,value in attributes:
            if value is absent:module.__dict__.pop(key,None)
            else:setattr(module,key,value)
        for parameter,requires_grad in flags:parameter.requires_grad_(requires_grad)
        for module,training in modes:module.training=training
        for module,original in devices:module.to(original)
        gc.collect();flush()