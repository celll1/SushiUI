"""Bounded official MOSS generation through the production backend, without server mutations."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request


def owner_state():
    result={}
    for name,path in (('generation','generation/status'),('training','training/active')):
        with urllib.request.urlopen('http://127.0.0.1:8000/api/v1/'+path,timeout=15) as response:
            result[name]=json.load(response)
    if result['training'].get('is_running') or result['generation'].get('status') not in ('idle','completed','error','cancelled'):
        raise RuntimeError('Owner backend became busy; stop this standalone probe')
    return result


def create_owner(device):
    from core.pipeline import DiffusionPipelineManager
    owner=DiffusionPipelineManager()
    owner.device=device
    owner.cancel_requested=False
    return owner


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile',action='store_true',help='Enable existing MOSS block compilation for an explicit profiling run')
    parser.add_argument('--keep-models-hot',action='store_true',help='Use existing guarded resident-component policy')
    parser.add_argument('--profile-cuda-events',action='store_true',help='Record request-local CUDA event timings; adds completion-time collection overhead')
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--size',type=int,required=True)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--lora',type=Path)
    parser.add_argument('--control',type=Path)
    parser.add_argument('--control-image',type=Path)
    parser.add_argument('--blocks-to-swap',type=int)
    parser.add_argument('--block-swap-ring-size',type=int)
    parser.add_argument('--pinned-memory',action='store_true')
    parser.add_argument('--reference-receipt',type=Path)
    parser.add_argument('--attention-type')
    parser.add_argument('--sampler');parser.add_argument('--schedule-type');parser.add_argument('--ancestral-seed',type=int)
    parser.add_argument('--cfg-schedule-type')
    for key in ('cfg-scale','cfg-schedule-min','cfg-schedule-max','cfg-schedule-power','cfg-rescale-snr-alpha','dynamic-threshold-percentile','dynamic-threshold-mimic-scale'):
        parser.add_argument('--'+key,type=float)
    parser.add_argument('--nag-enable',action='store_true')
    parser.add_argument('--nag-negative-prompt')
    for key in ('nag-scale','nag-tau','nag-alpha','nag-sigma-end'):parser.add_argument('--'+key,type=float)
    parser.add_argument('--spectrum-enable',action='store_true')
    parser.add_argument('--fbcache-enable',action='store_true')
    parser.add_argument('--spectrum-feature-mode',choices=['output','block'])
    for key in ('spectrum-m','spectrum-warmup-steps','spectrum-window-size','spectrum-cache-branch','spectrum-max-cache','fbcache-warmup-steps','fbcache-cache-branch'):
        parser.add_argument('--'+key,type=int)
    for key in ('spectrum-w','spectrum-w-decay','spectrum-delta-cap','spectrum-lam','spectrum-flex-window','spectrum-tail','fbcache-threshold'):
        parser.add_argument('--'+key,type=float)
    args=parser.parse_args()
    if bool(args.control)!=bool(args.control_image):raise ValueError('Supply both Control artifact and condition image')
    reference=json.loads(args.reference_receipt.read_text(encoding='utf-8')) if args.reference_receipt else None
    if reference is not None:
        for key,value in dict(prompt=args.prompt,seed=args.seed,steps=args.steps,size=args.size).items():
            if reference.get(key)!=value:raise ValueError('Reference recipe mismatch: '+key)
        if args.lora or args.control or reference.get('lora') or reference.get('actual',{}).get('controls'):
            raise ValueError('Reference hash comparison currently requires an unadapted base')
    before=owner_state()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    from core.model_loader import ModelLoader
    from api.param_defaults import image_defaults_for_arch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    free,total=torch.cuda.mem_get_info()
    if free<24*1024**3:raise RuntimeError('Probe requires at least24 GiB currently free')
    output=args.output.resolve()
    if output.exists():raise FileExistsError('Use a fresh probe output directory')
    output.mkdir(parents=True)
    owner=create_owner('cuda')
    loaded_at=time.monotonic()
    components=ModelLoader.load_from_diffusers(args.checkpoint,device='cpu',torch_dtype=torch.bfloat16)
    load_seconds=time.monotonic()-loaded_at
    owner._install_moss_image(components,model_id='standalone-probe',source_type='diffusers',source=args.checkpoint)
    records=[]
    def progress(step,steps,*rest):
        owner_state()
        records.append(dict(step=step,total=steps,allocated=torch.cuda.memory_allocated()))
        print(f'step {step}/{steps}',flush=True)
    params=image_defaults_for_arch('moss_image')
    params.update(prompt=args.prompt,width=args.size,height=args.size,steps=args.steps,seed=args.seed)
    if args.compile:params['use_torch_compile']=True
    if args.keep_models_hot:params['keep_models_hot']=True
    if args.blocks_to_swap is not None:params.update(enable_block_swap=True,blocks_to_swap=args.blocks_to_swap)
    if args.block_swap_ring_size is not None:params['block_swap_ring_size']=args.block_swap_ring_size
    if args.pinned_memory:params['use_pinned_memory']=True
    if args.attention_type is not None:params['attention_type']=args.attention_type
    if args.sampler is not None:params['sampler']=args.sampler
    if args.schedule_type is not None:params['schedule_type']=args.schedule_type
    if args.ancestral_seed is not None:params['ancestral_seed']=args.ancestral_seed
    for key in ('cfg_scale','cfg_schedule_type','cfg_schedule_min','cfg_schedule_max','cfg_schedule_power','cfg_rescale_snr_alpha','dynamic_threshold_percentile','dynamic_threshold_mimic_scale'):
        value=getattr(args,key)
        if value is not None:params[key]=value
    if args.nag_enable:params['nag_enable']=True
    for key in ('nag_scale','nag_tau','nag_alpha','nag_sigma_end','nag_negative_prompt'):
        value=getattr(args,key)
        if value is not None:params[key]=value
    from core.models.moss_image.inference_cache import KEYS
    for key in KEYS:
        value=getattr(args,key)
        if value is not None:params[key]=value
    if args.lora:params['loras']=[dict(path=str(args.lora.resolve()),strength=1.)]
    if args.control:
        from PIL import Image
        from api.param_defaults import CONTROLNET_ITEM_DEFAULTS
        config={**CONTROLNET_ITEM_DEFAULTS,'model_path':str(args.control.resolve()),'is_lllite':True,'enable_preprocessor':False}
        params['controlnets']=[config]
        with Image.open(args.control_image) as image:condition=image.convert('RGB').copy()
        params['controlnet_images']=[dict(config,image=condition)]
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    try:
        from core.attention.observed import begin_generation,observed_backends
        begin_generation(1)
        from core.models.moss_image.performance import cuda_event_profile
        with cuda_event_profile(args.profile_cuda_events):
            images,seed,ancestral=owner._generate_txt2img_moss_image(params,progress_callback=progress)
        torch.cuda.synchronize()
        generation_seconds=time.monotonic()-started
        paths=[]
        save_started=time.monotonic()
        for index,image in enumerate(images):
            path=output/f'image_{index:02d}.png'
            image.save(path)
            paths.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),width=image.width,height=image.height))
        image_save_seconds=time.monotonic()-save_started
        reference_match=None
        if reference is not None:
            if reference.get('provenance')!=components.get('provenance'):raise ValueError('Reference model provenance differs')
            for key in ('options','cfg_scale','sampler'):
                old=reference.get('actual',{}).get(key)
                if key=='options':
                    from core.models.moss_image.options import normalize_options
                    old=normalize_options(old)
                if old!=params['moss_image_actual'].get(key):raise ValueError('Reference effective recipe differs: '+key)
            reference_match=paths==reference.get('images')
            if not reference_match:raise RuntimeError('Official streamed image does not match reference PNG hashes')
        receipt=dict(scope='official packed DiT+Qwen TE production MOSS mixin standalone GPU generation; not live REST/UI',
            provenance=components.get('provenance'),prompt=args.prompt,seed=seed,ancestral_seed=ancestral,
            model_type=ModelLoader.detect_model_type(args.checkpoint),steps=args.steps,size=args.size,
            actual=params.get('moss_image_actual'),observed_attention_backends=observed_backends(1),images=paths,progress=records,reference_png_hashes_match=reference_match,
            lora=None if args.lora is None else args.lora.name,
            topology_restored=getattr(components['transformer'],'_residual_unet_spec',None) is None,
            structural_modules_restored=not hasattr(components['transformer'],'rewiring_preservation'),
            load_seconds=load_seconds,generation_seconds=generation_seconds,image_save_seconds=image_save_seconds,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            device=torch.cuda.get_device_name(),torch_version=torch.__version__,owner_before=before,owner_after=owner_state())
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2))
        print(json.dumps(receipt),flush=True)
    finally:
        for key in ('transformer','text_encoder','vae'):
            components[key].to('cpu')
        del components
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
