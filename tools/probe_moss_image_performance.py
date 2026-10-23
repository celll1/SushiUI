"""Bounded same-owner MOSS comparisons; refuses a busy production backend."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case',choices=['native','events','flash','sol','hot','dequant','fbcache','compile','fused','fused_hot','flash_fused_hot','sol_fused_hot'],required=True)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--size',type=int,required=True)
    parser.add_argument('--repeats',type=int,required=True)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    if min(args.steps,args.size,args.repeats)<1 or args.repeats>3:raise ValueError('Use bounded positive dimensions and 1..3 repeats')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    from probe_moss_image_gpu import owner_state,create_owner
    before=owner_state()
    import torch
    from core.model_loader import ModelLoader
    from api.param_defaults import image_defaults_for_arch
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.moss_image.performance import cuda_event_profile
    from core.models.moss_image.generation_residency import evict
    from core.attention.observed import begin_generation,observed_backends
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    free,total=torch.cuda.mem_get_info()
    if free<24*1024**3:raise RuntimeError('At least 24 GiB free is required')
    output=args.output.resolve()
    if output.exists():raise FileExistsError('Use a fresh output directory')
    output.mkdir(parents=True)
    owner=create_owner('cuda')
    started=time.perf_counter()
    components=ModelLoader.load_from_diffusers(args.checkpoint,device='cpu',torch_dtype=torch.bfloat16)
    load_seconds=time.perf_counter()-started
    owner._install_moss_image(components,model_id='moss-performance-probe',source_type='diffusers',source=args.checkpoint)
    convrot={name:[m for m in components[name].modules() if isinstance(m,ConvRotInt8Linear)] for name in ('transformer','text_encoder','vae')}
    if args.case=='dequant':
        for modules in convrot.values():
            for module in modules:module._force_dequant=True
    rows=[]
    try:
        for repeat in range(args.repeats):
            owner_state()
            params=image_defaults_for_arch('moss_image')
            params.update(prompt=args.prompt,width=args.size,height=args.size,steps=args.steps,seed=args.seed,
                sampler='euler',schedule_type='uniform',cfg_scale=3.0,enable_block_swap=False,
                spectrum_enable=False,fbcache_enable=False,use_torch_compile=args.case=='compile',
                keep_models_hot=args.case in ('hot','fused_hot','flash_fused_hot','sol_fused_hot'),attention_type='flash' if args.case in ('flash','flash_fused_hot') else 'normal')
            if 'fused' in args.case:params['moss_image_options']={'fuse_qkv':True}
            if args.case in ('sol','sol_fused_hot'):params['sparse_attention']=json.dumps(dict(method='sol',tau=.5,min_tokens=64,failure_policy='error'))
            if args.case=='fbcache':params.update(fbcache_enable=True,fbcache_threshold=.12,fbcache_warmup_steps=2)
            progress=[]
            def callback(step,total,*rest):
                owner_state()
                progress.append(dict(step=step,total=total,allocated=torch.cuda.memory_allocated()))
                print(f'{args.case} repeat {repeat} step {step}/{total}',flush=True)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            begin_generation(repeat+1)
            at=time.perf_counter()
            with cuda_event_profile(args.case=='events'):
                images,seed,ancestral=owner._generate_txt2img_moss_image(params,progress_callback=callback)
            torch.cuda.synchronize();seconds=time.perf_counter()-at
            saved=[];at=time.perf_counter()
            for index,image in enumerate(images):
                path=output/f'repeat_{repeat:02d}_{index:02d}.png';image.save(path)
                saved.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),size=list(image.size)))
            row=dict(repeat=repeat,generation_seconds=seconds,image_save_seconds=time.perf_counter()-at,
                seed=seed,ancestral_seed=ancestral,images=saved,actual=params.get('moss_image_actual'),
                sparse_actual=params.get('sparse_attention_actual'),backends=observed_backends(repeat+1),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),progress=progress)
            if args.case in ('sol','sol_fused_hot') and not row.get('sparse_actual',{}).get('calls',{}).get('sparse:sol'):
                raise RuntimeError('Requested Sol benchmark did not execute a shared sparse call')
            if 'fused' in args.case and not row['actual'].get('qkv_fusion',{}).get('applied'):
                raise RuntimeError('Requested QKV fusion benchmark was not applied')
            if not row['actual'].get('qkv_fusion',{}).get('closed',True):
                raise RuntimeError('Request QKV fusion buffers were not released')
            rows.append(row)
            receipt=dict(format='moss-performance-gpu-v1',guard_base_url='http://127.0.0.1:8000/api/v1/',case=args.case,complete=len(rows)==args.repeats,
                prompt=args.prompt,seed=args.seed,steps=args.steps,size=args.size,load_seconds=load_seconds,
                provenance=components.get('provenance'),convrot_layers={k:len(v) for k,v in convrot.items()},
                device=torch.cuda.get_device_name(),torch=torch.__version__,runs=rows,owner_before=before)
            (output/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            print(f'REPEAT_COMPLETE {args.case} {repeat} {seconds:.3f}s',flush=True)
        owner_state()
    finally:
        evict(owner)
        for name in ('transformer','text_encoder','vae'):components[name].to('cpu')
        del owner,components
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
