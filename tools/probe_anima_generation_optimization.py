"""Reserved-GPU real-weight comparison of independently selectable optimizations."""
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'backend')]
from tools.probe_anima_run185_profile import generation_dependencies,companion_options,header,telemetry,write
from tools.probe_fixed_condition_kv import owner_idle

VARIANTS={
    'baseline':(False,False,False), 'cfg':(True,False,False),
    'fusion':(False,True,False), 'allocator':(False,False,True), 'combined':(True,True,True)}

def run(args,torch):
    import numpy as np
    from PIL import Image
    defaults,Manager,timer,begin,observed,validate=generation_dependencies()
    owner=Manager();owner.device='cuda'
    options=companion_options(args.companion)
    owner.load_model('safetensors',str(args.checkpoint),**options)
    model=owner.anima_components['transformer'];model.to(dtype=torch.bfloat16)
    assert not model.training
    actual=getattr(model,'_residual_unet_spec',None)
    saved=header(args.checkpoint).get('__metadata__',{})
    if args.model=='run185':
        assert actual==validate(json.loads(saved['sushi.rewire.spec']))
        assert actual['regions'][0]['start_block']==6 and actual['regions'][0]['end_block']==22
        assert actual['multiscale_regions']==[dict(region='middle',width=256)]
    else:assert actual is None
    vae=owner.anima_components['vae']
    receipt=dict(complete=False,model=args.model,checkpoint=args.checkpoint.name,topology=actual,
        torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),dtypes=dict(Counter(str(p.dtype) for p in model.parameters())),
        variants=VARIANTS,records=[],warmups=[],lifecycle=[])
    write(args.output/'receipt.json',receipt)
    references={};sequence=0
    if args.reuse_matrix:
        previous=json.loads(args.reuse_matrix.read_text(encoding='utf-8'))
        assert previous['complete'] and previous['model']==args.model and previous['topology']==actual
        assert previous['checkpoint']==args.checkpoint.name and len(previous['records'])==45
        assert all(sum(r['size']==size and r['variant']==variant for r in previous['records'])==3
            for size in (512,1024,1536) for variant in VARIANTS)
        import os
        receipt['records']=previous['records']
        for row in receipt['records']:
            if 'image' in row:row['image']=os.path.relpath(args.reuse_matrix.parent/row['image'],args.output)
        receipt['warmups']=previous['warmups']
        receipt['matrix_source']=dict(receipt=args.reuse_matrix.name,
            sha256=hashlib.sha256(args.reuse_matrix.read_bytes()).hexdigest(),
            reason='All 45 timed numerical checks passed; repeat release lifecycle after fixing cancellation exception ownership')

    def generate(size,variant,mode='txt2img',steps=16,label='timed'):
        nonlocal sequence
        owner_idle(args.api_base)
        random.seed(713);np.random.seed(713);torch.manual_seed(713)
        values=VARIANTS[variant]
        params=dict(defaults('anima'),width=size,height=size,steps=steps,seed=713,cfg_scale=3.,sampler='euler',
            prompt='a red fox sitting beside a blue ceramic vase, daylight, detailed illustration',negative_prompt='blurry, low quality',
            keep_models_hot=True,cross_attention_kv_cache=True,cross_attention_kv_cache_max_mb=512,
            use_torch_compile=False,attention_type='flash',preview_interval=0,
            anima_cfg_batch=values[0],anima_fuse_pointwise=values[1],anima_reuse_allocator=values[2])
        captured=[];original=vae.decode
        def decode(*a,**kw):
            captured.append(a[0].detach().clone());return original(*a,**kw)
        begin(time.time_ns());timer.reset();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started=time.perf_counter()
        with patch.object(vae,'decode',decode):
            if mode=='txt2img':image,_,_=owner.generate_txt2img(params)
            else:
                source=Image.new('RGB',(size,size),(127,90,55));params['denoising_strength']=.75
                if mode=='img2img':image,_,_=owner.generate_img2img(params,init_image=source)
                else:
                    mask=Image.new('L',(size,size),0)
                    import PIL.ImageDraw
                    PIL.ImageDraw.Draw(mask).rectangle((size//4,size//4,size*3//4,size*3//4),fill=255)
                    image,_,_=owner.generate_inpaint(params,init_image=source,mask_image=mask)
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
        assert captured
        latent=captured[-1].float().cpu();assert torch.isfinite(latent).all()
        pixels=np.array(image).astype(np.float32);image_hash=hashlib.sha256(image.tobytes()).hexdigest()
        key=(mode,size,steps);reference=references.setdefault(key,(latent,pixels,image_hash))
        delta=latent-reference[0];pixel_delta=pixels-reference[1]
        row=dict(label=label,mode=mode,size=size,steps=steps,variant=variant,seconds=elapsed,
            phases=timer.phases_dict(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            allocated_after_bytes=torch.cuda.memory_allocated(),reserved_after_bytes=torch.cuda.memory_reserved(),
            max_abs_error=delta.abs().max().item(),relative_l2=delta.norm().item()/max(reference[0].norm().item(),1e-12),
            pixel_rmse=float(np.sqrt(np.mean(pixel_delta**2))),pixels_identical=image_hash==reference[2],image_sha256=image_hash,
            cfg=params.get('anima_cfg_batch_actual'),fusion=params.get('anima_fusion_actual'),allocator=params.get('anima_allocator_actual'),
            cache=params.get('cross_attention_kv_cache_actual'),observed_backends=observed(),telemetry=telemetry())
        assert 'flash' in row['observed_backends']
        assert row['cache']['retained_bytes']==0 and row['cache']['applied']
        if values[0]:assert row['cfg']['applied'],row['cfg']
        if values[1]:assert row['fusion']['applied'] and not row['fusion'].get('failed'),row['fusion']
        if not values[0]:
            torch.testing.assert_close(latent,reference[0],atol=0,rtol=0)
            assert row['pixels_identical']
        if label=='timed' or mode!='txt2img':
            name=f'{sequence:03d}-{mode}-{size}-{variant}.png';image.save(args.output/name);row['image']=name
        sequence+=1
        print('ROW',args.model,mode,size,variant,round(elapsed,4),'error',row['max_abs_error'],flush=True)
        return row
    try:
        if not args.reuse_matrix:
            for size in (512,1024,1536):
                for variant in VARIANTS:
                    receipt['warmups'].append(generate(size,variant,label='first-use'))
                    write(args.output/'receipt.json',receipt)
                for repeat in range(3):
                    order=list(VARIANTS) if repeat%2==0 else list(reversed(VARIANTS))
                    for variant in order:
                        # Set up each variant's own hot allocator state outside timing.
                        torch.cuda.empty_cache()
                        receipt['warmups'].append(generate(size,variant,steps=2,label='steady-state-setup'))
                        receipt['records'].append(generate(size,variant))
                        write(args.output/'receipt.json',receipt)
        else:
            for size in (512,1536):
                receipt['warmups'].append(generate(size,'fusion',steps=2,label='release-fusion-control'))
        for mode in ('img2img','inpaint'):
            for variant in ('baseline','combined'):
                receipt['lifecycle'].append(generate(512,variant,mode,steps=4))
        # A cancelled forward must clear resident components and the fusion scope.
        from core.models.anima import anima_pipeline_ops as ops
        from core.inference.pointwise import _ACTIVE
        def cancel():
            raise RuntimeError('owned cancellation probe')
        with patch.object(ops,'raise_if_cancelled',cancel):
            try:generate(512,'combined',steps=4,label='cancel')
            except RuntimeError as error:assert 'owned cancellation probe' in str(error)
            else:raise AssertionError('Cancellation did not escape')
        assert not owner._keep_hot['resident'] and _ACTIVE.get() is None
        assert all(p.device.type=='cpu' for component in owner.anima_components.values() if hasattr(component,'parameters') for p in component.parameters())
        receipt['cancel_cleared_residency']=True
        receipt['lifecycle'].append(generate(512,'combined',steps=4,label='after-cancel'))
        receipt['complete']=True
    finally:
        release=owner.release_gpu_memory('generation optimization GPU handoff')
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        receipt['release']=release
        if torch.cuda.memory_allocated():
            holders=[]
            for value in gc.get_objects():
                try:
                    if not isinstance(value,torch.Tensor) or not value.is_cuda or type(value).__name__=='FakeTensor':continue
                    names=[]
                    for ref in gc.get_referrers(value):
                        if isinstance(ref,dict):names.extend(str(k) for k,v in list(ref.items()) if v is value)
                    holders.append(dict(shape=list(value.shape),dtype=str(value.dtype),bytes=value.numel()*value.element_size(),references=names[:20]))
                except (RuntimeError,TypeError):continue
            del value
            receipt['release_live_tensors']=holders
            print('RELEASE_LIVE_TENSORS',holders,flush=True)
        receipt['release_allocated_bytes']=torch.cuda.memory_allocated()
        receipt['release_reserved_bytes']=torch.cuda.memory_reserved()
        write(args.output/'receipt.json',receipt)
    assert receipt['release_allocated_bytes']==0,receipt['release_allocated_bytes']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allow-gpu',action='store_true');p.add_argument('--model',choices=['native','run185'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--companion',type=Path,required=True)
    p.add_argument('--reuse-matrix',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--api-base',default='http://127.0.0.1:8000/api/v1')
    args=p.parse_args()
    if not args.allow_gpu:p.error('Explicit reserved GPU authorization required')
    owner_idle(args.api_base)
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    run(args,torch)

if __name__=='__main__':main()
