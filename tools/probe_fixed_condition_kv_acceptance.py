"""Real-weight cache OFF/ON acceptance in an explicitly reserved GPU window."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import random
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.probe_fixed_condition_kv import owner_idle


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8")


def images(args, torch):
    from PIL import Image, ImageDraw
    import numpy as np
    from api.param_defaults import image_defaults_for_arch, OUTPAINT_DEFAULTS
    from core.pipeline import DiffusionPipelineManager
    from core.inference.generation_timing import generation_timer
    owner = DiffusionPipelineManager()
    owner.device = "cuda"
    started = time.perf_counter()
    owner.load_model("safetensors", str(args.checkpoint))
    loaded = time.perf_counter()-started
    arch = owner.current_model_info["type"]
    if arch not in {"sdxl","sd15","anima"}: raise ValueError("Image cache architecture required")
    if args.dtype != "auto":
        denoiser = owner.anima_components["transformer"] if arch == "anima" else owner.txt2img_pipeline.unet
        denoiser.to(dtype=getattr(torch,args.dtype))
    modes = args.modes.split(",")
    base = dict(image_defaults_for_arch(arch), prompt="a red fox sitting beside a blue ceramic vase, daylight, detailed illustration",
        negative_prompt="blurry, low quality", width=args.size, height=args.size, seed=713,
        steps=args.steps, cfg_scale=3.0 if arch=="anima" else 5.0, sampler="euler",
        keep_models_hot=True, cross_attention_kv_cache_max_mb=args.budget_mb if args.budget_mb is not None else image_defaults_for_arch(arch)["cross_attention_kv_cache_max_mb"], use_torch_compile=False,
        preview_interval=0, loop_decode="full")
    source=Image.new("RGB",(args.size,args.size),(80,110,130))
    draw=ImageDraw.Draw(source);draw.rectangle((args.size//4,args.size//4,args.size*3//4,args.size*3//4),fill=(190,90,40))
    mask=Image.new("L",source.size,0);ImageDraw.Draw(mask).rectangle((args.size//2,0,args.size,args.size),fill=255)
    records=[]
    def execute(mode,enabled,index,steps):
        owner_idle(args.api_base)
        random.seed(713);np.random.seed(713);torch.manual_seed(713)
        params=dict(base,steps=steps,cross_attention_kv_cache=enabled)
        if mode=="nag":params.update(nag_enable=True,nag_scale=3.,nag_tau=2.5,nag_alpha=.25,nag_negative_prompt="blurry")
        if mode=="negpip":params["prompt"]="(blurry:-1) "+base["prompt"]
        if mode in {"img2img","inpaint"}:params["denoising_strength"]=1.
        if mode=="outpaint":params={**OUTPAINT_DEFAULTS,**params,"canvas_width":args.size,"canvas_height":args.size,"place_x":args.size//4,"place_y":args.size//4,"place_width":args.size//2,"place_height":args.size//2}
        denoiser=owner.anima_components["transformer"] if arch=="anima" else owner.txt2img_pipeline.unet
        vae=owner.anima_components["vae"] if arch=="anima" else owner.txt2img_pipeline.vae
        events=[];latents=[]
        original_forward=denoiser.forward;original_decode=vae.decode
        def forward(*a,**kw):
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record();value=original_forward(*a,**kw);end.record();events.append((begin,end));return value
        def decode(*a,**kw):
            latents.append(a[0].detach().clone());return original_decode(*a,**kw)
        torch.cuda.synchronize();torch.cuda.empty_cache();generation_timer.reset()
        started=time.perf_counter()
        with patch.object(denoiser,"forward",forward),patch.object(vae,"decode",decode):
            if mode=="img2img":value=owner.generate_img2img(params,source)
            elif mode=="inpaint":value=owner.generate_inpaint(params,source,mask)
            elif mode=="outpaint":value=owner.generate_outpaint(params,source.resize((args.size//2,args.size//2)))
            else:value=owner.generate_txt2img(params)
        torch.cuda.synchronize();seconds=time.perf_counter()-started
        image=value[0]
        if not isinstance(image,Image.Image): raise TypeError("Expected decoded image")
        if not latents:raise RuntimeError("No pre-decode latent captured")
        latent=latents[-1].float().cpu()
        if not torch.isfinite(latent).all():raise RuntimeError("Non-finite final latent")
        name=f"{mode}-{index}-{'on' if enabled else 'off'}"
        image.save(args.output/(name+".png"))
        actual=params.get("cross_attention_kv_cache_actual")
        if enabled and (not actual or not actual.get("applied")):raise RuntimeError("No cross-K/V reuse: "+repr(actual))
        if enabled and actual["retained_bytes"]!=0:raise RuntimeError("Cache retained after request")
        row=dict(mode=mode,enabled=enabled,index=index,steps=steps,seconds=seconds,
            forward_event_ms=sum(a.elapsed_time(b) for a,b in events),forwards=len(events),
            phases=generation_timer.phases_dict(),peaks=generation_timer.peak_vram_dict(),
            cache=actual,image=name+".png",image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            latent_shape=list(latent.shape),latent_dtype=str(latents[-1].dtype))
        if arch!="anima" and owner.original_processors is not None:raise RuntimeError("Processors were not restored")
        return row,latent,np.asarray(image).copy()
    try:
        execute("txt2img",False,"warmup",2)
        for mode in modes:
            count=4 if mode=="txt2img" else 2
            order=(False,True,True,False)[:count]
            reference=None
            for index,enabled in enumerate(order):
                print("IMAGE_CASE",arch,mode,index,enabled,flush=True)
                row,latent,pixels=execute(mode,enabled,index,args.steps if mode=="txt2img" else 4)
                if reference is None:reference=(latent,pixels)
                difference=(latent-reference[0]).abs()
                row.update(max_abs_error=difference.max().item(),mean_abs_error=difference.mean().item(),pixels_identical=bool(np.array_equal(pixels,reference[1])))
                torch.testing.assert_close(latent,reference[0],rtol=2e-3,atol=2e-3)
                records.append(row)
                write(args.output/"receipt.json",dict(architecture=arch,checkpoint=args.checkpoint.name,load_seconds=loaded,
                    instrumented=True,rng_control="Python/NumPy/Torch reset per request, including VAE posterior",size=args.size,records=records,complete=False))
        summary={}
        for mode in modes:
            cells=[r for r in records if r["mode"]==mode]
            summary[mode]={"off_seconds":statistics.median(r["seconds"] for r in cells if not r["enabled"]),
                "on_seconds":statistics.median(r["seconds"] for r in cells if r["enabled"])}
        write(args.output/"receipt.json",dict(architecture=arch,checkpoint=args.checkpoint.name,load_seconds=loaded,
            instrumented=True,rng_control="Python/NumPy/Torch reset per request, including VAE posterior",size=args.size,records=records,summary=summary,complete=True))
    finally:
        owner.release_gpu_memory("fixed KV GPU acceptance complete")
        del owner;gc.collect();torch.cuda.empty_cache()


def yue(args,torch):
    from core.models.yue2.loader import load_yue2_from_path
    from core.models.yue2.vendor.nar import CachedNAR,Chunk,song_chunks
    from core.models.yue2.vendor.protocol import SongRequest,token_prefixes
    from core.models.yue2.components import ar_modules,nar_modules
    from core.models.yue2.pipeline import move
    started=time.perf_counter();components=load_yue2_from_path(str(args.checkpoint));model=components["transformer"]
    load_seconds=time.perf_counter()-started
    tokens=token_prefixes(SongRequest(style="gentle acoustic piano",lyrics="",cot="off"),components["tokenizer"])
    original_chunk=song_chunks(tokens,list(range(32)),713)[0]
    prefix,noise=original_chunk.ar_tokens,original_chunk.noise
    rows=[]
    for restricted in (0,len(prefix)//2):
        reference=None
        for index,enabled in enumerate((False,True,True,False)):
            owner_idle(args.api_base);model.to("cpu");gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            started=time.perf_counter();move(ar_modules(model),"cuda");move((model.vae2llm,model.latent_pos_embed),"cuda")
            chunk=Chunk(prefix,noise,restricted)
            engine=CachedNAR(model,chunk,cache_condition=enabled)
            try:
                if enabled:engine.offload_ar()
                move(nar_modules(model),"cuda");torch.cuda.synchronize();prepared=time.perf_counter()-started
                begin=time.perf_counter();latent=engine.solve(steps=32);torch.cuda.synchronize();solve=time.perf_counter()-begin
                total=time.perf_counter()-started
                if reference is None:reference=latent
                error=(latent-reference).abs()
                torch.testing.assert_close(latent,reference,atol=2e-3,rtol=2e-3)
                if not torch.isfinite(latent).all():raise RuntimeError("Non-finite YuE2 latent")
                row=dict(restricted=restricted,index=index,enabled=enabled,preparation_seconds=prepared,
                    solve_seconds=solve,total_seconds=total,max_abs_error=error.max().item(),mean_abs_error=error.mean().item(),
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                    cache_before_release=engine.cache_metrics.receipt(),latent_shape=list(latent.shape))
            finally:engine.close()
            row["cache_after_release"]=engine.cache_metrics.receipt();rows.append(row)
            write(args.output/"receipt.json",dict(architecture="yue2",checkpoint=args.checkpoint.name,load_seconds=load_seconds,records=rows,complete=False))
            print("YUE_CASE",restricted,index,enabled,round(total,3),flush=True)
    model.to("cpu")
    write(args.output/"receipt.json",dict(architecture="yue2",checkpoint=args.checkpoint.name,load_seconds=load_seconds,records=rows,complete=True,
        scope="Real dense NAR weights with protocol-built fixed synthetic codec tokens/noise; excludes autoregressive sampling, audio VAE decode and music-quality acceptance",prefix_tokens=len(prefix),frames=len(noise)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-gpu",action="store_true")
    parser.add_argument("--kind",choices=("image","yue2"),required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--modes",default="txt2img,img2img,inpaint,outpaint,nag,negpip")
    parser.add_argument("--budget-mb",type=int)
    parser.add_argument("--size",type=int,default=512)
    parser.add_argument("--steps",type=int,default=16)
    parser.add_argument("--dtype",choices=("auto","float16","bfloat16"),default="auto")
    parser.add_argument("--api-base",default="http://127.0.0.1:8000/api/v1")
    args=parser.parse_args()
    if not args.allow_gpu:parser.error("Requires explicit --allow-gpu")
    if not args.checkpoint.is_file():parser.error("Existing checkpoint required")
    if not 4<=args.steps<=50 or not 256<=args.size<=1024 or args.size%64:parser.error("Bounded size/steps required")
    if args.budget_mb is not None and not 1<=args.budget_mb<=4096:parser.error("budget-mb must be 1..4096")
    owner_idle(args.api_base)
    sys.path.insert(0,str(ROOT/"backend"))
    import torch
    if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4);torch.manual_seed(713)
    import api.routes
    args.output.mkdir(parents=True,exist_ok=True)
    (images if args.kind=="image" else yue)(args,torch)
    owner_idle(args.api_base)


if __name__=="__main__":main()
