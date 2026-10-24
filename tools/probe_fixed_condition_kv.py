"""Bounded fixed-condition cache microbench; no weights download or server mutation."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
import urllib.request
from unittest.mock import patch


def owner_idle(api_base):
    state = {}
    for key, endpoint in (("training", "training/active"), ("generation", "generation/status")):
        with urllib.request.urlopen(f"{api_base.rstrip('/')}/{endpoint}", timeout=10) as response:
            state[key] = json.load(response)
    if state["training"].get("is_running") is not False or state["generation"].get("status") != "idle":
        raise RuntimeError("Owner backend is busy or state is unknown; GPU probe refused")
    return state


def image_pair(torch, name, model, projection, call, args):
    from core.inference.fixed_kv_cache import fixed_kv_scope
    result, outputs = {}, {}
    for enabled in (False, True):
        if args.device == "cuda":
            owner_idle(args.api_base)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        scope = fixed_kv_scope(args.budget_mb * 2**20) if enabled else nullcontext(None)
        with torch.no_grad(), scope as cache, patch.object(projection, "forward", wraps=projection.forward) as count:
            started = time.perf_counter()
            first = call()
            if args.device == "cuda": torch.cuda.synchronize()
            cold = time.perf_counter() - started
            started = time.perf_counter()
            for _ in range(args.repeats):
                last = call()
            if args.device == "cuda": torch.cuda.synchronize()
            warm = (time.perf_counter() - started) / args.repeats
            outputs[enabled] = (first.float().cpu(), last.float().cpu())
            metrics = cache.metrics.receipt() if cache is not None else None
            result["on" if enabled else "off"] = dict(cold_ms=cold*1000, warm_ms=warm*1000,
                projection_calls=count.call_count, cache_before_release=metrics,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device == "cuda" else None)
        if cache is not None:
            result["on"]["cache_after_release"] = cache.metrics.receipt()
    tolerance = {"float32": 1e-5, "float16": 2e-3, "bfloat16": 2e-2}[args.dtype]
    for before, after in zip(outputs[False], outputs[True]):
        torch.testing.assert_close(after, before, atol=tolerance, rtol=tolerance)
        if not torch.isfinite(after).all(): raise RuntimeError(f"Non-finite {name} output")
    result["max_abs_error"] = max((a-b).abs().max().item() for a,b in zip(outputs[False], outputs[True]))
    if result["on"]["projection_calls"] != 1 or result["off"]["projection_calls"] != args.repeats+1:
        raise RuntimeError(f"{name} did not reuse fixed projections")
    return result


def yue_pair(torch, args):
    from core.models.yue2.vendor.modeling_yue2 import YuE2Config, YuE2ForCausalLM
    from core.models.yue2.vendor.nar import CachedNAR, Chunk
    model = YuE2ForCausalLM(YuE2Config(hidden_size=32,num_hidden_layers=2,num_attention_heads=4,
        num_key_value_heads=2,head_dim=8,intermediate_size=48,vocab_size=32,
        max_position_embeddings=64,max_latent_frames=32)).eval().to(device=args.device,dtype=getattr(torch,args.dtype))
    chunk = Chunk([1,2,3],torch.randn(8,64))
    outputs, result = {}, {}
    for enabled in (False, True):
        if args.device == "cuda":
            owner_idle(args.api_base)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        engine = CachedNAR(model,chunk,cache_condition=enabled)
        try:
            if args.device == "cuda": torch.cuda.synchronize()
            preparation = time.perf_counter()-started
            state = chunk.noise.to(device=args.device,dtype=getattr(torch,args.dtype))
            started = time.perf_counter()
            first = engine.velocity(state,.3)
            if args.device == "cuda": torch.cuda.synchronize()
            cold = time.perf_counter()-started
            started = time.perf_counter()
            for _ in range(args.repeats): last = engine.velocity(state,.3)
            if args.device == "cuda": torch.cuda.synchronize()
            warm = (time.perf_counter()-started)/args.repeats
            outputs[enabled] = (first.float().cpu(),last.float().cpu())
            result["on" if enabled else "off"] = dict(preparation_ms=preparation*1000,
                cold_ms=cold*1000,warm_ms=warm*1000,cache_before_release=engine.cache_metrics.receipt(),
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device == "cuda" else None)
        finally:
            engine.close()
        result["on" if enabled else "off"]["cache_after_release"] = engine.cache_metrics.receipt()
    tolerance = {"float32":1e-5,"float16":2e-3,"bfloat16":2e-2}[args.dtype]
    for before,after in zip(outputs[False],outputs[True]):
        torch.testing.assert_close(after,before,atol=tolerance,rtol=tolerance)
        if not torch.isfinite(after).all(): raise RuntimeError("Non-finite YuE2 output")
    result["max_abs_error"] = max((a-b).abs().max().item() for a,b in zip(outputs[False],outputs[True]))
    if result["on"]["cache_before_release"]["calls"]["prefill"] != 1 or result["off"]["cache_before_release"]["calls"]["prefill"] != args.repeats+1:
        raise RuntimeError("YuE2 prefix execution count mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--allow-gpu",action="store_true")
    parser.add_argument("--dtype",choices=("float32","float16","bfloat16"),default="float32")
    parser.add_argument("--repeats",type=int,default=8)
    parser.add_argument("--budget-mb",type=int,default=64)
    parser.add_argument("--api-base",default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100 or not 1 <= args.budget_mb <= 4096:
        parser.error("repeats must be 1..100 and budget-mb 1..4096")
    if args.device == "cuda":
        if not args.allow_gpu: parser.error("CUDA requires --allow-gpu and an idle owner backend")
        owner_idle(args.api_base)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"backend"))
    import torch
    if args.device == "cpu":
        torch.cuda.get_device_capability = lambda *a,**k:(8,9)
        torch.cuda._lazy_init = lambda *a,**k:None
        torch._C._cuda_init = lambda *a,**k:None
    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(2)
    torch.manual_seed(713)
    import api.routes  # Preserve the production import order.
    from diffusers.models.attention_processor import Attention
    from core.inference.attention_processors import UnifiedAttnProcessor
    from core.models.anima.anima_models import Attention as AnimaAttention
    from core.models.anima.anima_attention import AttentionParams
    dtype = getattr(torch,args.dtype)
    receipt = dict(kind="tiny_fixed_condition_microbench",device=args.device,dtype=args.dtype,
        torch_version=torch.__version__,repeats=args.repeats,seed=713,
        measured_scope="Tiny attention/NAR only; excludes official weights, VAE, text encoder and staging",
        counter_overhead="SD/Anima forward-call counter included equally in OFF/ON; no hooks",cases={})
    for name,context_dim,head_dim in (("sd15",768,40),("sdxl",2048,64)):
        model = Attention(query_dim=2*head_dim,cross_attention_dim=context_dim,heads=2,dim_head=head_dim).eval().to(device=args.device,dtype=dtype)
        model.set_processor(UnifiedAttnProcessor())
        query = torch.randn(2,64,2*head_dim,device=args.device,dtype=dtype)
        context = torch.randn(2,77,context_dim,device=args.device,dtype=dtype)
        receipt["cases"][name] = image_pair(torch,name,model,model.to_k,
            lambda:model(query,encoder_hidden_states=context),args)
    model = AnimaAttention(128,256,2,64).eval().to(device=args.device,dtype=dtype)
    query = torch.randn(1,64,128,device=args.device,dtype=dtype)
    context = torch.randn(1,128,256,device=args.device,dtype=dtype)
    attn_params = AttentionParams.create_attention_params("native",False)
    receipt["cases"]["anima"] = image_pair(torch,"anima",model,model.k_proj,
        lambda:model(query,attn_params,context=context),args)
    receipt["cases"]["yue2"] = yue_pair(torch,args)
    if args.device == "cpu":
        if torch.cuda.is_initialized(): raise RuntimeError("CPU probe initialized CUDA")
        receipt["cuda_initialized"] = False
    else:
        owner_idle(args.api_base)
        receipt["gpu"] = torch.cuda.get_device_name()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"cases":list(receipt["cases"]),"device":args.device,"passed":True}))


if __name__ == "__main__":
    main()
