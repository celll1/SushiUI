"""Bounded physical ConvRot launch/dispatch/gradient probe; never controls training."""
from __future__ import annotations
import argparse
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen

SHAPES = [(m,k,n) for m in (4127,16508) for k,n in ((3072,3072),(3072,16384),(8192,3072))]
SHAPES += [(m,k,n) for m in (1024,4096) for k,n in ((2048,2048),(2048,8192),(8192,2048))]
SHAPES += [(m,1024,1024) for m in (1,31)]


def save(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--describe',action='store_true')
    args=parser.parse_args()
    if args.describe:
        print(json.dumps(dict(shapes=SHAPES,arms=['native_old','native_shared','triton6','triton10'],
            warm_repeats=3,forced_added_launches=48,training='three-block LoRA, two-block ring, all backward modes, checkpoint, three real updates',
            first_use='observed first invocation per shape/arm; prior JIT cache reuse possible'),indent=2));return
    if args.output is None: parser.error('--output is required')
    with urlopen('http://127.0.0.1:8000/api/v1/training/active',timeout=30) as response:
        assert not json.load(response)['is_running'],'Production must be stopped by the owner before this probe'
    args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'backend'))
    import torch
    import triton
    import comfy_kitchen as ck
    from comfy_kitchen.registry import registry
    from comfy_kitchen.backends.triton import quantization as kernels
    from core.models.common import convrot_gemm as gemm
    from core.models.common.convrot_int8_linear import ConvRotInt8Linear
    from core.models.common import quantized_frozen_training as training
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(713)
    report=dict(complete=False,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                protocol=dict(seed=713,repeats=3,tf32=False,first_use='observed first invocation per shape/arm; prior JIT cache reuse possible'),
                matrix=[],forced=[],training=[],compile={},progress='starting')
    receipt=args.output/'receipt.json'
    def progress(stage):
        report['progress']=stage;save(receipt,report);print(stage,flush=True)
    def fingerprint(tensor):
        value=tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return hashlib.sha256(value).hexdigest()
    def config(tuner):
        best=getattr(tuner,'best_config',None)
        return list(gemm._config_spec(best)) if best is not None else None
    def clocks():
        try:
            return subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,temperature.gpu,power.draw,memory.used','--format=csv,noheader,nounits'],text=True).strip()
        except (OSError,subprocess.CalledProcessError): return 'unavailable'
    @contextlib.contextmanager
    def arm_scope(arm):
        with registry.use_backend('triton' if arm.startswith('triton') else 'cuda'):
            yield ck.int8_linear if arm in ('native_old','triton6') else gemm.int8_linear
    def measure(fn, inner):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter();first=fn();torch.cuda.synchronize()
        first_seconds=time.perf_counter()-begin;first_peak=torch.cuda.max_memory_allocated();del first
        deadline=time.perf_counter()+.1
        while time.perf_counter()<deadline:
            for _ in range(8):fn()
            torch.cuda.synchronize()
        rows=[]
        result=None
        for repeat in range(3):
            if result is not None: del result
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
            base_allocated=torch.cuda.memory_allocated();base_reserved=torch.cuda.memory_reserved()
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            begin=time.perf_counter();start.record()
            for _ in range(inner): result=fn()
            end.record();torch.cuda.synchronize()
            rows.append(dict(wall_seconds=(time.perf_counter()-begin)/inner,
                cuda_ms=start.elapsed_time(end)/inner,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                base_allocated=base_allocated,base_reserved=base_reserved,incremental_allocated=torch.cuda.max_memory_allocated()-base_allocated))
        return result.detach().cpu(),dict(first_seconds=first_seconds,first_peak=first_peak,samples=rows,
            median_seconds=statistics.median(r['wall_seconds'] for r in rows))
    def matrix():
        for index,(m,k,n) in enumerate(SHAPES):
            progress(f'matrix {index+1}/{len(SHAPES)} M{m} K{k} N{n}')
            torch.manual_seed(713+index)
            x=torch.randn(m,k,device='cuda',dtype=torch.bfloat16)*.1
            weight=torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
            scale=torch.rand(n,device='cuda',dtype=torch.float32)*.001+.0001
            outputs={};records=[]
            order=['triton6','native_old','native_shared','triton10'] if index%2==0 else ['triton6','triton10','native_shared','native_old']
            for arm in order:
                with torch.no_grad(),arm_scope(arm) as linear:
                    fn=lambda:linear(x,weight,scale,out_dtype=x.dtype,convrot=True,convrot_groupsize=256)
                    outputs[arm],timing=measure(fn,100 if m<1024 else 20)
                    kwargs=dict(x=x,weight=weight,weight_scale=scale,bias=None,out_dtype=x.dtype,
                                convrot=True,convrot_groupsize=256,input_act=None)
                    selected=registry.get_implementation('int8_linear',kwargs=kwargs)
                    tuner=(kernels._int8_matmul_dequant_per_row_kernel if arm=='triton6' else
                           gemm._expanded_tuners(kernels)[1] if arm=='triton10' else None)
                    records.append(dict(arm=arm,backend=selected.__module__,config=config(tuner),clocks=clocks(),**timing))
            assert torch.equal(outputs['triton6'],outputs['triton10']),'Expanded Triton changed output'
            assert torch.equal(outputs['native_old'],outputs['native_shared']),'Native dispatch changed output'
            native=outputs['native_old'].float();reference=outputs['triton6'].float()
            delta=native-reference
            raw_records=[]
            with torch.no_grad():
                h=kernels._build_hadamard(256,device=x.device,dtype=x.dtype)
                codes,scales=kernels.triton_quantize_rowwise(kernels._rotate_activation(x,h,256))
                out=torch.empty(m,n,device=x.device,dtype=x.dtype)
                for arm,tuner in (('triton6',kernels._int8_matmul_dequant_per_row_kernel),('triton10',gemm._expanded_tuners(kernels)[1])):
                    def raw():
                        def grid(meta):return (triton.cdiv(m,meta['block_m'])*triton.cdiv(n,meta['block_n']),)
                        tuner[grid](a_ptr=codes,b_ptr=weight,c_ptr=out,a_scale_ptr=scales,b_scale_ptr=scale,bias_ptr=x,
                            m=m,n=n,k=k,stride_am=codes.stride(0),stride_ak=codes.stride(1),stride_bk=weight.stride(1),stride_bn=weight.stride(0),
                            stride_cm=n,stride_cn=1,has_bias=False)
                        return out
                    actual,timing=measure(raw,100 if m<1024 else 20)
                    assert torch.equal(actual,outputs['triton6'])
                    raw_records.append(dict(arm=arm,config=config(tuner),**timing))
            report['matrix'].append(dict(m=m,k=k,n=n,records=records,raw_gemm_records=raw_records,triton_exact=True,native_exact=True,
                cross_backend_max_abs=delta.abs().max().item(),cross_backend_relative_l2=(delta.norm()/reference.norm().clamp_min(1e-30)).item()))
            save(receipt,report)
            del outputs,x,weight,scale,native,reference,delta,fn,linear,h,codes,scales,out,raw,actual,kwargs
            gc.collect();torch.cuda.empty_cache()
    def forced():
        progress('forced added configs: scale/bias/output dtype correctness')
        m,n,k=31,65,256
        torch.manual_seed(913)
        a=torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
        b=torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
        sa=torch.rand(m,1,device='cuda')*.01+.001
        integer=a.cpu().int() @ b.cpu().int().T
        for per_row in (False,True):
            source=getattr(kernels,gemm._KERNEL_NAMES[int(per_row)]).fn
            sb=torch.rand(n if per_row else 1,device='cuda')*.01+.001
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for has_bias in (False,True):
                    bias=torch.randn(n,device='cuda',dtype=dtype) if has_bias else None
                    reference=None
                    for spec in (gemm.CONFIG_SPECS[0],*gemm.CONFIG_SPECS[6:]):
                        bm,bn,bk,stages,warps=spec
                        out=torch.empty(m,n,device='cuda',dtype=dtype)
                        source[(triton.cdiv(m,bm)*triton.cdiv(n,bn),)](
                            a_ptr=a,b_ptr=b,c_ptr=out,a_scale_ptr=sa,b_scale_ptr=sb,bias_ptr=bias if bias is not None else a,
                            m=m,n=n,k=k,stride_am=k,stride_ak=1,stride_bk=1,stride_bn=k,stride_cm=n,stride_cn=1,
                            has_bias=has_bias,block_m=bm,block_n=bn,block_k=bk,group_size_m=8,num_stages=stages,num_warps=warps)
                        actual=out.cpu()
                        if reference is None: reference=actual;continue
                        assert torch.equal(actual,reference),(per_row,dtype,has_bias,spec)
                        expected=integer.float()*(sa.cpu()*sb.cpu().reshape(1,-1))
                        if bias is not None: expected+=bias.cpu().float()
                        torch.testing.assert_close(actual.float(),expected,rtol=.008 if dtype==torch.bfloat16 else .001 if dtype==torch.float16 else 2e-5,
                                                   atol=.02 if dtype==torch.bfloat16 else .003 if dtype==torch.float16 else 2e-5)
                        report['forced'].append(dict(per_row=per_row,dtype=str(dtype),bias=has_bias,config=list(spec),exact=True))
        assert len(report['forced'])==48
    def train():
        from torch.utils.checkpoint import checkpoint
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__();self.base=ConvRotInt8Linear(3072,3072,False,torch.bfloat16,convrot_groupsize=256,marker_numel=1,device='cuda')
                self.base.weight.random_(-8,9);self.base.weight_scale.fill_(.003);self.base.comfy_quant.zero_()
                self.down=torch.nn.Linear(3072,8,bias=False,device='cuda');self.up=torch.nn.Linear(8,3072,bias=False,device='cuda')
                torch.nn.init.normal_(self.up.weight,std=.01)
            def forward(self,x): return x+.1*torch.tanh(self.base(x)+self.up(self.down(x.float())).to(x.dtype))
        class Model(torch.nn.Module):
            def __init__(self): super().__init__();self.blocks=torch.nn.ModuleList([Block(),Block(),Block()])
            def forward(self,x):
                for block in self.blocks: x=checkpoint(block,x,use_reentrant=False)
                return x
        def trial(mode,arm):
            torch.manual_seed(1713);model=Model();cache=None
            frozen_before={name:fingerprint(buf) for name,buf in model.named_buffers()}
            if mode=='transient': assert training.enable_frozen_training_fused(model)==3
            elif mode=='cached': assert training.enable_frozen_training_cached_backward(model,dtype=torch.bfloat16)[0]==3
            else:
                count,limit,cache=training.enable_frozen_training_prefetch_backward(model,dtype=torch.bfloat16,cache_blocks=2,prefetch_depth=1,block_groups=('blocks',))
                assert count==3
            x=torch.randn(1,4127,3072,device='cuda',dtype=torch.bfloat16,requires_grad=True)*.1;x=x.detach().requires_grad_(True)
            target=torch.randn_like(x)*.1
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
            initial={name:value.detach().clone() for name,value in model.named_parameters()}
            original=gemm.int8_linear
            losses=[];first_grads=None;pred=None
            with arm_scope(arm):
                try:
                    if arm in ('triton6','native_old'): gemm.int8_linear=ck.int8_linear
                    def step(record):
                        nonlocal first_grads,pred
                        opt.zero_grad(set_to_none=True);x.grad=None
                        prediction=model(x);loss=(prediction.float()-target.float()).square().mean();loss.backward()
                        if record and first_grads is None:
                            first_grads=[value.grad.detach().clone() for value in model.parameters()]+[x.grad.detach().clone()];pred=prediction.detach().clone()
                        opt.step();return loss.detach()
                    deadline=time.perf_counter()+.2
                    while time.perf_counter()<deadline:
                        step(False);torch.cuda.synchronize()
                    with torch.no_grad():
                        for name,value in model.named_parameters():value.copy_(initial[name])
                    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
                    for _ in range(3): losses.append(step(True))
                    torch.cuda.synchronize();seconds=(time.perf_counter()-begin)/3
                finally: gemm.int8_linear=original
            assert all(math.isfinite(value.item()) for value in losses)
            assert all(torch.isfinite(value).all() for value in first_grads)
            assert any(not torch.equal(value,initial[name]) for name,value in model.named_parameters())
            assert all(fingerprint(dict(model.named_buffers())[name])==digest for name,digest in frozen_before.items())
            assert not any('backward_weight' in name for name in model.state_dict())
            result=dict(mode=mode,arm=arm,seconds=seconds,losses=[v.item() for v in losses],
                parameters=[fingerprint(v) for v in model.parameters()],gradients=[fingerprint(v) for v in first_grads],
                prediction=fingerprint(pred),frozen_unchanged=True,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                ring_limit_bytes=cache.resident_limit_bytes if cache else None)
            if cache is not None:
                cache.stream.synchronize();assert len(cache.resident_blocks)<=2
            return result
        for mode in ('transient','cached','prefetch'):
            progress('training '+mode)
            results={}
            for arm in ('native_old','native_shared','triton6','triton10'):
                results[arm]=trial(mode,arm);gc.collect();torch.cuda.empty_cache()
            for old,new in (('native_old','native_shared'),('triton6','triton10')):
                for key in ('parameters','gradients','prediction','losses'):assert results[old][key]==results[new][key],(mode,key)
            report['training'].extend(results.values());save(receipt,report)
    def compile_check():
        progress('CUDA Inductor custom-op smoke')
        x=torch.randn(2,256,device='cuda',dtype=torch.bfloat16)
        weight=torch.randint(-127,128,(32,256),device='cuda',dtype=torch.int8);scale=torch.ones(32,device='cuda')*.001
        def fn(value):return gemm.int8_linear(value,weight,scale,convrot=True)+value[:,:32]
        with torch.no_grad(),registry.use_backend('triton'):
            expected=fn(x)
            compiled=torch.compile(fn,fullgraph=True,options={'triton.cudagraphs':False})
            actual=compiled(x);assert torch.equal(actual,expected)
        torch._dynamo.reset();report['compile']=dict(exact=True,cudagraphs=False)
    try:
        progress('matrix starting')
        matrix();forced();train();compile_check()
        progress('release')
        from comfy_kitchen.tensor import int8_utils
        from comfy_kitchen.backends import cuda
        int8_utils._HADAMARD_CACHE.clear();cuda._cublas_workspaces.clear()
        if gemm._TUNERS:
            assert all(getattr(tuner,'nargs',None) is None for tuner in gemm._TUNERS)
        torch.cuda.synchronize();gc.collect()
        clear=getattr(torch._C,'_cuda_clearCublasWorkspaces',None)
        if clear: clear()
        torch.cuda.empty_cache()
        report.update(complete=True,progress='complete',released_allocated=torch.cuda.memory_allocated(),released_reserved=torch.cuda.memory_reserved())
        assert report['released_allocated']==report['released_reserved']==0,report
        save(receipt,report);print('GPU_ACCEPTANCE_COMPLETE',flush=True)
    except BaseException as exc:
        report.update(complete=False,error=f'{type(exc).__name__}: {exc}')
        save(receipt,report);(args.output/'failure.log').write_text(traceback.format_exc(),encoding='utf-8');raise


if __name__=='__main__': main()
