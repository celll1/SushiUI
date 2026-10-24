"""Bounded GPU dispatch/launch comparison; no model weights or training changes."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'backend')]
from tools.probe_fixed_condition_kv import owner_idle

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-gpu',action='store_true')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--api-base',default='http://127.0.0.1:8000/api/v1')
    args=p.parse_args()
    if not args.allow_gpu:p.error('Reserved GPU authorization required')
    owner_idle(args.api_base);args.output.mkdir(parents=True,exist_ok=False)
    import gc,torch
    from core.inference.pointwise import modulate,gated_residual,fusion_scope
    def inline(x,scale,shift,gate):
        return x+gate*(x*(1+scale)+shift)
    def shared(x,scale,shift,gate):
        return gated_residual(x,gate,modulate(x,scale,shift))
    rows=[]
    for batch,h in ((1,32),(2,32),(1,64),(2,64)):
        owner_idle(args.api_base)
        x=torch.randn(batch,1,h,h,2048,device='cuda',dtype=torch.bfloat16)
        scale=torch.randn(batch,1,1,1,2048,device='cuda',dtype=torch.bfloat16);shift=scale*.5;gate=scale*.1
        inputs=(x,scale,shift,gate)
        with torch.no_grad():
            expected=inline(*inputs)
            for stage,variants in (('before_compile',('inline','shared')),('after_compile',('inline','shared','compiled'))):
                if stage=='after_compile':
                    record={};start=time.perf_counter()
                    with fusion_scope(record):
                        value=shared(*inputs);torch.cuda.synchronize()
                    rows.append(dict(stage='compile_first_use',batch=batch,grid=h,seconds=time.perf_counter()-start,record=record))
                for repeat in range(3):
                    for variant in variants if repeat%2==0 else reversed(variants):
                        function=inline if variant=='inline' else shared;record={}
                        with fusion_scope(record if variant=='compiled' else None):
                            for _ in range(10):value=function(*inputs)
                            torch.cuda.synchronize();start=time.perf_counter()
                            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                            for _ in range(100):value=function(*inputs)
                            b.record();torch.cuda.synchronize();seconds=time.perf_counter()-start
                        torch.testing.assert_close(value,expected,atol=0,rtol=0)
                        rows.append(dict(stage=stage,variant=variant,batch=batch,grid=h,repeat=repeat,iterations=100,
                            wall_seconds=seconds,cuda_milliseconds=a.elapsed_time(b),record=record,max_error=0.))
        del x,scale,shift,gate,inputs,expected,value
    torch.cuda.synchronize();clear=getattr(torch._C,'_cuda_clearCublasWorkspaces',None)
    if callable(clear):clear()
    gc.collect();torch.cuda.empty_cache()
    receipt=dict(complete=True,gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,rows=rows,
        released_allocated_bytes=torch.cuda.memory_allocated(),released_reserved_bytes=torch.cuda.memory_reserved())
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    assert receipt['released_allocated_bytes']==0
    print('POINTWISE_MICRO_PASS',len(rows),flush=True)

if __name__=='__main__':main()
