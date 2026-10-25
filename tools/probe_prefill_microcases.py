"""Synthetic input-key and decode cleanup checks; CPU unless --execute is given."""
import argparse
import gc
import json
from pathlib import Path
import sys
import threading


def check(torch,device,folder):
    from PIL import Image
    from core.training.encoder_reuse import stage_vae_input,_pixel_digest,_UploadedInputFingerprint
    from core.training.prefill_images import decoded_prefill_images
    rows=[]
    for layout in ('nchw','channels_last'):
        host=torch.arange(3*16*24,dtype=torch.float32).reshape(1,3,16,24)
        if layout=='channels_last':host=host.contiguous(memory_format=torch.channels_last)
        uploaded,fingerprint=stage_vae_input(host,device=device,dtype=torch.float32,cache_key=True)
        if device.type=='cpu':
            uploaded=uploaded.clone();fingerprint=_UploadedInputFingerprint(uploaded,_pixel_digest(host))
        assert fingerprint.for_pixels(uploaded)==_pixel_digest(uploaded)
        assert fingerprint.for_pixels(uploaded.unsqueeze(2))==_pixel_digest(uploaded.unsqueeze(2))
        assert fingerprint.for_pixels(uploaded.clone()) is None
        assert fingerprint.for_pixels(uploaded.transpose(2,3)) is None
        uploaded.add_(1);assert fingerprint.for_pixels(uploaded) is None
        del uploaded;gc.collect();assert fingerprint.source() is None
        rows.append(dict(case=layout,exact=True,mutation_fallback=True,weak_release=True))
    host=torch.randn(1,3,8,8)
    for target,dtype in ((torch.device('cpu'),torch.float32),(device,torch.bfloat16)):
        value,fingerprint=stage_vae_input(host,device=target,dtype=dtype,cache_key=True)
        assert fingerprint is None
        torch.testing.assert_close(value,host.to(device=target,dtype=dtype),rtol=0,atol=0)
        rows.append(dict(case='fallback_'+str(target)+'_'+str(dtype),exact=True))
    image_path=folder/'synthetic.png';image=Image.new('RGB',(32,24),'white');image.save(image_path);image.close()
    items=[({'image_path':str(image_path)},None),({'image_path':str(folder/'missing.png')},None)]
    with decoded_prefill_images(items,enabled=True,loader=Image.open) as stream:
        next(stream)
        try:next(stream)
        except FileNotFoundError:pass
        else:raise AssertionError('Ordered error was lost')
    with decoded_prefill_images(items[:1]*2,enabled=True,loader=Image.open) as stream:next(stream)
    assert not any(thread.name.startswith('prefill-image') for thread in threading.enumerate())
    rows.append(dict(case='decode_failure_early_close',exact=True,threads_released=True))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Fresh output required')
    if args.execute:
        from run_prefill_gpu_batch import ensure_idle
        ensure_idle()
    import torch
    if not args.execute:
        torch.cuda.is_available=lambda:False;torch.cuda.get_device_capability=lambda *a,**k:(8,9)
        torch.cuda._lazy_init=lambda *a,**k:None;torch._C._cuda_init=lambda *a,**k:None
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'backend'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rows=check(torch,torch.device('cuda:0' if args.execute else 'cpu'),args.output.parent)
    gc.collect()
    result=dict(complete=True,execute=args.execute,cases=rows,synthetic=True)
    if args.execute:
        torch.cuda.synchronize();torch.cuda.empty_cache()
        result.update(allocated_after=torch.cuda.memory_allocated(),reserved_after=torch.cuda.memory_reserved())
        assert result['allocated_after']==result['reserved_after']==0
    else:assert not torch.cuda.is_initialized()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('PREFILL_MICROCASES_COMPLETE',len(rows),args.execute)


if __name__=='__main__':main()
