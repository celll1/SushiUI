"""Standalone official-weight Iris depth/restoration GPU acceptance receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from probe_iris_3b_gpu import owner_state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=("depth","restoration"),required=True)
    parser.add_argument("--package",required=True)
    parser.add_argument("--image",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/"backend"))
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    before=owner_state()
    import torch
    import numpy as np
    from PIL import Image
    import api.routes
    from api.param_defaults import IRIS_DOWNSTREAM_DEFAULTS as defaults
    from core.models.iris_3b.downstream import DownstreamModel
    from core.models.iris_3b.vendor.downstream.restoration import fit_budget
    if not torch.cuda.is_available():raise RuntimeError("CUDA is required")
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    with Image.open(args.image) as source:source=source.convert("RGB")
    source_hash=hashlib.sha256(Path(args.image).read_bytes()).hexdigest()
    image=source if args.task=="depth" else fit_budget(source,defaults["input_short_side"],defaults["input_long_side"])
    events=[];raw=[]
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    print(f"Loading official {args.task} package on CPU",flush=True)
    runner=DownstreamModel(args.package,args.task,device="cuda")
    loaded=time.monotonic()
    def check_raw(module,inputs,result):
        value=result if args.task=="depth" else result.x
        value=value.detach().float()
        if not torch.isfinite(value).all().item():raise RuntimeError("Nonfinite raw model prediction")
        raw.append(dict(shape=list(value.shape),dtype=str(result.dtype if args.task=="depth" else result.x.dtype),
            minimum=value.min().item(),maximum=value.max().item()))
    hook=runner.predictor.model.register_forward_hook(check_raw)
    def progress(step,total):
        owner_state()
        events.append((step,total))
        print(f"{args.task} forward {step}/{total}, elapsed={time.monotonic()-loaded:.2f}s",flush=True)
    try:
        owner_state()
        options=dict(attention_type=defaults["attention_type"],progress=progress)
        result=runner.depth(image,max_side=defaults["max_side"],**options) if args.task=="depth" else runner.restore(
            image,scale=defaults["scale"],color_fix=defaults["color_fix"],**options)
        torch.cuda.synchronize()
        finished=time.monotonic()
        result.image.save(output/"image.png")
        depth_stats=None
        if result.relative_log_depth is not None:
            array=result.relative_log_depth.astype(np.float32)
            np.save(output/"depth.npy",array,allow_pickle=False)
            depth_stats=dict(shape=list(array.shape),dtype=str(array.dtype),minimum=float(array.min()),
                maximum=float(array.max()),percentiles=np.percentile(array,[2,50,98]).tolist())
        receipt=dict(scope="standalone production downstream runtime with official weights; no live API/UI or controlled benchmark",
            implementation=os.environ.get("IRIS_PROBE_COMMIT"),task=args.task,package=str(Path(args.package).resolve()),
            source_image=str(Path(args.image).resolve()),source_sha256=source_hash,source_size=list(source.size),
            effective_input_size=list(image.size),output_size=list(result.image.size),parameters=dict(defaults,task=args.task),
            torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
            load_seconds=loaded-started,inference_seconds=finished-loaded,raw_predictions=raw,
            progress=events,depth=depth_stats,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),allocated_after_inference_bytes=torch.cuda.memory_allocated(),
            reserved_after_inference_bytes=torch.cuda.memory_reserved(),image_sha256=hashlib.sha256((output/"image.png").read_bytes()).hexdigest(),
            owner_before=before,owner_after=owner_state())
        if result.relative_log_depth is not None:receipt["depth_sha256"]=hashlib.sha256((output/"depth.npy").read_bytes()).hexdigest()
    finally:
        hook.remove()
        runner.predictor.to("cpu")
        del runner
        torch.cuda.empty_cache()
    receipt['allocated_after_cleanup_bytes']=torch.cuda.memory_allocated()
    receipt['reserved_after_cleanup_bytes']=torch.cuda.memory_reserved()
    (output/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":main()
