"""CPU-only Iris packed export; run with the repository virtualenv."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--format",required=True,choices=("int8","int8_convrot","fp8"))
    parser.add_argument("--text-encoder",type=Path)
    parser.add_argument("--threads",type=int,default=8)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.threads<1:raise ValueError("threads must be positive")
    import torch
    torch.cuda.is_available=lambda:False
    torch.cuda.get_device_capability=lambda *a,**k:(8,9)
    torch.cuda._lazy_init=lambda *a,**k:None
    torch._C._cuda_init=lambda *a,**k:None
    torch.set_num_threads(args.threads)
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"backend"))
    from dataclasses import replace
    from core.models.iris_3b.loader import load_model,save_model
    from core.models.iris_3b.quantization import convert_model
    started=time.perf_counter()
    model,cfg=load_model(args.source,dtype=torch.bfloat16)
    if args.text_encoder:
        if not (args.text_encoder/"config.json").is_file():raise ValueError("text encoder requires config.json")
        cfg.text_encoder=replace(cfg.text_encoder,pretrained=str(args.text_encoder.resolve()))
    def progress(count,path):
        if count%20==0:print(f"Converted {count}: {path}",flush=True)
    report=convert_model(model,args.format,progress_callback=progress)
    if not report["converted"]:raise ValueError("No eligible Iris Linear targets")
    written=Path(save_model(model,cfg,args.output))
    digest=hashlib.sha256()
    with written.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):digest.update(chunk)
    report.update(source=str(args.source.resolve()),output=str(written.resolve()),
        sha256=digest.hexdigest(),output_bytes=written.stat().st_size,
        rotation_dtype="fp32",elapsed_seconds=time.perf_counter()-started,
        cuda_initialized=torch.cuda.is_initialized())
    assert not torch.cuda.is_initialized()
    written.with_suffix(".audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Saved {written}: {report['converted']} layers, {report['output_bytes']} bytes",flush=True)


if __name__=="__main__":main()
