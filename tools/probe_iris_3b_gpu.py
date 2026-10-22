"""Bounded, standalone real-weight Iris GPU generation receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request


def owner_state():
    results = {}
    for key, endpoint in (("generation", "generation/status"), ("training", "training/active")):
        with urllib.request.urlopen(f"http://127.0.0.1:8000/api/v1/{endpoint}", timeout=10) as response:
            results[key] = json.load(response)
    if results["generation"]["status"] != "idle" or results["training"]["is_running"]:
        raise RuntimeError("Owner backend is busy; skip standalone GPU probe")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=14)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100 or not 16 <= args.size <= 1024 or args.size % 16:
        parser.error("Probe requires 1..100 steps and a 16-aligned size in 16..1024")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "backend"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    before = owner_state()
    import torch
    import api.routes  # Establish the production API module namespace.
    from core.models.iris_3b.loader import load_components
    from core.pipeline_backends.iris_3b import Iris3BMixin
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    instance = Iris3BMixin()
    instance.device = "cuda"
    instance.cancel_requested = False
    print("Loading actual checkpoint and local Qwen3-VL encoder", flush=True)
    instance.iris_3b_components = load_components(args.checkpoint)
    loaded = time.monotonic()
    steps = []
    def progress(index, total, clean, *_):
        owner_state()
        if not torch.isfinite(clean).all().item():
            raise RuntimeError("Non-finite model preview")
        steps.append(index)
        print(f"step {index + 1}/{total} elapsed={time.monotonic()-loaded:.2f}s", flush=True)
    params = {"width": args.size, "height": args.size, "steps": args.steps,
              "seed": args.seed, "prompt": "a red fox sleeping in fresh snow, golden hour",
              "attention_type": "native", "attention_impl": "conduit", "cpu_text_encoding": False}
    if args.adapter:
        params['loras']=[dict(path=str(Path(args.adapter).resolve()),strength=1.)]
    raw=dict(forwards=0,minimum=None,maximum=None,all_finite=True)
    def inspect_raw(module,inputs,result):
        value=result.x.detach().float()
        if not torch.isfinite(value).all().item():raise RuntimeError('Nonfinite raw model prediction')
        low=value.min().item();high=value.max().item()
        raw['forwards']+=1
        raw['minimum']=low if raw['minimum'] is None else min(raw['minimum'],low)
        raw['maximum']=high if raw['maximum'] is None else max(raw['maximum'],high)
    hook=instance.iris_3b_components['transformer'].register_forward_hook(inspect_raw)
    try:
        image, seed, _ = instance._generate_txt2img_iris_3b(params, progress_callback=progress)
        torch.cuda.synchronize()
        finished = time.monotonic()
        if steps != list(range(args.steps)) or image.size != (args.size, args.size):
            raise RuntimeError("Unexpected progress or image dimensions")
        image_path = output / "image.png"
        image.save(image_path)
        receipt = {"scope": "standalone production mixin, actual weights and text encoder; functional generation only",
                   "implementation": os.environ.get("IRIS_PROBE_COMMIT"), "raw_predictions": raw,
                   "checkpoint": str(Path(args.checkpoint).resolve()), "parameters": params, "seed": seed,
                   "torch": torch.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(), "load_seconds": loaded-started,
                   "generation_seconds": finished-loaded, "completed_steps": len(steps),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "allocated_after_cleanup_bytes": torch.cuda.memory_allocated(),
                   "reserved_after_cleanup_bytes": torch.cuda.memory_reserved(),
                   "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                   "owner_before": before, "owner_after": owner_state()}
        if args.adapter:receipt['adapter_sha256']=hashlib.sha256(Path(args.adapter).read_bytes()).hexdigest()
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)
    finally:
        hook.remove()
        instance.iris_3b_components["text_encoder"].to("cpu")
        instance.iris_3b_components["transformer"].to("cpu")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
