"""Compare fixed-weight Euler schedules without changing a running trainer."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch


def refine_tail(sigmas, intervals=4, subdivisions=4):
    """Preserve the prefix and subdivide the last physical-sigma intervals."""
    import torch

    if sigmas.ndim != 1 or intervals < 1 or intervals >= len(sigmas) or subdivisions < 2:
        raise ValueError("Invalid tail refinement")
    prefix = len(sigmas) - 1 - intervals
    pieces = [sigmas[:prefix]]
    fractions = torch.arange(subdivisions, device=sigmas.device, dtype=sigmas.dtype) / subdivisions
    for left, right in zip(sigmas[prefix:-1], sigmas[prefix + 1:]):
        pieces.append(left + (right - left) * fractions)
    return torch.cat([*pieces, sigmas[-1:]])


def tensor_hash(value):
    import torch

    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def compare_tensors(first, second):
    import torch

    delta = second.double() - first.double()
    return {"exact": torch.equal(first, second), "mse": float(delta.square().mean()),
            "max_abs": float(delta.abs().max())}


def save_report(output, report):
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def decode_results(vae, output, report):
    import torch
    from PIL.PngImagePlugin import PngInfo
    from core.models.anima import anima_pipeline_ops as ops

    torch.cuda.set_per_process_memory_fraction(20 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    report["decode_memory_cap_gib"] = 20
    report["decode_tf32"] = {"matmul": torch.backends.cuda.matmul.allow_tf32,
                             "cudnn": torch.backends.cudnn.allow_tf32}
    vae.cuda().eval().requires_grad_(False)
    if hasattr(vae, "disable_tiling"):
        vae.disable_tiling()
    torch.cuda.reset_peak_memory_stats()
    for stem, stats in report["generations"].items():
        latent = torch.load(output / f"{stem}.pt", weights_only=True, map_location="cpu")
        with torch.no_grad():
            image = ops.vae_decode_latents(vae, latent.cuda())[0]
        metadata = PngInfo()
        metadata.add_text("audit", json.dumps({"checkpoint_step": report["checkpoint_step"],
            "checkpoint_sha256": report["checkpoint_sha256"], "seed": report["seed"],
            "arm": stats["arm"], "sigmas": stats["sigmas"]}))
        image.save(output / f"{stem}.png", pnginfo=metadata)
        stats["image_mode"] = image.mode
        if image.mode == "RGBA":
            import numpy as np
            alpha = np.asarray(image.getchannel("A"))
            stats["alpha"] = {"min": int(alpha.min()), "mean": float(alpha.mean()),
                              "fraction_below_250": float((alpha < 250).mean())}
        report["decode_peak_allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
        save_report(output, report)
        torch.cuda.empty_cache()
        print("DECODED", stem, flush=True)
    vae.cpu()
    report["completed"] = True
    save_report(output, report)
    print("FINISHED", output.resolve(), flush=True)


def check_schedule(root):
    import torch

    path = root / "backend/core/models/anima/anima_scheduler.py"
    spec = importlib.util.spec_from_file_location("anima_schedule_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scheduler = module.AnimaFlowMatchScheduler()
    scheduler.set_timesteps(40, torch.device("cpu"), shift=module.calculate_shift_anima(4096))
    base = scheduler.sigmas
    refined = refine_tail(base)
    assert len(refined) == 53
    assert torch.equal(refined[:37], base[:37])
    assert torch.equal(refined[36::4], base[36:])
    assert torch.all(refined[:-1] > refined[1:])
    assert refined[-1] == 0 and torch.isfinite(refined).all()
    for start in (0.0, 0.2, 0.9):
        coarse_integral = sum(float(b-a) * (3*start+2) for a, b in zip(base[:-1], base[1:]))
        fine_integral = sum(float(b-a) * (3*start+2) for a, b in zip(refined[:-1], refined[1:]))
        assert abs(coarse_integral-fine_integral) < 1e-6
    assert not torch.cuda.is_initialized()
    return {"prefix_intervals": 36, "tail_intervals": 4, "subdivisions": 4,
            "evaluations": 52, "tail_start": float(base[36]),
            "last_positive": float(refined[-2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--prompts-manifest", type=Path, required=True)
    parser.add_argument("--companion", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attention", choices=("sdpa", "flash"), default="flash")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--decode-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.check_only:
        print(json.dumps(check_schedule(root), indent=2))
        return
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return

    sys.path[:0] = [str(root), str(root / "backend")]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.decode_only:
        from safetensors import safe_open
        from core.models.common.vae_source import load_declared_latent_io
        from core.models.components.spatial_swap import read_declaration, restored_image_codec

        report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
        assert len(report["generations"]) == 12 and all(v["exact"] for v in report["prefix_checks"].values())
        free, _ = torch.cuda.mem_get_info()
        if free < 24 * 2**30:
            raise RuntimeError(f"Insufficient full-decode headroom: {free / 2**30:.2f} GiB")
        declared = load_declared_latent_io(report["checkpoint"], arch="anima")
        with safe_open(report["checkpoint"], framework="pt", device="cpu") as artifact:
            alignment = read_declaration(artifact.metadata() or {})
        vae, _ = restored_image_codec(declared.load_module(torch_dtype=torch.float32), declared, alignment)
        decode_results(vae, args.output, report)
        return
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.vae_alignment import latent_geometry

    torch.cuda.set_per_process_memory_fraction(14 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    free, _ = torch.cuda.mem_get_info()
    if free < 18 * 2**30:
        raise RuntimeError(f"Insufficient shared-GPU headroom: {free / 2**30:.2f} GiB free")

    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    checkpoint = Path(snapshot["snapshot"])
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    source = json.loads(args.prompts_manifest.read_text(encoding="utf-8"))
    settings = source["temporary_sample_settings"]
    cases = [{**label, **prompt} for label, prompt in zip(source["labels"], settings["prompts"])
             if label["composition"] == "full_body"]
    assert len(cases) == 3
    width, height = settings["width"], settings["height"]
    if (width, height) != (1024, 1024):
        raise ValueError("This probe's fixed-grid comparison requires 1024x1024 prompts")
    seed = int(settings["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": str(checkpoint), "checkpoint_step": snapshot["step"],
              "checkpoint_sha256": digest.hexdigest(), "seed": seed, "width": width, "height": height,
              "guidance_scale": settings["guidance_scale"], "cases": cases,
              "architecture": "Anima flat ssDiT, 28 blocks, patch 2, N=1024, D=2048",
              "vae": "Qwen-Image 2.1, 64ch, spatial scale 16, native per-channel normalized state",
              "latent_shape": [1, 64, 1, height // 16, width // 16],
              "refiner": "OFF", "unet": "OFF", "sdxl_like": "OFF",
              "precision": "FP32 weights/state/CFG/Euler/VAE; BF16 DiT autocast; TF32 disabled",
              "attention_requested": args.attention, "decode": "full canvas; no tiling",
              "noise_generator": "CUDA FP32; identical saved noise tensor in all cells",
              "scope": "Differences and convergence measures are not absolute artifact-quality scores.",
              "generation_order": ["euler40", "euler80", "euler160", "tail52"],
              "generations": {}, "prefix_checks": {}}
    save_report(args.output, report)
    print("LOADING", checkpoint, flush=True)
    components = load_anima_components(str(checkpoint), companion_path=args.companion,
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model, vae, encoder = (components[key] for key in ("transformer", "vae", "text_encoder"))
    model.eval().requires_grad_(False)
    vae.eval().requires_grad_(False)
    assert latent_geometry(model) == (16, 64)
    assert len(model.blocks) == 28 and model.model_channels == 2048 and model.patch_spatial == 2
    assert not getattr(model, "_residual_unet_spec", None)
    assert getattr(model, "latent_detail_refiner", None) is None
    declaration = model.vae_latent_bridge.declaration
    assert declaration["token_policy"] == "target_native"
    assert not declaration.get("hidden_grid") and not declaration.get("grid_transport")
    report["alignment"] = declaration
    report["input_projection_shape"] = list(model.x_embedder.proj[1].weight.shape)
    report["output_projection_shape"] = list(model.final_layer.linear.weight.shape)
    encoder.cuda().eval().requires_grad_(False)
    contexts = {}
    for case in cases:
        for text in (case["positive"], case["negative"]):
            if text not in contexts:
                contexts[text] = ops.encode_prompt(encoder, components["tokenizer"], components["t5_tokenizer"],
                                                  text, device="cuda", dtype=torch.bfloat16)
    encoder.cpu()
    torch.cuda.empty_cache()
    context_hashes = {}
    for i, (text, context) in enumerate(contexts.items()):
        context_hashes[str(i)] = {key: tensor_hash(value) for key, value in context.items() if torch.is_tensor(value)}
    report["conditioning_hashes"] = context_hashes
    noise = torch.randn(tuple(report["latent_shape"]), device="cuda", dtype=torch.float32,
                        generator=torch.Generator(device="cuda").manual_seed(seed)).cpu()
    torch.save(noise, args.output / "shared_noise.pt")
    report["noise_sha256"] = tensor_hash(noise)
    model.cuda()
    set_attention_backend(model, args.attention, AttentionMode.INFERENCE)
    torch.cuda.reset_peak_memory_stats()

    class TailScheduler(AnimaFlowMatchScheduler):
        def set_timesteps(self, num_inference_steps, device, shift=None):
            if num_inference_steps != 52:
                raise ValueError("Tail scheduler requires 52 evaluations")
            super().set_timesteps(40, device, shift)
            self.base_sigmas = self.sigmas.clone()
            self.sigmas = refine_tail(self.sigmas)
            self.timesteps = self.sigmas[:-1].clone()
            self.num_inference_steps = len(self.timesteps)
            assert self.num_inference_steps == 52
            assert torch.equal(self.sigmas[:37], self.base_sigmas[:37])

    reference_prefixes = {}
    for case in cases:
        for arm, steps in (("euler40", 40), ("euler80", 80), ("euler160", 160), ("tail52", 52)):
            stem = case["label"] + "_" + arm
            scheduler = TailScheduler() if arm == "tail52" else AnimaFlowMatchScheduler()
            calls = []
            prefix = []

            def shared_noise(*shape, **kwargs):
                if tuple(shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape) != tuple(noise.shape):
                    raise ValueError("Unexpected random-noise request")
                calls.append(1)
                return noise.to(device=kwargs["device"], dtype=kwargs["dtype"]).clone()

            def progress(i, total, latents, *_):
                if arm in ("euler40", "tail52") and i == 35:
                    prefix.append(latents.detach().cpu().clone())
                if i == 0 or (i+1) % 40 == 0 or i == total-1:
                    print("PROGRESS", stem, i+1, "/", total, flush=True)

            started = time.monotonic()
            print("GENERATING", stem, flush=True)
            with patch.object(torch, "randn", side_effect=shared_noise), torch.no_grad(), \
                    torch.autocast("cuda", dtype=torch.bfloat16):
                latent = ops.sample_txt2img(model, scheduler, contexts[case["positive"]], contexts[case["negative"]],
                    height, width, steps, settings["guidance_scale"],
                    torch.Generator(device="cuda").manual_seed(seed), "cuda", torch.bfloat16,
                    step_callback=progress, spectrum_params={})
            torch.cuda.synchronize()
            assert len(calls) == 1 and latent.dtype == torch.float32 and torch.isfinite(latent).all()
            if arm == "euler40":
                assert len(prefix) == 1
                reference_prefixes[case["label"]] = prefix[0]
            elif arm == "tail52":
                check = compare_tensors(reference_prefixes[case["label"]], prefix[0])
                report["prefix_checks"][case["label"]] = check
                assert check["exact"], "Tail arm changed the supposedly fixed prefix trajectory"
            torch.save(latent.cpu(), args.output / f"{stem}.pt")
            report["generations"][stem] = {"arm": arm, "evaluations": steps, "dit_forwards": 2*steps,
                "elapsed_seconds_shared_gpu": time.monotonic()-started,
                "sigmas": scheduler.sigmas.cpu().tolist(), "finite_latent": True,
                "latent_rms": float(latent.double().square().mean().sqrt()),
                "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30}
            save_report(args.output, report)
            del latent

    model.cpu()
    del model, components["transformer"]
    gc.collect()
    torch.cuda.empty_cache()
    decode_results(vae, args.output, report)


if __name__ == "__main__":
    main()
