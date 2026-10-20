"""Decode and summarize the frozen middle-delta experiment without using CUDA."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'backend')]
from examples.anima_coarse_delta_probe import save


def decode(folder, manifest):
    with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)), \
         patch.object(torch.cuda, '_lazy_init', return_value=None), \
         patch.object(torch._C, '_cuda_init', return_value=None):
        _decode_cpu(folder, manifest)
    assert not torch.cuda.is_initialized()


def _decode_cpu(folder, manifest):
    import psutil
    torch.set_num_threads(2)
    if sys.platform == 'win32':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    device = 'cpu'
    with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 9)), \
         patch.object(torch.cuda, '_lazy_init', return_value=None), \
         patch.object(torch._C, '_cuda_init', return_value=None):
        from core.models.common.vae_source import load_declared_latent_io
        from core.models.components.spatial_swap import restored_image_codec
        from core.models.anima.anima_pipeline_ops import vae_decode_latents
    declared = load_declared_latent_io(manifest['checkpoint'], arch='anima')
    vae, _ = restored_image_codec(declared.load_module(torch_dtype=torch.float32), declared, manifest['alignment'])
    vae.eval().requires_grad_(False).to(device)
    assert all(parameter.device.type == 'cpu' for parameter in vae.parameters())
    rows = []
    for case in manifest['cases']:
        for arm in manifest['arms']:
            stem = f'{case["label"]}_{arm["label"]}'
            source, destination = folder / (stem+'.pt'), folder / (stem+'.png')
            if destination.exists():
                with Image.open(destination) as image:
                    if image.info.get('checkpoint_sha256') != manifest['checkpoint_sha256']:
                        raise ValueError('Existing image belongs to another checkpoint')
                    if 'FP32 full-canvas cpu decode' not in image.info.get('vae', ''):
                        raise ValueError('Existing image uses a different decoder protocol')
                    image.verify()
                continue
            if psutil.virtual_memory().available < 5 * 2**30:
                raise RuntimeError('Preserve host headroom for production')
            tick = time.monotonic()
            latent = torch.load(source, weights_only=True, map_location='cpu')
            if arm['label'] == 'fixed_100':
                normal = torch.load(folder / f'{case["label"]}_adaptive_100.pt', weights_only=True)
                torch.testing.assert_close(latent, normal, rtol=0, atol=0)
                with Image.open(folder / f'{case["label"]}_adaptive_100.png') as reference:
                    image = reference.convert('RGB')
            else:
                with torch.no_grad(), torch.autocast(device, enabled=False):
                    image = vae_decode_latents(vae, latent.float().to(device))[0].convert('RGB')
            metadata = PngImagePlugin.PngInfo()
            for key, value in dict(checkpoint_sha256=manifest['checkpoint_sha256'], checkpoint_step=manifest['checkpoint_step'],
                seed=case['seed'], prompt=case['positive'], negative_prompt=case['negative'],
                alpha=arm['alpha'], fixed_gate=arm['fixed_gate'], gate_reference=manifest['fixed_gate'],
                steps=manifest['steps'], cfg=manifest['cfg'],
                architecture='Anima28 D2048;6F16C6F+SDXL-like;N4096/1024/4096;internal80;bridge/R retained',
                vae=f'Qwen2.1 C64 spatial16;normalized native diffusion;FP32 full-canvas {device} decode;no tiling').items():
                metadata.add_text(key, str(value))
            image.save(destination, pnginfo=metadata)
            rows.append(dict(stem=stem, seconds=time.monotonic()-tick, bytes=destination.stat().st_size))
            save(folder / 'decode_progress.json', dict(rows=rows, cuda_initialized=torch.cuda.is_initialized()))
            print('DECODED', stem, round(rows[-1]['seconds'], 2), flush=True)
            del latent, image
            gc.collect()
    assert not torch.cuda.is_initialized()
    save(folder/'decode_info.json', dict(device=device, dtype='float32', tiling=False,
        cuda_initialized=False))


def summarize(folder, manifest):
    quantitative = json.loads((folder / 'quant_report.json').read_text(encoding='utf-8'))
    generation = json.loads((folder / 'generate_report.json').read_text(encoding='utf-8'))
    assert quantitative['complete'] and generation['complete']
    summaries = []
    for sigma in manifest['quant_sigmas']:
        selected = [row for row in quantitative['rows'] if row['sigma'] == sigma]
        baseline = np.mean([r['velocity_mse'] for r in selected if r['label'] == 'adaptive_100'])
        for arm in manifest['arms']:
            rows = [r for r in selected if r['label'] == arm['label']]
            assert len(rows) == len(manifest['inputs'])
            mse = float(np.mean([r['velocity_mse'] for r in rows]))
            summaries.append(dict(sigma=sigma, **arm, mean_velocity_mse=mse,
                relative_change_percent=100*(mse/baseline-1),
                mean_prediction_delta_mse=float(np.mean([r['prediction_delta_mse'] for r in rows]))))
    images = []
    for case in manifest['cases']:
        reference = np.asarray(Image.open(folder / f'{case["label"]}_adaptive_100.png')).astype(np.float64)/255
        baseline = torch.load(folder / f'{case["label"]}_adaptive_100.pt', weights_only=True)
        for arm in manifest['arms']:
            stem = f'{case["label"]}_{arm["label"]}'
            image = np.asarray(Image.open(folder / (stem+'.png'))).astype(np.float64)/255
            latent = torch.load(folder / (stem+'.pt'), weights_only=True)
            mse = float(np.mean((image-reference)**2))
            images.append(dict(case=case['label'], **arm, latent_delta_mse=float((latent-baseline).square().mean()),
                rgb_delta_mse=mse, psnr_to_baseline_db=-10*math.log10(mse) if mse else None))
    save(folder / 'summary.json', dict(quantitative=summaries, generation_differences=images,
        aggregation='Equal mean over two caption-matched inputs, separately per sigma; generation difference is not absolute quality',
        gpu_peak_allocated_gib=max(quantitative['peak_allocated_gib'],generation['peak_allocated_gib']),
        gpu_peak_reserved_gib=max(quantitative['peak_reserved_gib'],generation['peak_reserved_gib'])))


def render(folder, manifest):
    device = json.loads((folder/'decode_info.json').read_text())['device']
    font_path = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'arial.ttf'
    font = ImageFont.truetype(str(font_path), 22)
    small = ImageFont.truetype(str(font_path), 17)
    size, gap, header, label_h = 512, 12, 245, 48
    for case in manifest['cases']:
        canvas = Image.new('RGB', (4*size+5*gap, header+2*(size+label_h+gap)+gap), '#171b21')
        draw = ImageDraw.Draw(canvas)
        lines = [f'Step{manifest["checkpoint_step"]} | Anima TE/DiT28, D2048 | Qwen2.1 VAE C64 / W,H stride16',
            'N-preserved 6F16C6F + SDXL-like | N4096 x6 -> N1024 x16 -> N4096 x6 at1024square',
            'Native normalized state [1,64,1,64,64]; native patch2 + parent lift; internal80; bridge/R retained',
            'Velocity head/loss; latent refiner OFF; fixed checkpoint; no added training updates',
            'Euler40; constant CFG3.5; seed611809507; FP32 weights/state/CFG; BF16 DiT; native SDPA',
            f'FP32 full-canvas {device.upper()} VAE decode, no tiling; tiles1024x1024 resized to512x512',
            'Top: gate adapts normally | Bottom: gate multiplier shared from100% reference at each step/CFG branch',
            'Only middle delta is scaled; encoder/fine compressed skips retained; rows share initial noise']
        for index, line in enumerate(lines):
            draw.text((gap, 8+index*26), line, font=font if index == 0 else small, fill='white')
        for index, arm in enumerate(manifest['arms']):
            row, column = divmod(index, 4)
            x, y = gap+column*(size+gap), header+row*(size+label_h+gap)
            draw.text((x,y), f'Delta {int(arm["alpha"]*100)}% | {case["label"]}', font=font, fill='white')
            draw.text((x,y+27), 'Gate fixed' if arm['fixed_gate'] else 'Gate adaptive', font=small, fill='#c3cbd6')
            with Image.open(folder / f'{case["label"]}_{arm["label"]}.png') as image:
                canvas.paste(image.convert('RGB').resize((size,size),Image.Resampling.LANCZOS), (x,y+label_h))
        path = folder / f'matrix_{case["label"]}.png'
        canvas.save(path)
        print('MATRIX', path.resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decode', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((args.output / 'manifest.json').read_text(encoding='utf-8'))
    if args.decode:
        decode(args.output, manifest)
    summarize(args.output, manifest)
    render(args.output, manifest)
    save(args.output / 'complete.json', dict(complete=True, checkpoint_sha256=manifest['checkpoint_sha256'],
         checkpoint_step=manifest['checkpoint_step'], matrices=[f'matrix_{c["label"]}.png' for c in manifest['cases']]))


if __name__ == '__main__':
    main()
