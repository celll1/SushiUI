"""Opt-in isolate native Anima U-Net approximation from any VAE swap."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--alignment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fine-blocks', type=int, nargs='+', default=[2, 8])
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if any(n < 1 or n > 12 for n in args.fine_blocks):
        raise ValueError('Fine block counts must leave a nonempty middle region')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from torch.nn import functional as F
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from skimage.metrics import structural_similarity
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import vae_decode_latents
    from core.models.anima.residual_unet import default_topology, restore_topology
    from core.rewiring.spec import validate_spec
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from examples.vae_swap_token_lift_probe import generate, PROMPTS
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    components = load_anima_components(args.original, dit_dtype=torch.float32,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').cuda().eval().requires_grad_(False)
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    vae = components.pop('vae')
    del components
    gc.collect()
    cached = torch.load(args.inputs, weights_only=True)
    white = torch.load(args.alignment, weights_only=True)['noise_alignment.white']
    base = default_topology(model)
    assert 'token_lift' not in base and 'preserve_output' not in base
    graphs = {'flat': None}
    for n in args.fine_blocks:
        spec = deepcopy(base)
        spec['regions'][0].update(start_block=n, end_block=28-n)
        graphs[f'unet_{n}'] = validate_spec(spec)
    graphs['hybrid_'+str(args.fine_blocks[0])] = default_hybrid_spec(
        graphs['unet_'+str(args.fine_blocks[0])], {'main': model.model_channels})
    contexts = {name: {key: cached[f'{name}_{key}'].cuda() for key in
        ('prompt_embeds', 'source_mask', 't5_input_ids', 't5_attn_mask')}
        for name in ('portrait', 'landscape', 'uncond')}
    report = dict(original=args.original, codec='original 16ch/8x', weight_dtype='FP32',
        scope='Native VAE only; fine tokens are independent, without duplicate parent lift or teacher replay',
        topology=graphs, generations={}, comparisons={})
    for arm, spec in graphs.items():
        restore_topology(model, spec)
        for case in PROMPTS:
            name = case['name']
            initial = F.pixel_shuffle(F.conv2d(cached[f'{name}_noise'][:, :, 0], white), 2).unsqueeze(2)
            latent, timing = generate(model, initial, contexts[name], contexts['uncond'], args, name+'_'+arm)
            torch.save(latent, args.output/f'{name}_{arm}.pt')
            report['generations'][name+'_'+arm] = timing
    model.cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    vae.cuda().float().eval().requires_grad_(False)
    images = {}
    for arm in graphs:
        for case in PROMPTS:
            name = case['name']
            latent = torch.load(args.output/f'{name}_{arm}.pt', weights_only=True)
            image = vae_decode_latents(vae, latent.cuda())[0].convert('RGB')
            image.save(args.output/f'{name}_{arm}.png')
            images[name+'_'+arm] = image
            if arm != 'flat':
                actual, reference = (np.asarray(images[name+'_'+a]).astype(float)/255 for a in (arm, 'flat'))
                mse = float(((actual-reference)**2).mean())
                report['comparisons'][name+'_'+arm] = dict(
                    psnr_db=None if mse == 0 else float(-10*np.log10(mse)),
                    ssim=float(structural_similarity(actual, reference, channel_axis=-1, data_range=1.)))
    w, h, gap, header = 552, 336, 12, 108
    canvas = Image.new('RGB', (len(graphs)*w+(len(graphs)+1)*gap, header+2*(h+44+gap)), '#171b21')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
    for row, text in enumerate(('Original Anima base + original VAE16ch/8x ONLY; no VAE swap or latent refiner',
        'Independent fine N5152 / pooled N1288, D2048 | nearest delta restoration, parent-average RoPE',
        'Matched coupled noise and text | Euler40 CFG3.5 shift3 | no teacher replay or fitting')):
        draw.text((gap, 8+26*row), text, font=font, fill='white')
    for column, arm in enumerate(graphs):
        for row, case in enumerate(PROMPTS):
            left, top = gap+column*(w+gap), header+row*(h+44+gap)
            draw.text((left, top), case['name']+' | '+arm, font=font, fill='white')
            canvas.paste(images[case['name']+'_'+arm].resize((w, h), Image.Resampling.LANCZOS), (left, top+32))
    canvas.save(args.output/'comparison.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', args.output, flush=True)


if __name__ == '__main__':
    main()
