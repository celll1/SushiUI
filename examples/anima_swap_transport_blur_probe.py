"""Opt-in isolate VAE-swap transport from parent lift and hybrid additions."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--original', required=True)
    parser.add_argument('--run-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=1472)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import yaml
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from skimage.metrics import structural_similarity
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    from core.models.anima.residual_unet import restore_topology
    from core.rewiring.hybrid_spec import legacy_topology, default_hybrid_spec
    from examples.vae_swap_token_lift_probe import generate
    from examples.vae_swap_commonization_parity import tensor_difference
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.run_config.read_text(encoding='utf-8'))['config']['process'][0]
    prompt = cfg['sample']['prompts'][0]['positive']
    seed = cfg['sample']['seed']
    components = load_anima_components(args.checkpoint, companion_path=args.original,
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').float().cuda().eval().requires_grad_(False)
    if getattr(model, 'latent_detail_refiner', None) is not None:
        raise ValueError('This probe requires the refiner-off run')
    graph = model._residual_unet_spec
    if graph['method'] != 'hybrid_unet_ssdit' or graph.get('token_lift') != 'anima_parent_2x2_v1':
        raise ValueError('Expected the current parent hybrid checkpoint')
    alignment = model.vae_latent_bridge.declaration
    if alignment['new_channels'] != 64 or alignment['new_scale'] != 16:
        raise ValueError('Expected native Qwen2.1 codec')
    encoder = components.pop('text_encoder').cuda().eval().requires_grad_(False)
    with torch.no_grad():
        cond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            prompt, device='cuda', dtype=torch.bfloat16)
        uncond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            '', device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    noise = torch.randn(1, 64, 1, args.height//16, args.width//16,
        generator=torch.Generator().manual_seed(seed))
    probe = torch.randn(1, 64, 1, 32, 32, generator=torch.Generator().manual_seed(731)).cuda()
    base = legacy_topology(graph)
    flat = dict(base, regions=[])
    report = dict(checkpoint=args.checkpoint, original=args.original, prompt=prompt, seed=seed,
        scope='Same saved base/IO/bridge weights. Initial-transport arms reset only added lift/hybrid modules; not an exact step0 weight reconstruction.',
        alignment=alignment, topology=graph, width=args.width, height=args.height, steps=args.steps,
        attention='SDPA', weight_dtype='FP32', sampling_dtype='BF16 autocast, FP32 Euler state',
        external_target='64ch /16x', refiner='off', predictions={}, generations={}, comparisons={})
    latents, predictions = {}, {}
    arms = ('saved_hybrid', 'swap_coarse', 'nd_flat_zero', 'unet_zero', 'hybrid_zero')
    for arm in arms:
        if arm == 'swap_coarse':
            restore_topology(model, None)
        elif arm == 'nd_flat_zero':
            restore_topology(model, flat)
        elif arm == 'unet_zero':
            restore_topology(model, base)
        elif arm == 'hybrid_zero':
            restore_topology(model, default_hybrid_spec(base, {'main': model.model_channels}))
        rows = {}
        with torch.no_grad():
            for sigma in (0., .25, .75, 1.):
                value = model(probe, probe.new_tensor([sigma]), cond['prompt_embeds'].float(),
                    padding_mask=probe.new_zeros(1, 1, 32, 32),
                    target_input_ids=cond['t5_input_ids'], target_attention_mask=cond['t5_attn_mask'],
                    source_attention_mask=cond['source_mask']).float().cpu()
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite prediction')
                rows[str(sigma)] = value
        predictions[arm] = rows
        latent, stats = generate(model, noise, cond, uncond, args, arm)
        latents[arm] = latent
        report['generations'][arm] = stats
        torch.save(latent, output/f'{arm}.pt')
        if arm not in ('saved_hybrid', 'swap_coarse'):
            report['predictions'][arm] = {k: tensor_difference(predictions['swap_coarse'][k], v)
                                          for k, v in rows.items()}
        print('ARM', arm, 'DONE', flush=True)
    model.cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    vae = components.pop('vae').cuda().eval().requires_grad_(False)
    images = {}
    with torch.no_grad():
        for arm, latent in latents.items():
            image = vae_decode_latents(vae, latent.cuda())[0].convert('RGB')
            image.save(output/f'{arm}.png')
            images[arm] = image
    vae.cpu()
    del vae, components
    gc.collect()
    torch.cuda.empty_cache()
    for arm in arms:
        if arm == 'swap_coarse':
            continue
        stats = tensor_difference(latents['swap_coarse'], latents[arm])
        first = np.asarray(images['swap_coarse']).astype(np.float64)/255
        second = np.asarray(images[arm]).astype(np.float64)/255
        mse = float(((first-second)**2).mean())
        stats.update(rgb_mse=mse, psnr_db=None if mse == 0 else float(-10*np.log10(mse)),
            ssim=float(structural_similarity(first, second, channel_axis=-1, data_range=1.)))
        report['comparisons'][arm] = stats
    native = load_anima_components(args.original, dit_dtype=torch.float32,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    original = native.pop('transformer').float().cuda().eval().requires_grad_(False)
    set_attention_backend(original, 'sdpa', AttentionMode.INFERENCE)
    native_noise = torch.randn(1, 16, 1, args.height//8, args.width//8,
        generator=torch.Generator().manual_seed(seed))
    latent, stats = generate(original, native_noise, cond, uncond, args, 'original')
    report['generations']['original'] = stats
    original.cpu()
    del original
    gc.collect()
    torch.cuda.empty_cache()
    vae = native['vae'].cuda().eval().requires_grad_(False)
    with torch.no_grad():
        images['original'] = vae_decode_latents(vae, latent.cuda())[0].convert('RGB')
    images['original'].save(output/'original.png')
    torch.save(predictions, output/'predictions.pt')
    labels = [('original', 'Anima base | native VAE 16ch/8x | 28F'),
        ('saved_hybrid', 'Anima step54 | Qwen2.1 VAE 64ch/16x | trained hybrid'),
        ('swap_coarse', 'Same step54 base/IO/bridge | Qwen2.1 VAE | 28C'),
        ('nd_flat_zero', 'Same base/IO/bridge | Qwen2.1 VAE | 28F, zero lift'),
        ('unet_zero', 'Same base/IO/bridge | Qwen2.1 VAE | 2F/24C/2F, zero lift'),
        ('hybrid_zero', 'Same base/IO/bridge | Qwen2.1 VAE | 2F/24C/2F + zero hybrid')]
    w, h, gap, header, label_height = 552, 336, 12, 104, 54
    canvas = Image.new('RGB', (3*w+4*gap, header+2*(h+label_height+gap)), '#171b21')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    draw.text((gap, 8), 'Fresh-run blur diagnosis | F N5152, C N1288, all D2048 | 1472x896', font=font, fill='white')
    draw.text((gap, 34), 'Left top: native base. Other arms share step54 base/IO/bridge; added zero paths isolate transport.', font=font, fill='white')
    draw.text((gap, 60), f'Euler {args.steps}, CFG3.5, shift3 | seed {seed} | each image uses its own declared native VAE', font=font, fill='white')
    for i, (arm, label) in enumerate(labels):
        left, top = gap+(i%3)*(w+gap), header+(i//3)*(h+label_height+gap)
        parts = label.split(' | ')
        draw.text((left, top), parts[0], font=font, fill='white')
        draw.text((left, top+22), ' | '.join(parts[1:]), font=font, fill='#c4d0df')
        canvas.paste(images[arm].resize((w, h), Image.Resampling.LANCZOS), (left, top+label_height))
    canvas.save(output/'comparison.png')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', output, flush=True)


if __name__ == '__main__':
    main()
