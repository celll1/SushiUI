"""Opt-in compare the trained swap backup with native base and fresh-run samples."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trained', required=True)
    parser.add_argument('--original', required=True)
    parser.add_argument('--run-config', type=Path, required=True)
    parser.add_argument('--fresh-audit', type=Path, required=True)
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
    from core.models.anima.residual_unet import configure_training_topology, restore_topology
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from examples.vae_swap_token_lift_probe import generate
    from examples.vae_swap_commonization_parity import tensor_difference
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.run_config.read_text(encoding='utf-8'))['config']['process'][0]
    prompt, seed = config['sample']['prompts'][0]['positive'], config['sample']['seed']
    previous = json.loads((args.fresh_audit/'report.json').read_text(encoding='utf-8'))
    if (previous['prompt'] != prompt or previous['seed'] != seed
            or (previous['width'], previous['height'], previous['steps']) != (args.width, args.height, args.steps)):
        raise ValueError('Fresh audit conditions do not match the requested comparison')
    components = load_anima_components(args.trained, companion_path=args.original,
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').float().cuda().eval().requires_grad_(False)
    if getattr(model, 'latent_detail_refiner', None) is None:
        raise ValueError('Expected the equipped trained checkpoint, without detaching its refiner')
    refiner_width = model.latent_detail_refiner.spec.width
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    encoder = components.pop('text_encoder').cuda().eval().requires_grad_(False)
    with torch.no_grad():
        cond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'], prompt,
                             device='cuda', dtype=torch.bfloat16)
        uncond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'], '',
                               device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    noise = torch.randn(1, 64, 1, args.height//16, args.width//16,
                         generator=torch.Generator().manual_seed(seed))
    if getattr(model, '_residual_unet_spec', None) is not None:
        raise ValueError('Expected the old coarse checkpoint before topology conversion')
    report = dict(trained=args.trained, original=args.original, fresh=previous['checkpoint'],
        fresh_step=54, prompt=prompt, seed=seed, width=args.width, height=args.height, steps=args.steps,
        cfg=3.5, shift=3., attention='SDPA', weight_dtype='FP32', sampling_dtype='BF16 autocast / FP32 state',
        trained_refiner_width=refiner_width,
        scope='Different training histories: qualitative comparison. Only old-versus-converted trained arms measure structural parity.',
        generations={}, comparisons={})
    latents = {}
    for arm in ('trained_coarse', 'trained_hybrid', 'trained_hybrid_no_refiner'):
        if arm == 'trained_hybrid':
            base = configure_training_topology(model,
                dict(training_method='full_finetune', dit_rewiring_mode='configure', latent_refiner='inherit'))
            restore_topology(model, default_hybrid_spec(base, {'main': model.model_channels}))
            report['converted_topology'] = model._residual_unet_spec
        elif arm == 'trained_hybrid_no_refiner':
            del model.latent_detail_refiner
        latent, stats = generate(model, noise, cond, uncond, args, arm)
        latents[arm] = latent
        torch.save(latent, args.output/f'{arm}.pt')
        report['generations'][arm] = stats
    model.cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    vae = components.pop('vae').cuda().eval().requires_grad_(False)
    images = {}
    with torch.no_grad():
        for arm, latent in latents.items():
            image = vae_decode_latents(vae, latent.cuda())[0].convert('RGB')
            image.save(args.output/f'{arm}.png')
            images[arm] = image
    for arm in ('original', 'swap_coarse', 'saved_hybrid'):
        with Image.open(args.fresh_audit/f'{arm}.png') as image:
            images[arm] = image.convert('RGB').copy()
    for arm in ('trained_hybrid', 'trained_hybrid_no_refiner'):
        reference = 'trained_coarse' if arm == 'trained_hybrid' else 'trained_hybrid'
        first, second = (np.asarray(images[k]).astype(np.float64)/255 for k in (reference, arm))
        mse = float(((first-second)**2).mean())
        report['comparisons'][arm] = dict(tensor_difference(latents[reference], latents[arm]), reference_arm=reference,
            rgb_mse=mse, psnr_db=None if mse == 0 else float(-10*np.log10(mse)),
            ssim=float(structural_similarity(first, second, channel_axis=-1, data_range=1.)))
    labels = [
        ('original', 'Original Anima base | original VAE16ch/8x', '28 fine blocks | refiner OFF'),
        ('trained_coarse', '102624-step backup | Qwen2.1 VAE64ch/16x', f'28 coarse blocks | trained refiner ON K{refiner_width}'),
        ('trained_hybrid', '102624-step backup, converted | Qwen2.1 VAE64ch/16x', f'2F/24C/2F + SDXL-like | trained refiner ON K{refiner_width}'),
        ('swap_coarse', 'Fresh-run step54, topology removed | Qwen2.1 VAE64ch/16x', '28 coarse blocks | refiner OFF'),
        ('saved_hybrid', 'Fresh-run step54, saved configuration | Qwen2.1 VAE64ch/16x', '2F/24C/2F + SDXL-like | refiner OFF'),
        ('trained_hybrid_no_refiner', '102624-step backup, converted | Qwen2.1 VAE64ch/16x', '2F/24C/2F + SDXL-like | trained refiner REMOVED'),
    ]
    w, h, gap, header, label_height = 736, 448, 12, 110, 54
    canvas = Image.new('RGB', (3*w+4*gap, header+2*(h+label_height+gap)), '#171b21')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    for i, text in enumerate(('Original base vs trained backup vs fresh-run step54 | Anima D2048 | F N5152, C N1288',
        f'Same run184 prompt / seed {seed}, 1472x896, Euler40, CFG3.5, shift3, SDPA',
        'All swap arms use the same native Qwen2.1 noise. Original native VAE uses its own native noise grid.')):
        draw.text((gap, 8+i*28), text, font=font, fill='white')
    for i, (arm, line1, line2) in enumerate(labels):
        left, top = gap+(i%3)*(w+gap), header+(i//3)*(h+label_height+gap)
        draw.text((left, top), line1, font=font, fill='white')
        draw.text((left, top+24), line2, font=font, fill='#c4d0df')
        canvas.paste(images[arm].resize((w, h), Image.Resampling.LANCZOS), (left, top+label_height))
    canvas.save(args.output/'comparison.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', args.output, flush=True)


if __name__ == '__main__':
    main()
