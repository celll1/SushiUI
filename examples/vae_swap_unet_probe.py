"""Opt-in Anima/VAE token-lift U-Net operator, position, depth and generation audit."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'backend')]
os.environ['HF_HUB_OFFLINE'] = '1'

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from core.experiments.vae_token_lift import AnimaTokenLiftProbe
from core.experiments.vae_lift_unet import AnimaLiftUNetProbe
from examples.vae_swap_token_lift_probe import PROMPTS, generate


def regions(deep=False):
    outer = dict(id='outer', stream='main', parent=None, start_block=2, end_block=26, down_factor=[2, 2])
    inner = dict(id='inner', stream='main', parent='outer', start_block=12, end_block=16, down_factor=[2, 2])
    return [outer, inner] if deep else [outer]


def child_variance(hidden):
    b, _, h, w, d = hidden.shape
    grid = hidden[:, 0].float().reshape(b, h//2, 2, w//2, 2, d)
    centered = grid-grid.mean((2, 4), keepdim=True)
    return float(centered.square().mean())


@torch.no_grad()
def prediction_sweep(probes, context, report):
    x = torch.randn((1, 64, 1, 32, 32), generator=torch.Generator().manual_seed(731)).cuda()
    kwargs = dict(padding_mask=torch.zeros(1, 1, 32, 32, device='cuda'),
        target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
        source_attention_mask=context['source_mask'])
    native = probes['flat'].backbone
    report['prediction_sweep'] = {}
    for precision in ('fp32', 'bf16'):
        rows = {}
        for sigma in (0., .25, .75, 1.):
            value = x if precision == 'fp32' else x.to(torch.bfloat16)
            text = context['prompt_embeds'].float() if precision == 'fp32' else context['prompt_embeds']
            timestep = torch.tensor([sigma], device='cuda', dtype=value.dtype)
            outputs = {}
            for name, probe in probes.items():
                restored = []
                handle = native.blocks[26].register_forward_pre_hook(
                    lambda module, args: restored.append(child_variance(args[0])))
                try:
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                        outputs[name] = probe(value, timestep, text, **kwargs).float()
                finally:
                    handle.remove()
                delta = outputs[name]-outputs['flat']
                rows.setdefault(name, {})[str(sigma)] = dict(mse=float(delta.square().mean()),
                    relative_rms=float(delta.square().mean().sqrt()/outputs['flat'].square().mean().sqrt().clamp_min(1e-8)),
                    restored_child_variance=restored[0])
            print('SWEEP', precision, sigma, {name: rows[name][str(sigma)] for name in probes}, flush=True)
        report['prediction_sweep'][precision] = rows
    report['feature_release'] = []
    generator = torch.Generator(device='cuda').manual_seed(971)
    weights = torch.randn(probes['flat'].fine_input.weight.shape, generator=generator, device='cuda')
    phases = torch.randn(probes['flat'].phase.shape, generator=generator, device='cuda')
    for scale, position in ((0., 0.), (.001, 0.), (.01, 0.), (0., .1), (0., 1.)):
        for probe in probes.values():
            probe.fine_input.weight.copy_(weights*scale)
            probe.phase.copy_(phases*scale)
            probe.position_mix.fill_(position)
        outputs = {name: probe(x, x.new_tensor([.5]), context['prompt_embeds'].float(), **kwargs).float()
                   for name, probe in probes.items()}
        row = dict(random_fine_weight_std=scale, position_mix=position,
                   mse={name: float((value-outputs['flat']).square().mean()) for name, value in outputs.items()})
        report['feature_release'].append(row)
        print('RELEASE', row, flush=True)
    for probe in probes.values():
        probe.fine_input.weight.zero_()
        probe.phase.zero_()
        probe.position_mix.zero_()


def expected_tokens(name, fine):
    if name == 'flat':
        return [fine]*28
    if name == 'deep':
        return [fine]*2+[fine//4]*10+[fine//16]*4+[fine//4]*10+[fine]*2
    return [fine]*2+[fine//4]*24+[fine]*2


def image_fidelity(output):
    from skimage.metrics import structural_similarity
    result = {}
    for case in PROMPTS:
        stem = case['name']
        reference = np.asarray(Image.open(output/f'{stem}_flat.png')).astype(np.float64)/255
        reference_latent = torch.load(output/f'{stem}_flat.pt', weights_only=True)
        for name in ('bilinear', 'nearest', 'deep'):
            actual = np.asarray(Image.open(output/f'{stem}_{name}.png')).astype(np.float64)/255
            latent = torch.load(output/f'{stem}_{name}.pt', weights_only=True)
            result[f'{stem}_{name}'] = dict(
                psnr_db=float(-10*np.log10(((actual-reference)**2).mean())),
                ssim=float(structural_similarity(actual, reference, data_range=1., channel_axis=-1)),
                latent_mse=float((latent-reference_latent).square().mean()))
    return result


def matrix(output, args, report):
    descriptions = report['descriptions']
    names = ['flat', 'bilinear', 'nearest', 'deep']
    w, h, gap, header, label = args.width//3, args.height//3, 12, 164, 28
    canvas = Image.new('RGB', (len(names)*(w+gap)+gap, header+len(PROMPTS)*(h+label+gap)+gap), '#161a20')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 14)
    fine = (args.height//16)*(args.width//16)
    draw.text((gap, 6), f'Shared trained Anima weights | 0 adaptation steps | {args.width} x {args.height} | Euler {args.steps}, CFG 3.5', fill='white', font=font)
    draw.text((gap, 31), f'F: lifted patch-1 grid / N={fine}    C: parent patch-2 grid / N={fine//4}    X: pooled patch-4 grid / N={fine//16}    D=2048', fill='#b7c6d5', font=small)
    for column, name in enumerate(names):
        x = gap+column*(w+gap)
        draw.text((x, 63), descriptions[name]['structure'], fill='white', font=font)
        draw.text((x, 90), 'VAE: Qwen-Image 2.1 / 64ch / scale16', fill='#c8d4df', font=small)
        draw.text((x, 114), descriptions[name]['operators'], fill='#c8d4df', font=small)
        draw.text((x, 137), f"Same local refiner K={report['refiner_width']}", fill='#aebbc8', font=small)
    for row, case in enumerate(PROMPTS):
        y = header+row*(h+label+gap)
        for column, name in enumerate(names):
            x = gap+column*(w+gap)
            draw.text((x, y+3), f"{case['name']} | seed {case['seed']}", fill='white', font=small)
            with Image.open(output/f"{case['name']}_{name}.png") as image:
                canvas.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, y+label))
    canvas.save(output/'matrix.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--companion-model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--width', type=int, default=1472)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--sweep-only', action='store_true')
    parser.add_argument('--gradient-smoke', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), indent=2)); return
    if args.steps < 1 or min(args.width, args.height) < 64 or args.width % 64 or args.height % 64:
        raise ValueError('The two-level audit requires image dimensions divisible by 64')
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    components = load_anima_components(args.checkpoint, companion_path=args.companion_model,
        dit_dtype=torch.bfloat16, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components['transformer'].cuda().eval().requires_grad_(False)
    pair = getattr(model, 'vae_latent_bridge', None)
    if (pair is None or pair.declaration['new_channels'] != 64 or pair.declaration['new_scale'] != 16
            or model.model_channels != 2048 or len(model.blocks) != 28
            or getattr(components['declared_vae'], 'vae_class', None) != 'AutoencoderKLQwenImage21'):
        raise ValueError('This audit requires the Qwen-Image 2.1 VAE swap on native Anima 28x2048')
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    encoder = components['text_encoder'].cuda().eval().requires_grad_(False)
    with torch.no_grad():
        contexts = [encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            case['prompt'], device='cuda', dtype=torch.bfloat16) for case in PROMPTS]
        uncond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            '', device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    torch.cuda.empty_cache()
    probes = dict(flat=AnimaTokenLiftProbe(model),
        bilinear=AnimaLiftUNetProbe(model, regions(), up='bilinear', position='coarse_integer'),
        rms_bilinear=AnimaLiftUNetProbe(model, regions(), up='bilinear', position='coarse_integer', down='rms_pool'),
        nearest=AnimaLiftUNetProbe(model, regions()),
        wrong_rope=AnimaLiftUNetProbe(model, regions(), position='doubled'),
        deep=AnimaLiftUNetProbe(model, regions(True)))
    for probe in probes.values():
        probe.cuda().eval()
    descriptions = dict(
        flat=dict(structure='A. Anima flat: 28F', operators='Lifted parent RoPE / no pooling'),
        bilinear=dict(structure='B. Anima U1: 2F / 24C / 2F', operators='avg down / bilinear up / integer RoPE'),
        rms_bilinear=dict(structure='Anima U: 2F / 24C / 2F', operators='RMS down / bilinear up / integer RoPE'),
        nearest=dict(structure='C. Anima U1: 2F / 24C / 2F', operators='avg down / nearest up / parent RoPE'),
        wrong_rope=dict(structure='Anima U: 2F / 24C / 2F', operators='avg down / nearest up / wrong RoPE x2'),
        deep=dict(structure='D. Anima U2: 2F/10C/4X/10C/2F', operators='avg down / nearest up / parent RoPE'))
    refiner = getattr(model, 'latent_detail_refiner', None)
    report = dict(scope='Offline U-Net initialization; all generation arms use the target VAE',
        checkpoint=args.checkpoint, vae='Qwen-Image 2.1 / 64ch / scale16', architecture='Anima',
        vae_identity=components['vae_identity'], refiner_width=refiner.spec.width if refiner is not None else None,
        width=args.width, height=args.height, steps=args.steps, cfg=3.5, shift=3.,
        descriptions=descriptions, arms={})
    prediction_sweep(probes, contexts[0], report)
    if args.gradient_smoke:
        active = probes['nearest'].train()
        model.enable_gradient_checkpointing()
        x = torch.randn(1, 64, 1, 32, 32, device='cuda', dtype=torch.bfloat16)
        context = contexts[0]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            value = active(x, x.new_tensor([.5]), context['prompt_embeds'], padding_mask=x.new_zeros(1, 1, 32, 32),
                target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
                source_attention_mask=context['source_mask'])
            loss = (value.float()-1).square().mean()
        loss.backward()
        gradients = dict(fine_input=active.fine_input.weight.grad, phase=active.phase.grad,
                         position_mix=active.position_mix.grad)
        assert all(value is not None and torch.isfinite(value).all() and value.abs().sum() > 0 for value in gradients.values())
        report['gradient_smoke'] = {name: float(value.norm()) for name, value in gradients.items()}
        report['gradient_smoke']['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        print('GRADIENT', report['gradient_smoke'], flush=True)
        active.zero_grad(set_to_none=True)
        model.disable_gradient_checkpointing()
        active.eval()
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.sweep_only:
        return
    for name in ('flat', 'bilinear', 'nearest', 'deep'):
        for case, context in zip(PROMPTS, contexts):
            noise = torch.randn((1, 64, 1, args.height//16, args.width//16),
                                generator=torch.Generator().manual_seed(case['seed']))
            latent, stats = generate(probes[name], noise, context, uncond, args, f"{case['name']}_{name}")
            assert stats['block_tokens'] == expected_tokens(name, (args.height//16)*(args.width//16))
            torch.save(latent, output/f"{case['name']}_{name}.pt")
            report['arms'][f"{case['name']}_{name}"] = stats
            (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    model.cpu()
    torch.cuda.empty_cache()
    vae = components['vae'].cuda().eval().requires_grad_(False)
    for name in ('flat', 'bilinear', 'nearest', 'deep'):
        for case in PROMPTS:
            latent = torch.load(output/f"{case['name']}_{name}.pt", weights_only=True).cuda()
            vae_decode_latents(vae, latent)[0].save(output/f"{case['name']}_{name}.png")
    report['image_fidelity'] = image_fidelity(output)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    matrix(output, args, report)
    print('FINISHED', output/'matrix.png', flush=True)


if __name__ == '__main__':
    main()
