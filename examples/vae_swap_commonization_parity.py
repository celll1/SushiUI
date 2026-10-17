"""Opt-in real-weight Anima swap/lift/U-Net comparison across source revisions."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys


def tensor_difference(expected, actual):
    import torch
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError('Comparison tensor shape or dtype changed')
    delta = actual.double()-expected.double()
    mse = float(delta.square().mean())
    return dict(exact=torch.equal(expected, actual), mse=mse,
                max_abs=float(delta.abs().max()),
                relative_rms=(mse/max(float(expected.double().square().mean()), 1e-30))**.5)


def compare(baseline, output, cases):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from skimage.metrics import structural_similarity
    import torch
    old = json.loads((baseline/'report.json').read_text(encoding='utf-8'))
    new = json.loads((output/'report.json').read_text(encoding='utf-8'))
    result = dict(baseline=old['revision'], current=new['revision'], predictions={}, generations={})
    for field in ('checkpoint', 'companion_model', 'width', 'height', 'steps', 'alignment',
                  'refiner_width', 'topology', 'parameter_shapes', 'prompts'):
        if old[field] != new[field]:
            raise ValueError(f'Implementation metadata changed: {field}')
    old_inputs = torch.load(baseline/'inputs.pt', weights_only=True)
    new_inputs = torch.load(output/'inputs.pt', weights_only=True)
    if old_inputs.keys() != new_inputs.keys():
        raise ValueError('Comparison inputs changed')
    result['inputs'] = {key: tensor_difference(value, new_inputs[key]) for key, value in old_inputs.items()}
    if not all(row['exact'] for row in result['inputs'].values()):
        raise ValueError('Comparison did not use identical noise and text encodings')
    previous = torch.load(baseline/'predictions.pt', weights_only=True)
    current = torch.load(output/'predictions.pt', weights_only=True)
    if previous.keys() != current.keys():
        raise ValueError('Prediction comparison cases changed')
    result['predictions'] = {key: tensor_difference(value, current[key]) for key, value in previous.items()}
    labels = dict(swap='Anima flat 28C (saved target-native swap)',
                  lift='Anima flat 28F (ND-preserving parent lift)',
                  unet='Anima U-Net 2F / 24C / 2F (production preset)')
    w, h, gap, header, label = 552, 336, 12, 100, 44
    sheet = Image.new('RGB', (2*w+3*gap, header+len(labels)*len(cases)*(h+label+gap)), '#171b21')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
    draw.text((gap, 8), f"Before {old['revision']} / after {new['revision']} | Anima + Qwen-Image 2.1 VAE (64ch / 16x)", fill='white', font=font)
    draw.text((gap, 34), f"{new['width']}x{new['height']} | Euler {new['steps']} / CFG 3.5 / shift 3 | same trained refiner K={new['refiner_width']}", fill='white', font=font)
    coarse = (new['width']//32)*(new['height']//32)
    draw.text((gap, 60), f'F: N={4*coarse}, C: N={coarse}, D=2048 | left: before / right: after', fill='white', font=font)
    for row, (arm, case) in enumerate((arm, case) for arm in labels for case in cases):
        stem = f"{case['name']}_{arm}"
        stats = tensor_difference(torch.load(baseline/f'{stem}.pt', weights_only=True),
                                  torch.load(output/f'{stem}.pt', weights_only=True))
        with Image.open(baseline/f'{stem}.png') as first, Image.open(output/f'{stem}.png') as second:
            if first.mode != second.mode or first.size != second.size:
                raise ValueError(f'Generated image layout changed: {stem}')
            all_channel_delta = np.asarray(second).astype(np.int16)-np.asarray(first).astype(np.int16)
            expected = np.asarray(first.convert('RGB')).astype(np.float64)/255
            actual = np.asarray(second.convert('RGB')).astype(np.float64)/255
            image_mse = float(((actual-expected)**2).mean())
            stats.update(image_exact=bool((all_channel_delta == 0).all()), image_mode=first.mode,
                         all_channel_max_abs=int(np.abs(all_channel_delta).max()), image_mse=image_mse,
                         psnr_db=None if image_mse == 0 else float(-10*np.log10(image_mse)),
                         ssim=float(structural_similarity(expected, actual, data_range=1., channel_axis=-1)))
            y = header+row*(h+label+gap)
            for column, image in enumerate((first, second)):
                x = gap+column*(w+gap)
                draw.text((x, y), labels[arm], fill='white', font=font)
                draw.text((x, y+21), f"{case['name']} | seed {case['seed']}", fill='#b7c8d9', font=font)
                sheet.paste(image.convert('RGB').resize((w, h), Image.Resampling.LANCZOS), (x, y+label))
        result['generations'][stem] = stats
    sheet.save(output/'comparison.png')
    (output/'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('COMPARISON', json.dumps(result, indent=2), flush=True)
    if not all(row['exact'] for row in result['predictions'].values()):
        raise AssertionError('Prediction regression across revisions; inspect comparison.json')
    if not all(row['exact'] and row['image_exact'] for row in result['generations'].values()):
        raise AssertionError('Generation regression across revisions; inspect comparison.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--companion-model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--width', type=int, default=1472)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if min(args.width, args.height, args.steps) < 1 or args.width % 32 or args.height % 32:
        raise ValueError('Positive dimensions must align to 32 pixels')
    source = args.source_root.resolve()
    sys.path[:0] = [str(source), str(source/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    from core.models.anima.residual_unet import configure_training_topology
    from core.experiments.vae_token_lift import AnimaTokenLiftProbe
    from examples.vae_swap_token_lift_probe import PROMPTS, generate
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    components = load_anima_components(args.checkpoint, companion_path=args.companion_model,
        dit_dtype=torch.bfloat16, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').cuda().eval().requires_grad_(False)
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    alignment = model.vae_latent_bridge.declaration
    if (alignment['version'] != 2 or alignment['new_channels'] != 64 or alignment['new_scale'] != 16
            or model.model_channels != 2048 or len(model.blocks) != 28):
        raise ValueError('This comparison requires the saved v2 Anima/Qwen 64ch/16x teacher')
    encoder = components.pop('text_encoder').cuda().eval().requires_grad_(False)
    with torch.no_grad():
        contexts = [encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            case['prompt'], device='cuda', dtype=torch.bfloat16) for case in PROMPTS]
        uncond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            '', device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    report = dict(revision=args.revision, checkpoint=args.checkpoint, companion_model=args.companion_model,
                  width=args.width, height=args.height, steps=args.steps, cfg=3.5, shift=3.,
                  alignment=alignment, prompts=PROMPTS,
                  refiner_width=model.latent_detail_refiner.spec.width, arms={}, topology=None,
                  parameter_shapes={name: list(value.shape) for name, value in model.state_dict().items()})
    x = torch.randn(1, 64, 1, 32, 32, generator=torch.Generator().manual_seed(731)).cuda()
    inputs = dict(prediction_state=x.cpu())
    for label, context in [*[(case['name'], context) for case, context in zip(PROMPTS, contexts)], ('uncond', uncond)]:
        for key, value in context.items():
            inputs[f'{label}_{key}'] = value.cpu()
    context = contexts[0]
    kwargs = dict(padding_mask=x.new_zeros(1, 1, 32, 32), target_input_ids=context['t5_input_ids'],
        target_attention_mask=context['t5_attn_mask'], source_attention_mask=context['source_mask'])
    predictions = {}
    for arm in ('swap', 'lift', 'unet'):
        if arm == 'lift':
            active = AnimaTokenLiftProbe(model).cuda().eval()
        else:
            if arm == 'unet':
                report['topology'] = configure_training_topology(model,
                    dict(training_method='full_finetune', dit_rewiring_mode='configure', latent_refiner='inherit'))
                if report['topology'].get('token_lift') != 'anima_parent_2x2_v1':
                    raise ValueError('Saved v2 model unexpectedly lost its optimized parent-lift preset')
                if getattr(model, 'rewiring_preservation', None) is not None:
                    raise ValueError('Saved v2 model unexpectedly enabled generic teacher replay')
            active = model
        for precision in ('fp32', 'bf16'):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                for sigma in (0., .25, .75, 1.):
                    value = x if precision == 'fp32' else x.bfloat16()
                    text = context['prompt_embeds'].float() if precision == 'fp32' else context['prompt_embeds']
                    predictions[f'{arm}_{precision}_{sigma}'] = active(value, value.new_tensor([sigma]), text,
                        **kwargs).float().cpu()
        print('PREDICTIONS', arm, flush=True)
        for case, cond in zip(PROMPTS, contexts):
            noise = torch.randn(1, 64, 1, args.height//16, args.width//16,
                generator=torch.Generator().manual_seed(case['seed']))
            inputs[f"{case['name']}_noise"] = noise
            stem = f"{case['name']}_{arm}"
            latent, stats = generate(active, noise, cond, uncond, args, stem)
            n = (args.width//32)*(args.height//32)
            expected = [n]*28 if arm == 'swap' else [4*n]*28 if arm == 'lift' else [4*n]*2+[n]*24+[4*n]*2
            if stats['block_tokens'] != expected:
                raise AssertionError(f'Unexpected block execution: {stats["block_tokens"]}')
            torch.save(latent, output/f'{stem}.pt')
            report['arms'][stem] = stats
        if active is not model:
            del active
    torch.save(inputs, output/'inputs.pt')
    torch.save(predictions, output/'predictions.pt')
    model.cpu()
    del model, active
    gc.collect()
    torch.cuda.empty_cache()
    vae = components['vae'].cuda().eval().requires_grad_(False)
    with torch.no_grad():
        for arm in ('swap', 'lift', 'unet'):
            for case in PROMPTS:
                stem = f"{case['name']}_{arm}"
                latent = torch.load(output/f'{stem}.pt', weights_only=True).cuda()
                vae_decode_latents(vae, latent)[0].save(output/f'{stem}.png')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if args.baseline:
        compare(args.baseline, output, PROMPTS)
    print('FINISHED', output, flush=True)


if __name__ == '__main__':
    main()
