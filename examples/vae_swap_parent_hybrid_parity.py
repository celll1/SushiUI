"""Opt-in real Anima/Qwen-VAE parent U-Net versus zero-output SDXL-like additions."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--companion-model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=1472)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if min(args.width, args.height, args.steps) < 1 or args.width % 32 or args.height % 32:
        raise ValueError('Dimensions must be positive multiples of 32')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    from core.models.anima.residual_unet import configure_training_topology, restore_topology
    from core.rewiring.hybrid_spec import default_hybrid_spec, hybrid_parameter_counts, legacy_topology
    from examples.vae_swap_commonization_parity import tensor_difference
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
    base = configure_training_topology(model,
        dict(training_method='full_finetune', dit_rewiring_mode='configure', latent_refiner='inherit'))
    if (base.get('token_lift') != 'anima_parent_2x2_v1'
            or model.model_channels != 2048 or len(model.blocks) != 28):
        raise ValueError('This probe requires the verified v2 Anima parent lift')
    alignment = model.vae_latent_bridge.declaration
    if alignment['new_channels'] != 64 or alignment['new_scale'] != 16:
        raise ValueError('This probe requires the Qwen2.1 64ch/16x VAE')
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
    graph = default_hybrid_spec(base, {'main': model.model_channels})
    assert legacy_topology(graph) == base
    native_shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    refiner_enabled = getattr(model, 'latent_detail_refiner', None) is not None
    report = dict(checkpoint=args.checkpoint, companion_model=args.companion_model, alignment=alignment,
        scope='Existing swapped checkpoint output retention; not fresh native-base swap quality',
        latent_refiner='inherited ON' if refiner_enabled else 'OFF',
        topology=base, hybrid_topology=graph, hybrid_parameters=hybrid_parameter_counts(graph),
        model_parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
        prediction_modes='FP32 input/no autocast; BF16 input/autocast; identical loaded BF16 body',
        width=args.width, height=args.height, steps=args.steps, cfg=3.5, shift=3.,
        prompts=PROMPTS, predictions={}, generations={}, timings={})
    x = torch.randn(1, 64, 1, 32, 32, generator=torch.Generator().manual_seed(731)).cuda()
    context = contexts[0]
    kwargs = dict(padding_mask=x.new_zeros(1, 1, 32, 32), target_input_ids=context['t5_input_ids'],
        target_attention_mask=context['t5_attn_mask'], source_attention_mask=context['source_mask'])
    predictions = {}
    initial_latents = {}
    for arm in ('parent', 'hybrid'):
        if arm == 'hybrid':
            restore_topology(model, graph)
            assert all(tuple(model.state_dict()[key].shape) == shape for key, shape in native_shapes.items())
            assert getattr(model, 'rewiring_preservation', None) is None
        for precision in ('fp32_input', 'bf16_autocast'):
            bf16 = precision == 'bf16_autocast'
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                for sigma in (0., .25, .75, 1.):
                    value = x.bfloat16() if bf16 else x
                    text = context['prompt_embeds'] if bf16 else context['prompt_embeds'].float()
                    key = f'{precision}_{sigma}'
                    actual = model(value, value.new_tensor([sigma]), text, **kwargs).float().cpu()
                    if arm == 'parent':
                        predictions[key] = actual
                    else:
                        report['predictions'][key] = tensor_difference(predictions[key], actual)
        for case, cond in zip(PROMPTS, contexts):
            noise = torch.randn(1, 64, 1, args.height//16, args.width//16,
                generator=torch.Generator().manual_seed(case['seed']))
            stem = f"{case['name']}_{arm}"
            latent, stats = generate(model, noise, cond, uncond, args, stem)
            n = (args.width//32)*(args.height//32)
            if stats['block_tokens'] != [4*n]*2+[n]*24+[4*n]*2:
                raise AssertionError('Hybrid changed the production block schedule')
            torch.save(latent, output/f'{stem}.pt')
            report['timings'][stem] = stats
            if arm == 'parent':
                initial_latents[case['name']] = latent
            else:
                report['generations'][case['name']] = tensor_difference(initial_latents[case['name']], latent)
        print('ARM COMPLETE', arm, flush=True)
    torch.save(predictions, output/'reference_predictions.pt')
    # Frozen native parameters still transmit gradients to the added modules.
    model.train().enable_gradient_checkpointing()
    model.requires_grad_(False)
    model.rewiring_modules.requires_grad_(True)
    optimizer = torch.optim.SGD(model.rewiring_modules.parameters(), lr=1e-3)
    gradient_rows = []
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(x.bfloat16(), x.new_tensor([.5]).bfloat16(), context['prompt_embeds'], **kwargs)
            loss = (prediction.float()-x).square().mean()
        loss.backward()
        rows = {name: float(p.grad.float().norm()) if p.grad is not None else None
                for name, p in model.rewiring_modules.named_parameters()}
        if not torch.isfinite(loss) or not all(value is not None and value >= 0 and value < float('inf') for value in rows.values()):
            raise AssertionError('Nonfinite or missing hybrid gradients')
        gradient_rows.append(dict(step=step, loss=float(loss.detach()), gradients=rows))
        optimizer.step()
        print('GRADIENT UPDATE', step, float(loss.detach()), flush=True)
    if not all(value > 0 for value in gradient_rows[-1]['gradients'].values()):
        raise AssertionError('Some hybrid parameters never received a nonzero gradient')
    report['gradient_smoke'] = gradient_rows
    model.cpu()
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    vae = components['vae'].cuda().eval().requires_grad_(False)
    images = {}
    with torch.no_grad():
        for arm in ('parent', 'hybrid'):
            for case in PROMPTS:
                stem = f"{case['name']}_{arm}"
                image = vae_decode_latents(vae, torch.load(output/f'{stem}.pt', weights_only=True).cuda())[0]
                image.save(output/f'{stem}.png')
                images[stem] = image
    for case in PROMPTS:
        first, second = (images[f"{case['name']}_{arm}"] for arm in ('parent', 'hybrid'))
        report['generations'][case['name']]['image_exact'] = first.mode == second.mode and first.size == second.size and first.tobytes() == second.tobytes()
    w, h, gap, header = args.width//2, args.height//2, 12, 166
    matrix = Image.new('RGB', (2*w+3*gap, header+2*(h+42+gap)), '#171b21')
    draw = ImageDraw.Draw(matrix)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    draw.text((gap, 8), 'Anima + Qwen2.1 VAE (64ch / 16x), native diffusion state', font=font, fill='white')
    draw.text((gap, 34), 'Both: parent U-Net 2 fine / 24 coarse / 2 fine blocks, D=2048', font=font, fill='white')
    draw.text((gap, 60), f'Existing swapped checkpoint: {Path(args.checkpoint).stem}', font=font, fill='white')
    draw.text((gap, 86), f"Latent refiner: {'inherited ON' if refiner_enabled else 'OFF'} | Output retention of this checkpoint; not fresh native-base swap quality", font=font, fill='white')
    draw.text((gap, 112), f'Euler {args.steps}, CFG 3.5 | left: before / right: SDXL-like modules at initialization', font=font, fill='white')
    for row, case in enumerate(PROMPTS):
        for column, arm in enumerate(('parent', 'hybrid')):
            y, left = header+row*(h+42+gap), gap+column*(w+gap)
            draw.text((left, y), f"{case['name']} | seed {case['seed']}", font=font, fill='white')
            matrix.paste(images[f"{case['name']}_{arm}"].resize((w, h), Image.Resampling.LANCZOS), (left, y+32))
    matrix.save(output/'comparison.png')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if not all(value['exact'] for value in report['predictions'].values()):
        raise AssertionError('Prediction changed at hybrid initialization')
    if not all(value['exact'] and value['image_exact'] for value in report['generations'].values()):
        raise AssertionError('Generation changed at hybrid initialization')
    print('FINISHED', output, flush=True)


if __name__ == '__main__':
    main()
