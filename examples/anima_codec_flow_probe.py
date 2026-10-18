"""Opt-in target-state sampling through an experimental invertible codec flow."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--transport', type=Path, required=True)
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--training-pairs', type=Path)
    parser.add_argument('--noise-reference', choices=('source', 'target'), default='source')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.steps < 1:
        raise ValueError('Sampling steps must be positive')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from PIL import Image, ImageDraw, ImageFont
    from skimage.metrics import structural_similarity
    from core.experiments.vae_flow_transport import CodecFlowTransport
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_pipeline_ops import vae_decode_latents
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.common.vae_source import resolve_vae_source
    from core.models.components.latent_adapter import NormalizedImageVAE
    from core.attention import AttentionMode
    from examples.vae_swap_token_lift_probe import generate, PROMPTS
    from examples.vae_swap_commonization_parity import tensor_difference

    class Probe(nn.Module):
        def __init__(self, backbone, transport):
            super().__init__()
            self.backbone, self.transport = backbone, transport

        def forward(self, x, sigma, context, **kwargs):
            if x.ndim != 5 or x.shape[1:3] != (64, 1) or x.dtype != torch.float32:
                raise ValueError('Flow input must be the FP32 native target diffusion state')
            with torch.autocast('cuda', enabled=False):
                packed = self.transport.inverse(x[:, :, 0], sigma.float())
                native = F.pixel_shuffle(packed, 2).unsqueeze(2)
            kwargs = dict(kwargs, padding_mask=x.new_zeros(x.shape[0], 1, *native.shape[-2:]))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                velocity = self.backbone(native.bfloat16(), sigma.bfloat16(), context, **kwargs)
            with torch.autocast('cuda', enabled=False):
                return self.transport.velocity(packed, F.pixel_unshuffle(velocity[:, :, 0].float(), 2), sigma.float()).unsqueeze(2)

    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    transport = CodecFlowTransport.from_artifact(torch.load(args.transport, weights_only=True)).cuda().eval().requires_grad_(False)
    components = load_anima_components(args.original, dit_dtype=torch.float32,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').cuda().eval().requires_grad_(False)
    if getattr(model, 'vae_latent_bridge', None) is not None or getattr(model, 'latent_detail_refiner', None) is not None:
        raise ValueError('This experiment requires the original base without an inherited swap or refiner')
    source_vae = components.pop('vae')
    del components
    gc.collect()
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    probe = Probe(model, transport)
    cached = torch.load(args.inputs, weights_only=True)
    contexts = {name: {key: cached[f'{name}_{key}'].cuda() for key in
        ('prompt_embeds', 'source_mask', 't5_input_ids', 't5_attn_mask')}
        for name in ('portrait', 'landscape', 'uncond')}
    report = dict(scope='Experimental target-state Euler integration, not production sample-path acceptance; no U-Net or refiner',
        original=args.original, transport=str(args.transport), inputs=str(args.inputs), steps=args.steps,
        structure='Anima28 fine blocks, independent N5152, D2048; native target64ch/16x external state, original16ch/8x internally',
        prediction='J_F(source)*native_velocity + partial_sigma_F',
        solver='Euler in invertible coordinates; inverse current target state, transport CFG velocity back, advance source Euler, then return target state',
        precision='FP32 state/transport/CFG/Euler/weights, BF16 native DiT autocast',
        cfg=3.5, shift=3., noise_reference=args.noise_reference,
        noise_contract='Source: original native-shape RNG seed, target=F1(pack(source)); target: cached target RNG, source=inverseF1(target)',
        cases=PROMPTS, generations={}, comparisons={})
    with torch.no_grad():
        for case in PROMPTS:
            name = case['name']
            if args.noise_reference == 'source':
                native_noise = torch.randn(1, 16, 1, 112, 184,
                    generator=torch.Generator().manual_seed(case['seed'])).cuda()
                noise = transport(F.pixel_unshuffle(native_noise[:, :, 0], 2), native_noise.new_ones(1)).unsqueeze(2)
            else:
                noise = cached[f'{name}_noise'].cuda().float()
                initial = transport.inverse(noise[:, :, 0], noise.new_ones(1))
                native_noise = F.pixel_shuffle(initial, 2).unsqueeze(2)
            baseline, timing = generate(model, native_noise.cpu(),
                contexts[name], contexts['uncond'], args, name+'_original')
            torch.save(baseline, args.output/f'{name}_original.pt')
            report['generations'][name+'_original'] = timing
            scheduler = AnimaFlowMatchScheduler()
            scheduler.set_timesteps(args.steps, torch.device('cuda'), shift=3.)
            state = noise.clone()
            counts = []
            handles = [block.register_forward_pre_hook(lambda module, values:
                counts.append(values[0].shape[2]*values[0].shape[3])) for block in model.blocks]
            start = time.perf_counter()
            try:
                for step in range(args.steps):
                    sigma = scheduler.sigmas[step].expand(1).float()
                    values = []
                    for context in (contexts[name], contexts['uncond']):
                        value = probe(state, sigma, context['prompt_embeds'],
                            target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
                            source_attention_mask=context['source_mask'])
                        if handles:
                            for handle in handles:
                                handle.remove()
                            handles.clear()
                        values.append(value)
                    velocity = values[1]+3.5*(values[0]-values[1])
                    state = transport.euler(state[:, :, 0], velocity[:, :, 0], sigma,
                        scheduler.sigmas[step+1].expand(1).float()).unsqueeze(2)
                    if not torch.isfinite(state).all():
                        raise ValueError(f'Nonfinite target state at step {step}')
                    if (step+1) % 10 == 0:
                        print(name, 'target flow', step+1, 'seconds', time.perf_counter()-start, flush=True)
            finally:
                for handle in handles:
                    handle.remove()
            assert counts == [5152]*28, counts
            assert state.shape == noise.shape
            recovered = F.pixel_shuffle(transport.inverse(state[:, :, 0], state.new_zeros(1)), 2).unsqueeze(2)
            report['generations'][name+'_flow'] = dict(seconds=time.perf_counter()-start, block_tokens=counts)
            report['comparisons'][name+'_recovered_source'] = tensor_difference(baseline, recovered.cpu())
            torch.save(state.cpu(), args.output/f'{name}_flow.pt')
            torch.save(recovered.cpu(), args.output/f'{name}_recovered.pt')
    if args.training_pairs:
        pairs = torch.load(args.training_pairs, weights_only=True)
        clean = pairs['target'][:1].cuda().float().unsqueeze(2)
        if clean.shape != (1, 64, 1, 32, 32):
            raise ValueError('Gradient probe requires native target VAE latents at 512px')
        transport.requires_grad_(True)
        model.enable_gradient_checkpointing()
        sigma = clean.new_full((1,), .5)
        noise = torch.randn_like(clean)
        state = .5*clean+.5*noise
        context = contexts['uncond']
        prediction = probe(state, sigma, context['prompt_embeds'],
            target_input_ids=context['t5_input_ids'], target_attention_mask=context['t5_attn_mask'],
            source_attention_mask=context['source_mask'])
        loss = (prediction-(noise-clean)).square().mean()
        loss.backward()
        norms = {}
        for name, parameter in transport.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise ValueError(f'Target-native loss did not reach {name}')
            norms[name] = float(parameter.grad.norm())
        if max(norms.values()) <= 0 or any(p.grad is not None for p in model.parameters()):
            raise ValueError('Gradient ownership differs from the frozen-backbone probe')
        report['target_training_gradient'] = dict(shape=list(prediction.shape), loss=float(loss.detach()),
            labels='Direct native target noise-clean; clean is a loss label only',
            gradients=norms, scope='Backward through the full frozen original DiT into transport; no optimizer update or training-quality acceptance')
        print('TARGET LOSS BACKWARD', float(loss.detach()), flush=True)
        transport.requires_grad_(False)
        transport.zero_grad(set_to_none=True)
        del loss, prediction, state, noise, clean, pairs
    model.cpu()
    transport.cpu()
    del probe, model, transport, cached
    gc.collect()
    torch.cuda.empty_cache()
    images = {}
    source_vae.cuda().float().eval().requires_grad_(False)
    for case in PROMPTS:
        name = case['name']
        for label in ('original', 'recovered'):
            latent = torch.load(args.output/f'{name}_{label}.pt', weights_only=True).cuda()
            image = vae_decode_latents(source_vae, latent)[0].convert('RGB')
            image.save(args.output/f'{name}_{label}.png')
            images[name+'_'+label] = image
    source_vae.cpu()
    del source_vae
    gc.collect()
    torch.cuda.empty_cache()
    declaration = dict(json.loads(args.declaration.read_text(encoding='utf-8'))['fresh_alignment'])
    declaration.pop('hidden_grid', None)
    resolved = resolve_vae_source(declaration['source'], arch='anima', download=False)
    codec = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration).cuda().eval().requires_grad_(False)
    for case in PROMPTS:
        name = case['name']
        latent = torch.load(args.output/f'{name}_flow.pt', weights_only=True).cuda()
        image = vae_decode_latents(codec, latent)[0].convert('RGB')
        image.save(args.output/f'{name}_flow.png')
        images[name+'_flow'] = image
        for label in ('recovered', 'flow'):
            a, b = (np.asarray(images[name+'_'+key]).astype(float)/255 for key in (label, 'original'))
            error = float(((a-b)**2).mean())
            report['comparisons'][name+'_'+label+'_rgb'] = dict(psnr_db=float(-10*np.log10(max(error, 1e-20))),
                ssim=float(structural_similarity(a, b, channel_axis=-1, data_range=1.)))
    w, h, gap, header, label_h = 736, 448, 12, 114, 66
    canvas = Image.new('RGB', (3*(w+gap)+gap, header+2*(h+label_h+gap)), '#171b21')
    font = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 17)
    draw = ImageDraw.Draw(canvas)
    for i, text in enumerate(('元Anima base新規swap実験 / refiner OFF / U-Netなし / 全28 block：独立N5152・D2048',
        '元VAE16ch/8x ↔ 可逆codec座標 ↔ Qwen2.1 VAE64ch/16x / 外部state64×1×56×92 / 内部16×1×112×184',
        f'1472×896 / Euler{args.steps}（座標補正）/ CFG3.5 / shift3 / FP32 state・変換・CFG、BF16 DiT / 各行は対応noise')):
        draw.text((gap, 8+28*i), text, font=font, fill='white')
    for row, case in enumerate(PROMPTS):
        name = case['name']
        for col, label in enumerate(('original', 'recovered', 'flow')):
            left, top = gap+col*(w+gap), header+row*(h+label_h+gap)
            draw.text((left, top), f"{name}, seed {case['seed']} | "+dict(original='元Anima＋元VAE', recovered='swap生成の内部状態→元VAE',
                flow='swap生成→Qwen VAE')[label], font=font, fill='white')
            if label != 'original':
                stats = report['comparisons'][name+'_'+label+'_rgb']
                draw.text((left, top+27), f"PSNR {stats['psnr_db']:.2f}dB / SSIM {stats['ssim']:.5f}", font=font, fill='#c4d0df')
            canvas.paste(images[name+'_'+label].resize((w, h), Image.Resampling.LANCZOS), (left, top+label_h))
    canvas.save(args.output/'comparison.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', json.dumps(report['comparisons']), flush=True)


if __name__ == '__main__':
    main()
