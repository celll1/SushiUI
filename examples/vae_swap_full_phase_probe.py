"""Opt-in fresh Anima swap probe retaining all four source latent phases."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--paired', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--clean-map', type=Path)
    parser.add_argument('--render-existing', action='store_true')
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--width', type=int, default=1472)
    parser.add_argument('--height', type=int, default=896)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from torch import nn
    from torch.nn import functional as F
    from PIL import Image, ImageDraw, ImageFont
    from core.models.components.latent_adapter import SpatialAlignmentPair, PairedSpatialCalibration, NormalizedImageVAE
    from core.models.common.vae_source import resolve_vae_source
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_pipeline_ops import vae_decode_latents
    from core.attention import AttentionMode
    from core.experiments.vae_alignment import metrics
    from core.experiments.vae_codec_refinement import LocalCodecMap
    from examples.vae_swap_token_lift_probe import generate, PROMPTS

    class FullPhaseProbe(nn.Module):
        def __init__(self, backbone, pair):
            super().__init__()
            self.backbone, self.pair = backbone, pair
            self.clean_map = None
            self.last_clean = []

        def forward(self, x, timesteps, context, **kwargs):
            if x.ndim != 5 or x.shape[1:3] != (64, 1):
                raise ValueError('Expected native Qwen2.1 image state')
            target = x[:, :, 0]
            source = F.pixel_shuffle(self.pair.flow_state(target.float(), timesteps.float()), 2)
            kwargs = dict(kwargs, padding_mask=x.new_zeros(x.shape[0], 1, *source.shape[-2:]))
            velocity = self.backbone(source.unsqueeze(2).to(x), timesteps, context, **kwargs)
            packed = F.pixel_unshuffle(velocity[:, :, 0].float(), 2)
            s = timesteps.float()[:, None, None, None]
            clean = F.pixel_unshuffle(source.float(), 2)-s*packed
            self.last_clean = (self.last_clean+[clean.detach().cpu()])[-2:]
            if self.clean_map is not None:
                source_noise = F.pixel_unshuffle(source.float(), 2)+(1-s)*packed
                with torch.autocast('cuda', enabled=False):
                    noise = F.conv2d(source_noise.float(), self.pair.noise_alignment.white.transpose(0, 1))
                return (noise-self.clean_map(clean).float()).unsqueeze(2)
            return self.pair.flow_velocity(packed, convention='eps_minus_x0', x_t=target.float(),
                                           sigma=timesteps.float()).unsqueeze(2)

    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    paired = torch.load(args.paired, weights_only=True)
    source, target = paired['source'].float(), paired['target'].float()
    assert source.shape == target.shape and source.shape[0] == 48 and source.shape[1] == 64
    declaration = dict(version=2, method='paired_spatial', token_policy='target_native',
        source=args.target, source_identity='experimental_packed_source', target_identity=paired['fingerprint'],
        old_channels=64, old_scale=16, new_channels=64, new_scale=16, ndim=5, norm='per_channel',
        norm_pack=1, input_channels=4, noise_policy='gaussian_row_orthogonal_v1',
        noise_estimate='wiener_radial_v1', noise_output='estimated_residual_v1')
    pair = SpatialAlignmentPair(declaration)
    fitter = PairedSpatialCalibration(pair, ridge=1e-2)
    for i in range(24):
        fitter.add(source[i:i+1], target[i:i+1])
    fitter.finish()
    pair.noise_prior.capture([target[:24]])
    with torch.no_grad():
        report = dict(original=args.original, target=args.target, paired=str(args.paired),
            scope='Fresh original base; all four source latent phases retained. Experimental wrapper, not an artifact format.',
            structure='28 fine blocks, N=5152 D=2048 at 1472x896; no refiner or U-Net',
            calibration=dict(fit=24, validation=8, test=16,
                incoming_test=metrics(pair.input(target[32:]), source[32:]),
                outgoing_test=metrics(pair.output(source[32:]), target[32:])),
            generations={})
    if args.clean_map:
        report['clean_map'] = str(args.clean_map)
        report['clean_map_contract'] = 'Q^T * source_noise_hat - G(source_clean_hat); candidate vector field, no pointwise codec-flow equivalence claimed'
    torch.save(pair.state_dict(), args.output/'alignment.pt')
    print('CALIBRATION', json.dumps(report['calibration']), flush=True)
    swap_arms = ('full_phase_v2', 'full_phase_cnn') if args.clean_map else ('full_phase_v2',)
    if args.render_existing:
        from core.models.anima.anima_loader import discover_anima_components, load_qwen_image_vae
        original_vae = load_qwen_image_vae(discover_anima_components(args.original)['vae'], dtype=torch.float32)
        report['render_existing'] = True
    else:
        components = load_anima_components(args.original, dit_dtype=torch.float32,
            te_dtype=torch.bfloat16, vae_dtype=torch.float32)
        backbone = components.pop('transformer').cuda().eval().requires_grad_(False)
        set_attention_backend(backbone, 'sdpa', AttentionMode.INFERENCE)
        original_vae = components.pop('vae')
        del components
        gc.collect()
        cached = torch.load(args.inputs, weights_only=True)
        contexts = {name: {key: cached[f'{name}_{key}'].cuda() for key in
            ('prompt_embeds', 'source_mask', 't5_input_ids', 't5_attn_mask')}
            for name in ('portrait', 'landscape', 'uncond')}
        probe = FullPhaseProbe(backbone, pair.cuda().eval().requires_grad_(False))
        readout = (LocalCodecMap.from_artifact(torch.load(args.clean_map, weights_only=True)).cuda().eval().requires_grad_(False)
                   if args.clean_map else None)
        for case in PROMPTS:
            name = case['name']
            noise = cached[f'{name}_noise']
            if noise.shape[-2:] != (args.height//16, args.width//16):
                raise ValueError('Cached noise disagrees with requested native codec geometry')
            for arm in ('original', *swap_arms):
                probe.clean_map = readout if arm == 'full_phase_cnn' else None
                model = backbone if arm == 'original' else probe
                initial = F.pixel_shuffle(noise[:, :, 0], 2).unsqueeze(2) if arm == 'original' else noise
                if arm == 'original':
                    initial = F.pixel_shuffle(F.conv2d(noise[:, :, 0], pair.noise_alignment.white.cpu()), 2).unsqueeze(2)
                    pair.cuda()
                latent, timing = generate(model, initial, contexts[name], contexts['uncond'], args, name+'_'+arm)
                torch.save(latent, args.output/f'{name}_{arm}.pt')
                if arm != 'original':
                    conditional, unconditional = probe.last_clean
                    guided = unconditional+3.5*(conditional-unconditional)
                    torch.save(F.pixel_shuffle(guided, 2).unsqueeze(2), args.output/f'{name}_{arm}_internal.pt')
                report['generations'][name+'_'+arm] = timing
        (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        backbone.cpu()
        del probe, backbone
        gc.collect()
        torch.cuda.empty_cache()
    original_vae.cuda().float().eval()
    for case in PROMPTS:
        name = case['name']
        latent = torch.load(args.output/f'{name}_original.pt', weights_only=True).cuda()
        image = vae_decode_latents(original_vae, latent)[0]
        image.save(args.output/f'{name}_original.png')
        for arm in swap_arms:
            internal = torch.load(args.output/f'{name}_{arm}_internal.pt', weights_only=True).cuda()
            vae_decode_latents(original_vae, internal)[0].save(args.output/f'{name}_{arm}_internal.png')
    original_vae.cpu()
    del original_vae
    gc.collect()
    torch.cuda.empty_cache()
    resolved = resolve_vae_source(args.target, arch='anima', download=False)
    target_vae = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration).cuda().eval()
    for case in PROMPTS:
        name = case['name']
        for arm in swap_arms:
            latent = torch.load(args.output/f'{name}_{arm}.pt', weights_only=True).cuda()
            image = vae_decode_latents(target_vae, latent)[0]
            image.save(args.output/f'{name}_{arm}.png')
        with Image.open(args.output/f'{name}_original.png') as image:
            import numpy as np
            pixels = torch.from_numpy(np.array(image).copy()).permute(2, 0, 1)[None].cuda().float()/127.5-1
            pixels = torch.cat((pixels, torch.ones_like(pixels[:, :1])), dim=1)
            with torch.no_grad():
                latent = target_vae.encode(pixels).latent_dist.mode()
            vae_decode_latents(target_vae, latent)[0].save(args.output/f'{name}_target_reconstruction.png')
    w, h, gap, header = args.width//2, args.height//2, 12, 92
    columns = ('original', *swap_arms, 'target_reconstruction')
    canvas = Image.new('RGB', (len(columns)*w+(len(columns)+1)*gap, header+2*(h+42+gap)), '#171b21')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    for y, text in enumerate(('Fresh original Anima base, 28 fine blocks, N=5152 D=2048, refiner OFF',
        'Original: VAE16ch/8x | Swaps: Qwen2.1 VAE64ch/16x | Rightmost: target VAE reconstruction control',
        'Coupled orthogonal initial noise, Euler40 CFG3.5 shift3; no U-Net or additional training')):
        draw.text((gap, 8+26*y), text, font=font, fill='white')
    for row, case in enumerate(PROMPTS):
        for column, arm in enumerate(columns):
            left, top = gap+column*(w+gap), header+row*(h+42+gap)
            draw.text((left, top), case['name']+' | '+arm, font=font, fill='white')
            with Image.open(args.output/f"{case['name']}_{arm}.png") as image:
                canvas.paste(image.resize((w, h), Image.Resampling.LANCZOS), (left, top+32))
    canvas.save(args.output/'comparison.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', args.output, flush=True)


if __name__ == '__main__':
    main()
