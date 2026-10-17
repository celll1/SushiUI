"""Opt-in two-row matrix separating native-base and trained-swap conversion stages."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--trained', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--run-config', type=Path, required=True)
    parser.add_argument('--calibration-images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', choices=['run', 'portrait', 'landscape'], default=['run'])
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
    import numpy as np
    import yaml
    from PIL import Image, ImageOps, ImageDraw, ImageFont
    from skimage.metrics import structural_similarity
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompt, vae_decode_latents
    from core.models.anima.vae_alignment import initialize_swap
    from core.models.anima.residual_unet import default_topology, restore_topology, configure_training_topology
    from core.models.components.latent_adapter import PairedSpatialCalibration, calibration_source_side
    from core.models.components.vae_registry import normalize
    from core.models.common.vae_source import resolve_vae_source
    from core.training.arch.anima import AnimaArchHandler
    from core.experiments.vae_alignment import approved_image_paths
    from examples.vae_swap_token_lift_probe import generate, PROMPTS
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    process = yaml.safe_load(args.run_config.read_text(encoding='utf-8'))['config']['process'][0]
    available = {'run': dict(name='run', seed=process['sample']['seed'],
                            prompt=process['sample']['prompts'][0]['positive'])}
    available.update({case['name']: case for case in PROMPTS})
    cases = [available[name] for name in args.cases]
    components = load_anima_components(args.original, dit_dtype=torch.float32,
        te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    encoder = components.pop('text_encoder').cuda().eval().requires_grad_(False)
    with torch.no_grad():
        contexts = {case['name']: encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'],
            case['prompt'], device='cuda', dtype=torch.bfloat16) for case in cases}
        uncond = encode_prompt(encoder, components['tokenizer'], components['t5_tokenizer'], '',
                              device='cuda', dtype=torch.bfloat16)
    encoder.cpu()
    del encoder
    model = components.pop('transformer').cuda().eval().requires_grad_(False)
    vae = components.pop('vae')
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    report = dict(original=args.original, trained=args.trained, target=args.target, cases=cases,
        scope='Top: exact original-base weights, fresh calibrated zero-training swap. Bottom: saved trained swap and function-preserving topology conversions. No step54 weights.',
        stages=['original', 'nd_swap', 'unet'], width=1472, height=896, steps=args.steps, cfg=3.5, shift=3.,
        attention='SDPA', weight_dtype='FP32', sampling_dtype='BF16 autocast / FP32 state',
        refiner=dict(base='OFF', trained='inherited ON K128'), generations={}, comparisons={})
    images = {}

    def sample(row, stage, *, channels, scale):
        for case in cases:
            name = case['name']
            noise = torch.randn(1, channels, 1, 896//scale, 1472//scale,
                                 generator=torch.Generator().manual_seed(case['seed']))
            latent, timing = generate(model, noise, contexts[name], uncond, args, row+'_'+name+'_'+stage)
            torch.save(latent, args.output/f'{row}_{name}_{stage}.pt')
            report['generations'][row+'_'+name+'_'+stage] = timing

    def decode(row, stages, codec):
        codec.cuda().float().eval().requires_grad_(False)
        for case in cases:
            for stage in stages:
                stem = f"{row}_{case['name']}_{stage}"
                latent = torch.load(args.output/f'{stem}.pt', weights_only=True)
                image = vae_decode_latents(codec, latent.cuda())[0].convert('RGB')
                image.save(args.output/f'{stem}.png')
                images[stem] = image
        codec.cpu()
        torch.cuda.empty_cache()

    sample('base', 'original', channels=16, scale=8)
    model.cpu()
    decode('base', ['original'], vae)
    handler = AnimaArchHandler()
    config = dict(process['train'], dit_rewiring_mode='inherit', latent_refiner='off')
    config.pop('dit_rewiring_spec', None)
    trainer = SimpleNamespace(transformer=model, vae=vae, wiring=handler.wiring, config=config,
                              vae_dtype=torch.float32, weight_dtype=torch.float32)
    resolved = resolve_vae_source(args.target, arch='anima', download=False)
    initialize_swap(trainer, resolved, handler=handler)
    pair, target_vae = model.vae_latent_bridge, trainer.vae
    count, side = config['vae_swap_calibration_samples'], config['vae_swap_calibration_resolution']
    paths = approved_image_paths(json.loads(args.calibration_images.read_text(encoding='utf-8')))[:count]
    if len(paths) != count:
        raise ValueError('Not enough approved calibration images')
    report['calibration'] = dict(count=count, target_side=side,
        source_side=calibration_source_side(side, pair.declaration), paths=paths,
        scope='Same production initialization and calibration algorithm, fresh approved calibration subset; not a reconstruction of the stopped run calibration subset')
    sources, targets = [], []
    with torch.no_grad():
        for source in (True, False):
            codec = vae if source else target_vae
            codec.cuda().float().eval().requires_grad_(False)
            image_side = report['calibration']['source_side'] if source else side
            for i, path in enumerate(paths):
                with Image.open(path) as image:
                    pixels = ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'), (image_side, image_side))
                    pixels = torch.from_numpy(np.array(pixels).copy()).permute(2, 0, 1)[None].cuda().float()/127.5-1
                latent = codec.encode(pixels.unsqueeze(2) if source else pixels).latent_dist.mode()
                latent = normalize(latent, codec).squeeze(2) if source else latent
                (sources if source else targets).append(latent.cpu())
                if (i+1) % 8 == 0:
                    print('CALIBRATION', 'source' if source else 'target', i+1, '/', count, flush=True)
            codec.cpu()
            torch.cuda.empty_cache()
        fit = PairedSpatialCalibration(pair, ridge=1e-2)
        for source, target in zip(sources, targets):
            fit.add(source, target)
        fit.finish()
        pair.noise_prior.capture(targets)
    torch.save(pair.state_dict(), args.output/'fresh_alignment.pt')
    report['fresh_alignment'] = pair.declaration
    unet = default_topology(model, alignment=pair.declaration)
    restore_topology(model, dict(unet, regions=[]))
    model.cuda().eval().requires_grad_(False)
    sample('base', 'nd_swap', channels=64, scale=16)
    restore_topology(model, unet)
    sample('base', 'unet', channels=64, scale=16)
    model.cpu()
    decode('base', ['nd_swap', 'unet'], target_vae)
    del model, vae, target_vae, components, trainer, resolved, pair
    gc.collect()
    torch.cuda.empty_cache()
    components = load_anima_components(args.trained, companion_path=args.original,
        dit_dtype=torch.float32, te_dtype=torch.bfloat16, vae_dtype=torch.float32)
    model = components.pop('transformer').cuda().eval().requires_grad_(False)
    vae = components.pop('vae')
    set_attention_backend(model, 'sdpa', AttentionMode.INFERENCE)
    if getattr(model, '_residual_unet_spec', None) is not None or model.latent_detail_refiner.spec.width != 128:
        raise ValueError('Expected the original step102624 coarse swap equipped with K128 refiner')
    sample('trained', 'original', channels=64, scale=16)
    unet = configure_training_topology(model,
        dict(training_method='full_finetune', dit_rewiring_mode='configure', latent_refiner='inherit'))
    restore_topology(model, dict(unet, regions=[]))
    sample('trained', 'nd_swap', channels=64, scale=16)
    restore_topology(model, unet)
    sample('trained', 'unet', channels=64, scale=16)
    model.cpu()
    decode('trained', ['original', 'nd_swap', 'unet'], vae)
    font = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 19)
    small = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 16)
    w, h, gap, left_margin, header, row_label = 736, 448, 12, 220, 166, 76
    for case in cases:
        name = case['name']
        canvas = Image.new('RGB', (left_margin+3*(w+gap)+gap, header+2*(h+row_label+gap)), '#171b21')
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), f"Anima D2048 | {name}, seed {case['seed']} | 1472x896, Euler40, CFG3.5, shift3", font=font, fill='white')
        draw.text((12, 40), '上段は元baseから新規校正・追加学習0 step。下段は102624-step保存重み。SDXL-likeは追加しない。', font=font, fill='white')
        draw.text((12, 72), '左下のoriginalは保存時の旧swap構成（既にQwen VAE）。各行内でrefiner条件を固定。', font=font, fill='white')
        for column, title in enumerate(('original', 'VAE swap：N・D保持', 'VAE swap＋U-Net')):
            draw.text((left_margin+gap+column*(w+gap), 120), title, font=font, fill='white')
        for row_index, row in enumerate(('base', 'trained')):
            top = header+row_index*(h+row_label+gap)
            draw.text((12, top+90), '元Anima base' if row == 'base' else '102624-step', font=font, fill='white')
            draw.text((12, top+125), 'refiner OFF' if row == 'base' else 'refiner ON K128', font=small, fill='#c4d0df')
            for column, stage in enumerate(('original', 'nd_swap', 'unet')):
                left = left_margin+gap+column*(w+gap)
                codec = '元VAE 16ch/8x' if row == 'base' and stage == 'original' else 'Qwen2.1 VAE 64ch/16x'
                structure = ('28F（N5152、VAEは保存時から据置）' if row == 'trained' and stage == 'nd_swap'
                    else '28F（N5152）' if stage == 'nd_swap' or row == 'base' and stage == 'original'
                    else '2F/24C/2F（N5152/1288/5152）' if stage == 'unet' else '28C（N1288、保存時の旧swap）')
                draw.text((left, top), codec, font=font, fill='white')
                draw.text((left, top+32), structure, font=small, fill='#c4d0df')
                canvas.paste(images[f'{row}_{name}_{stage}'].resize((w, h), Image.Resampling.LANCZOS), (left, top+row_label))
                if stage != 'original':
                    reference_stage = 'original' if row == 'trained' and stage == 'nd_swap' else 'nd_swap'
                    if reference_stage != stage:
                        first, second = (np.asarray(images[f'{row}_{name}_{s}']).astype(float)/255 for s in (reference_stage, stage))
                        mse = float(((first-second)**2).mean())
                        report['comparisons'][f'{row}_{name}_{stage}'] = dict(reference_stage=reference_stage,
                            psnr_db=None if mse == 0 else float(-10*np.log10(mse)),
                            ssim=float(structural_similarity(first, second, channel_axis=-1, data_range=1.)))
        canvas.save(args.output/f'{name}_matrix.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', args.output, flush=True)


if __name__ == '__main__':
    main()
