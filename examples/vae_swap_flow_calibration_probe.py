"""Opt-in fit an invertible clean codec map against targetE(sourceD(source))."""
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
    parser.add_argument('--paired', type=Path, required=True)
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--generated', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--augment-count', type=int, default=0)
    parser.add_argument('--pairs-cache', type=Path)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.steps < 1 or args.batch_size < 1 or args.augment_count < 0:
        raise ValueError('Calibration steps/batch size must be positive and augmentation count nonnegative')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import numpy as np
    import torch
    from torch.nn import functional as F
    from PIL import Image, ImageDraw, ImageFont
    from skimage.metrics import structural_similarity
    from core.experiments.vae_flow_transport import CodecFlowTransport
    from core.experiments.vae_alignment import fit_orthogonal, metrics
    from core.models.anima.anima_loader import discover_anima_components, load_qwen_image_vae
    from core.models.common.vae_source import resolve_vae_source
    from core.models.components.latent_adapter import NormalizedImageVAE
    from core.models.components.vae_registry import denormalize
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    declaration = dict(json.loads(args.declaration.read_text(encoding='utf-8'))['fresh_alignment'])
    declaration.pop('hidden_grid', None)
    paired = torch.load(args.paired, weights_only=True)
    source = paired['source'].float()
    split = paired.get('split', dict(fit=24, validation=8, test=16))
    fit_count, validation_count, test_count = (split[name] for name in ('fit', 'validation', 'test'))
    if (any(type(n) is not int or n < 1 for n in (fit_count, validation_count, test_count))
            or source.ndim != 4 or source.shape[:2] != (fit_count+validation_count+test_count, 64)
            or min(source.shape[-2:]) < 2):
        raise ValueError('Explicit disjoint splits must cover the packed native codec cache')
    physical_size = [16*value for value in source.shape[-2:]]
    validation_end = fit_count+validation_count
    total_count = len(source)
    augmentation = []
    random = torch.Generator().manual_seed(1741)
    for i in range(args.augment_count):
        indices = torch.randint(fit_count, (2,), generator=random)
        raw = F.pixel_shuffle(source[indices], 2)
        if i % 3 == 0:
            blend = float(torch.rand((), generator=random))*.6+.2
            raw = blend*raw[:1]+(1-blend)*raw[1:]
        else:
            raw = raw[:1]
        turns = i % 4 if raw.shape[-2] == raw.shape[-1] else 2*(i % 2)
        raw = raw.rot90(turns, (-2, -1))
        if i % 2:
            raw = raw.flip(-1)
        gain = .7+.7*float(torch.rand((), generator=random))
        noise = torch.randn(raw.shape, generator=random)
        raw = gain*raw+.1*raw.std((2, 3), keepdim=True)*noise
        augmentation.append(F.pixel_unshuffle(raw, 2))
    augmented = torch.cat(augmentation) if augmentation else source[:0]
    generated = {name: F.pixel_unshuffle(torch.load(args.generated/f'{name}_flat.pt',
        weights_only=True)[:, :, 0], 2) for name in ('portrait', 'landscape')}
    cache_path = args.pairs_cache or args.output/'composed_pairs.pt'
    if args.pairs_cache and not cache_path.is_file():
        raise ValueError('An explicit codec-pair cache must already exist')
    if cache_path.exists():
        cache = torch.load(cache_path, weights_only=True)
        if (cache['fingerprint'] != paired['fingerprint'] or cache['declaration'] != declaration
                or not torch.equal(cache.get('augmented_source', source[:0]), augmented)):
            raise ValueError('Cached codec pairs belong to another calibration')
    else:
        source_vae = load_qwen_image_vae(discover_anima_components(args.original)['vae'],
                                       dtype=torch.float32).cuda().eval().requires_grad_(False)
        pixels = []
        generated_pixels = {}
        with torch.no_grad():
            for i, item in enumerate(torch.cat((source, augmented)).split(1)):
                latent = F.pixel_shuffle(item.cuda(), 2).unsqueeze(2)
                pixels.append(source_vae.decode(denormalize(latent, source_vae)).sample[:, :, 0].clamp(-1, 1).cpu())
                if (i+1) % 8 == 0:
                    print('SOURCE DECODE', i+1, flush=True)
            for name, item in generated.items():
                latent = F.pixel_shuffle(item.cuda(), 2).unsqueeze(2)
                generated_pixels[name] = source_vae.decode(denormalize(latent, source_vae)).sample[:, :, 0].clamp(-1, 1).cpu()
        source_vae.cpu()
        del source_vae
        gc.collect()
        torch.cuda.empty_cache()
        resolved = resolve_vae_source(declaration['source'], arch='anima', download=False)
        codec = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration).cuda().eval().requires_grad_(False)
        target, generated_target = [], {}
        with torch.no_grad():
            for i, item in enumerate(pixels):
                target.append(codec.encode(item.cuda()).latent_dist.mode().cpu())
                if (i+1) % 8 == 0:
                    print('TARGET ENCODE', i+1, flush=True)
            for name, item in generated_pixels.items():
                generated_target[name] = codec.encode(item.cuda()).latent_dist.mode().cpu()
        codec.cpu()
        del codec, resolved
        gc.collect()
        torch.cuda.empty_cache()
        all_target = torch.cat(target)
        cache = dict(source=source, target=all_target[:total_count], pixels=torch.cat(pixels[:total_count]),
            augmented_source=augmented, augmented_target=all_target[total_count:], split=split,
            generated_source=generated, generated_target=generated_target,
            generated_pixels=generated_pixels, fingerprint=paired['fingerprint'], declaration=declaration)
        torch.save(cache, cache_path)
    x, y = cache['source'].cuda(), cache['target'].cuda()
    fit_x = torch.cat((x[:fit_count], cache.get('augmented_source', cache['source'][:0]).cuda()))
    fit_y = torch.cat((y[:fit_count], cache.get('augmented_target', cache['target'][:0]).cuda()))
    if args.initial:
        model = CodecFlowTransport.from_artifact(torch.load(args.initial, weights_only=True)).cuda()
        if (model.width, model.depth) != (args.width, args.depth):
            raise ValueError('Continuation must explicitly retain the codec map width and depth')
    else:
        rotation = fit_orthogonal(fit_x.cpu(), fit_y.cpu()).weight.T
        model = CodecFlowTransport(rotation, width=args.width, depth=args.depth).cuda()
        model.initialize_statistics(fit_x, fit_y)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    generator = torch.Generator(device='cuda').manual_seed(731)

    @torch.no_grad()
    def evaluate(start, end):
        prediction = model(x[start:end], x.new_zeros(end-start))
        result = metrics(prediction, y[start:end])
        result['inverse_mse'] = float((model.inverse(prediction, x.new_zeros(end-start))-x[start:end]).square().mean())
        return result

    initial = evaluate(fit_count, validation_end)
    best, best_step, artifact = initial, 0, model.artifact()
    log = []
    start_time = time.perf_counter()
    for step in range(1, args.steps+1):
        indices = torch.randint(len(fit_x), (args.batch_size,), generator=generator, device='cuda')
        prediction = model(fit_x[indices], x.new_zeros(args.batch_size))
        loss = (prediction-fit_y[indices]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite calibration loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            validation = evaluate(fit_count, validation_end)
            if validation['mse'] < best['mse']:
                best, best_step, artifact = validation, step, model.artifact()
                torch.save(artifact, args.output/'transport.pt')
            row = dict(step=step, train_loss=float(loss.detach()), validation=validation,
                best_step=best_step, grad_norm=float(norm), seconds=time.perf_counter()-start_time)
            log.append(row)
            print('FIT', json.dumps(row), flush=True)
    torch.save(artifact, args.output/'transport.pt')
    model.load_state_dict(artifact['state_dict'])
    model.eval().requires_grad_(False)
    report = dict(scope='Experimental invertible codec calibration; no production model, sampler, training, or U-Net acceptance',
        calibration=dict(fit_images=fit_count, validation_images=validation_count, test_images=test_count, source='packed original-VAE latent',
            augmented_training_pairs=args.augment_count,
            augmentation='Fit split only: native-latent flip/rotation, blend, gain and small noise; fresh exact sourceD/targetE labels',
            target='targetE(sourceD(source)); original reconstruction only, no evaluation prompt images in fitting',
            initial_validation=initial, best_validation=best, best_step=best_step, test=evaluate(validation_end, total_count)),
        original=args.original, paired=str(args.paired), initial=str(args.initial) if args.initial else None,
        declaration=declaration,
        steps=args.steps, width=args.width, depth=args.depth, batch_size=args.batch_size,
        physical_calibration_size=physical_size,
        parameters=sum(p.numel() for p in model.parameters()), seconds=time.perf_counter()-start_time,
        log=log, images={})
    with torch.no_grad():
        predictions = {name: model(value.cuda(), value.new_zeros(len(value)).cuda()).cpu()
                       for name, value in cache['generated_source'].items()}
        for name, value in cache['generated_source'].items():
            report['images'][name] = dict(latent=metrics(predictions[name], cache['generated_target'][name]),
                inverse_mse=float((model.inverse(predictions[name].cuda(), x.new_zeros(1)).cpu()-value).square().mean()))
    model.cpu()
    del model, optimizer, x, y, fit_x, fit_y
    gc.collect()
    torch.cuda.empty_cache()
    resolved = resolve_vae_source(declaration['source'], arch='anima', download=False)
    codec = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration).cuda().eval().requires_grad_(False)
    images = {}

    def to_image(tensor):
        pixels = ((tensor[0].float().clamp(-1, 1)+1)*127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(pixels)

    with torch.no_grad():
        for name in generated:
            images[name+'_original'] = to_image(cache['generated_pixels'][name])
            for label, latent in (('mapped', predictions[name]), ('codec_control', cache['generated_target'][name])):
                image = to_image(codec.decode(latent.cuda()).sample)
                images[name+'_'+label] = image
                a, b = (np.asarray(image).astype(float)/255, np.asarray(images[name+'_original']).astype(float)/255)
                error = float(((a-b)**2).mean())
                report['images'][name][label] = dict(psnr_db=float(-10*np.log10(max(error, 1e-20))),
                    ssim=float(structural_similarity(a, b, channel_axis=-1, data_range=1.)))
            for label in ('original', 'mapped', 'codec_control'):
                images[name+'_'+label].save(args.output/f'{name}_{label}.png')
    font = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 17)
    w, h, gap, header, label_h = 736, 448, 12, 110, 60
    canvas = Image.new('RGB', (3*(w+gap)+gap, header+2*(h+label_h+gap)), '#171b21')
    draw = ImageDraw.Draw(canvas)
    for i, text in enumerate(('Anima元baseの生成latentで境界変換のみ検証（新しいswapモデルの生成結果ではない）',
            f'元VAE16ch/8x → Qwen2.1 VAE64ch/16x / F0：可逆coupling {args.depth}段、幅{args.width} / fit {fit_count}＋拡張{args.augment_count}・val {validation_count}・test {test_count}',
        f'元の独立N5152・D2048・28 block / refiner OFF / 両codec {physical_size[1]}×{physical_size[0]}px校正、表示1472×896 / 評価promptは校正に未使用')):
        draw.text((gap, 8+28*i), text, font=font, fill='white')
    for row, name in enumerate(generated):
        for col, label in enumerate(('original', 'mapped', 'codec_control')):
            left, top = gap+col*(w+gap), header+row*(h+label_h+gap)
            draw.text((left, top), f'{name} | '+dict(original='元VAE decode', mapped='学習したF0 → Qwen VAE decode',
                codec_control='Qwen E/D 再構成control')[label], font=font, fill='white')
            if label != 'original':
                stats = report['images'][name][label]
                draw.text((left, top+26), f"PSNR {stats['psnr_db']:.2f}dB / SSIM {stats['ssim']:.5f}", font=font, fill='#c4d0df')
            canvas.paste(images[name+'_'+label].resize((w, h), Image.Resampling.LANCZOS), (left, top+label_h))
    canvas.save(args.output/'comparison.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', json.dumps(report['images']), flush=True)


if __name__ == '__main__':
    main()
