"""Opt-in refine the experimental codec coordinates with frozen target decode loss."""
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
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.steps < 1:
        raise ValueError('RGB calibration steps must be positive')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/'backend')]
    os.environ['HF_HUB_OFFLINE'] = '1'
    import numpy as np
    import torch
    from torch.nn import functional as F
    from PIL import Image, ImageDraw, ImageFont
    from skimage.metrics import structural_similarity
    from core.experiments.vae_flow_transport import CodecFlowTransport
    from core.experiments.vae_alignment import metrics
    from core.models.anima.anima_loader import discover_anima_components, load_qwen_image_vae
    from core.models.components.vae_registry import denormalize
    from core.models.components.latent_adapter import NormalizedImageVAE
    from core.models.common.vae_source import resolve_vae_source
    torch.set_num_threads(8)
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    cache = torch.load(args.pairs, weights_only=True)
    split = cache.get('split', dict(fit=24, validation=8, test=16))
    fit_count, validation_count, test_count = (split[name] for name in ('fit', 'validation', 'test'))
    if (any(type(n) is not int or n < 1 for n in (fit_count, validation_count, test_count))
            or len(cache['source']) != fit_count+validation_count+test_count):
        raise ValueError('Explicit RGB calibration splits must cover the cache')
    validation_end = fit_count+validation_count
    fit_x = torch.cat((cache['source'][:fit_count], cache['augmented_source']))
    fit_y = torch.cat((cache['target'][:fit_count], cache['augmented_target']))
    pixel_path = args.output/'fit_pixels.pt'
    if pixel_path.exists():
        pixel_cache = torch.load(pixel_path, weights_only=True)
        if pixel_cache['fingerprint'] != cache['fingerprint'] or pixel_cache['count'] != len(fit_x):
            raise ValueError('RGB cache belongs to another calibration')
        fit_pixels = pixel_cache['pixels']
    else:
        pixels = [cache['pixels'][:fit_count]]
        if len(cache['augmented_source']):
            source_vae = load_qwen_image_vae(discover_anima_components(args.original)['vae'],
                dtype=torch.float32).cuda().eval().requires_grad_(False)
            with torch.no_grad():
                for i, item in enumerate(cache['augmented_source'].split(1)):
                    native = F.pixel_shuffle(item.cuda(), 2).unsqueeze(2)
                    pixels.append(source_vae.decode(denormalize(native, source_vae)).sample[:, :, 0].clamp(-1, 1).cpu())
                    if (i+1) % 32 == 0:
                        print('RGB LABELS', i+1, flush=True)
            source_vae.cpu()
            del source_vae
            gc.collect()
            torch.cuda.empty_cache()
        fit_pixels = torch.cat(pixels)
        torch.save(dict(fingerprint=cache['fingerprint'], count=len(fit_x), pixels=fit_pixels), pixel_path)
        del pixels
    declaration = cache['declaration']
    resolved = resolve_vae_source(declaration['source'], arch='anima', download=False)
    codec = NormalizedImageVAE(resolved.load_module(torch_dtype=torch.float32), declaration).cuda().eval().requires_grad_(False)
    model = CodecFlowTransport.from_artifact(torch.load(args.initial, weights_only=True)).cuda()
    fit_x, fit_y = fit_x.cuda(), fit_y.cuda()
    validation_x = cache['source'][fit_count:validation_end].cuda()
    validation_y = cache['target'][fit_count:validation_end].cuda()
    validation_pixels = cache['pixels'][fit_count:validation_end].cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(2731)

    def loss_terms(prediction, reference, predicted_latent, expected_latent):
        rgb = (prediction-reference).square().mean()
        edge = ((prediction[..., 1:, :]-prediction[..., :-1, :])-
            (reference[..., 1:, :]-reference[..., :-1, :])).square().mean()
        edge = edge+((prediction[..., :, 1:]-prediction[..., :, :-1])-
            (reference[..., :, 1:]-reference[..., :, :-1])).square().mean()
        latent = (predicted_latent-expected_latent).square().mean()
        return rgb+.25*edge+.001*latent, dict(rgb=float(rgb.detach()), edge=float(edge.detach()), latent=float(latent.detach()))

    @torch.no_grad()
    def evaluate():
        values = []
        for i in range(validation_count):
            prediction = model(validation_x[i:i+1], validation_x.new_zeros(1))
            pixels = codec.decode(prediction).sample
            total, terms = loss_terms(pixels, validation_pixels[i:i+1], prediction, validation_y[i:i+1])
            values.append(dict(total=float(total), **terms))
        return {key: sum(row[key] for row in values)/len(values) for key in values[0]}

    initial = evaluate()
    best, best_step, artifact = initial, 0, model.artifact()
    log = []
    start = time.perf_counter()
    for step in range(1, args.steps+1):
        index = int(torch.randint(len(fit_x), (), generator=generator))
        prediction = model(fit_x[index:index+1], fit_x.new_zeros(1))
        pixels = codec.decode(prediction).sample
        reference = fit_pixels[index:index+1].cuda()
        loss, terms = loss_terms(pixels, reference, prediction, fit_y[index:index+1])
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite RGB calibration loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % 50 == 0 or step == args.steps:
            validation = evaluate()
            if validation['total'] < best['total']:
                best, best_step, artifact = validation, step, model.artifact()
                torch.save(artifact, args.output/'transport.pt')
            row = dict(step=step, train=float(loss.detach()), terms=terms, validation=validation,
                best_step=best_step, grad_norm=float(norm), seconds=time.perf_counter()-start)
            log.append(row)
            print('RGB FIT', json.dumps(row), flush=True)
    torch.save(artifact, args.output/'transport.pt')
    model.load_state_dict(artifact['state_dict'])
    report = dict(scope='Experimental clean codec mapping, not a generation or production acceptance',
        original=args.original, initial=str(args.initial), pairs=str(args.pairs), steps=args.steps,
        selection='Validation RGB+edge+.001 latent loss; test and generation latents excluded from fitting',
        fit_images=fit_count, augmentation=len(cache['augmented_source']),
        validation_images=validation_count, test_images=test_count,
        physical_calibration_size=[16*value for value in cache['source'].shape[-2:]],
        initial_validation=initial, best_validation=best, best_step=best_step,
        seconds=time.perf_counter()-start, log=log, images={})
    with torch.no_grad():
        predicted = model(cache['source'][validation_end:].cuda(), fit_x.new_zeros(test_count))
        report['test_latent'] = metrics(predicted.cpu(), cache['target'][validation_end:])
        errors = []
        for i in range(test_count):
            decoded = codec.decode(predicted[i:i+1]).sample
            errors.append(float((decoded.cpu()-cache['pixels'][validation_end+i:validation_end+i+1]).square().mean()))
        report['test_rgb_mse_normalized_minus1_plus1'] = sum(errors)/len(errors)
    images = {}

    def to_image(value):
        array = ((value[0].float().clamp(-1, 1)+1)*127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(array)

    with torch.no_grad():
        for name, value in cache['generated_source'].items():
            prediction = model(value.cuda(), fit_x.new_zeros(1))
            images[name+'_original'] = to_image(cache['generated_pixels'][name])
            report['images'][name] = dict(latent=metrics(prediction.cpu(), cache['generated_target'][name]))
            for label, latent in (('mapped', prediction), ('codec_control', cache['generated_target'][name].cuda())):
                image = to_image(codec.decode(latent).sample)
                images[name+'_'+label] = image
                a, b = (np.asarray(item).astype(float)/255 for item in (image, images[name+'_original']))
                mse = float(((a-b)**2).mean())
                report['images'][name][label] = dict(psnr_db=float(-10*np.log10(max(mse, 1e-20))),
                    ssim=float(structural_similarity(a, b, channel_axis=-1, data_range=1.)))
            for label in ('original', 'mapped', 'codec_control'):
                images[name+'_'+label].save(args.output/f'{name}_{label}.png')
    w, h, gap, header, label_h = 736, 448, 12, 110, 62
    canvas = Image.new('RGB', (3*(w+gap)+gap, header+2*(h+label_h+gap)), '#171b21')
    font = ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc', 17)
    draw = ImageDraw.Draw(canvas)
    for i, text in enumerate(('元Anima baseの生成latentで境界変換のみ検証 / 生成経路の検証ではない / refiner OFF',
        f'元VAE16ch/8x → 可逆F0 → Qwen2.1 VAE64ch/16x / RGB・edge・latent損失 / fit {fit_count}＋拡張{len(cache["augmented_source"])}・val {validation_count}・test {test_count}',
        '元の独立N5152・D2048・全28 block / 1472×896 / 評価promptはfitに未使用')):
        draw.text((gap, 8+28*i), text, font=font, fill='white')
    for row, name in enumerate(cache['generated_source']):
        for col, label in enumerate(('original', 'mapped', 'codec_control')):
            left, top = gap+col*(w+gap), header+row*(h+label_h+gap)
            draw.text((left, top), name+' | '+dict(original='元VAE decode', mapped='RGB校正F0 → Qwen decode',
                codec_control='Qwen E/D 再構成control')[label], font=font, fill='white')
            if label != 'original':
                stats = report['images'][name][label]
                draw.text((left, top+27), f"PSNR {stats['psnr_db']:.2f}dB / SSIM {stats['ssim']:.5f}", font=font, fill='#c4d0df')
            canvas.paste(images[name+'_'+label].resize((w, h), Image.Resampling.LANCZOS), (left, top+label_h))
    canvas.save(args.output/'comparison.png')
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('FINISHED', json.dumps(report['images']), flush=True)


if __name__ == '__main__':
    main()
