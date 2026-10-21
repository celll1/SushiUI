"""Render private matched-ROI matrices without copying dataset artwork to Git."""
import argparse
from pathlib import Path
from statistics import mean, median
from examples.anima_smallset_head_support import read, save


def render(here):
    from PIL import Image, ImageDraw, ImageFont
    selection = read(here / 'selection.json')
    calibration = read(here / 'calibration/report.json')
    original = here / 'original/raw_final'
    raw = here / 'swap/raw_final'
    fits = {name: here / 'calibration' / name for name in calibration['conditions'] if 'ridge0.001' in name}
    conditions = dict(original=original, swap_raw=raw, **fits)
    summary = dict(conditions={}, train_gate=dict(psnr_db=28, ssim=.90), teacher_at_inference=False,
        original_objective='velocity', swap_objective='clean', training_updates_per_arm=4000,
        trained_images=8, readout_calibration_images=[8], entirely_unseen_images=0)
    for name, directory in conditions.items():
        result = read(directory / 'evaluation.json')
        summary['conditions'][name] = dict(groups={}, train_numeric_pass=result['train_numeric_pass'])
        for group, rows in [('trained8', selection['train'])]:
            labels = {row['label'] for row in rows}
            metrics = [v for stem, v in result['pixel_metrics'].items() if stem.split('_seed')[0] in labels]
            values = {}
            for region in ('full', 'content', 'face', 'clothing'):
                psnr = [r[region]['psnr_db'] for r in metrics]
                ssim = [r[region]['ssim'] for r in metrics]
                values[region] = dict(psnr_mean=mean(psnr), psnr_median=median(psnr), psnr_min=min(psnr),
                    ssim_mean=mean(ssim), ssim_min=min(ssim),
                    passes=sum(p >= 28 and s >= .9 for p, s in zip(psnr, ssim)), count=len(psnr))
            summary['conditions'][name]['groups'][group] = values
    save(here / 'summary.json', summary)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
    primary = [('teacher', 'Teacher'), ('original_vae', 'Original VAE16/s8'),
        ('original', 'Original native16, raw4000'), ('swap_vae', 'Qwen2.1 VAE64/s16'),
        ('swap_raw', 'Native64 clean, raw4000'),
        ('fit8_W0Wt_ridge0.001', 'Shared head /8 train images')]
    time_columns = [('swap_vae', 'Frozen Qwen2.1 VAE'), ('swap_raw', 'Raw4000'),
        ('fit8_W0_ridge0.001', '8images / W0 only'), ('fit8_W0Wt_ridge0.001', '8images / W0+sigmaWt')]
    def path(row, name, seed):
        if name in ('teacher', 'original_vae', 'swap_vae'):
            return here / (row['label'] + '_' + name + '.png')
        return conditions[name] / (row['label'] + '_seed' + str(seed) + '.png')
    for title, columns in [('primary', primary), ('time_head', time_columns)]:
        for group, rows in [('train_first4', selection['train'][:4]), ('train_last4', selection['train'][4:])]:
            for seed in (611809507, 918273645):
                for region in ('full', 'face', 'clothing'):
                    size, gap, top, caption = 256, 10, 150, 32
                    canvas = Image.new('RGB', (len(columns) * (size + gap) + gap,
                        top + 4 * (size + caption + gap)), '#171b21')
                    draw = ImageDraw.Draw(canvas)
                    headers = [f'8-image memorization | {group} / {region} | seed{seed}, pureT2I Euler40, shift3, CFG1 /1024x1024',
                        'All: original Anima base / flat28 ssDiT / N4096 D2048 / FP32 masters,BF16 compute; frozen TE,LLM adapter,VAE',
                        'Original: native16ch/stride8 [1,16,1,128,128],patch2,velocity | swap: target64ch/stride16 [1,64,1,64,64],token lift,clean',
                        '4000SGD BS1 (500exposures/image),LR3e-5 warmup20/cosine.1; shared ridge.001 W0(+sigmaWt),16offline noisy states/image',
                        'No80ch, output bridge or R; input/spatial halos retained. Teachers only OFFLINE targets, no teacher/reference at inference.',
                        'All8 images are trained AND share the same calibrated head. No unseen-image gate. Original/swap objectives differ.']
                    for i, line in enumerate(headers):
                        draw.text((gap, 5 + 23 * i), line, font=font, fill='white')
                    for i, row in enumerate(rows):
                        for j, (name, label) in enumerate(columns):
                            x, y = gap + j * (size + gap), top + i * (size + caption + gap)
                            draw.text((x, y), row['label'] + ' / ' + label, font=font, fill='white')
                            image = Image.open(path(row, name, seed)).convert('RGB')
                            if region != 'full':
                                image = image.crop(row['rois'][region])
                            canvas.paste(image.resize((size, size), Image.Resampling.LANCZOS if region == 'full' else Image.Resampling.NEAREST), (x, y + caption))
                    canvas.save(here / f'matrix_{title}_{group}_{region}_seed{seed}.png')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    render(args.root.resolve())
