"""Render codec/bridge/denoising controls with reference-based image errors."""
import argparse
import json
from pathlib import Path


def load_image(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert('RGB').copy()


def scores(prediction, reference):
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from skimage.metrics import structural_similarity
    first, second = (np.asarray(image).astype(np.float64)/255 for image in (prediction, reference))
    error = first-second
    mse = float((error**2).mean())
    luma_error = error@np.array([.2126, .7152, .0722])
    high = luma_error-gaussian_filter(luma_error, 1.)
    return dict(mse=mse, mae_255=float(abs(error).mean()*255),
        psnr_db=None if mse == 0 else float(-10*np.log10(mse)),
        ssim=float(structural_similarity(first, second, channel_axis=-1, data_range=1.)),
        highpass_error_rms_255=float((high[4:-4, 4:-4]**2).mean()**.5*255))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--rois', type=Path, required=True)
    args = parser.parse_args()
    from PIL import Image, ImageDraw, ImageFont
    report = json.loads((args.output/'attribution.json').read_text(encoding='utf-8'))
    if not report.get('completed'):
        raise ValueError('GPU experiment has not completed')
    rois = json.loads(args.rois.read_text(encoding='utf-8'))
    previous = json.loads((args.previous/'report.json').read_text(encoding='utf-8'))
    cases = report['selection']['cases']
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 19)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    codec_arms = [
        ('teacher', 'Teacher RGB', 'No model; shared preprocessed canvas'),
        ('original_mode', 'Original VAE: mode', '16ch / 8x; DiT bypassed'),
        ('target_mode', 'Qwen2.1 VAE: mode', '64ch / 16x; DiT bypassed'),
        ('target_sample', 'Qwen2.1 VAE: sample', 'Posterior seed 611809508; DiT bypassed'),
        ('input_oracle', 'Input A inverse: ORACLE', 'Teacher used for diagnostic; NO DiT'),
        ('output_oracle', 'Output B capacity: ORACLE', 'Teacher used for diagnostic; NO DiT')]
    denoise_arms = [
        ('target_sample', 'Target VAE sample reconstruction', 'Reference latent for this panel'),
        ('single_0.0625', 'One prediction at sigma .0625', 'CFG1; x_clean = x_t - sigma*v'),
        ('single_0.25', 'One prediction at sigma .25', 'CFG1; x_clean = x_t - sigma*v'),
        ('single_0.5', 'One prediction at sigma .5', 'CFG1; x_clean = x_t - sigma*v'),
        ('tail_cfg1', 'Teacher-noised tail: CFG1', 'Start sigma .25; Euler32 to zero'),
        ('tail_cfg3.5', 'Teacher-noised tail: CFG3.5', 'Start sigma .25; Euler32 to zero')]
    noise_arms = [
        ('target_sample', 'Target VAE sample reconstruction', 'Clean latent; no diffusion noise'),
        ('noisy_025', 'No denoising: noisy input', 'x_t = .75*x_clean + .25*noise'),
        ('single_0.25', 'One clean estimate', 'Sigma .25, CFG1'),
        ('tail_cfg1', 'Denoised tail: CFG1', 'Sigma .25 to zero, Euler32')]
    readout_arms = [
        ('target_sample', 'Target VAE sample reconstruction', 'Held-out teacher; no fitting on this image'),
        ('bridge_fp32_025', 'Current output bridge', 'Same frozen DiT features; B in FP32; sigma .25'),
        ('crossfit_025', 'Output bridge refit on OTHER 2 images', 'Held-out image; residual 3x3 fit; ridge .01')]
    common = [
        f"Run184 fixed step {report['checkpoint_step']} | sha256 {report['checkpoint_sha256'][:16]} | TF32 OFF",
        'Frozen Anima: flat ssDiT, 28 blocks, patch2, N1024 / D2048; U-Net / SDXL-like / refiner OFF',
        '1024x1024; original VAE latent [1,16,1,128,128]; target native normalized latent [1,64,1,64,64]',
        'Target Qwen2.1 VAE 64ch/16x, bridge80ch; FP32 VAE/weights/state; BF16 DiT; full decode, no tiles',
        'Teacher RGB: EXIF, white alpha composite, Lanczos letterbox (no crop); metrics exclude letterbox padding',
    ]

    def wrap(draw, text, font, width):
        lines, current = [], ''
        for word in text.split():
            trial = (current+' '+word).strip()
            if current and draw.textlength(trial, font=font) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        return [*lines, current]

    def sheet(name, columns, notes, *, crop=None, cell=320, rows=cases):
        gap, row_label = 12, 32
        width = len(columns)*(cell+gap)+gap
        draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))
        lines = [line for text in [*common, *notes] for line in wrap(draw, text, font, width-24)]
        header = len(lines)*23+112
        canvas = Image.new('RGB', (width, header+len(rows)*(cell+row_label+gap)+34), '#171b21')
        draw = ImageDraw.Draw(canvas)
        for i, line in enumerate(lines):
            draw.text((12, 7+23*i), line, font=font, fill='white')
        for col, (_, title, subtitle) in enumerate(columns):
            x = gap+col*(cell+gap)
            title_lines = wrap(draw, title, small, cell)
            subtitle_lines = wrap(draw, subtitle, small, cell)
            for i, line in enumerate(title_lines+subtitle_lines):
                draw.text((x, header-100+i*22), line, font=small,
                          fill='white' if i<len(title_lines) else '#c0ccd8')
        for row, case in enumerate(rows):
            label = case['label']
            y = header+row*(cell+row_label+gap)
            text = label + (f" | fixed ROI {rois[label][crop]}" if crop else ' | exact same image/state across row')
            draw.text((12, y), text, font=font, fill='white')
            for col, (arm, _, _) in enumerate(columns):
                image = (load_image(case['teacher_png']) if arm == 'teacher' else
                         load_image(args.output/(label+'_'+arm+'.png')))
                if crop:
                    image = image.crop(rois[label][crop]).resize((cell, cell), Image.Resampling.NEAREST)
                elif cell != 1024:
                    image = image.resize((cell, cell), Image.Resampling.LANCZOS)
                canvas.paste(image, (gap+col*(cell+gap), y+row_label))
        draw.text((12, canvas.height-26), 'Diagnostic teacher-assisted reconstruction / denoising. These teacher panels are NOT text-to-image generation.', font=small, fill='#c0ccd8')
        canvas.save(args.output/(name+'.png'))

    for name, columns, notes in [
        ('codec_bridge_matrix', codec_arms, ['ORACLE columns test information/range capacity; A and B are NOT assumed to be mutual inverses.']),
        ('denoising_matrix', denoise_arms, [f"Shared CUDA FP32 diffusion noise seed {report['seed']}; same teacher caption; Flash requested (masked calls native)"]),
        ('noise_removal_matrix', noise_arms, ['Controlled noise-input baseline: reconstruction error includes residual uncertainty; no exact sample recovery is assumed.']),
        ('readout_crossfit_matrix', readout_arms, ['Only output B is refitted on 2 other images at 3 sigmas; A / DiT / noise residual remain frozen.'])]:
        sheet(name, columns, notes)
        sheet(name+'_full_resolution', columns, notes, cell=1024)
        for crop in ('face', 'clothing'):
            sheet(name+'_'+crop, columns, [f'Fixed 160x160 {crop} crop; 2x NEAREST enlargement; same coordinates in every column.'], crop=crop)

    metrics = dict(definition='Pixel errors against references; highpass error is luma residual minus Gaussian(sigma1), RMS excludes 4px ROI border. Not an absolute artifact detector.', cases={})
    all_arms = list(dict.fromkeys(arm for arm, _, _ in [*codec_arms, *denoise_arms, *readout_arms, *noise_arms]))
    for case in cases:
        label = case['label']
        teacher = load_image(case['teacher_png'])
        target = load_image(args.output/(label+'_target_sample.png'))
        values = {}
        for arm in all_arms:
            image = teacher if arm == 'teacher' else load_image(args.output/(label+'_'+arm+'.png'))
            values[arm] = {}
            for reference_name, reference in [('teacher', teacher), ('target_sample', target)]:
                values[arm][reference_name] = {region:scores(image.crop(box), reference.crop(box))
                    for region, box in dict(content=case['content_box'], **rois[label]).items()}
        metrics['cases'][label] = values
    draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    cycle_lines = [line for text in common[:4]+['Previous Euler40, CFG3.5, seed611809507 | PNG -> target VAE mode -> full decode',
        'This cycle changes a generated image; its difference scores do not measure absolute quality.']
        for line in wrap(draw, text, small, 1036)]
    cycle_header = len(cycle_lines)*23+24
    cycle = Image.new('RGB', (2*512+36, cycle_header+len(previous['cases'])*(512+58)), '#171b21')
    draw = ImageDraw.Draw(cycle)
    for i, text in enumerate(cycle_lines):
        draw.text((12, 8+23*i), text, font=small, fill='white')
    for row, case in enumerate(previous['cases']):
        label = case['label']
        y = cycle_header+row*(512+58)
        draw.text((12,y),case['character'].replace(chr(92),''),font=font,fill='white')
        first = load_image(args.previous/(label+'_euler40.png'))
        second = load_image(args.output/(label+'_generated_reencoded.png'))
        for col, image in enumerate((first, second)):
            draw.text((12+col*524,y+23),'Original generated PNG' if col==0 else 'Target VAE re-encoded/decode',font=small,fill='white')
            cycle.paste(image.resize((512,512),Image.Resampling.LANCZOS),(12+col*524,y+45))
        metrics.setdefault('generated_cycle_change',{})[label] = scores(second,first)
    cycle.save(args.output/'generated_cycle_matrix.png')
    (args.output/'image_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    for name, values in metrics['cases'].items():
        print(name, json.dumps({arm:round(values[arm]['teacher']['content']['psnr_db'] or 100.,3)
              for arm in all_arms if arm != 'teacher'}))
    print('Saved matrices and image_metrics.json',args.output.resolve())


if __name__ == '__main__':
    main()
