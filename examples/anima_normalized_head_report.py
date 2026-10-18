"""Render teacher-target frozen normalized-head witnesses and their image errors."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from PIL import Image, ImageDraw, ImageFont
    from anima_artifact_attribution_report import load_image, scores
    report = json.loads((args.output/'head_capacity.json').read_text(encoding='utf-8'))
    if not report.get('completed'):
        raise ValueError('Witness decoding has not completed')
    rois = json.loads((args.previous/'rois.json').read_text(encoding='utf-8'))
    source = json.loads((args.previous/'attribution.json').read_text(encoding='utf-8'))
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 19)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    cases = source['selection']['cases']
    metrics = dict(reference='Same target VAE posterior-sample reconstruction; PNG RGB errors, not a generation score', cases={})

    def image_for(case, sigma, kind):
        if kind == 'reference':
            path = args.previous/(case['label']+'_target_sample.png')
        elif kind == 'actual_dit':
            path = args.previous/(case['label']+'_single_0.25.png')
        else:
            path = args.output/(case['label']+f'_s{sigma:g}_'+kind+'.png')
        return load_image(path)

    def wrap(draw, text, style, width):
        lines, current = [], ''
        for word in text.split():
            trial = (current+' '+word).strip()
            if current and draw.textlength(trial, font=style)>width:
                lines.append(current)
                current = word
            else:
                current = trial
        return [*lines, current]

    def sheet(sigma, columns, *, crop=None, cell=320):
        gap, label_height = 12, 32
        width = gap+len(columns)*(cell+gap)
        draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))
        common = [
            f"Fixed run184 step129000 | sha256 {source['checkpoint_sha256'][:16]} | all checkpoint weights FROZEN",
            'Anima flat ssDiT 28 blocks, patch2, N1024/D2048; U-Net / SDXL-like / refiner OFF',
            'Qwen2.1 VAE 64ch/16x; 1024x1024; native normalized latent [1,64,1,64,64]; bridge80ch',
            f'Sigma {sigma:g}: x_t=(1-sigma)*teacher_latent+sigma*noise; shared seed611809507; target v=noise-clean',
            'Only free pre-LayerNorm hidden is solved; actual LayerNorm/AdaLN/linear/B re-evaluated; TF32 OFF',
            'BF16 column: same solved hidden, actual BF16 timestep/head/bridge; VAE FP32 full decode, no tiles',
            'TEACHER-TARGET ORACLE; no DiT trunk or text in oracle columns; NOT text-to-image generation',
            ('Fixed 160x160 '+crop+' ROI; 2x nearest enlargement' if crop else 'Same 1024x1024 canvas; no region alignment or crop changes')]
        lines = [line for text in common for line in wrap(draw, text, font, width-24)]
        column_lines = [(wrap(draw, title, small, cell), wrap(draw, subtitle, small, cell))
                        for _, title, subtitle in columns]
        column_height = max(len(title)+len(subtitle) for title, subtitle in column_lines)*22+20
        header = len(lines)*23+column_height+24
        canvas = Image.new('RGB', (width, header+len(cases)*(cell+label_height+gap)+32), '#171b21')
        draw = ImageDraw.Draw(canvas)
        for i, line in enumerate(lines):
            draw.text((12, 7+23*i), line, font=font, fill='white')
        for col, (title, subtitle) in enumerate(column_lines):
            for i, line in enumerate(title+subtitle):
                draw.text((gap+col*(cell+gap), header-column_height+i*22), line,
                    font=small, fill='white' if i<len(title) else '#c0ccd8')
        for row, case in enumerate(cases):
            name = case['label']
            y = header+row*(cell+label_height+gap)
            draw.text((12, y), name+(f' | ROI {rois[name][crop]}' if crop else ''), font=font, fill='white')
            for col, (kind, _, _) in enumerate(columns):
                image = image_for(case, sigma, kind)
                if crop:
                    image = image.crop(rois[name][crop]).resize((cell, cell), Image.Resampling.NEAREST)
                elif cell != 1024:
                    image = image.resize((cell, cell), Image.Resampling.LANCZOS)
                canvas.paste(image, (gap+col*(cell+gap), y+label_height))
        draw.text((12, canvas.height-25), 'Capacity witnesses optimize features against the teacher; they do not show the DiT learning or generating these features.', font=small, fill='#c0ccd8')
        suffix = '_'+crop if crop else '_full_resolution' if cell==1024 else ''
        canvas.save(args.output/(f'matrix_s{sigma:g}'+suffix+'.png'))

    for sigma in report['sigmas']:
        columns = [('reference', 'Target VAE reference', 'Teacher encode/sample/decode; no DiT')]
        if sigma == .25:
            columns.append(('actual_dit', 'Actual DiT prediction', 'CFG1, sigma .25, one clean estimate'))
        columns.extend([
            ('free_bridge', 'Free80ch -> B: ORACLE', 'No head constraints; teacher-target inverse'),
            ('normalized_fp32', 'Actual normalized head: ORACLE', 'Solved pre-LN hidden -> LN/AdaLN/head/B; FP32'),
            ('normalized_bf16', 'Same hidden: BF16 runtime head', 'Actual timestep + head + B in BF16 autocast')])
        sheet(sigma, columns)
        sheet(sigma, columns, cell=1024)
        for region in ('face', 'clothing'):
            sheet(sigma, columns, crop=region)
        for case in cases:
            key = case['label']+f'_s{sigma:g}'
            reference = image_for(case, sigma, 'reference')
            values = {}
            for kind, _, _ in columns:
                candidate = image_for(case, sigma, kind)
                values[kind] = {region: scores(candidate.crop(box), reference.crop(box))
                    for region, box in dict(content=case['content_box'], **rois[case['label']]).items()}
            metrics['cases'][key] = values
            print(key, json.dumps({kind: values[kind]['content']['psnr_db'] for kind, _, _ in columns}), flush=True)
    (args.output/'image_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
