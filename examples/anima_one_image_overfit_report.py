"""Render explicitly labeled T2I, teacher-denoise and VAE controls for one-image FT."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--earlier',type=Path)
    parser.add_argument('--nd-baseline',type=Path)
    parser.add_argument('--lift-lr-baseline',type=Path)
    args = parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = args.output
    report = json.loads((output/'overfit.json').read_text(encoding='utf-8'))
    assert report['complete'] and report['vae_before_after_max_pixel_error'] == 0
    updates = report['updates_completed']
    initial_updates = report.get('initial_updates',0)
    token_count=report.get('N',1024)
    base_lr = next(group['lr'] for group in report['groups'] if group['name']=='base')
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path),18) if font_path.exists() else ImageFont.load_default(size=18)
    large = ImageFont.truetype(str(font_path),21) if font_path.exists() else font
    rois = dict(face=(270,105,430,265),clothing=(175,470,335,630))
    metrics = dict(vae={},t2i={},denoising={},rois=rois)
    with Image.open(output/'teacher_pixels.png') as source:
        teacher = source.convert('RGB')
    with Image.open(output/'vae_before.png') as source:
        reference = source.convert('RGB')
    for stem in ('vae_before','vae_after','vae_fp32'):
        with Image.open(output/(stem+'.png')) as source:
            metrics['vae'][stem] = image_metrics(source,teacher)
    def image_errors(path):
        with Image.open(path) as source:
            value = source.convert('RGB')
        return dict(vs_training_vae=image_metrics(value,reference),vs_teacher=image_metrics(value,teacher),
            crops={name:image_metrics(value.crop(box),reference.crop(box)) for name,box in rois.items()})
    rows = [(seed,1.) for seed in report['generation_seeds']]+[(report['generation_seeds'][0],3.5)]
    for update in (0,updates):
        for seed,cfg in rows:
            stem = f'u{update:05d}_t2i_seed{seed}_cfg{cfg:g}'
            metrics['t2i'][stem] = image_errors(output/(stem+'.png'))
        for sigma in (.0625,.125,.25,.5,.75,.95):
            stem = f'u{update:05d}_single_s{sigma:g}'
            metrics['denoising'][stem] = image_errors(output/(stem+'.png'))
    (output/'image_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    common = [
        f'Anima | flat ssDiT 28 blocks | native patch2 | N={token_count}, D=2048 | U-Net / SDXL-like / refiner OFF',
        'Qwen-Image2.1 VAE 64ch / 16x | native normalized latent [1,64,1,64,64] (B,C,T,H,W) | 1024x1024 pixels',
        f'Source: run184 step129000 | one-image updates {initial_updates} -> {initial_updates+updates} | batch1, fresh AdamW8bit, LR{base_lr:g}, IO x10, warmup200',
        'FP32 weights/VAE/state/CFG/Euler; BF16 DiT; SDPA; TF32 OFF | same prompt + held-out noise before/after',
        'Teacher: downscale only | frozen VAE: fixed BF16 training posterior sample, full-canvas FP32 decode, PNG',
        'Condition: fixed private dataset caption; negative=empty | full text: private overfit.json teacher.caption',
        f'Clipping: per-parameter x{report["clipping"]["factor"]:g}, warmup{report["clipping"]["warmup"]}; global max norm={report["clipping"]["global_clip"]}',
    ]
    if report.get('lift_feature_lr_factor',1)!=1:
        common.append(f'Only lift fine_input + phase LR x{report["lift_feature_lr_factor"]:g}; position_mix + common DiT remain at base LR')
    def draw_matrix(name,rowspec,width,height,header_lines,crop=None,nearest=False):
        gap,caption = 12,96
        columns = len(rowspec[0])
        canvas_width = columns*(width+gap)+gap
        wrapped = []
        for text in header_lines:
            line = ''
            for word in text.split():
                proposed = (line+' '+word).strip()
                if line and large.getlength(proposed)>canvas_width-2*gap:
                    wrapped.append(line); line = word
                else:
                    line = proposed
            wrapped.append(line)
        header = 28*(len(wrapped)+1)
        canvas = Image.new('RGB',(canvas_width,header+len(rowspec)*(height+caption+gap)),'#171b21')
        draw = ImageDraw.Draw(canvas)
        for index,line in enumerate(wrapped):
            draw.text((gap,10+28*index),line,font=large if index==0 else font,fill='white')
        for row,cells in enumerate(rowspec):
            for col,(stem,lines) in enumerate(cells):
                x,y = gap+col*(width+gap),header+row*(height+caption+gap)
                for index,line in enumerate(lines):
                    draw.text((x,y+27*index),line,font=font,fill='white' if index==0 else '#c4d0df')
                with Image.open(output/(stem+'.png')) as source:
                    image = source.convert('RGB')
                    if crop is not None: image = image.crop(crop)
                    image = image.resize((width,height),Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
                    canvas.paste(image,(x,y+caption))
        canvas.save(output/(name+'.png'))
    generation_rows = []
    for seed,cfg in rows:
        generation_rows.append([
            ('teacher_pixels',['Teacher training pixels','Real source -> one Lanczos resize','No teacher is passed to T2I']),
            ('vae_before',['VAE reconstruction BEFORE','Frozen target VAE, BF16 train latent','Same reference in every row']),
            (f'u00000_t2i_seed{seed}_cfg{cfg:g}',['T2I BEFORE',f'{initial_updates} updates / CFG{cfg:g} / shift3',f'Noise only, seed {seed}']),
            (f'u{updates:05d}_t2i_seed{seed}_cfg{cfg:g}',['T2I AFTER',f'{initial_updates+updates} updates / same sampler',f'Noise only, seed {seed}']),
            ('vae_after',['VAE reconstruction AFTER','Frozen target VAE / same train latent','Exactly identical to VAE BEFORE']),
        ])
    generation_header=common+['PURE T2I: Euler40 / fixed shift3; current noisy state + timestep + text only; no teacher/reference input']
    draw_matrix('matrix',generation_rows,384,384,generation_header)
    draw_matrix('matrix_full_resolution',generation_rows,1024,1024,generation_header)
    for name,box in rois.items():
        draw_matrix('matrix_'+name,generation_rows,320,320,
            generation_header+[f'Fixed source {name} ROI {box}, 160x160 -> 320x320 NEAREST; generated subjects can move'],crop=box,nearest=True)
    denoise_rows = []
    for sigma in (.0625,.25,.5,.95):
        before = next(row for row in report['evaluations']['0'] if row['sigma']==sigma)
        after = next(row for row in report['evaluations'][str(updates)] if row['sigma']==sigma)
        denoise_rows.append([
            ('vae_before',['VAE reconstruction reference',f'sigma={sigma:g} is NOT used here','Teacher sample -> frozen VAE decode']),
            (f'u00000_single_s{sigma:g}',['Actual DiT BEFORE, one forward',f'x_sigma=(1-s)z+s*eps, s={sigma:g}',f'vMSE mean4={before["velocity_mse"]:.6f}']),
            (f'u{updates:05d}_single_s{sigma:g}',['Actual DiT AFTER, one forward',f'CFG1 / s={sigma:g} / +{updates} updates',f'vMSE mean4={after["velocity_mse"]:.6f}']),
        ])
    detail_header = common+[
        'KNOWN-TEACHER DENOISE, NOT pure T2I | x0 estimate=x_sigma-sigma*v | no inverse/ORACLE hidden',
        'Shown noise seed911001; metrics in cell captions average four independent held-out noises',
    ]
    draw_matrix('denoising_matrix',denoise_rows,384,384,detail_header)
    for name,box in rois.items():
        draw_matrix('denoising_matrix_'+name,denoise_rows,320,320,
            detail_header+[f'Fixed {name} ROI {box}; NEAREST 2x'],crop=box,nearest=True)
    if args.nd_baseline is not None:
        previous=json.loads((args.nd_baseline/'overfit.json').read_text(encoding='utf-8'))
        assert report['token_policy']=='preserve_nd' and previous['updates_completed']==updates
        assert previous['source_sha256']==report['source_sha256'] and report['baseline_inputs_bit_identical']
        baseline_metrics=json.loads((args.nd_baseline/'image_metrics.json').read_text(encoding='utf-8'))
        prior=lambda stem:str((args.nd_baseline/stem).resolve())
        shared=[
            'Anima flat ssDiT 28 blocks | LOW: N1024 x28; HIGH: N4096 x28 (2x2 parent lift) | D2048 both',
            common[1],
            f'Same source run184 step129000 -> {updates} one-image updates | batch1, fresh AdamW8bit, LR7.5e-7, IO x10, adapter2e-7, warmup200',
            'Same teacher pixels, BF16 training posterior, caption, noise seeds, sigma sequence | per-parameter clip8 + global1',
            'U-Net / SDXL-like / refiner OFF | FP32 weights/state/VAE full-canvas decode; BF16 DiT; SDPA; TF32 OFF',
            f'HIGH adds {report["new_lift_parameters"]:,} trainable lift/phase parameters; codec C/H/W and backbone D stay fixed',
            'Initialization preserves the mathematical source function; finite-precision differences are measured, not assumed zero',
            common[5],
        ]
        if report.get('lift_feature_lr_factor',1)!=1:
            shared.append(common[-1])
        cross=[]
        for seed,cfg in rows:
            cross.append([
                ('teacher_pixels',['Teacher training pixels','Real image -> one Lanczos downscale','No teacher input to T2I']),
                ('vae_before',['Frozen VAE reconstruction','Same before/after; max pixel error0','Qwen2.1 64ch/16x native latent']),
                (prior(f'u00000_t2i_seed{seed}_cfg{cfg:g}'),['LOW before / N1024',f'0 updates / CFG{cfg:g} / seed{seed}','Flat 28 blocks / D2048']),
                (f'u00000_t2i_seed{seed}_cfg{cfg:g}',['HIGH before / N4096','0 updates / same CFG + seed','Flat 28 lifted blocks / D2048']),
                (prior(f'u{updates:05d}_t2i_seed{seed}_cfg{cfg:g}'),['LOW after / N1024',f'{updates} updates / same CFG + seed','Flat 28 blocks / D2048']),
                (f'u{updates:05d}_t2i_seed{seed}_cfg{cfg:g}',['HIGH after / N4096',f'{updates} updates / same CFG + seed','Flat 28 lifted blocks / D2048']),
            ])
        generation_shared=shared+['PURE T2I: Euler40 / fixed shift3 / empty negative; noisy state + timestep + text only']
        draw_matrix('nd_matrix',cross,384,384,generation_shared)
        draw_matrix('nd_matrix_full_resolution',cross,1024,1024,generation_shared)
        for name,box in rois.items():
            draw_matrix('nd_matrix_'+name,cross,320,320,
                generation_shared+[f'Fixed {name} ROI {box}; NEAREST 2x; subjects can move'],crop=box,nearest=True)
        cross_denoise=[]
        for sigma in (.0625,.25,.5,.95):
            cross_denoise.append([
                ('vae_before',['Frozen VAE reference','Teacher -> encode/decode','No DiT execution']),
                (prior(f'u00000_single_s{sigma:g}'),['LOW before / N1024',f'sigma={sigma:g} / one forward','Known-teacher noisy state']),
                (f'u00000_single_s{sigma:g}',['HIGH before / N4096',f'sigma={sigma:g} / one forward','Same noisy state + text']),
                (prior(f'u{updates:05d}_single_s{sigma:g}'),['LOW after / N1024',f'{updates} updates / sigma={sigma:g}','Same noisy state + text']),
                (f'u{updates:05d}_single_s{sigma:g}',['HIGH after / N4096',f'{updates} updates / sigma={sigma:g}','Same noisy state + text']),
            ])
        for name,box in [('full',None),*rois.items()]:
            draw_matrix('nd_denoising_'+name,cross_denoise,384 if box is None else 320,
                384 if box is None else 320,shared+[
                    'KNOWN-TEACHER DENOISE, NOT pure T2I | x0=x_sigma-sigma*v | shown held-out noise seed911001'],
                crop=box,nearest=box is not None)
        comparison=dict(source_sha256=report['source_sha256'],updates=updates,
            low=previous['evaluations'],high=report['evaluations'],
            low_t2i=baseline_metrics['t2i'],high_t2i=metrics['t2i'],
            initial_fp32_parity=report['fp32_initial_parity'],phase_observations=report['phase_observations'])
        (output/'nd_comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
        figure,axes=plt.subplots(2,3,figsize=(13,8))
        for axis,sigma in zip(axes.flat,(.0625,.125,.25,.5,.75,.95)):
            for label,arm in [('N1024',previous),('N4096',report)]:
                steps=sorted(map(int,arm['evaluations']))
                values=[next(row['velocity_mse'] for row in arm['evaluations'][str(step)] if row['sigma']==sigma) for step in steps]
                axis.plot(steps,values,marker='o',label=label)
            axis.set(title=f'sigma={sigma:g}',xlabel='One-image updates',ylabel='Held-out velocity MSE')
            axis.grid(alpha=.25);axis.legend()
        figure.suptitle('Matched source, teacher and noise: flat Anima / Qwen2.1 native VAE / D2048')
        figure.tight_layout();figure.savefig(output/'nd_learning_curves.png',dpi=160);plt.close(figure)
    if args.lift_lr_baseline is not None:
        if args.nd_baseline is None:
            raise ValueError('The lift LR comparison also requires the completed low-N baseline')
        control=json.loads((args.lift_lr_baseline/'overfit.json').read_text(encoding='utf-8'))
        assert control['complete'] and control['N']==report['N']==4096
        assert control['updates_completed']==updates and control['source_sha256']==report['source_sha256']
        assert report['lr_control_initial_predictions_and_generations_bit_identical']==9
        assert report['lr_control_sigma_lr_schedule_and_clip_identical']
        control_metrics=json.loads((args.lift_lr_baseline/'image_metrics.json').read_text(encoding='utf-8'))
        prior=lambda base,stem:str((base/stem).resolve())
        header=[
            'Anima flat ssDiT28, D2048 | LOW: patch2 N1024; HIGH arms: patch2 + 2x2 parent lift N4096 | no U-Net/refiner',
            common[1],
            f'Pinned run184 step129000 -> {updates} one-image updates, batch1, fresh AdamW8bit, warmup200; same pixels/caption/noise/sigma',
            'Common DiT/bridge LR7.5e-7; fresh IO7.5e-6; LLM adapter2e-7 | only HIGH x10 lift fine_input/phase use LR7.5e-6',
            'HIGH x1 lift fine_input/phase LR7.5e-7; position_mix LR7.5e-7 in BOTH HIGH arms; parameter sets/shapes identical',
            'FP32 master weights/state/CFG/Euler/full-canvas VAE; BF16 DiT; SDPA; TF32 OFF; PNG | per-param clip8 + global1',
            'HIGH initialization: all 6 saved denoising + 3 T2I latents bit-identical | no trained overlay used at start',
            common[5],
        ]
        cross=[]
        for seed,cfg in rows:
            stem=f'u{updates:05d}_t2i_seed{seed}_cfg{cfg:g}'
            cross.append([
                ('teacher_pixels',['Teacher training pixels','Direct one-time downscale','Not a T2I input']),
                ('vae_before',['Frozen VAE reconstruction','Identical in all arms before/after','Qwen2.1 64ch/16x']),
                (f'u00000_t2i_seed{seed}_cfg{cfg:g}',['Shared HIGH before / N4096',f'0 updates / CFG{cfg:g} / seed{seed}','x1 and x10 bit-identical']),
                (prior(args.nd_baseline,stem),['LOW after / N1024',f'{updates} updates / same CFG + seed','Flat ssDiT28 / D2048']),
                (prior(args.lift_lr_baseline,stem),['HIGH after / lift LR x1',f'{updates} updates / N4096 / D2048','fine_input + phase LR7.5e-7']),
                (stem,['HIGH after / lift LR x10',f'{updates} updates / N4096 / D2048','fine_input + phase LR7.5e-6']),
            ])
        t2i_header=header+['PURE T2I: Euler40 / fixed shift3 / empty negative; noisy state + timestep + text only']
        for name,box in [('full',None),*rois.items()]:
            draw_matrix('lift_lr_matrix_'+name,cross,384 if box is None else 320,384 if box is None else 320,
                t2i_header+([] if box is None else [f'Fixed {name} ROI {box}, NEAREST 2x; generated subjects can move']),
                crop=box,nearest=box is not None)
        draw_matrix('lift_lr_matrix_full_resolution',cross,1024,1024,t2i_header)
        cross_denoise=[]
        for sigma in (.0625,.25,.5,.95):
            stem=f'u{updates:05d}_single_s{sigma:g}'
            cross_denoise.append([
                ('vae_before',['Frozen VAE reference',f'Comparison sigma={sigma:g}','No DiT execution']),
                (f'u00000_single_s{sigma:g}',['Shared HIGH before',f'sigma={sigma:g} / N4096','x1 and x10 bit-identical']),
                (prior(args.nd_baseline,stem),['LOW after / N1024',f'{updates} updates / sigma={sigma:g}','Same noisy state + text']),
                (prior(args.lift_lr_baseline,stem),['HIGH after / lift LR x1',f'{updates} updates / sigma={sigma:g}','Same noisy state + text']),
                (stem,['HIGH after / lift LR x10',f'{updates} updates / sigma={sigma:g}','Same noisy state + text']),
            ])
        for name,box in [('full',None),*rois.items()]:
            draw_matrix('lift_lr_denoising_'+name,cross_denoise,384 if box is None else 320,384 if box is None else 320,
                header+['KNOWN-TEACHER DENOISE, NOT pure T2I | one forward x0=x_sigma-sigma*v | shown seed911001'],
                crop=box,nearest=box is not None)
        comparison=dict(source_sha256=report['source_sha256'],updates=updates,low=previous['evaluations'],
            high_lr1=control['evaluations'],high_lr10=report['evaluations'],
            low_t2i=baseline_metrics['t2i'],high_lr1_t2i=control_metrics['t2i'],high_lr10_t2i=metrics['t2i'],
            high_lr1_phase=control['phase_observations'],high_lr10_phase=report['phase_observations'],
            isolated_lr_change=report['lift_feature_lr_change'])
        (output/'lift_lr_comparison.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
        figure,axes=plt.subplots(2,3,figsize=(13,8))
        for axis,sigma in zip(axes.flat,(.0625,.125,.25,.5,.75,.95)):
            for label,arm in [('LOW N1024',previous),('HIGH lift LR x1',control),('HIGH lift LR x10',report)]:
                steps=sorted(map(int,arm['evaluations']))
                axis.plot(steps,[next(row['velocity_mse'] for row in arm['evaluations'][str(step)] if row['sigma']==sigma)
                    for step in steps],marker='o',label=label)
            axis.set(title=f'sigma={sigma:g}',xlabel='One-image updates',ylabel='Held-out velocity MSE')
            axis.grid(alpha=.25);axis.legend()
        figure.suptitle('Anima / Qwen2.1 native VAE / D2048 | isolated lift fine_input + phase LR control')
        figure.tight_layout();figure.savefig(output/'lift_lr_learning_curves.png',dpi=160);plt.close(figure)
    if args.earlier is not None:
        previous = json.loads((args.earlier/'overfit.json').read_text(encoding='utf-8'))
        assert previous['updates_completed']==initial_updates
        assert previous['source_sha256']==report['source_sha256']
        prior = lambda stem: str((args.earlier/stem).resolve())
        combined_header = common[:2]+[
            f'Pinned source step129000 | 0 -> {initial_updates} updates at LR7.5e-7 -> {initial_updates+updates} at LR{base_lr:g}',
            'Both phases: fresh AdamW8bit + warmup200; relative group LRs retained; optimizer reset at phase boundary',
            'FP32 weights/VAE/state/CFG/Euler; BF16 DiT; SDPA; TF32 OFF | unchanged architecture, same held-out noise + text',
            'Frozen VAE reconstruction before/after: pixel max error 0 | fixed training image, no enlargement',
            common[5],common[6],
        ]
        combined_rows=[]
        for seed,cfg in rows:
            combined_rows.append([
                ('teacher_pixels',['Teacher training pixels','Real source, 1024x1024','Direct Lanczos downscale only']),
                ('vae_before',['Frozen VAE reconstruction','Fixed BF16 training latent','Before/after pixel-identical']),
                (prior(f'u00000_t2i_seed{seed}_cfg{cfg:g}'),['T2I BEFORE, 0 updates',f'Euler40 / CFG{cfg:g} / shift3',f'Noise only, seed {seed}']),
                (prior(f'u{initial_updates:05d}_t2i_seed{seed}_cfg{cfg:g}'),['T2I AFTER phase 1',f'{initial_updates} updates, LR7.5e-7',f'Noise only, seed {seed}']),
                (f'u{updates:05d}_t2i_seed{seed}_cfg{cfg:g}',['T2I AFTER phase 2',f'{initial_updates+updates} total updates, LR{base_lr:g}',f'Noise only, seed {seed}']),
            ])
        combined_generation_header=combined_header+['PURE T2I: Euler40 / fixed shift3; current noisy state + timestep + text only']
        draw_matrix('cumulative_matrix',combined_rows,384,384,combined_generation_header)
        draw_matrix('cumulative_matrix_full_resolution',combined_rows,1024,1024,combined_generation_header)
        for name,box in rois.items():
            draw_matrix('cumulative_matrix_'+name,combined_rows,320,320,
                combined_generation_header+[f'Fixed {name} ROI {box}; NEAREST 2x; generated subjects can move'],crop=box,nearest=True)
        combined_denoise=[]
        for sigma in (.0625,.25,.5,.95):
            combined_denoise.append([
                ('vae_before',['VAE reference','Fixed teacher latent','No DiT execution']),
                (prior(f'u00000_single_s{sigma:g}'),['Actual DiT, 0 updates',f'sigma={sigma:g} / CFG1','Known-teacher single forward']),
                (prior(f'u{initial_updates:05d}_single_s{sigma:g}'),['Actual DiT, phase 1',f'{initial_updates} updates / sigma={sigma:g}','Known-teacher single forward']),
                (f'u{updates:05d}_single_s{sigma:g}',['Actual DiT, phase 2',f'{initial_updates+updates} updates / sigma={sigma:g}','Known-teacher single forward']),
            ])
        for name,box in [('full',None),*rois.items()]:
            draw_matrix('cumulative_denoising_'+name,combined_denoise,384 if box is None else 320,
                384 if box is None else 320,combined_header+[
                    'KNOWN-TEACHER DENOISE, NOT pure T2I | x0=x_sigma-sigma*v | shown held-out seed911001'],
                crop=box,nearest=box is not None)
    figure,axes = plt.subplots(1,2,figsize=(13,4.8))
    steps = sorted(int(key) for key in report['evaluations'])
    for sigma in (.0625,.125,.25,.5,.75,.95):
        values = [next(row['velocity_mse'] for row in report['evaluations'][str(step)] if row['sigma']==sigma) for step in steps]
        axes[0].plot(steps,values,marker='o',label=f'sigma={sigma:g}')
    axes[0].set(xlabel='One-image updates',ylabel='Held-out velocity MSE (4 noises)',yscale='log')
    axes[0].legend(); axes[0].grid(alpha=.25)
    values = np.array([row['velocity_mse'] for row in report['training']])
    axes[1].plot(np.arange(1,len(values)+1),values,alpha=.25,label='Fresh-noise train loss')
    if len(values)>=25:
        axes[1].plot(np.arange(25,len(values)+1),np.convolve(values,np.ones(25)/25,mode='valid'),label='25-update mean')
    axes[1].set(xlabel='One-image updates',ylabel='Production velocity MSE',yscale='log')
    axes[1].legend(); axes[1].grid(alpha=.25)
    figure.suptitle(f'Anima N{token_count} flat / Qwen2.1 VAE | one image | FP32 weights + BF16 compute | fixed architecture')
    figure.tight_layout(); figure.savefig(output/'learning_curves.png',dpi=160); plt.close(figure)
    print(json.dumps({'vae_before_after_max_pixel_error':report['vae_before_after_max_pixel_error'],
        'updates':updates,'t2i':{name:row['vs_training_vae'] for name,row in metrics['t2i'].items()}},indent=2))


if __name__ == '__main__':
    main()
