"""Verify matched precision trials and render private, condition-labelled matrices."""
import argparse
import json
from pathlib import Path
import statistics
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--trials',type=Path)
    source.add_argument('--single-experiment',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fp32-optimizer-control',type=Path)
    parser.add_argument('--fp32-repeat-prefix',type=Path)
    parser.add_argument('--previous-bf16',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from PIL import Image,ImageDraw,ImageFont
    import torch
    torch.set_num_threads(4)
    from safetensors import safe_open
    from examples.anima_training_sample_audit import image_metrics
    from examples.anima_training_precision_control import ARMS
    paths=({'fp32_fp32':args.single_experiment} if args.single_experiment else {name:args.trials/name for name,_,_ in ARMS})
    if args.fp32_optimizer_control:paths['fp32_fp32_moments32']=args.fp32_optimizer_control
    reports={name:json.loads((path/'overfit.json').read_text(encoding='utf-8')) for name,path in paths.items()}
    base=reports.get('fp32_bf16',next(iter(reports.values())));updates=base['updates_completed']
    assert base['complete'] and updates==base['updates_requested']
    reference=paths.get('fp32_bf16',next(iter(paths.values())))
    report=dict(source_sha256=base['source_sha256'],updates=updates,arms={},checks={})
    clean=torch.load(reference/'clean_train.pt',map_location='cpu',weights_only=True).bfloat16()
    raw=torch.load(reference/'encoded_fp32.pt',map_location='cpu',weights_only=True).float()
    noises=torch.load(reference/'eval_noises.pt',map_location='cpu',weights_only=True)
    rounding=dict(scope='CPU arithmetic reference, not a lower bound on learned prediction error',
                  teacher_latent_storage_mse=float((clean.float()-raw).square().mean()),sigmas=[])
    for sigma in (.0625,.125,.25,.5,.75,.95):
        values=[]
        for noise in noises:
            noise=noise.bfloat16();time=torch.tensor(sigma,dtype=torch.bfloat16)
            exact=(1-sigma)*clean.float()+sigma*noise.float()
            actual=((1-time)*clean+time*noise).float()
            target=noise.float()-clean.float()
            values.append(dict(state_mse=float((actual-exact).square().mean()),
                target_rounding_mse=float(((noise-clean).float()-target).square().mean()),
                state_error_velocity_equivalent_mse=float(((actual-exact)/sigma).square().mean())))
        rounding['sigmas'].append(dict(sigma=sigma,**{k:sum(row[k] for row in values)/len(values) for k in values[0]}))
    with Image.open(reference/'vae_before.png') as first,Image.open(reference/'vae_fp32.png') as second:
        rounding['teacher_bf16_vs_raw_fp32_vae_pixels']=image_metrics(first,second)
    report['input_rounding_reference']=rounding
    def tensor_equal(a,b):
        if isinstance(a,dict):return a.keys()==b.keys() and all(tensor_equal(a[k],b[k]) for k in a)
        if isinstance(a,list):return len(a)==len(b) and all(tensor_equal(x,y) for x,y in zip(a,b))
        return torch.equal(a,b)
    for name,data in reports.items():
        assert data['complete'] and data['updates_completed']==updates
        for key in ('source_sha256','teacher','groups','N','D','clipping','checkpoint_modes','matched_training_noise_sha256'):
            assert data[key]==base[key],(name,key)
        assert data['matched_training_noise_sha256']
        assert [(r['sigma'],r['lr_multiplier']) for r in data['training']]==[(r['sigma'],r['lr_multiplier']) for r in base['training']]
        for filename in ('clean_train.pt','encoded_fp32.pt','eval_noises.pt','contexts.pt'):
            assert tensor_equal(torch.load(paths[name]/filename,map_location='cpu',weights_only=True),
                                torch.load(reference/filename,map_location='cpu',weights_only=True)),(name,filename)
        for filename in ('teacher_pixels.png','vae_before.png','vae_after.png'):
            assert (paths[name]/filename).read_bytes()==(reference/filename).read_bytes(),(name,filename)
        assert data['vae_before_after_max_pixel_error']==0
        if data['training_precision']['weight']=='bf16':
            assert data['stochastic_rounding_seams']==['update_step']
            assert set(data['weight_parameter_dtypes'])=={'torch.bfloat16'}
        else:assert set(data['weight_parameter_dtypes'])=={'torch.float32'}
        if data['training_precision']['weight']=='fp32':
            for path in reference.glob('u00000*.pt'):
                assert tensor_equal(torch.load(path,map_location='cpu',weights_only=True),
                    torch.load(paths[name]/path.name,map_location='cpu',weights_only=True)),(name,path.name)
        for path in paths[name].glob('u*.pt'):
            value=torch.load(path,map_location='cpu',weights_only=True)
            native_shape=tuple(data['latent'])
            assert tuple(value.shape) in (native_shape,native_shape[:2]+native_shape[3:]) and torch.isfinite(value).all(),path
        elapsed=[later['elapsed']-early['elapsed'] for early,later in zip(data['training'],data['training'][1:])
                 if later['update'] not in (101,301,601)]
        measurements={}
        for phase in (0,updates):
            measurements[str(phase)]={}
            for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
                stem=f'u{phase:05d}_t2i_seed{seed}_cfg{cfg:g}'
                with Image.open(paths[name]/(stem+'.png')) as value,Image.open(reference/'vae_before.png') as target:
                    measurements[str(phase)][stem]=image_metrics(value,target)
        report['arms'][name]=dict(precision=data['training_precision'],evaluations=data['evaluations'],
            generation_vs_vae=measurements,peak_allocated_gib=data['peak_allocated_gib'],
            median_update_seconds=statistics.median(elapsed) if elapsed else None,skipped_attempts=data['attempts_skipped'],
            optimizer_state_dtypes=data['optimizer_state_dtypes'],overlay_sha256=data['overlay_sha256'])
        known={}
        for sigma in (.0625,.125,.25,.5,.75,.95):
            with Image.open(paths[name]/f'u{updates:05d}_single_s{sigma:g}.png') as value,\
                 Image.open(reference/'vae_before.png') as target:
                known[str(sigma)]={'full':image_metrics(value,target)}
                for region,box in [('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
                    known[str(sigma)][region]=image_metrics(value.crop(box),target.crop(box))
        report['arms'][name]['known_state_vs_vae']=known
        sampled={}
        with safe_open(data['source_checkpoint'],framework='pt',device='cpu') as original,\
             safe_open(data['weights_overlay'],framework='pt',device='cpu') as trained:
            for key in ('blocks.0.self_attn.q_proj.weight','blocks.27.self_attn.q_proj.weight','t_embedder.1.linear_2.weight'):
                source_key='net.'+key if 'net.'+key in original.keys() else key
                before=original.get_tensor(source_key).reshape(-1)[:65536].float()
                after=trained.get_tensor(key).reshape(-1)[:65536].float()
                if data['training_precision']['weight']=='bf16':before=before.bfloat16().float()
                delta=after-before
                sampled[key]=dict(elements=delta.numel(),unchanged_fraction=float((delta==0).float().mean()),
                    drift_rms=float(delta.square().mean().sqrt()),max_abs=float(delta.abs().max()))
        report['arms'][name]['weight_update_samples_vs_actual_storage_initialization']=sampled
    report['same_condition_repeats']={}
    for name,path in [('fp32_fp32',args.fp32_repeat_prefix),('fp32_bf16',args.previous_bf16)]:
        if path is None:continue
        prior=json.loads((path/'overfit.json').read_text(encoding='utf-8'));current=reports[name]
        for key in ('source_sha256','teacher','groups','clipping'):
            assert prior[key]==current[key],(name,key)
        count=min(len(prior['training']),len(current['training']))
        assert [(r['sigma'],r['lr_multiplier']) for r in prior['training'][:count]]==[
            (r['sigma'],r['lr_multiplier']) for r in current['training'][:count]]
        assert prior['training'][0]['velocity_mse']==current['training'][0]['velocity_mse']
        for filename in paths[name].glob('u00000*.pt'):
            assert tensor_equal(torch.load(filename,map_location='cpu',weights_only=True),
                torch.load(path/filename.name,map_location='cpu',weights_only=True)),(name,filename.name)
        differences={}
        for point in prior['evaluations'].keys() & current['evaluations'].keys():
            differences[point]=[dict(sigma=a['sigma'],prior_mse=a['velocity_mse'],current_mse=b['velocity_mse'],
                relative_change_percent=100*(b['velocity_mse']/a['velocity_mse']-1))
                for a,b in zip(prior['evaluations'][point],current['evaluations'][point])]
        report['same_condition_repeats'][name]=dict(shared_updates=count,evaluations=differences,
            scope='Descriptive same-condition rerun difference, not a confidence interval')
    report['checks']=dict(source_teacher_context_clean_noise_sigma_lr_groups_clip_checkpointing_identical=True,
        all_fp32_weight_initial_predictions_bit_identical=True,vae_pixels_identical=True,all_saved_native_latents_finite=True)
    args.output.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    original=base.get('model_profile')=='original_anima'
    lr=('Body/native IO LR7.5e-7 / adapter2e-7; no bridge or fresh swap IO' if original else
        'Body/bridge LR7.5e-7 / fresh IO7.5e-6 / LLM adapter2e-7')
    common=[
        f'{base["architecture"]}; U-Net, SDXL-like and latent refiner OFF',
        f'{base["vae"]}; native diffusion latent {base["latent"]}; image1024x1024',
        f'{base.get("source_label","run184 step129000")} -> {updates} one-image updates; same teacher, caption, sigma and canonical BF16 noise',
        lr+'; warmup200; per-param clip8 + global1',
        'Common evaluation: FP32 weight storage + BF16 DiT; FP32 state/CFG/Euler/full-canvas frozen VAE; SDPA; TF32 OFF; PNG',
        'BF16 weight: standard BF16 load, stochastic rounding on every update; FP16: dynamic GradScaler; fresh AdamW8bit unless labelled32bit',
    ]
    def label(name,phase):
        p=reports[name]['training_precision']
        return [f"W {p['weight'].upper()} / train {p['compute'].upper()}",
                f"SR {'ON' if p['stochastic_rounding'] else 'n/a'} / moments {p['optimizer_state_bits']}bit",
                f'{phase} successful updates']
    def render(stem,rows,scope,box=None,fp32=False):
        size=384 if box is None else 320;gap=12;caption=86
        header=common+[scope]+([] if box is None else [f'Fixed ROI{box}, nearest-neighbour2x; subjects may move'])
        if fp32:
            header[4]='Common evaluation: FP32 weights, DiT, state/time, CFG/Euler and frozen full-canvas VAE; SDPA; TF32 OFF; PNG'
        top=12+len(header)*26
        width=max(gap+len(rows[0])*(size+gap),int(max(font.getlength(line) for line in header))+2*gap)
        canvas=Image.new('RGB',(width,top+len(rows)*(size+caption+gap)),'#171b21');draw=ImageDraw.Draw(canvas)
        for i,line in enumerate(header):draw.text((gap,8+i*26),line,font=font,fill='white')
        for i,row in enumerate(rows):
            y=top+i*(size+caption+gap)
            for j,(path,lines) in enumerate(row):
                x=gap+j*(size+gap)
                for k,line in enumerate(lines):draw.text((x,y+k*24),line,font=small,fill='white')
                with Image.open(path) as source:
                    value=source.convert('RGB')
                    if box:value=value.crop(box)
                    value=value.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS)
                    canvas.paste(value,(x,y+caption))
        canvas.save(args.output/(stem+'.png'))
    for phase in (0,updates):
        rows=[]
        for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
            stem=f'u{phase:05d}_t2i_seed{seed}_cfg{cfg:g}'
            row=[(reference/'teacher_pixels.png',['Teacher pixels','One direct downscale','Never a T2I input']),
                 (reference/'vae_before.png',['Frozen VAE reconstruction',f'CFG{cfg:g} / seed{seed}','Identical before/after'])]
            row += [(path/(stem+'.png'),label(name,phase)) for name,path in paths.items()]
            rows.append(row)
        scope='PURE T2I / Euler40 / fixed shift3 / empty negative; CFG and seed on each row; noise + text inputs only'
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            render(f'precision_t2i_u{phase:05d}_{suffix}',rows,scope,box)
    rows=[]
    for sigma in (.0625,.25,.5,.95):
        stem=f'u{updates:05d}_single_s{sigma:g}'
        row=[(reference/'vae_before.png',['Frozen VAE reference',f'sigma={sigma:g} / seed911001','No DiT execution']),
             (reference/f'u00000_single_s{sigma:g}.png',['FP32/BF16 before',f'sigma={sigma:g} /0 updates','Same noisy teacher state'])]
        row += [(path/(stem+'.png'),label(name,updates)) for name,path in paths.items()]
        rows.append(row)
    for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
        render('precision_denoise_'+suffix,rows,'KNOWN-TEACHER one-forward x0=x_sigma-sigma*v / CFG1; NOT pure T2I',box)
    if all((path/'inference_precision/precision.json').exists() for path in paths.values()):
        rows=[]
        t2i=[(reference/'teacher_pixels.png',['Teacher pixels','Never a T2I input','One direct downscale']),
             (reference/'vae_before.png',['Frozen VAE reconstruction','Seed611809507 / CFG1','Identical across all arms'])]
        for name,path in paths.items():
            data=json.loads((path/'inference_precision/precision.json').read_text(encoding='utf-8'))
            assert data['bf16_replay_bit_identical'] and data['overlay_sha256']==reports[name]['overlay_sha256']
            report['arms'][name]['common_fp32_inference']=data
            t2i.append((path/'inference_precision/full_fp32_t2i.png',label(name,updates)))
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            render('common_fp32_t2i_'+suffix,[t2i],'PURE T2I / Euler40 / fixed shift3 / CFG1 / seed611809507 / empty negative',box,True)
        for sigma in (.0625,.25,.5,.95):
            row=[(reference/'teacher_pixels.png',['Teacher pixels',f'sigma={sigma:g} / seed911001','One direct downscale']),
                 (reference/'vae_before.png',['Frozen VAE reconstruction','Target for x0 comparison','No DiT execution'])]
            row += [(path/f'inference_precision/full_fp32_s{sigma:g}.png',label(name,updates)) for name,path in paths.items()]
            rows.append(row)
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            render('common_fp32_denoise_'+suffix,rows,'KNOWN-TEACHER one-forward x0=x_sigma-sigma*v / CFG1; NOT pure T2I',box,True)
        report['checks']['common_fp32_inference_overlay_and_bf16_replay_verified']=True
    (args.output/'precision_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(2,3,figsize=(14,8))
    for axis,sigma in zip(axes.flat,(.0625,.125,.25,.5,.75,.95)):
        for name,data in reports.items():
            points=sorted(map(int,data['evaluations']))
            values=[next(row['velocity_mse'] for row in data['evaluations'][str(step)] if row['sigma']==sigma) for step in points]
            axis.plot(points,values,marker='o',label=name)
        axis.set(title=f'sigma={sigma:g}',xlabel='Successful optimizer updates',ylabel='Common BF16 evaluation: velocity MSE')
        axis.grid(alpha=.25);axis.legend(fontsize=8)
    figure.suptitle(f'Anima flat ssDiT28 / {base["vae"]} / N{base["N"]} D{base["D"]} | precision control')
    figure.tight_layout();figure.savefig(args.output/'precision_learning_curves.png',dpi=160);plt.close(figure)
    print(json.dumps(report['checks'],indent=2))
    for name,row in report['arms'].items():
        print(name,'MSE',[(r['sigma'],r['velocity_mse']) for r in row['evaluations'][str(updates)]],
              'GiB',row['peak_allocated_gib'],'seconds/update',row['median_update_seconds'])


if __name__=='__main__':main()
