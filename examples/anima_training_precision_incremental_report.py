"""Render each completed precision arm against the existing matched BF16 control."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--update',type=int)
    parser.add_argument('--swap-control',type=Path)
    args=parser.parse_args()
    show_baseline=args.baseline is not None and args.baseline.resolve()!=args.experiment.resolve()
    args.baseline=args.baseline or args.experiment
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from PIL import Image,ImageDraw,ImageFont
    import torch
    from examples.anima_training_sample_audit import image_metrics
    torch.set_num_threads(4)
    data=json.loads((args.experiment/'overfit.json').read_text(encoding='utf-8'))
    baseline=json.loads((args.baseline/'overfit.json').read_text(encoding='utf-8')) if show_baseline else data
    preview=args.update is not None
    updates=args.update if preview else data['updates_completed']
    if preview:assert 0<=updates<=data['updates_completed']
    else:assert data['complete'] and baseline['complete']
    if show_baseline and not preview:assert data['updates_completed']==baseline['updates_completed']
    for key in ('source_sha256','teacher','groups','clipping'):
        assert data[key]==baseline[key],key
    for filename in ('teacher_pixels.png','vae_before.png')+(() if preview else ('vae_after.png',)):
        assert (args.experiment/filename).read_bytes()==(args.baseline/filename).read_bytes(),filename
    if show_baseline:
        def equal(a,b):
            if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
            if isinstance(a,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
            return torch.equal(a,b)
        for filename in ('clean_train.pt','encoded_fp32.pt','contexts.pt','eval_noises.pt'):
            assert equal(torch.load(args.experiment/filename,map_location='cpu',weights_only=True),
                         torch.load(args.baseline/filename,map_location='cpu',weights_only=True)),filename
        if data['training_precision']['weight']=='fp32':
            for filename in args.experiment.glob('u00000*.pt'):
                assert equal(torch.load(filename,map_location='cpu',weights_only=True),
                             torch.load(args.baseline/filename.name,map_location='cpu',weights_only=True)),filename.name
    assert [(r['sigma'],r['lr_multiplier']) for r in data['training'][:updates]]==[
        (r['sigma'],r['lr_multiplier']) for r in baseline['training'][:updates]]
    precision=data['training_precision']
    args.output.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    original=data.get('model_profile')=='original_anima'
    partial_note=(f' / PARTIAL: training stopped at logged update{data["updates_completed"]}; shown images at update{updates}'
                  if data.get('pause_control_failed') else ' / PREVIEW: training continues' if preview else '')
    lr=('Body/native IO LR7.5e-7 / adapter2e-7; no bridge or fresh swap IO' if original else
        'LR body/bridge7.5e-7 / fresh IO7.5e-6 / adapter2e-7')
    baseline_note='Matched original-Anima baseline' if original else 'Prior matched global-clip1 trial'
    common=[
        f'{data["architecture"]}; U-Net, SDXL-like and refiner OFF',
        f'{data["vae"]}; diffusion latent {data["latent"]}; image1024x1024',
        f'{data.get("source_label","run184 step129000")} -> {updates} one-image updates'+partial_note,
        lr+'; warmup200; per-param clip8 + global1; fresh AdamW',
        'Common evaluation: FP32 stored weights, BF16 DiT; FP32 state/CFG/Euler/full-canvas frozen VAE; SDPA; TF32 OFF; PNG',
        f"Current TRAINING: weight={precision['weight']} / compute={precision['compute']} / moments={precision['optimizer_state_bits']}bit / SR={precision['stochastic_rounding']}",
    ]
    def render(stem,rows,scope,box=None):
        size=384 if box is None else 320;gap=12;caption=88
        lines=common+[scope]+([] if box is None else [f'Fixed ROI{box}, NEAREST2x; generated subjects may move'])
        top=12+26*len(lines)
        width=max(gap+len(rows[0])*(size+gap),int(max(font.getlength(line) for line in lines))+24)
        canvas=Image.new('RGB',(width,top+len(rows)*(size+caption+gap)),'#171b21');draw=ImageDraw.Draw(canvas)
        for i,line in enumerate(lines):draw.text((gap,8+i*26),line,font=font,fill='white')
        for i,row in enumerate(rows):
            y=top+i*(size+caption+gap)
            for j,(path,labels) in enumerate(row):
                x=gap+j*(size+gap)
                for k,label in enumerate(labels):draw.text((x,y+24*k),label,font=small,fill='white')
                with Image.open(path) as opened:
                    value=opened.convert('RGB')
                    if box:value=value.crop(box)
                    value=value.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS)
                    canvas.paste(value,(x,y+caption))
        canvas.save(args.output/(stem+'.png'))
    current_label=[f"{'AFTER' if updates else 'INITIAL'}: {precision['weight'].upper()}/{precision['compute'].upper()}",
        f"{updates} updates / moments{precision['optimizer_state_bits']}bit",
        f"SR {'ON' if precision['stochastic_rounding'] else 'n/a'} / same group LRs"]
    rows=[];metrics={}
    for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
        stem=f'u{updates:05d}_t2i_seed{seed}_cfg{cfg:g}'
        before=f'u00000_t2i_seed{seed}_cfg{cfg:g}'
        rows.append([
            (args.experiment/'teacher_pixels.png',['Teacher pixels','Never a T2I input','One direct downscale']),
            (args.experiment/'vae_before.png',['Frozen VAE reconstruction',f'CFG{cfg:g} / seed{seed}','Frozen decoder / fixed target latent']),
            *([(args.experiment/(before+'.png'),['BEFORE: current weight storage','0 updates / same CFG + seed',f"Initial {precision['weight'].upper()} storage"])] if updates else []),
            *([(args.baseline/(stem+'.png'),['AFTER: FP32/BF16 baseline',f'{updates} updates / moments8bit',baseline_note])] if show_baseline else []),
            (args.experiment/(stem+'.png'),current_label)])
        metrics[stem]={}
        with Image.open(args.experiment/'vae_before.png') as target:
            for label,path in [('baseline',args.baseline),('current',args.experiment)]:
                with Image.open(path/(stem+'.png')) as value:metrics[stem][label]=image_metrics(value,target)
    for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
        render('incremental_t2i_'+suffix,rows,'PURE T2I / Euler40 / fixed shift3 / empty negative; CFG + seed labelled on each row',box)
    rows=[]
    have_known=all((args.experiment/f'u{updates:05d}_single_s{sigma:g}.png').exists() for sigma in (.0625,.25,.5,.95))
    if not preview:assert have_known
    for sigma in ((.0625,.25,.5,.95) if have_known else ()):
        stem=f'u{updates:05d}_single_s{sigma:g}'
        rows.append([
            (args.experiment/'vae_before.png',['Frozen VAE reference',f'sigma={sigma:g} / seed911001','No DiT execution']),
            (args.experiment/f'u00000_single_s{sigma:g}.png',['BEFORE: current weight storage','0 updates / same noisy state','Known-teacher single forward']),
            *([(args.baseline/(stem+'.png'),['AFTER: FP32/BF16 baseline',f'{updates} updates / moments8bit','Known-teacher single forward'])] if show_baseline else []),
            (args.experiment/(stem+'.png'),current_label)])
    if rows:
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            render('incremental_denoise_'+suffix,rows,'KNOWN-TEACHER one-forward x0=x_sigma-sigma*v / CFG1; NOT pure T2I',box)
    report=dict(precision=precision,updates=updates,preview=preview,current=data['evaluations'],baseline=baseline['evaluations'],t2i_vs_vae=metrics)
    inference=args.experiment/'inference_precision'
    if not preview and (inference/'precision.json').exists():
        check=json.loads((inference/'precision.json').read_text(encoding='utf-8'))
        assert check['overlay_sha256']==data['overlay_sha256'] and check['bf16_replay_bit_identical']
        stem=f'u{updates:05d}_t2i_seed611809507_cfg1.png'
        comparison=[[
            (args.experiment/'vae_before.png',['Frozen VAE reconstruction','Same target / FP32 VAE','No DiT execution']),
            *([(args.baseline/stem,['Prior FP32/BF16 training','BF16 evaluation /1000 updates','AdamW8bit / CFG1 / seed611809507'])] if show_baseline else []),
            (args.experiment/stem,['Current training / BF16 eval',f"Train {precision['weight']}/{precision['compute']}",'Same learned weights as next cell']),
            (inference/'full_fp32_t2i.png',['Current training / FP32 eval',f"Train {precision['weight']}/{precision['compute']}",'FP32 DiT + state/time / same seed'])]]
        common[4]='Evaluation dtype labelled per cell; FP32 state/CFG/Euler and frozen full-canvas VAE; SDPA; TF32 OFF; PNG'
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            render('incremental_inference_'+suffix,comparison,'PURE T2I / Euler40 / fixed shift3 / CFG1 / seed611809507 / empty negative',box)
        report['common_fp32_inference']=check
    if args.swap_control:
        assert original
        swap=json.loads((args.swap_control/'overfit.json').read_text(encoding='utf-8'))
        assert swap['complete'] and swap['source_step']==129000 and swap['N']==1024
        assert swap['training_precision']['weight']==precision['weight']=='fp32'
        assert swap['training_precision']['compute']==precision['compute']=='fp32'
        assert swap['training_precision']['optimizer_state_bits']==precision['optimizer_state_bits']==8
        assert swap['teacher']==data['teacher']
        assert (args.swap_control/'teacher_pixels.png').read_bytes()==(args.experiment/'teacher_pixels.png').read_bytes()
        original_context=torch.load(args.experiment/'contexts.pt',map_location='cpu',weights_only=True)
        swap_context=torch.load(args.swap_control/'contexts.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(a[key],b[key]) for a,b in zip(original_context,swap_context) for key in a)
        common=[
            'Original: Anima flat ssDiT28 / patch2 / N4096 D2048; native Qwen VAE16ch-8x; latent B16x1x128x128',
            'Swap: Anima flat ssDiT28 / patch2 / N1024 D2048; Qwen2.1 VAE64ch-16x; native latent B64x1x64x64',
            f'Original pretrained base +{updates} updates; swap run184 step129000 +{swap["updates_completed"]} updates; BOTH no U-Net/refiner',
            'BOTH train FP32 weights/FP32 compute; fresh AdamW8bit; body LR7.5e-7 / adapter2e-7; warmup200; clip8 + global1',
            'Swap only: fresh IO LR7.5e-6 / bridge7.5e-7. Same teacher pixels/caption; same noise seed in different native latent spaces.',
            'Common evaluation: BF16 DiT; FP32 state/CFG/Euler/full-canvas VAE; SDPA; TF32 OFF; PNG',
            'Different starting checkpoints, VAE coordinates and N: this comparison does not isolate N or bridge alone.',
        ]
        if data.get('pause_control_failed'):
            common.append(f'Native training ended at logged update{data["updates_completed"]} without saved weights; native images shown here are update{updates}.')
        rows=[]
        for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
            stem=f'u{updates:05d}_t2i_seed{seed}_cfg{cfg:g}.png'
            control=f'u{swap["updates_completed"]:05d}_t2i_seed{seed}_cfg{cfg:g}.png'
            rows.append([
                (args.experiment/'teacher_pixels.png',['Teacher pixels',f'CFG{cfg:g} / seed{seed}','Never a T2I input']),
                (args.experiment/'vae_before.png',['Original VAE reconstruction','16ch /8x / FP32 decode','No DiT execution']),
                (args.experiment/stem,['Original Anima / no swap',f'{updates} one-image updates','N4096 D2048 / BF16 eval']),
                (args.swap_control/'vae_before.png',['Swap VAE reconstruction','64ch /16x / FP32 decode','No DiT execution']),
                (args.swap_control/control,['VAE swap / legacy low N',f'{swap["updates_completed"]} one-image updates','N1024 D2048 / BF16 eval'])])
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            render('cross_swap_'+suffix,rows,'PURE T2I / Euler40 / fixed shift3 / empty negative; CFG + seed labelled on each row',box)
        swap_inference=args.swap_control/'inference_precision'
        if not preview and (inference/'precision.json').exists() and (swap_inference/'precision.json').exists():
            swap_check=json.loads((swap_inference/'precision.json').read_text(encoding='utf-8'))
            assert swap_check['overlay_sha256']==swap['overlay_sha256'] and swap_check['bf16_replay_bit_identical']
            common[5]='Common evaluation: FP32 DiT + state/time + CFG/Euler/full-canvas VAE; SDPA; TF32 OFF; PNG'
            rows=[[
                (args.experiment/'teacher_pixels.png',['Teacher pixels','CFG1 / seed611809507','Never a T2I input']),
                (args.experiment/'vae_before.png',['Original VAE reconstruction','16ch /8x','No DiT execution']),
                (inference/'full_fp32_t2i.png',['Original Anima / no swap',f'{updates} updates / FP32 eval','N4096 D2048']),
                (args.swap_control/'vae_before.png',['Swap VAE reconstruction','64ch /16x','No DiT execution']),
                (swap_inference/'full_fp32_t2i.png',['VAE swap / legacy low N',f'{swap["updates_completed"]} updates / FP32 eval','N1024 D2048'])]]
            for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
                render('cross_swap_fp32_'+suffix,rows,'PURE T2I / Euler40 / fixed shift3 / CFG1 / seed611809507 / empty negative',box)
        report['swap_control']=dict(source_sha256=swap['source_sha256'],updates=swap['updates_completed'],
            teacher_pixels_and_context_bit_identical=True,scope='Different native latent spaces and starting checkpoints; no cross-VAE latent-MSE ranking')
    (args.output/'incremental_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE',args.output.resolve())


if __name__=='__main__':main()
