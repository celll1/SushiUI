"""Render private intermediate random-DiT controls without waiting for training end."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--baseline-precision',type=Path,required=True)
    parser.add_argument('--update',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    torch.set_num_threads(4)
    report=json.loads((args.experiment/'overfit.json').read_text())
    assert report['model_profile']=='native_random' and report['evaluation_precision']=='fp32'
    assert str(args.update) in report['evaluations']
    assert all(g['lr']==1e-4 for g in report['groups'])
    def equal(a,b):
        if torch.is_tensor(a):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    for name in ('clean_train.pt','contexts.pt','eval_noises.pt'):
        assert equal(torch.load(args.experiment/name,weights_only=True),torch.load(args.baseline/name,weights_only=True)),name
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    args.output.mkdir(parents=True,exist_ok=True)
    metrics=dict(update=args.update,fixture_bit_identical=True,evaluations=report['evaluations'][str(args.update)],images={})
    for mode in ('t2i','single'):
        header=[
            'All: Anima flat ssDiT28 / native patch2 / legacy 1/4N: N1024 D2048 / no U-Net, SDXL-like or refiner / image1024x1024',
            'Qwen2.1 VAE64ch / W,H compression16x / native normalized diffusion state B64x1x64x64 / frozen FP32 full-canvas decoder',
            f'Random control: image DiT + IO64 newly initialized (seed{report["random_init_seed"]}); NO old16 route, spatial bridge, or noise correction.',
            'Qwen TE + inherited Anima text conditioner FROZEN; FP32 image weights, train/eval compute and AdamW32bit states; TF32 OFF.',
            f'LR1e-4 / warmup200 / uniform8-bin sigma / clip per-parameter8 + global1 / {args.update} updates / fixed caption; CFG dropout OFF.',
            'Old80 +1000 is a historical fine-tuning reference (LR7.5e-7, fresh-IO10x, AdamW8bit); not a matched learning-rate/initialization control.',
            'Acceptance uses CFG1. CFG3.5 is a diagnostic with a never-trained empty branch in the random control.',
        ]
        header.append('PURE T2I: Euler40 / shift3 / per-row seed,CFG; teacher is NEVER a generation input. PNG.' if mode=='t2i' else
            'ONE FORWARD: noisy teacher state at sigma=.25, eval noise seed911001; x_clean_hat = x_t - sigma*v_hat. NOT pure T2I. PNG.')
        rows=[]
        conditions=((611809507,1),(918273645,1),(611809507,3.5)) if mode=='t2i' else ((911001,1),)
        for seed,cfg in conditions:
            if mode=='t2i':
                stem=f't2i_seed{seed}_cfg{cfg:g}'
                base_name='full_fp32_t2i' if seed==611809507 and cfg==1 else f'full_fp32_t2i_seed{seed}_cfg{cfg:g}'
                old=args.baseline_precision/(base_name+'.png')
            else:
                stem='single_s0.25';old=args.baseline_precision/'full_fp32_s0.25.png'
            initial=args.experiment/f'u00000_{stem}.png';current=args.experiment/f'u{args.update:05d}_{stem}.png'
            with Image.open(current) as a,Image.open(args.experiment/'vae_before.png') as b:
                metrics['images'][f'{mode}_{seed}_{cfg:g}']={}
                for label,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
                    metrics['images'][f'{mode}_{seed}_{cfg:g}'][label]=image_metrics(a.crop(box) if box else a,b.crop(box) if box else b)
            note=f'CFG{cfg:g} seed{seed}'
            rows.append([(args.experiment/'teacher_pixels.png',['Teacher','Not a T2I input',note]),
                (args.experiment/'vae_before.png',['Frozen Qwen2.1 VAE','Reconstruction target',note]),
                (old,['Pretrained old80 / +1000','Historical artifact reference',note]),
                (initial,['Random native64 / update0','No image weights inherited',note]),
                (current,[f'Random native64 / +{args.update}','NO bridge or noise residual',note])])
        for label,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            size=320;gap=12;labels=84
            lines=header+([f'Fixed ROI{box}; NEAREST2x; positions may differ before memorization converges'] if box else [])
            top=26*len(lines)+12
            width=max(5*(size+gap)+gap,int(max(font.getlength(line) for line in lines))+24)
            canvas=Image.new('RGB',(width,top+len(rows)*(size+labels+gap)),'#171b21');draw=ImageDraw.Draw(canvas)
            for i,line in enumerate(lines):draw.text((12,8+i*26),line,font=font,fill='white')
            for i,row in enumerate(rows):
                y=top+i*(size+labels+gap)
                for j,(path,titles) in enumerate(row):
                    x=gap+j*(size+gap)
                    for k,title in enumerate(titles):draw.text((x,y+24*k),title,font=small,fill='white')
                    with Image.open(path) as opened:
                        value=opened.convert('RGB');value=value.crop(box) if box else value
                        canvas.paste(value.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS),(x,y+labels))
            canvas.save(args.output/f'{mode}_{label}.png')
    (args.output/'comparison.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print('COMPLETE',args.output,flush=True)


if __name__=='__main__':main()
