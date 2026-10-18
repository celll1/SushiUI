"""Compare matched one-image controls; generated teacher pixels remain private."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--baseline-precision',type=Path)
    parser.add_argument('--target-precision',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    torch.set_num_threads(4)
    old=json.loads((args.baseline/'overfit.json').read_text())
    new=json.loads((args.target/'overfit.json').read_text())
    assert old['complete'] and new['complete']
    assert old['updates_completed']==new['updates_completed']==1000
    assert old['matched_training_noise_sha256']==new['matched_training_noise_sha256']
    assert old['clipping']==new['clipping']
    assert [(r['sigma'],r['lr_multiplier']) for r in old['training']]==[(r['sigma'],r['lr_multiplier']) for r in new['training']]
    def equal(a,b):
        if isinstance(a,torch.Tensor):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    for name in ('clean_train.pt','contexts.pt','eval_noises.pt'):
        assert equal(torch.load(args.baseline/name,weights_only=True),torch.load(args.target/name,weights_only=True)),name
    for name in ('teacher_pixels.png','vae_before.png'):
        assert (args.baseline/name).read_bytes()==(args.target/name).read_bytes(),name
    precision=bool(args.baseline_precision and args.target_precision)
    assert bool(args.baseline_precision)==bool(args.target_precision)
    old_eval=old['evaluations']['1000'];new_eval=new['evaluations']['1000']
    if precision:
        old_eval=json.loads((args.baseline_precision/'precision.json').read_text())['arms']['full_fp32']
        new_eval=json.loads((args.target_precision/'precision.json').read_text())['arms']['full_fp32']
    metrics=dict(fixture_bit_identical=True,training_noise_bit_identical=True,
        eval_precision='full_fp32' if precision else 'bf16_before_precision_revision',velocity_mse=[],images={})
    for a,b in zip(old_eval,new_eval):
        assert a['sigma']==b['sigma']
        metrics['velocity_mse'].append(dict(sigma=a['sigma'],legacy=a['velocity_mse'],target=b['velocity_mse'],
            relative_change=b['velocity_mse']/a['velocity_mse']-1))
    args.output.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    rows=[]
    for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
        if precision:
            name='full_fp32_t2i' if seed==611809507 and cfg==1 else f'full_fp32_t2i_seed{seed}_cfg{cfg:g}'
            a=args.baseline_precision/(name+'.png');b=args.target_precision/(name+'.png')
        else:
            name=f'u01000_t2i_seed{seed}_cfg{cfg:g}.png'
            a=args.baseline/name;b=args.target/name
        with Image.open(a) as x,Image.open(b) as y,Image.open(args.baseline/'vae_before.png') as reference:
            metrics['images'][f'{seed}_{cfg:g}']=dict(pair_difference=image_metrics(y,x),
                legacy_vs_vae=image_metrics(x,reference),target_vs_vae=image_metrics(y,reference))
        rows.append([(args.baseline/'teacher_pixels.png',['Teacher','Never a T2I input',f'CFG{cfg:g} seed{seed}']),
            (args.baseline/'vae_before.png',['Frozen Qwen2.1 VAE','Same target reconstruction',f'CFG{cfg:g} seed{seed}']),
            (a,['Legacy IO80 / +1000','Old16 + target64',f'CFG{cfg:g} seed{seed}']),
            (b,['Direct target IO64 / +1000','No old16 output branch',f'CFG{cfg:g} seed{seed}'])])
    header=[
        'Anima flat ssDiT28 / patch2 / legacy 1/4N: N1024 D2048 / no U-Net, SDXL-like or refiner',
        'Both: Qwen2.1 VAE64ch / W,H compression16x / native normalized state B64x1x64x64 / image1024x1024',
        'Same run184 step129000 parent +1000 one-image updates / FP32 weights and training / fresh AdamW8bit / uniform8-bin sigma / warmup200',
        'Matched pixels, caption, contexts, sigma sequence, fresh training noises and clip: per-parameter8 + global1; CFG dropout OFF.',
        'LR body7.5e-7, TE-adapter2e-7; IO factor10: legacy fresh coordinates only, direct complete center+halo; bias/noise7.5e-7.',
        'PURE T2I Euler40 / shift3 / per-row seed,CFG / '+('FP32' if precision else 'BF16 preview (before precision revision)')+' DiT / frozen FP32 full-canvas VAE / TF32 OFF / PNG',
        'Different IO factorization and effective IO LR scope: this is a combined design control, not a single-variable causal test.',
    ]
    for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
        size=384 if box is None else 320;gap=12;labels=84
        lines=header+([f'Fixed ROI{box}; NEAREST2x; generation positions can differ'] if box else [])
        top=len(lines)*26+12
        width=max(4*(size+gap)+gap,int(max(font.getlength(line) for line in lines))+24)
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
        canvas.save(args.output/(suffix+'.png'))
    (args.output/'comparison.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics['velocity_mse'],indent=2),flush=True)


if __name__=='__main__':main()
