"""Render private native-channel replay matrices; never commit the images."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    torch.set_num_threads(4)
    report=json.loads((args.experiment/'target_channel.json').read_text())
    assert report['complete'] and report['target_channels']==64
    args.output.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    metrics={}
    for precision in ('fp32','bf16'):
        header=[
            'Anima flat ssDiT28 / native patch2 / legacy 1/4N: N1024 D2048 / no U-Net, SDXL-like or refiner',
            'Both: Qwen2.1 VAE64ch / W,H compression16x / native normalized diffusion state B64x1x64x64 / image1024x1024',
            'Same run184 step129000 weights; zero extra updates. LEFT model IO80 (old16 + target64); RIGHT direct target IO64.',
            'Input and output spatial bridge coefficients are folded into trainable target-channel projections + spatial halos; no old16 output branch.',
            f'PURE T2I / Euler40 / shift3 / seeds and CFG per row / {precision.upper()} DiT compute / FP32 weights/state/CFG/full-canvas VAE / TF32 OFF',
            'Same caption, empty negative, independent seeded noise; teacher is never a T2I input. Output format PNG.',
        ]
        rows=[]
        for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
            stem=f't2i_seed{seed}_cfg{cfg:g}'
            a=args.experiment/f'before_{precision}_{stem}.png'
            b=args.experiment/f'after_{precision}_{stem}.png'
            with Image.open(a) as x,Image.open(b) as y:metrics[f'{precision}_{seed}_{cfg:g}']=image_metrics(y,x)
            la=torch.load(a.with_suffix('.pt'),weights_only=True);lb=torch.load(b.with_suffix('.pt'),weights_only=True)
            metrics[f'{precision}_{seed}_{cfg:g}']['latent_mse']=float((la-lb).square().mean())
            rows.append([(args.baseline/'teacher_pixels.png',['Teacher','Never a T2I input',f'CFG{cfg:g} seed{seed}']),
                (args.baseline/'vae_before.png',['Frozen target VAE','Same reconstruction',f'CFG{cfg:g} seed{seed}']),
                (a,['Before / learned IO80','Source step129000',f'CFG{cfg:g} seed{seed}']),
                (b,['After / direct IO64','Folded; zero extra updates',f'CFG{cfg:g} seed{seed}'])])
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            size=384 if box is None else 320;gap=12;labels=84
            lines=header+([f'Fixed ROI{box}; NEAREST2x; same seeded generation in paired cells'] if box else [])
            top=len(lines)*26+12
            width=max(4*(size+gap)+gap,int(max(font.getlength(line) for line in lines))+24)
            canvas=Image.new('RGB',(width,top+3*(size+labels+gap)),'#171b21');draw=ImageDraw.Draw(canvas)
            for i,line in enumerate(lines):draw.text((12,8+i*26),line,font=font,fill='white')
            for i,row in enumerate(rows):
                y=top+i*(size+labels+gap)
                for j,(path,titles) in enumerate(row):
                    x=gap+j*(size+gap)
                    for k,title in enumerate(titles):draw.text((x,y+24*k),title,font=small,fill='white')
                    with Image.open(path) as image:
                        value=image.convert('RGB');value=value.crop(box) if box else value
                        canvas.paste(value.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS),(x,y+labels))
            canvas.save(args.output/f'{precision}_{suffix}.png')
    (args.output/'image_comparison.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()
