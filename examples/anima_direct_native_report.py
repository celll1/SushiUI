"""Render private migration matrices; never place teacher reproductions in Git."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--migration', type=Path, required=True)
    parser.add_argument('--canary', type=Path, action='append', default=[])
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from PIL import Image, ImageDraw, ImageFont
    from examples.anima_training_sample_audit import image_metrics
    migration = json.loads((args.migration/'migration.json').read_text())
    cases = json.loads(args.cases.read_text())
    canaries = [(directory,json.loads((directory/'canary.json').read_text())) for directory in args.canary]
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = dict(source_step=133852, evaluations=migration['evaluations'], generations={})
    metrics['canary_evaluations'] = {directory.name:canary['evaluations'] for directory,canary in canaries}
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    headers = [
        'Anima flat ssDiT28 / patch2 / N1024 D2048 in ALL blocks / image1024x1024 / no U-Net or latent refiner.',
        'ALL states: Qwen2.1 VAE64ch, W/H compression16x, normalized native B64x1x64x64; frozen FP32 full-canvas VAE decode.',
        'Before: IO80 (old16+target64), spatial bridge + R. Converted: IO64 DIRECT, NO bridge, R, spatial halos or old16 activation.',
        f'Source133852; shared DiT/text weights retained; plain IO fitted at relative ridge{migration["ridge"]} on 8 general images, cond+null.',
        'PURE T2I: noise + text ONLY / Euler40 / shift3 / per-row seed,CFG / PNG. Teacher images are never generation inputs.',
    ]
    for directory,canary in canaries:
        headers += [f'Canary +{len(canary["training_updates"])} updates: FP32 weights/BF16 training; carried AdamW8bit moments; body LR{canary.get("body_lr",7.5e-7):g}, IO{canary.get("io_lr",7.5e-6):g}.',
                    'Native IO warmup200; global adapter inactive. Shared moments retained; copied tests do not advance the production cursor.']
        if canary.get('temporary_initializer_teacher'):
            headers.append('Above arm: OFFLINE source-prediction initialization; teacher used as loss target only. Saved student/runtime has no teacher or R.')
        if canary.get('input_conditioning'):
            headers.append(f'Above arm: native input singular-value floor{canary["input_conditioning"]["fraction"]:g} of maximum before adaptation.')
    def draw_grid(rows, names, lines, output, *, box=None):
        size=320;gap=12;title=84
        if box:lines=lines+[f'Fixed ROI{box}; nearest2x. Pixel metrics may include geometric shifts.']
        top=len(lines)*26+12
        width=max(len(rows[0])*(size+gap)+gap,int(max(font.getlength(s) for s in lines))+24)
        canvas=Image.new('RGB',(width,top+len(rows)*(size+title+gap)),'#171b21');d=ImageDraw.Draw(canvas)
        for i,line in enumerate(lines):d.text((12,8+i*26),line,font=font,fill='white')
        for i,row in enumerate(rows):
            y=top+i*(size+title+gap)
            for j,path in enumerate(row):
                x=gap+j*(size+gap)
                for k,line in enumerate(names[i][j]):d.text((x,y+k*24),line,font=small,fill='white')
                with Image.open(path) as im:
                    value=im.convert('RGB');value=value.crop(box) if box else value
                    canvas.paste(value.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS),(x,y+title))
        canvas.save(output)
    for precision in ('fp32','bf16'):
        rows=[];names=[]
        for case in cases['generations']:
            condition=f'{case["label"]} / seed{case["seed"]}'
            row=[args.migration/f'before_{precision}_{case["label"]}.png',args.migration/f'converted_{precision}_{case["label"]}.png']
            titles=[['Before / IO80 / source133852',condition,f'CFG{case["cfg"]:g}'],['Converted / native IO64',condition,f'CFG{case["cfg"]:g}']]
            for directory,canary in canaries:
                row.append(directory/f'trained_{precision}_{case["label"]}.png')
                titles.append([f'Native IO64 / +{len(canary["training_updates"])}',condition,f'CFG{case["cfg"]:g}'])
            rows.append(row);names.append(titles)
            with Image.open(row[0]) as before:
                metrics['generations'][precision+'_'+case['label']]={}
                for key,path in zip(['converted',*[d.name for d,_ in canaries]],row[1:]):
                    with Image.open(path) as after:metrics['generations'][precision+'_'+case['label']][key]=image_metrics(after,before)
        lines=headers+[('FP32 image inference, state/time/CFG/Euler.' if precision=='fp32' else
            'BF16 model input/time/autocast; FP32 initial noise, CFG, Euler state, stored weights and VAE. Separate from FP32 image inference.')]
        draw_grid(rows,names,lines,args.output/f'generation_{precision}.png')
        row=[args.migration/f'{case["label"]}_teacher.png',args.migration/f'{case["label"]}_vae.png',*rows[-1]]
        titles=[['Teacher','Never a T2I input',''],['Qwen2.1 VAE reconstruction','Frozen target reference',''],*names[-1]]
        for label,box in [('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            draw_grid([row],[titles],lines,args.output/f'{label}_{precision}.png',box=box)
    (args.output/'comparison.json').write_text(json.dumps(metrics,indent=2))
    print('COMPLETE',args.output,flush=True)


if __name__=='__main__':main()
