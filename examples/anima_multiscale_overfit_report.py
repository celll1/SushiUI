"""CPU-only private matrices; teacher images and reconstructions stay untracked."""
import argparse
import json
from pathlib import Path
import sys
from itertools import groupby


def render(experiment):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    report=json.loads((experiment/'overfit.json').read_text(encoding='utf-8'))
    updates=sorted({v['update'] for k,v in report['generations'].items()
        if (experiment/(k+'.png')).exists()})
    if not updates:return None
    update=updates[-1]
    before=Image.open(experiment/'vae_before.png').convert('RGB')
    rois=dict(face=(270,105,430,265),clothing=(175,470,335,630))
    metrics={}
    rows=[]
    for seed,cfg in [(s,1.) for s in report['generation_seeds']]+[(report['generation_seeds'][0],3.5)]:
        initial=f'u00000_t2i_seed{seed}_cfg{cfg:g}'
        final=f'u{update:05d}_t2i_seed{seed}_cfg{cfg:g}'
        with Image.open(experiment/(final+'.png')) as im:
            image=im.convert('RGB')
        metrics[final]=dict(full=image_metrics(image,before),
            **{name:image_metrics(image.crop(box),before.crop(box)) for name,box in rois.items()})
        rows.append([('teacher_pixels','Teacher pixels'),('vae_before','Frozen original VAE'),
            (initial,f'Initial / CFG{cfg:g} / seed{seed}'),(final,f'Raw update{update} / CFG{cfg:g} / seed{seed}')])
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    profile=report['structure']['profile']
    blocks=report['structure']['cnn_blocks']
    sequence=' -> '.join(f'{key}x{sum(1 for _ in values)}' for key,values in groupby(report['block_N']))
    selected=f'{blocks[0]}..{blocks[-1]}' if blocks else 'none'
    header=[f'Original Anima -> {profile} | raw one-image training0->{update} | 28 native blocks, D2048',
        'Original Qwen VAE16ch / W,H stride8 | native diffusion[1,16,1,128,128] | patch2 | no bridge/R',
        f'Native blocks N: {sequence}',
        f'Fine CNN N4096 / C{report["structure"]["fine_width"]}; native low-N DiT1024; CNN blocks(0-based):{selected}',
        'U-Net: residual-delta avgpool/nearest + adaptive skip. Text encoder + LLM adapter FROZEN.',
        f'FP32 weights/state/VAE; BF16 model | velocity MSE | baseLR{report["groups"][0]["lr"]:g}, fine x3 | warmup20 + cosine floor0.1',
        'Pure T2I: Euler40 / fixed shift3 / same caption and noise seeds. No teacher/reference input to generation.',
        'Teacher denoise is separate: 4 held-out noises per sigma; images are private copyright-sensitive evidence.']
    for kind,box in [('full',None),*rois.items()]:
        size=384 if box is None else 320
        gap=12;caption=48;top=235
        canvas=Image.new('RGB',(4*(size+gap)+gap,top+3*(size+caption+gap)),'#171b21')
        draw=ImageDraw.Draw(canvas)
        for i,line in enumerate(header):
            draw.text((gap,8+i*25),line,font=font,fill='white')
        for row,cells in enumerate(rows):
            for column,(stem,label) in enumerate(cells):
                x,y=gap+column*(size+gap),top+row*(size+caption+gap)
                draw.text((x,y),label,font=font,fill='white')
                with Image.open(experiment/(stem+'.png')) as source:
                    image=source.convert('RGB')
                    if box:image=image.crop(box)
                    image=image.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS)
                    canvas.paste(image,(x,y+caption))
        canvas.save(experiment/f'matrix_u{update:05d}_{kind}.png')
    result=dict(update=update,profile=profile,metrics=metrics,rois=rois,
        diagnostic='PSNR/SSIM to fixed VAE reconstruction include alignment differences; visual detail review is required')
    (experiment/f'image_metrics_u{update:05d}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def compare(root):
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_multiscale_overfit_support import PROFILES
    reports={profile:json.loads((root/profile/'overfit.json').read_text(encoding='utf-8')) for profile in PROFILES}
    assert all(r.get('complete') for r in reports.values())
    first=reports['28f'];update=first['updates_completed']
    for name,report in reports.items():
        assert report['updates_completed']==update
        assert report['matched_training_noise_sha256']==first['matched_training_noise_sha256']
        assert report['conditioner_sha256_after']==report['conditioner_sha256_before']==first['conditioner_sha256_before']
        for filename in ('clean_train.pt','encoded_fp32.pt'):
            assert torch.equal(torch.load(root/name/filename,map_location='cpu',weights_only=True),
                               torch.load(root/'28f'/filename,map_location='cpu',weights_only=True))
        contexts=torch.load(root/name/'contexts.pt',map_location='cpu',weights_only=True)
        baseline=torch.load(root/'28f'/'contexts.pt',map_location='cpu',weights_only=True)
        assert all(torch.equal(a[key],b[key]) for a,b in zip(contexts,baseline) for key in a)
    columns=['teacher','vae',*PROFILES]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    roi=dict(full=None,face=(270,105,430,265),clothing=(175,470,335,630))
    for kind,box in roi.items():
        size=320;gap=10;top=175;caption=65
        canvas=Image.new('RGB',(len(columns)*(size+gap)+gap,top+3*(size+caption+gap)),'#171b21')
        draw=ImageDraw.Draw(canvas)
        lines=[f'Original Anima same source -> {update} RAW updates each | frozen TE + LLM adapter | same teacher/noise/sigma',
            'VAE original16ch/stride8; native latent[1,16,1,128,128]; patch2; D2048; F4096/C1024; no bridge/R',
            'CNN variants:28F->10F8C10F + fineCNN8;6F16C6F+fineCNN16;2F24C2F+fineCNN24. Fine CNN N4096 width256.',
            'U-Net residual-delta avgpool/nearest + adaptive skip; native DiT weights inherited from the same original checkpoint.',
            'BS1, freshAdamW8bit, FP32 weights/BF16 compute, baseLR3e-5/fine9e-5,warmup20,cosinefloor0.1; Euler40 shift3.',
            'No best-state replacement: all displayed AFTER cells are raw final weights. Fixed crops can move with generated poses.']
        for i,line in enumerate(lines):draw.text((gap,8+i*25),line,font=font,fill='white')
        for row,(seed,cfg) in enumerate([(611809507,1.),(918273645,1.),(611809507,3.5)]):
            for column,name in enumerate(columns):
                x,y=gap+column*(size+gap),top+row*(size+caption+gap)
                draw.text((x,y),name,font=font,fill='white')
                draw.text((x,y+24),f'CFG{cfg:g} / seed{seed}',font=font,fill='white')
                path=(root/'28f'/('teacher_pixels.png' if name=='teacher' else 'vae_before.png')) if name in ('teacher','vae') else root/name/f'u{update:05d}_t2i_seed{seed}_cfg{cfg:g}.png'
                with Image.open(path) as source:
                    image=source.convert('RGB');image=image.crop(box) if box else image
                    canvas.paste(image.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS),(x,y+caption))
        canvas.save(root/f'comparison_{kind}.png')
    return dict(updates=update,matched_inputs=True,matched_noise=True,adapter_unchanged=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--experiment',type=Path);parser.add_argument('--comparison',type=Path)
    args=parser.parse_args()
    sys.path[:0]=[str(Path(__file__).resolve().parents[1])]
    if args.experiment:result=render(args.experiment)
    elif args.comparison:result=compare(args.comparison)
    else:parser.error('Select experiment or comparison')
    print(json.dumps(result))


if __name__=='__main__':main()
