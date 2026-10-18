"""Render private bridge-gain controls with their different initial functions labelled."""
import argparse
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','baseline','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--update',type=int)
    args=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import torch
    from PIL import Image,ImageDraw,ImageFont
    from examples.anima_training_sample_audit import image_metrics
    torch.set_num_threads(4)
    a=json.loads((args.experiment/'overfit.json').read_text(encoding='utf-8'))
    b=json.loads((args.baseline/'overfit.json').read_text(encoding='utf-8'))
    update=a['updates_completed'] if args.update is None else args.update
    assert update<=a['updates_completed'] and b['complete']
    if args.update is None:assert a['complete']
    for key in ('source_sha256','teacher','groups','clipping','checkpoint_modes','training_precision'):
        assert a[key]==b[key],key
    def equal(x,y):
        if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
        if isinstance(x,list):return len(x)==len(y) and all(equal(v,w) for v,w in zip(x,y))
        return torch.equal(x,y)
    for filename in ('clean_train.pt','encoded_fp32.pt','contexts.pt','eval_noises.pt'):
        assert equal(torch.load(args.experiment/filename,weights_only=True,map_location='cpu'),
                     torch.load(args.baseline/filename,weights_only=True,map_location='cpu')),filename
    for filename in ('teacher_pixels.png','vae_before.png'):
        assert (args.experiment/filename).read_bytes()==(args.baseline/filename).read_bytes()
    assert [(x['sigma'],x['lr_multiplier']) for x in a['training'][:update]]==[
        (x['sigma'],x['lr_multiplier']) for x in b['training'][:update]]
    gain=a['bridge_gain_control'];assert gain['scale']==.125 and not gain['head_compensation']
    args.output.mkdir(parents=True,exist_ok=True)
    header=[
        'Anima flat ssDiT28 / patch2 / N1024 D2048 / no U-Net, SDXL-like or refiner / image1024x1024',
        'Qwen2.1 VAE64ch / W,H compression16x / NATIVE normalized diffusion state B64x1x64x64',
        f'BOTH start run184 step129000; baseline +{b["updates_completed"]}, capped +{update} one-image updates',
        'CAP: output old16 weights x1/8; no head compensation; per-update convolution upper bound <=3; input and frozen noise R unchanged',
        'Initial functions DIFFER: initial columns below show the prior damaged by the cap. This does not isolate gain without initialization effects.',
        'BOTH TRAIN FP32 weights/FP32 compute; AdamW8bit; LR body/bridge7.5e-7, fresh IO7.5e-6, adapter2e-7; warmup200; clip8 + global1',
        'Common EVAL: BF16 DiT, FP32 state/CFG/Euler/full-canvas frozen VAE; SDPA / TF32 OFF / PNG',
    ]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    def render(stem,rows,scope,box=None):
        size=384 if box is None else 320;gap=12;label_height=84
        lines=header+[scope]+([f'Fixed ROI{box}; NEAREST2x; generated subjects may move'] if box else [])
        top=26*len(lines)+12
        width=max(gap+len(rows[0])*(size+gap),int(max(font.getlength(line) for line in lines))+24)
        canvas=Image.new('RGB',(width,top+len(rows)*(label_height+size+gap)),'#171b21');draw=ImageDraw.Draw(canvas)
        for i,line in enumerate(lines):draw.text((12,8+26*i),line,font=font,fill='white')
        for i,row in enumerate(rows):
            y=top+i*(label_height+size+gap)
            for j,(path,labels) in enumerate(row):
                x=gap+j*(size+gap)
                for k,line in enumerate(labels):draw.text((x,y+24*k),line,font=small,fill='white')
                with Image.open(path) as opened:
                    image=opened.convert('RGB')
                    if box:image=image.crop(box)
                    image=image.resize((size,size),Image.Resampling.NEAREST if box else Image.Resampling.LANCZOS)
                    canvas.paste(image,(x,y+label_height))
        canvas.save(args.output/(stem+'.png'))
    rows=[];metrics={}
    for seed,cfg in ((611809507,1),(918273645,1),(611809507,3.5)):
        def cell(root,step,description):
            return (root/f'u{step:05d}_t2i_seed{seed}_cfg{cfg:g}.png',[description,f'{step} updates',f'CFG{cfg:g} / seed{seed}'])
        rows.append([(args.experiment/'teacher_pixels.png',['Teacher','Never a T2I input','One direct downscale']),
            (args.experiment/'vae_before.png',['Frozen VAE reconstruction','FP32 full-canvas decode','Same target latent']),
            cell(args.baseline,0,'BASE initial / no cap'),cell(args.experiment,0,'CAP initial / no training'),
            cell(args.baseline,b['updates_completed'],'BASE after training'),cell(args.experiment,update,'CAP after training')])
        with Image.open(args.experiment/'vae_before.png') as target:
            for label,path in [('base',rows[-1][-2][0]),('cap',rows[-1][-1][0])]:
                with Image.open(path) as image:metrics[f'{seed}_cfg{cfg:g}_{label}']=image_metrics(image,target)
    for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
        render('gain_t2i_'+suffix,rows,'PURE T2I / Euler40 / fixed shift3 / empty negative / CFG and seeds labelled per row',box)
    if (args.experiment/f'u{update:05d}_single_s0.25.png').exists():
        rows=[]
        for sigma in (.0625,.25,.5,.95):
            stem=lambda step:f'u{step:05d}_single_s{sigma:g}.png'
            rows.append([(args.experiment/'vae_before.png',['Frozen VAE reference',f'sigma={sigma:g}','No DiT execution']),
                (args.baseline/stem(0),['BASE initial','Same noisy teacher state','1 forward']),
                (args.experiment/stem(0),['CAP initial','Same noisy teacher state','1 forward']),
                (args.baseline/stem(b['updates_completed']),['BASE after training',f'{b["updates_completed"]} updates','1 forward']),
                (args.experiment/stem(update),['CAP after training',f'{update} updates','1 forward'])])
        for suffix,box in [('full',None),('clothing',(175,470,335,630)),('face',(270,105,430,265))]:
            render('gain_denoise_'+suffix,rows,'KNOWN-TEACHER single forward / x0=x_sigma-sigma*v / noise seed911001 / NOT pure T2I',box)
    report=dict(update=update,baseline_updates=b['updates_completed'],gain=gain,metrics_vs_own_vae=metrics,
                evaluations=a['evaluations'],baseline_evaluations=b['evaluations'],
                input_context_noise_sigma_lr_clip_matched=True,initial_function_preserved=False)
    (args.output/'gain_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE',args.output.resolve(),flush=True)


if __name__=='__main__':main()
