"""Render private output-R transfer previews, including incomplete experiment results."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','migration','cases','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    from PIL import Image,ImageDraw,ImageFont
    report=json.loads((args.experiment/'anneal.json').read_text())
    selection=json.loads(args.cases.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    headers=[
        'SOURCE133852 / Anima flat ssDiT28 / patch2 / N1024 D2048 in ALL blocks / no U-Net, SDXL-like or refiner.',
        'Qwen2.1 VAE64ch / W,H compression16x / normalized native B64x1x64x64 / image1024x1024.',
        'SOURCE: IO80 old16+64. FOLDED: native IO64, no independent old16 activation; spatial/input corrections retained.',
        'PURE T2I: noise + text only / Euler40, shift3 / FP32 model, state, time, CFG and full-canvas VAE / PNG.',
        f'Offline initialization: FP32 weights/{report.get("compute_precision","bf16").upper()} training; body LR{report["body_lr"]:g}, IO/spatial{report["io_lr"]:g}; carried AdamW8bit moments.',
        f'Loss = 1.0 source-prediction MSE + {report.get("velocity_weight",.1):g} true velocity MSE; teacher is a loss target ONLY, absent from saved runtime.',
        f'Output R: cosine fade after{report["warmup"]} updates, ramp{report["ramp"]}; R0 columns force zero at inference.',
        'Final R tensor physically removed: '+str(report.get('output_R_physically_removed',False))+' / production promoted: '+str(report.get('production_promoted',False)),
    ]
    if report.get('linear_R_fit'):
        fit=report['linear_R_fit']
        headers.append(f'Existing target heads absorb a fitted R estimate (ridge.01): calibration R MSE{fit["calibration_R_mse"]:.5f} -> fit residual{fit["calibration_fit_mse"]:.5f}.')
    columns=[('source','Source IO80 / R retained'),('initial','Native IO64 / initial R=1')]
    columns += [(key,f'Native IO64 / {key}') for key in sorted(report['generations']) if key.startswith('u')]
    if 'final' in report['generations']:columns.append(('final','Native IO64 / final R absent' if report.get('output_R_physically_removed') else 'Native IO64 / paused R retained'))
    def render(columns,cases,path):
        size,gap,title=320,12,76
        top=len(headers)*26+12
        width=max(len(columns)*(size+gap)+gap,int(max(font.getlength(line) for line in headers))+24)
        grid=Image.new('RGB',(width,top+len(cases)*(size+gap+title)),'#171b21');draw=ImageDraw.Draw(grid)
        for i,line in enumerate(headers):draw.text((12,8+26*i),line,font=font,fill='white')
        for i,case in enumerate(cases):
            for j,(prefix,label) in enumerate(columns):
                x,y=gap+j*(size+gap),top+i*(size+gap+title)
                for k,line in enumerate((label,case['label'],f'seed{case["seed"]} / CFG{case["cfg"]:g}')):
                    draw.text((x,y+24*k),line,font=small,fill='white')
                file=args.migration/f'before_fp32_{case["label"]}.png' if prefix=='source' else args.experiment/f'{prefix}_{case["label"]}.png'
                if file.exists():
                    with Image.open(file) as value:grid.paste(value.convert('RGB').resize((size,size),Image.Resampling.LANCZOS),(x,y+title))
                else:draw.text((x,y+title),'Not generated yet',font=small,fill='white')
        grid.save(path)
    render(columns,selection['generations'],args.output/'matrix.png')
    if 'linear_R_fit' in report['generations']:
        render([*columns[:2],('linear_R_fit','Native IO64 / fitted head / R0')],selection['generations'][:1],args.output/'R_fit_portrait.png')
    print('RENDERED',args.output,flush=True)


if __name__=='__main__':main()
