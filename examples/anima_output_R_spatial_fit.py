"""Fit the existing spatial target readout to output R; all fixtures stay private."""
import argparse
import json
from pathlib import Path
import sys


def neighbors(phase):
    y,x=phase
    dy,dx=(-1 if y==0 else 1),(-1 if x==0 else 1)
    return ((0,0),(0,dx),(dy,0),(dy,dx))


def spatial_features(hidden,phase):
    import torch
    from torch.nn import functional as F
    b,t,h,w,d=hidden.shape
    if t!=1:raise ValueError('Spatial R fit requires single-frame patch2 features')
    padded=F.pad(hidden[:,0].permute(0,3,1,2),(1,1,1,1))
    return torch.cat([padded[:,:,1+y:1+y+h,1+x:1+x+w].permute(0,2,3,1).reshape(-1,d)
        for y,x in neighbors(phase)],-1)


def scatter_coefficient(center,halo,phase,weight):
    from core.models.components.target_channel_io import OFFSETS
    c=center.shape[0]//4;d=center.shape[1]
    for i,(dy,dx) in enumerate(neighbors(phase)):
        row=(((phase[0]+dy)%2)*2+(phase[1]+dx)%2)*c
        target=center if (dy,dx)==(0,0) else halo[OFFSETS.index((dy,dx))]
        target[row:row+c].add_(weight[:,i*d:(i+1)*d])


def predict(hidden,center,halo):
    from torch.nn import functional as F
    from core.models.components.target_channel_io import OFFSETS,shifted
    b,_,h,w,_=hidden.shape;c=center.shape[0]//4
    def unpack(value):return value[:,0].reshape(b,h,w,2,2,c).permute(0,5,1,3,2,4).reshape(b,c,h*2,w*2)
    result=unpack(F.linear(hidden,center))
    for weight,(y,x) in zip(halo,OFFSETS):result=result+shifted(unpack(F.linear(hidden,weight)),y,x)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('capture','fit'),required=True)
    parser.add_argument('--migration',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--artifact-dir',type=Path,required=True)
    parser.add_argument('--captures',type=Path)
    parser.add_argument('--ridges',type=float,nargs='+',default=[.01])
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:print(json.dumps(vars(args),default=str,indent=2));return
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'backend')]
    import torch
    if args.stage=='fit':
        torch.cuda.get_device_capability=lambda *a,**k:(8,9)
        torch.cuda._lazy_init=lambda *a,**k:None
        torch._C._cuda_init=lambda *a,**k:None
    from examples.anima_direct_native_support import digest,save_json
    torch.set_num_threads(8)
    args.output.mkdir(parents=True,exist_ok=True);args.artifact_dir.mkdir(parents=True,exist_ok=True)
    path=args.captures or args.artifact_dir/'source_hidden.pt'
    source=json.loads(args.migration.read_text())
    if args.stage=='capture':
        from core.models.anima.anima_loader import load_anima_dit
        from core.models.anima.anima_attention import set_attention_backend
        from core.attention import AttentionMode
        from examples.anima_direct_native_support import forward
        assert not path.exists() and digest(source['source'])==source['source_sha256']
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        model=load_anima_dit(source['source'],dtype=torch.float32,latent_channels=64).float().eval().requires_grad_(False)
        if torch.cuda.mem_get_info()[0]<14*2**30:raise RuntimeError('Read-only capture requires14 GiB free GPU memory')
        model.cuda();set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
        contexts=torch.load(args.migration.parent/'contexts.pt',map_location='cpu',weights_only=True)
        captures=torch.load(args.migration.parent/'distillation.pt',map_location='cpu',weights_only=True)
        fixtures=torch.load(args.migration.parent/'fixtures.pt',map_location='cpu',weights_only=True)
        captured={};records=[]
        hook=model.final_layer.linear.register_forward_pre_hook(lambda m,a:captured.update(hidden=a[0].detach()))
        pair=model.vae_latent_bridge
        with torch.no_grad():
            for i,record in enumerate(captures):
                state=record['state'].cuda();t=torch.tensor([record['sigma']],device='cuda')
                target=pair.noise_alignment.residual(pair.noise_prior.estimate(state[:,:,0],t)).cpu()
                for key in record['predictions']:
                    forward(model,state,record['sigma'],contexts[key])
                    records.append(dict(split='calibration',sigma=record['sigma'],hidden=captured['hidden'].cpu(),target=target))
                if i%12==11:print('CAPTURED',i+1,flush=True)
            calibration_labels={record['label'] for record in captures}
            for case in (row for row in fixtures if row['label'] not in calibration_labels):
                clean=case['clean'].float().cuda()[:,:,None]
                for sigma in (.0625,.25,.5,.95):
                    for seed in (911001,911002):
                        noise=torch.randn(clean.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed))
                        state=(1-sigma)*clean+sigma*noise
                        target=pair.noise_alignment.residual(pair.noise_prior.estimate(state[:,:,0],torch.tensor([sigma],device='cuda'))).cpu()
                        forward(model,state,sigma,contexts[case['label']])
                        records.append(dict(split='validation',label=case['label'],sigma=sigma,hidden=captured['hidden'].cpu(),target=target))
        hook.remove();torch.save(dict(source_sha256=source['source_sha256'],records=records),path)
        save_json(args.output/'capture.json',dict(source_sha256=source['source_sha256'],records=len(records),file=str(path),sha256=digest(path)))
        print('CAPTURE_COMPLETE',path,flush=True);return
    from core.models.anima.native_io_conversion import RidgeProjection
    if any(not 0<value<=1 for value in args.ridges) or len(set(args.ridges))!=len(args.ridges):
        raise ValueError('Use distinct positive bounded readout ridges')
    assert not (args.output/'fit.json').exists()
    data=torch.load(path,map_location='cpu',weights_only=True)
    assert data['source_sha256']==source['source_sha256']
    records=data['records'];d=records[0]['hidden'].shape[-1];c=records[0]['target'].shape[1]
    variants={value:dict(center=torch.zeros(4*c,d),halo=torch.zeros(8,4*c,d)) for value in args.ridges}
    report=dict(source_sha256=source['source_sha256'],trials={f'{value:g}':dict(relative_ridge=value,phases=[],validation=[]) for value in args.ridges},complete=False)
    for y in range(2):
        for x in range(2):
            fit=RidgeProjection();energy=0.
            for record in records:
                if record['split']!='calibration':continue
                target=record['target'][:,:,y::2,x::2].permute(0,2,3,1).reshape(-1,c)
                fit.add(spatial_features(record['hidden'],(y,x)),target)
                energy+=float(target.double().square().sum())
            for ridge in args.ridges:
                weight=fit.finish(ridge)
                error=float((weight*(weight@fit.gram)).sum()-2*(weight*fit.rhs.T).sum()+energy)
                variant=variants[ridge]
                scatter_coefficient(variant['center'],variant['halo'],(y,x),weight.float())
                row=dict(phase=[y,x],R_mse=energy/(fit.samples*c),fit_mse=error/(fit.samples*c),norm=float(weight.norm()))
                report['trials'][f'{ridge:g}']['phases'].append(row)
                save_json(args.output/'fit.json',report);print('FIT_PHASE',ridge,row,flush=True)
            del fit,weight
    for ridge,variant in variants.items():
        center,halo=variant['center'],variant['halo'];trial=report['trials'][f'{ridge:g}']
        for record in records:
            if record['split']!='validation':continue
            value=predict(record['hidden'],center,halo)
            trial['validation'].append(dict(label=record['label'],sigma=record['sigma'],
                R_mse=float(record['target'].square().mean()),fit_mse=float((value-record['target']).square().mean())))
        destination=args.artifact_dir/(f'spatial_R_fit_ridge{ridge:g}.pt' if len(args.ridges)>1 else 'spatial_R_fit.pt')
        torch.save(dict(source_sha256=source['source_sha256'],center=center,halo=halo,
            stats=dict(relative_ridge=ridge,calibration_R_mse=sum(row['R_mse'] for row in trial['phases'])/4,
                calibration_fit_mse=sum(row['fit_mse'] for row in trial['phases'])/4,
                coefficient_norm=float((center.square().sum()+halo.square().sum()).sqrt()))),destination)
        trial.update(file=str(destination),sha256=digest(destination))
        print('FIT_VARIANT_COMPLETE',ridge,trial['validation'],flush=True)
    report['complete']=True
    save_json(args.output/'fit.json',report);print('FIT_COMPLETE',flush=True)


if __name__=='__main__':main()
