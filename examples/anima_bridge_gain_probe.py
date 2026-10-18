"""Measure Anima bridge gains and decompose frozen predictions; outputs stay private."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def response(weight, frequencies):
    import torch
    weight=weight.double()
    frequencies=torch.as_tensor(frequencies,dtype=torch.float64)
    offsets=torch.cartesian_prod(torch.arange(3)-1,torch.arange(3)-1).double()
    phase=torch.exp(2j*torch.pi*(frequencies@offsets.T))
    return torch.einsum('ocp,fp->foc',weight.flatten(2).to(torch.complex128),phase)


def bridge_weights(path):
    from safetensors import safe_open
    with safe_open(str(path),framework='pt',device='cpu') as artifact:
        return {key.split('vae_latent_bridge.',1)[1]:artifact.get_tensor(key).float()
                for key in artifact.keys() if 'vae_latent_bridge.' in key}


def static(args):
    import torch
    points=[(0.,0.),(.25,0.),(.5,0.),(0.,.25),(0.,.5),(.25,.25),(.5,.5)]
    result={}
    for path in args.checkpoint:
        w=bridge_weights(path);out=w['output.projection.weight']
        matrices={'old16':out[:,:16],'pass64':out[:,16:],'full80':out,
                  'input_old16':w['input.projection.weight'][:16]}
        gain={name:response(weight,points) for name,weight in matrices.items()}
        white=w['noise_alignment.white'][:,:,0,0].double().to(torch.complex128)
        gain['R']=torch.eye(64,dtype=torch.complex128)[None]-response(w['noise_alignment.outgoing'],points)@white
        rows=[]
        for i,point in enumerate(points):
            row={'cycles_per_cell_yx':point}
            for name,matrix in gain.items():
                singular=torch.linalg.svdvals(matrix[i])
                row[name]={'max':float(singular[0]),'min':float(singular[-1]),'condition':float(singular[0]/singular[-1])}
            rows.append(row)
        result[str(path)]=dict(gains=rows,legacy_weight_frobenius=float(out[:,:16].norm()),
            frozen_outgoing_frobenius=float(w['noise_alignment.outgoing'].norm()),
            live_vs_captured_relative_change=float((out[:,:16]-w['noise_alignment.outgoing']).norm()/w['noise_alignment.outgoing'].norm()))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'static.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


def runtime(args):
    import gc
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.vae_alignment import split_passthrough_io
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    source=json.loads((args.experiment/'overfit.json').read_text(encoding='utf-8'))
    assert source['complete'] and source['N']==1024 and source['D']==2048
    assert sha(source['source_checkpoint'])==source['source_sha256']
    assert sha(source['weights_overlay'])==source['overlay_sha256']
    assert not (args.output/'runtime.json').exists()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    components=load_anima_components(source['source_checkpoint'],companion_path=args.companion,
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model=components['transformer'];del components;gc.collect()
    split_passthrough_io(model)
    model.load_state_dict(load_file(source['weights_overlay'],device='cpu'),strict=True)
    model.float().eval().requires_grad_(False).cuda()
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    context=torch.load(args.experiment/'contexts.pt',map_location='cpu',weights_only=True)[0]
    context={k:v.cuda() for k,v in context.items()}
    clean=torch.load(args.experiment/'clean_train.pt',map_location='cpu',weights_only=True).float().cuda()
    noises=torch.load(args.experiment/'eval_noises.pt',map_location='cpu',weights_only=True)
    pair=model.vae_latent_bridge;original=pair.flow_velocity;captured={}
    def capture(value,**kwargs):
        assert kwargs['convention']=='eps_minus_x0'
        estimate=pair.noise_prior.estimate(kwargs['x_t'],kwargs['sigma'])
        captured.update(raw=value.detach(),estimate=estimate.detach())
        return original(value,**dict(kwargs,estimate=estimate))
    pair.flow_velocity=capture
    records=[]
    with torch.no_grad():
        for sigma in (.0625,.25,.5,.95):
            for i,noise in enumerate(noises):
                noise=noise.cuda();state=(1-sigma)*clean+sigma*noise
                prediction=model(x=state[:,:,None],timesteps=torch.tensor([sigma],device='cuda'),
                    context=context['prompt_embeds'].float(),padding_mask=torch.zeros(1,1,64,64,device='cuda'),
                    target_input_ids=context['t5_input_ids'],target_attention_mask=context['t5_attn_mask'],
                    source_attention_mask=context['source_mask'])[:,:,0].float()
                raw=captured['raw'];weight=pair.output.projection.weight
                old=F.conv2d(raw[:,:16],weight[:,:16],padding=1)
                passed=F.conv2d(raw[:,16:],weight[:,16:],padding=1)
                residual=pair.noise_alignment.residual(captured['estimate'])
                bias=-pair.output.projection.bias[None,:,None,None].expand_as(old)
                target=noise-clean;error=prediction-target
                closure=float((old+passed+residual+bias-prediction).square().mean())
                assert closure<1e-9,closure
                data=dict(old=old,passed=passed,residual=residual,bias=bias,target=target,
                          error=error,raw=raw,prediction=prediction)
                name=f's{sigma:g}_n{i}.pt'
                torch.save({k:v.cpu() for k,v in data.items()},args.output/name)
                records.append(dict(sigma=sigma,noise=i,velocity_mse=float(error.square().mean()),
                                    closure_mse=closure,file=name))
                print('CAPTURE',records[-1],flush=True)
    report=dict(source=source,experiment=str(args.experiment.resolve()),records=records,
                precision='FP32 weights/DiT/state/time; TF32 OFF; frozen model, no training')
    (args.output/'runtime.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


def analyze(args):
    import torch
    runtime=json.loads((args.output/'runtime.json').read_text(encoding='utf-8'))
    weights=bridge_weights(runtime['source']['weights_overlay'])
    frequency=torch.fft.fftfreq(64,dtype=torch.float64)
    fy,fx=torch.meshgrid(frequency,frequency,indexing='ij')
    matrices=response(weights['output.projection.weight'][:,:16],torch.stack((fy.flatten(),fx.flatten()),-1))
    u,s,_=torch.linalg.svd(matrices,full_matrices=False)
    radius=(fy.square()+fx.square()).sqrt().flatten()
    bands={'all':torch.ones_like(radius,dtype=torch.bool),'low_<.125':radius<.125,
           'mid_.125-.25':(radius>=.125)&(radius<.25),'high_>=.25':radius>=.25}
    records=[];ablations=[]
    image_directory=args.output/'ablations';image_directory.mkdir(exist_ok=True)
    experiment=args.experiment or Path(runtime['experiment'])
    clean=torch.load(experiment/'clean_train.pt',map_location='cpu',weights_only=True).float()
    noises=torch.load(experiment/'eval_noises.pt',map_location='cpu',weights_only=True)
    for row in runtime['records']:
        data=torch.load(args.output/row['file'],map_location='cpu',weights_only=True)
        error,old=data['error'].double(),data['old'].double()
        coefficient=1-float((old*error).sum()/old.square().sum())
        values={'baseline':error,'old_eighth':error-.875*old,'old_off':error-old,
                'pass_off':error-data['passed'].double(),'R_off':error-data['residual'].double(),
                'oracle_old_scalar':error+(coefficient-1)*old}
        ablations.append(dict(sigma=row['sigma'],noise=row['noise'],oracle_scalar=coefficient,
                              mse={k:float(v.square().mean()) for k,v in values.items()}))
        if row['noise']==0:
            state=(1-row['sigma'])*clean+row['sigma']*noises[0]
            for name,value in values.items():
                prediction=data['prediction']+(value-error).float()
                result=state-row['sigma']*prediction
                if name=='baseline':
                    replay=experiment/'inference_precision'/f'full_fp32_s{row["sigma"]:g}.pt'
                    assert torch.equal(result,torch.load(replay,map_location='cpu',weights_only=True))
                torch.save(result,image_directory/f's{row["sigma"]:g}_{name}.pt')
        for windowed in (False,True):
            window=(torch.hann_window(64,periodic=False)[:,None]*torch.hann_window(64,periodic=False)[None,:]) if windowed else torch.ones(64,64)
            spectra={k:torch.fft.fft2(v[0].double()*window,norm='ortho').flatten(1).T for k,v in data.items() if k!='raw'}
            e=spectra['error'];energy=e.abs().square().sum(-1)
            coeff=torch.einsum('foc,fo->fc',u.conj(),e)
            target_coeff=torch.einsum('foc,fo->fc',u.conj(),spectra['target'])
            alignment={}
            for label,mask in [('gain>=4',s>=4),('gain>=2',s>=2),('old_span',torch.ones_like(s,dtype=torch.bool)),('top4',torch.arange(16)[None,:].expand_as(s)<4)]:
                projected=(coeff.abs().square()*mask).sum(-1)
                projected_target=(target_coeff.abs().square()*mask).sum(-1)
                alignment[label]={}
                for name,band in bands.items():
                    total=energy[band].sum();expected=(energy[band]*mask[band].sum(-1)/64).sum()
                    alignment[label][name]=dict(error_fraction=float(projected[band].sum()/total),
                        isotropic_fraction=float(expected/total),enrichment_vs_isotropic=float(projected[band].sum()/expected),
                        target_fraction=float(projected_target[band].sum()/spectra['target'][band].abs().square().sum()))
            dot=lambda a,b:float((a.conj()*b).real.sum())
            norms={k:dot(v,v) for k,v in spectra.items()}
            contributions={k:dict(rms=(norms[k]/(64*64*64*float(window.square().mean())))**.5,
                signed_error_inner_fraction=dot(v,e)/norms['error'],
                cosine_with_error=dot(v,e)/(norms[k]*norms['error'])**.5)
                for k,v in spectra.items() if k not in ('error','prediction')}
            records.append(dict(**row,window='hann' if windowed else 'none',alignment=alignment,
                error_frequency_fractions={k:float(energy[mask].sum()/energy.sum()) for k,mask in bands.items()},
                band_frequency_fractions={k:float(mask.double().mean()) for k,mask in bands.items()},
                contributions=contributions))
    (args.output/'analysis.json').write_text(json.dumps(dict(records=records,maximum_legacy_gain=float(s.max()),baseline_replay_bit_identical=True,
        caveat='Frequency response assumes a periodic interior; Hann sensitivity suppresses zero-padding boundaries. Contributions are correlated signals, not causal error percentages.'),indent=2),encoding='utf-8')
    (args.output/'ablations.json').write_text(json.dumps(dict(records=ablations,
        scope='Frozen one-forward readout interventions, not trained models; scalar oracle uses the teacher.'),indent=2),encoding='utf-8')
    for sigma in (.0625,.25,.5,.95):
        rows=[r for r in records if r['sigma']==sigma and r['window']=='hann']
        print('SIGMA',sigma,'MSE',sum(r['velocity_mse'] for r in rows)/len(rows),
            'gain>=4 error share',sum(r['alignment']['gain>=4']['all']['error_fraction'] for r in rows)/len(rows),
            'enrichment',sum(r['alignment']['gain>=4']['all']['enrichment_vs_isotropic'] for r in rows)/len(rows),flush=True)


def decode_ablations(args):
    import torch
    from examples.anima_artifact_attribution_probe import target_codec
    from core.models.anima.anima_pipeline_ops import vae_decode_latents
    runtime=json.loads((args.output/'runtime.json').read_text(encoding='utf-8'))
    source=runtime['source']
    assert sha(source['source_checkpoint'])==source['source_sha256']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    codec=target_codec(source['source_checkpoint']).float().eval().requires_grad_(False).cuda()
    directory=args.output/'ablations'
    with torch.no_grad():
        for path in sorted(directory.glob('*.pt')):
            if path.with_suffix('.png').exists():continue
            latent=torch.load(path,map_location='cpu',weights_only=True).float().cuda()
            vae_decode_latents(codec,latent)[0].convert('RGB').save(path.with_suffix('.png'))
            print('DECODED',path.stem,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('static','runtime','analyze','decode'),required=True)
    p.add_argument('--checkpoint',type=Path,action='append',default=[])
    p.add_argument('--experiment',type=Path)
    p.add_argument('--companion')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if not args.execute:print(json.dumps(vars(args),default=str,indent=2));return
    sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'backend')]
    import torch
    torch.set_num_threads(8)
    {'static':static,'runtime':runtime,'analyze':analyze,'decode':decode_ablations}[args.stage](args)


if __name__=='__main__':main()
