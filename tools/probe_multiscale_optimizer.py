"""Bounded real-weight CUDA diagnostics in one owner-approved idle window."""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen


def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    tmp.replace(path)


def owner_idle():
    with urlopen('http://127.0.0.1:8000/api/v1/training/active',timeout=30) as r:
        assert not json.load(r)['is_running'],'Training became active'
    with urlopen('http://127.0.0.1:8000/api/v1/generation/status',timeout=30) as r:
        assert json.load(r)['status'] in ('idle','completed','error','cancelled'),'Generation became active'


def tensor_hash(values):
    h=hashlib.sha256()
    for k,v in sorted(values):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(args):
    owner_idle()
    import torch
    from safetensors.torch import save_file,load_file
    from core.models.anima.anima_loader import load_anima_dit
    from core.models.anima.anima_attention import set_attention_backend
    from core.attention import AttentionMode
    from core.training.base_trainer import BaseTrainer
    from core.training.optimizer_factory import OptimizerFactory
    from core.training.multiscale_optimizer import KEY,split_epsilon_groups

    torch.set_num_threads(4)
    protected=json.loads(args.protected.read_text(encoding='utf-8'))
    checkpoint=next(Path(x['path']) for x in protected['files'] if x['path'].endswith('.safetensors'))
    optimizer_path=next(Path(x['path']) for x in protected['files'] if x['path'].endswith('_optimizer.pt'))
    source=torch.load(optimizer_path,map_location='cpu',mmap=True,weights_only=True)
    selected={'state':{},'param_groups':[],'_sushi_param_names':[],'_sushi_opt_class':source['_sushi_opt_class']}
    for group,names in zip(source['param_groups'],source['_sushi_param_names'],strict=True):
        pairs=[(idx,n) for idx,n in zip(group['params'],names,strict=True) if '.rewiring_multiscale.' in n]
        if not pairs:continue
        selected['param_groups'].append(dict(group,params=[idx for idx,_ in pairs]))
        selected['_sushi_param_names'].append([n for _,n in pairs])
        selected['state'].update({idx:source['state'][idx] for idx,_ in pairs})
    del source
    assert len(selected['state'])==194
    model=load_anima_dit(str(checkpoint),device='cpu',dtype=torch.float32)
    assert model._residual_unet_spec['multiscale_regions']==[{'region':'middle','width':256}]
    model.requires_grad_(False)
    model.rewiring_multiscale.requires_grad_(True)
    initial={n:p.detach().cpu().clone() for n,p in model.rewiring_multiscale.named_parameters()}
    frozen=lambda:((n,p) for n,p in model.named_parameters() if not n.startswith('rewiring_multiscale.'))
    frozen_before=tensor_hash(frozen())
    model.cuda().train()
    model.enable_gradient_checkpointing()
    set_attention_backend(model,'flash',AttentionMode.TRAINING)
    source_lr=selected['param_groups'][0]['lr']
    # Generated clean latents and conditioning avoid loading private dataset images.
    offline=torch.load(args.offline/'offline_inputs.pt',map_location='cpu',weights_only=True)
    names=[c['name'] for c in offline['cases'] if c['role']!='holdout'][:2]
    examples=[]
    for i,name in enumerate(names):
        clean=torch.load(args.offline/f'original_{name}.pt',map_location='cpu',weights_only=True).float()[...,:64,:64]
        noise=torch.randn(clean.shape,generator=torch.Generator().manual_seed(185000+i))
        sigma=torch.tensor([.35 if i==0 else .65],dtype=torch.bfloat16)
        context=offline['contexts'][name]
        examples.append(dict(kwargs=dict(x=((1-sigma.float())*clean+sigma.float()*noise).cuda(),timesteps=sigma.cuda(),
            context=context['prompt_embeds'].cuda(),padding_mask=torch.zeros(1,1,64,64,device='cuda',dtype=torch.bfloat16),
            target_input_ids=context['t5_input_ids'].cuda(),target_attention_mask=context['t5_attn_mask'].cuda(),
            source_attention_mask=context['source_mask'].cuda()),target=(noise-clean).cuda()))
    del offline,clean,noise,context
    receipt=dict(source_step=protected['step'],checkpoint_name=checkpoint.name,torch=torch.__version__,
                 gpu=torch.cuda.get_device_name(),fixture='512px flow-noise objective from fixed generated clean latents and cached real text conditioning',
                 scope='CNN194 parameters inside the complete run185 network; backbone and other added modules frozen; short mechanism experiment, not a full-run quality trial',
                 frozen_before=frozen_before,profiles=[],micro_updates=[],complete=False)
    write(args.output/'receipt.json',receipt)

    def make_optimizer(eps,payload=selected):
        trainer=SimpleNamespace(config={KEY:eps},trains_base_weights=True,is_anima=True,is_moss_image=False,
             transformer=model,blocks_to_swap=0,num_optimizer_groups=0,device=torch.device('cuda'),log_prefix='[probe]')
        trainer._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
        trainer._optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param
        trainer._load_optimizer_state_by_parameter_name=BaseTrainer._load_optimizer_state_by_parameter_name.__get__(trainer)
        group=dict(params=list(model.rewiring_multiscale.parameters()),lr=source_lr,name='base',component='unet')
        groups=split_epsilon_groups(trainer,[group],'adamw8bit')
        opt=OptimizerFactory.create_optimizer('adamw8bit',groups,learning_rate=source_lr,
                                             betas=tuple(selected['param_groups'][0]['betas']),eps=1e-8,weight_decay=.01)
        assert BaseTrainer._load_one_optimizer_state(trainer,opt,copy.deepcopy(payload),'probe named optimizer')
        assert len(opt.state)==194 and not trainer._optimizer_state_partially_fresh
        assert all(g['eps']==(eps if eps is not None else 1e-8) for g in opt.param_groups)
        return opt,trainer

    def cpu_payload(opt,trainer):
        data=opt.state_dict()
        def move(x):
            if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
            if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
            if isinstance(x,list):return [move(v) for v in x]
            if isinstance(x,tuple):return tuple(move(v) for v in x)
            return x
        data=move(data)
        mapping=trainer._build_ema_param_name_map()
        data['_sushi_param_names']=[[mapping[id(p)] for p in g['params']] for g in opt.param_groups]
        data['_sushi_opt_class']=type(opt).__name__
        return data

    def step(opt,index,observe=False,capture=False,replay_gradients=None):
        opt.zero_grad(set_to_none=True)
        example=examples[index%2]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction=model(**example['kwargs'])
            loss=(prediction.float()-example['target']).square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        data={'loss':float(loss.detach())}
        if observe:
            names,stats=[],[]
            for n,p in model.rewiring_multiscale.named_parameters():
                assert p.grad is not None
                names.append(n)
                stats.append(torch.stack((p.grad.float().square().mean().sqrt(),p.grad.float().abs().max(),torch.isfinite(p.grad).all().float())))
            stats=torch.stack(stats).cpu().tolist()
            data['gradients']={n:dict(rms=v[0],maximum=v[1],finite=bool(v[2])) for n,v in zip(names,stats)}
            assert all(v['finite'] for v in data['gradients'].values())
        if capture:
            data['_captured_gradients']={n:p.grad.detach().cpu().clone() for n,p in model.rewiring_multiscale.named_parameters()}
        if replay_gradients is not None:
            error_sq, reference_sq, maximum = [], [], []
            for n,p in model.rewiring_multiscale.named_parameters():
                given=replay_gradients[n].cuda()
                difference=p.grad.float()-given.float()
                error_sq.append(difference.square().sum())
                reference_sq.append(given.float().square().sum())
                maximum.append(difference.abs().max())
                p.grad.copy_(given)
            sums=torch.stack((torch.stack(error_sq).sum(),torch.stack(reference_sq).sum(),torch.stack(maximum).max())).cpu().tolist()
            data['fresh_gradient_comparison']=dict(relative_l2=(sums[0]/max(sums[1],1e-300))**.5,max_abs=sums[2])
        opt.step()
        return data

    # Replay the installed bnb kernel with saved moments and zero new gradients.
    pairs={n:(selected['state'][idx],group) for group,names in zip(selected['param_groups'],selected['_sushi_param_names'],strict=True)
           for idx,n in zip(group['params'],names,strict=True)}
    import bitsandbytes as bnb
    for stage in (6,13,21):
        for component in ('norm1.weight','conv1.weight','condition.weight'):
            n=f'rewiring_multiscale.regions.middle.steps.{stage}.{component}'
            state,group=pairs['transformer.'+n]
            before=initial[n.removeprefix('rewiring_multiscale.')]
            for eps in (1e-8,1e-10,1e-12):
                owner_idle()
                p=torch.nn.Parameter(before.cuda())
                opt=bnb.optim.AdamW8bit([p],lr=source_lr,eps=eps,weight_decay=.01)
                opt.state[p]={k:(v.detach().clone().cuda() if isinstance(v,torch.Tensor) else v) for k,v in state.items()}
                p.grad=torch.zeros_like(p)
                opt.step()
                delta=p.detach().cpu()-before
                receipt['micro_updates'].append(dict(stage=stage,component=component,eps=eps,
                    changed=int(torch.count_nonzero(delta)),parameters=p.numel(),delta_rms=float(delta.double().square().mean().sqrt()),finite=bool(torch.isfinite(p).all())))
                del opt,p
    write(args.output/'receipt.json',receipt)

    for label,eps in (('baseline',None),('eps1e-10',1e-10),('eps1e-12',1e-12)):
        owner_idle()
        model.rewiring_multiscale.load_state_dict(initial,strict=True)
        torch.manual_seed(185)
        torch.cuda.manual_seed_all(185)
        opt,trainer=make_optimizer(eps)
        profile=dict(label=label,eps=eps,steps=[],named_restored=194,named_fresh=0)
        activation=[]
        hooks=[]
        for stage in (6,13,21):
            module=model.rewiring_multiscale.regions['middle'].steps[str(stage)]
            def hook(m,inputs,output,stage=stage):
                if len([x for x in activation if x['stage']==stage])>=1:return
                fine=inputs[0].detach()
                difference=output.detach().float()-fine.float()
                activation.append(dict(stage=stage,fine_dtype=str(fine.dtype),fine_rms=float(fine.float().square().mean().sqrt()),
                    realized_residual_rms=float(difference.square().mean().sqrt()),changed_fraction=float((difference!=0).float().mean())))
            hooks.append(module.register_forward_hook(hook))
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        saved=None
        for i in range(8):
            data=step(opt,i,observe=i in (0,7),capture=eps==1e-12 and i>=4)
            if '_captured_gradients' in data:saved['replay_gradients'].append(data.pop('_captured_gradients'))
            profile['steps'].append(data)
            print(label,i+1,data['loss'],flush=True)
            if i==3 and eps==1e-12:
                saved=dict(weights={k:v.detach().cpu().clone() for k,v in model.rewiring_multiscale.state_dict().items()},
                           optimizer=cpu_payload(opt,trainer),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),replay_gradients=[])
        torch.cuda.synchronize()
        profile.update(seconds=time.perf_counter()-started,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),activation=activation)
        for h in hooks:h.remove()
        final={k:v.detach().cpu().clone() for k,v in model.rewiring_multiscale.state_dict().items()}
        profile['parameter_changes']={k:dict(changed=int(torch.count_nonzero(final[k]-v)),parameters=v.numel(),
            delta_rms=float((final[k].double()-v.double()).square().mean().sqrt()),finite=bool(torch.isfinite(final[k]).all())) for k,v in initial.items()}
        assert all(v['finite'] for v in profile['parameter_changes'].values())
        save_file(final,str(args.output/(label+'-cnn.safetensors')),metadata={'source_step':str(protected['step']),'probe_only':'true'})
        torch.save(cpu_payload(opt,trainer),args.output/(label+'-optimizer.pt'))
        if saved is not None:
            del opt
            model.rewiring_multiscale.load_state_dict(saved['weights'],strict=True)
            opt,trainer=make_optimizer(eps,saved['optimizer'])
            torch.set_rng_state(saved['rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
            restored=cpu_payload(opt,trainer)
            state_equal=True
            for idx,state in saved['optimizer']['state'].items():
                for key,value in state.items():
                    other=restored['state'][idx][key]
                    state_equal &= bool(torch.equal(value,other)) if isinstance(value,torch.Tensor) else value==other
            assert state_equal,'Saved optimizer tensor/scalar state did not round-trip exactly'
            replay=[]
            for i in range(4,8):
                replay.append(step(opt,i,replay_gradients=saved['replay_gradients'][i-4]))
            errors=[(v.detach().cpu()-final[k]).double() for k,v in model.rewiring_multiscale.state_dict().items()]
            max_abs=max(float(v.abs().max()) for v in errors)
            rms=(sum(float(v.square().sum()) for v in errors)/sum(v.numel() for v in errors))**.5
            profile['continuation']=dict(replay=replay,max_parameter_abs=max_abs,parameter_delta_rms=rms,
                method='Exact recorded-gradient optimizer replay; fresh full-network gradients compared separately',
                state_roundtrip_bitwise_equal=state_equal,bitwise_equal=max_abs==0.,restored=194,fresh=0)
            print('CONTINUATION_DIAGNOSTIC',profile['continuation'],flush=True)
            receipt['pending_continuation_profile']=profile
            write(args.output/'receipt.json',receipt)
            assert max_abs==0.,'Identical-gradient named optimizer continuation is not bitwise exact'
            save_file(saved['weights'],str(args.output/'continuation-step4-cnn.safetensors'))
            torch.save(saved['optimizer'],args.output/'continuation-step4-optimizer.pt')
            torch.save(saved['replay_gradients'],args.output/'continuation-recorded-gradients.pt')
        receipt.pop('pending_continuation_profile',None)
        receipt['profiles'].append(profile)
        write(args.output/'receipt.json',receipt)
        del opt,trainer,profile,final,saved
        model.zero_grad(set_to_none=True)
        gc.collect();torch.cuda.empty_cache()
    receipt['frozen_after']=tensor_hash(frozen())
    assert receipt['frozen_before']==receipt['frozen_after']
    del module,h,hooks,hook
    del model,examples,initial,selected,pairs
    torch.clear_autocast_cache()
    if hasattr(torch._C, '_cuda_clearCublasWorkspaces'):
        torch._C._cuda_clearCublasWorkspaces()
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    receipt.update(complete=True,release_allocated=torch.cuda.memory_allocated(),release_reserved=torch.cuda.memory_reserved())
    write(args.output/'receipt.json',receipt)
    print('GPU_NUMERICS_COMPLETE',receipt['release_allocated'],receipt['release_reserved'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--protected',required=True,type=Path)
    parser.add_argument('--offline',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    run(args)


if __name__=='__main__':main()
