"""Copied native64 initialization with spatial coefficients and gradual output-R removal."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time


def strength(update, warmup, ramp):
    if warmup < 0 or ramp < 1 or update < 1:
        raise ValueError('Invalid output R annealing schedule')
    fraction = min(1.,max(0.,(update-1-warmup)/ramp))
    return math.cos(fraction*math.pi/2)**2 if fraction < 1 else 0.


def fit_output_noise(model, captures, contexts):
    import torch
    from torch.nn import functional as F
    from core.models.anima.native_io_conversion import RidgeProjection,output_features
    from examples.anima_direct_native_support import forward
    fit=RidgeProjection();latest={};energy=0.
    hook=model.final_layer.linear.register_forward_pre_hook(lambda m,a:latest.update(hidden=a[0].detach()))
    with torch.no_grad():
        for record in captures:
            state=record['state'].cuda()
            pair=model.vae_latent_bridge
            noise=pair.estimate(state,torch.tensor([record['sigma']],device='cuda'))
            target=output_features(F.conv2d(noise.float(),pair.output_noise.float(),padding=1)[:,:,None])
            for key in record['predictions']:
                forward(model,state,record['sigma'],contexts[key])
                fit.add(latest['hidden'],target)
                energy+=float(target.double().square().sum())
        coefficient=fit.finish(.01)
        error=float((coefficient*(coefficient@fit.gram)).sum()-2*(coefficient*fit.rhs.T).sum()+energy)
        stats=dict(relative_ridge=.01,calibration_R_mse=energy/(fit.samples*coefficient.shape[0]),
            calibration_fit_mse=error/(fit.samples*coefficient.shape[0]),coefficient_norm=float(coefficient.norm()))
    hook.remove();latest.clear()
    return coefficient.float(),stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('migration','cases','params','companion','output','artifact-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--warmup',type=int,default=100)
    parser.add_argument('--ramp',type=int,default=800)
    parser.add_argument('--evaluate-every',type=int,default=200)
    parser.add_argument('--body-lr',type=float,default=3e-5)
    parser.add_argument('--io-lr',type=float,default=3e-4)
    parser.add_argument('--generation-count',type=int,choices=(1,3),default=3)
    parser.add_argument('--fit-R-head',action='store_true')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args),default=str,indent=2));return
    if args.updates <= args.warmup+args.ramp:
        raise ValueError('Require a final training phase at exactly zero output R')
    if args.evaluate_every < 1 or not all(math.isfinite(lr) and lr>0 for lr in (args.body_lr,args.io_lr)):
        raise ValueError('Require positive evaluation interval and finite positive learning rates')
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend')]
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    import bitsandbytes as bnb
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components,load_anima_dit
    from core.models.anima.target_channel_io import fuse
    from core.models.anima.native_io_conversion import migrate_optimizer
    from core.models.anima.checkpointing import configure as checkpointing
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.base_trainer import BaseTrainer
    from core.training.ops import anima_ops
    from core.training.optimizers.fused_grad_clip import FusedGradClipper
    from examples.anima_probe_control import pause_requested
    from examples.anima_direct_native_support import (
        digest,shared_digest,forward,evaluate,generate,save_json,fixture_trainer,context_on_device,verify_source_predictions)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True);args.artifact_dir.mkdir(parents=True,exist_ok=True)
    if (args.output/'anneal.json').exists():raise ValueError('Keep earlier annealing records')
    migration=json.loads(args.migration.read_text())
    assert digest(migration['source'])==migration['source_sha256']
    selection=json.loads(args.cases.read_text())
    generation_cases=selection['generations'][:args.generation_count]
    config=json.loads(args.params.read_text(encoding='utf-8-sig'))
    config.update(learning_rate=args.body_lr,vae_swap_io_lr_factor=args.io_lr/args.body_lr,
        vae_swap_bridge_lr_factor=args.io_lr/args.body_lr)
    contexts=torch.load(args.migration.parent/'contexts.pt',map_location='cpu',weights_only=True)
    fixtures=torch.load(args.migration.parent/'fixtures.pt',map_location='cpu',weights_only=True)
    captures=torch.load(args.migration.parent/'distillation.pt',map_location='cpu',weights_only=True)
    train=fixtures[:len(selection['calibration'])];heldout=fixtures[len(train):]
    c=load_anima_components(migration['source'],companion_path=str(args.companion),
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae=c['transformer'],c['vae']
    del c['text_encoder'];gc.collect()
    model.float().eval().requires_grad_(False).cuda();vae.float().eval().requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    new_global=('anima_partition_global_adapter.input_halo','anima_partition_global_adapter.input_bias',
        'anima_partition_global_adapter.input_noise')
    report=dict(source_step=133852,source_sha256=migration['source_sha256'],
        architecture='Anima flat28 patch2 / N1024 D2048 / Qwen2.1 VAE64ch16x / native B64x1x64x64',
        scope='Offline native64 initializer: spatial/input corrections retained; output R annealed then physically removed. No old16 output branch.',
        training='FP32 weights/BF16 compute; 0.1 true velocity MSE + 1.0 source-prediction MSE; teacher is loss target only',
        compute_precision='bf16',velocity_weight=.1,
        body_lr=args.body_lr,io_lr=args.io_lr,warmup=args.warmup,ramp=args.ramp,
        production_promoted=False,shared_sha256_before=shared_digest(model,extra_exclude=new_global),
        teacher_replay=verify_source_predictions(model,captures,contexts),
        evaluations={},generations={},training_updates=[],complete=False)
    fuse(model,model.vae_latent_bridge)
    assert shared_digest(model,extra_exclude=new_global)==report['shared_sha256_before']
    pair=model.vae_latent_bridge
    assert model.in_channels==model.out_channels==64 and not hasattr(pair,'input')
    errors=[]
    with torch.no_grad():
        for index in (0,2,5):
            record=captures[index]
            for key,expected in record['predictions'].items():
                actual=forward(model,record['state'].cuda(),record['sigma'],contexts[key]).cpu()
                errors.append(float((actual-expected).square().mean()))
    assert max(errors)<1e-8,errors
    report['folded_source_prediction_mse']=errors
    report['generations']['initial']=generate(model,vae,generation_cases,contexts,args.output,'initial')
    for case in generation_cases:
        old=torch.load(args.migration.parent/f'before_fp32_{case["label"]}.pt',map_location='cpu',weights_only=True)
        new=torch.load(args.output/f'initial_{case["label"]}.pt',map_location='cpu',weights_only=True)
        difference=float((old-new).square().mean());assert difference<1e-7,difference
        report['generations']['initial'][case['label']]['source_latent_mse']=difference
    save_json(args.output/'anneal.json',report)
    print('INITIAL_FUNCTION_PRESERVED',report['folded_source_prediction_mse'],flush=True)
    head_R=None
    if args.fit_R_head:
        head_R,report['linear_R_fit']=fit_output_noise(model,captures,contexts)
        old_head=model.final_layer.linear.weight.detach().clone()
        old_R=pair.output_noise.detach().clone()
        with torch.no_grad():
            model.final_layer.linear.weight.add_(head_R)
            pair.output_noise.zero_()
        report['evaluations']['linear_R_fit']=evaluate(model,vae,heldout,contexts,args.output,'linear_R_fit',save_single=False)
        report['generations']['linear_R_fit']=generate(model,vae,generation_cases[:1],contexts,args.output,'linear_R_fit')
        with torch.no_grad():
            model.final_layer.linear.weight.copy_(old_head);pair.output_noise.copy_(old_R)
        del old_head,old_R
        print('FITTED_R_HEAD',report['linear_R_fit'],flush=True)
        save_json(args.output/'anneal.json',report)
    del captures
    model.requires_grad_(True)
    base_R=pair.output_noise.detach().clone()
    pair.output_noise.requires_grad_(False)
    trainer=fixture_trainer(model,vae,config);trainer.vae_identity=c['declared_vae'];trainer.bundle_vae=True
    trainer.training_dtype=torch.bfloat16;trainer.mixed_precision=True
    optimizer=bnb.optim.AdamW8bit(AnimaFullParameterAdapter(trainer).arch_param_groups(),lr=args.body_lr,
        betas=(config['optimizer_beta1'],config['optimizer_beta2']),eps=config['optimizer_epsilon'],weight_decay=config['optimizer_weight_decay'])
    source_optimizer=Path(migration['source']).with_name(Path(migration['source']).name.replace('.safetensors','_optimizer.pt'))
    assert digest(source_optimizer)==migration['source_optimizer_sha256']
    original=torch.load(source_optimizer,map_location='cpu',weights_only=False)
    saved,receipt=migrate_optimizer(original);del original
    class Harness(BaseTrainer):
        def setup_trainable_parameters(self):raise AssertionError('restore only')
        def save_checkpoint(self,*a,**k):raise AssertionError('restore only')
        def load_checkpoint(self,*a,**k):raise AssertionError('restore only')
    owner=Harness.__new__(Harness);owner.__dict__.update(vars(trainer))
    owner._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
    assert owner._load_one_optimizer_state(optimizer,saved,'output R anneal')
    by_name={name:saved['state'][key] for names,group in zip(saved['_sushi_param_names'],saved['param_groups'])
        for name,key in zip(names,group['params']) if key in saved['state']}
    kept=elements=0
    for name,p in model.named_parameters():
        previous=by_name.get('transformer.'+name)
        if previous is None:continue
        current=optimizer.state[p];kept+=1
        for key,value in previous.items():
            if torch.is_tensor(value):
                assert torch.equal(value.cpu(),current[key].cpu()),(name,key)
                elements+=value.numel()
            else:assert value==current[key]
    assert kept==len(receipt['kept'])
    report['optimizer_restore']=dict(shared_states=kept,retained_tensor_elements=elements,bit_identical=True,
        groups=[{k:v for k,v in group.items() if k!='params'} for group in optimizer.param_groups])
    print('OPTIMIZER_RESTORED',report['optimizer_restore'],flush=True)
    del saved,by_name;gc.collect()
    teacher=load_anima_dit(migration['source'],dtype=torch.float32,latent_channels=64).float().eval().requires_grad_(False).cuda()
    set_attention_backend(teacher,'sdpa',AttentionMode.INFERENCE)
    captured={}
    input_hook=model.register_forward_pre_hook(lambda m,a,k:captured.update(state=k['x'].detach(),sigma=k['timesteps'].detach()),with_kwargs=True)
    output_hook=model.register_forward_hook(lambda m,a,y:captured.update(prediction=y))
    model.enable_gradient_checkpointing();checkpointing(model,config)
    clipper=FusedGradClipper(config['fused_grad_clip_factor'],config['fused_grad_clip_warmup_steps'])
    clipper.name_parameters({id(p):name for name,p in model.named_parameters()})
    generator=torch.Generator(device='cuda').manual_seed(817263)
    condition_generator=torch.Generator(device='cuda').manual_seed(612783)
    lrs=[g['lr'] for g in optimizer.param_groups]
    started=time.monotonic()
    model.train();set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
    previous_factor=1.
    for update in range(1,args.updates+1):
        factor=strength(update,args.warmup,args.ramp)
        with torch.no_grad():
            pair.output_noise.copy_(base_R*factor)
            if head_R is not None:model.final_layer.linear.weight.add_(head_R*(previous_factor-factor))
        previous_factor=factor
        for group,lr in zip(optimizer.param_groups,lrs):group['lr']=lr*min((update-1)/max(args.warmup,1),1.)
        case=train[(update-1+(update-1)//8)%len(train)]
        sigma=(torch.rand(1,device='cuda',generator=generator)+(update-1)%8)/8
        clean=case['clean'].cuda()
        trainer._active_mnt_noise=torch.randn(clean.shape,device='cuda',dtype=torch.bfloat16,generator=generator)
        draw=float(torch.rand((),device='cuda',generator=condition_generator))
        key='' if draw<.25 else selection['generations'][int((draw-.25)*8)]['label'] if draw<.5 else case['label']
        context=context_on_device(contexts[key],torch.bfloat16)
        optimizer.zero_grad(set_to_none=True)
        true_loss,prediction_loss,_=anima_ops.train_step(trainer,clean,context['prompt_embeds'],context,timesteps=sigma)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            target=forward(teacher,captured['state'],float(captured['sigma']),contexts[key])
        transfer=(captured.pop('prediction').float()-target.float()).square().mean()
        loss=transfer+.1*true_loss
        captured.clear()
        assert torch.isfinite(loss)
        loss.backward()
        for group in optimizer.param_groups:
            for p in group['params']:clipper.clip(p,optimizer)
        clipper.take_step_summary()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['max_grad_norm'],error_if_nonfinite=True)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        row=dict(update=update,R_strength=factor,velocity_mse=float(prediction_loss.detach()),source_prediction_mse=float(transfer.detach()),
            grad_norm=float(norm),elapsed=time.monotonic()-started)
        report['training_updates'].append(row)
        if update%10==0:
            save_json(args.output/'anneal.json',report);print('UPDATE',row,flush=True)
        if update%args.evaluate_every==0 or update==args.updates:
            set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
            label=f'u{update:05d}'
            current=evaluate(model,vae,heldout,contexts,args.output,label,save_single=False,teacher=teacher)
            with torch.no_grad():pair.output_noise.zero_()
            without=evaluate(model,vae,heldout,contexts,args.output,label+'_R0',save_single=False,teacher=teacher) if factor else current
            report['evaluations'][label]=dict(R_strength=factor,current=current,without_R=without)
            if update%400==0 or update==args.updates:
                report['generations'][label+'_R0']=generate(model,vae,generation_cases,contexts,args.output,label+'_R0')
            with torch.no_grad():pair.output_noise.copy_(base_R*factor)
            captured.clear();save_json(args.output/'anneal.json',report)
            model.train();set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
        if pause_requested(args.output,update,None):
            report['paused_at_completed_update']=update;break
    input_hook.remove();output_hook.remove();captured.clear()
    teacher.cpu();del teacher;gc.collect();torch.cuda.empty_cache()
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE);model.eval()
    if factor==0:
        pair.remove_output_noise()
        assert not any(name.endswith('output_noise') for name in model.state_dict())
    report['output_R_physically_removed']=not hasattr(pair,'output_noise')
    report['generations']['final']=generate(model,vae,generation_cases,contexts,args.output,'final')
    names=[['transformer.'+next(name for name,p in model.named_parameters() if p is parameter) for parameter in group['params']] for group in optimizer.param_groups]
    payload=optimizer.state_dict();payload['_sushi_opt_class']=type(optimizer).__name__;payload['_sushi_param_names']=names
    parameter_names={id(p):name for name,p in model.named_parameters()}
    payload['_private_R_anneal']=dict(updates=update,base_R=base_R.cpu() if factor else None,R_strength=factor,
        head_R_fit=head_R.cpu() if factor and head_R is not None else None,
        noise_generator=generator.get_state(),condition_generator=condition_generator.get_state(),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        clipper_scale={parameter_names[key]:value.cpu() for key,value in clipper._scale.items()},
        clipper_seen={parameter_names[key]:value for key,value in clipper._seen.items()})
    optimizer_path=args.artifact_dir/'native64_optimizer.pt';torch.save(payload,optimizer_path)
    del payload,optimizer;model.cpu();gc.collect();torch.cuda.empty_cache()
    checkpoint=AnimaFullParameterAdapter(trainer).write_checkpoint(133852,0,args.artifact_dir/'native64_step_133852.safetensors')
    state_path=args.artifact_dir/'native64_state.json'
    original_state=Path(migration['state']);shutil.copy2(original_state,state_path)
    restored=load_anima_dit(str(checkpoint),dtype=torch.float32,latent_channels=64).float().eval().requires_grad_(False).cuda()
    assert hasattr(restored.vae_latent_bridge,'output_noise')==bool(factor)
    set_attention_backend(restored,'sdpa',AttentionMode.INFERENCE)
    report['generations']['reloaded']=generate(restored,vae,generation_cases[:1],contexts,args.output,'reloaded')
    name=generation_cases[0]['label']
    assert torch.equal(torch.load(args.output/f'final_{name}.pt',map_location='cpu',weights_only=True),
        torch.load(args.output/f'reloaded_{name}.pt',map_location='cpu',weights_only=True))
    report['saved_generation_bit_identical']=True
    report.update(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),optimizer=str(optimizer_path),
        state=str(state_path),state_sha256=digest(state_path),complete=True,elapsed_seconds=time.monotonic()-started,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    assert digest(migration['source'])==migration['source_sha256']
    save_json(args.output/'anneal.json',report)
    print('COMPLETE',args.output,flush=True)


if __name__=='__main__':main()
