"""Migrate copied Anima IO to the declared replacement codec's native channels."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time


def fit_head(model, captures, contexts):
    import torch
    from core.models.components.native_io_calibration import CleanReadoutCalibration,NativeImageReadout
    from examples.anima_direct_native_support import forward
    layout=NativeImageReadout.from_alignment(model.vae_latent_bridge.declaration,
        patch=model.patch_spatial,channel_order='inner')
    latest={};fit=CleanReadoutCalibration(layout)
    hook=model.final_layer.linear.register_forward_pre_hook(lambda m,a:latest.update(hidden=a[0].detach()))
    try:
        with torch.no_grad():
            for record in captures:
                state=record['state'].cuda()
                for key in record['predictions']:
                    velocity=forward(model,state,record['sigma'],contexts[key])
                    h=latest.pop('hidden')
                    fit.add(h,state,velocity,record['sigma'],kind='eps_minus_x0')
        return fit.finish(.01).float().cpu()
    finally:
        hook.remove()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('migration','cases','params','companion','output','artifact-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--head-fit',type=Path)
    parser.add_argument('--prototype',type=Path)
    parser.add_argument('--updates',type=int,default=100)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:print(json.dumps(vars(args),default=str,indent=2));return
    if args.updates<1:raise ValueError('Require a short actual training check')
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'backend')]
    from urllib.request import urlopen
    with urlopen('http://127.0.0.1:8000/api/v1/training/active',timeout=10) as response:
        if json.load(response)['is_running']:raise RuntimeError('Stop the active run before GPU migration validation')
    import torch
    import bitsandbytes as bnb
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components,load_anima_dit
    from core.models.anima.clean_io_conversion import convert
    from core.models.anima.native_io_conversion import migrate_optimizer
    from core.models.anima.checkpointing import configure
    from core.models.components.target_channel_io import predicts_clean
    from core.models.components.native_io_calibration import NativeImageReadout
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.base_trainer import BaseTrainer
    from core.training.ops.anima_ops import train_step
    from core.training.optimizers.fused_grad_clip import FusedGradClipper
    from examples.anima_direct_native_support import (
        digest,shared_digest,verify_source_predictions,context_on_device,evaluate,generate,fixture_trainer,save_json)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True);args.artifact_dir.mkdir(parents=True,exist_ok=True)
    if (args.output/'migration.json').exists():raise ValueError('Keep prior migration receipts')
    source=json.loads(args.migration.read_text())
    step=source['source_step']
    if type(step) is not int or step<1:raise ValueError('Source manifest requires its positive checkpoint step')
    assert digest(source['source'])==source['source_sha256']
    assert digest(source['state'])==source['source_state_sha256']
    source_state=json.loads(Path(source['state']).read_text())
    if source_state['global_step']!=step or source_state.get('occurrence_gradients'):
        raise ValueError('Clean migration requires a completed matching optimizer boundary')
    contexts=torch.load(args.migration.parent/'contexts.pt',map_location='cpu',weights_only=True)
    fixtures=torch.load(args.migration.parent/'fixtures.pt',map_location='cpu',weights_only=True)
    cases=json.loads(args.cases.read_text());config=json.loads(args.params.read_text(encoding='utf-8-sig'))
    if torch.cuda.mem_get_info()[0]<30*2**30:raise RuntimeError('Clean migration requires30 GiB free GPU memory')
    c=load_anima_components(source['source'],companion_path=str(args.companion),
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae=c['transformer'],c['vae'];del c['text_encoder'];gc.collect()
    layout=NativeImageReadout.from_alignment(model.vae_latent_bridge.declaration,
        patch=model.patch_spatial,channel_order='inner')
    for case in cases['generations']:
        layout.state_shape(case.get('height',1024),case.get('width',1024))
    for fixture in fixtures:
        layout.pack(fixture['clean'])
    model.float().eval().requires_grad_(False).cuda();vae.float().eval().requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    captures=torch.load(args.migration.parent/'distillation.pt',map_location='cpu',weights_only=True)
    replay=verify_source_predictions(model,captures,contexts)
    excluded=('anima_partition_global_adapter.input_halo','anima_partition_global_adapter.input_bias',
              'anima_partition_global_adapter.input_noise')
    shared=shared_digest(model,extra_exclude=excluded)
    if args.head_fit:
        fitted=torch.load(args.head_fit,map_location='cpu',weights_only=True)
        if fitted.get('source_sha256')!=source['source_sha256'] or fitted.get('mode')!='sample':
            raise ValueError('Clean readout fit must identify this exact source and sample prediction')
        coefficient=fitted['weight']
    else:
        coefficient=fit_head(model,captures,contexts)
    del captures
    receipt=convert(model,coefficient)
    assert shared_digest(model,extra_exclude=excluded)==shared
    assert predicts_clean(model) and not hasattr(model.vae_latent_bridge,'output_noise')
    report=dict(source_sha256=source['source_sha256'],source_step=step,conversion=receipt,
        architecture=(f'Anima flat ssDiT{len(model.blocks)} patch{layout.patch} / native IO{layout.channels} / '
                      f'D{model.model_channels} / {c["declared_vae"].vae_class} {layout.channels}ch{layout.scale}x'),
        state=f'normalized native [B,{layout.channels},1,H/{layout.scale},W/{layout.scale}]',
        shared_sha256=shared,teacher_replay=replay,
        loss='native target x_clean MSE; no sigma^-2 weighting',runtime='v=(x_t-q(h,sigma))/sigma',
        input_spatial_gaussian_alignment_retained=True,output_R_removed=True,refiner=False,
        generations={},evaluations={},training_updates=[],production_promoted=False,complete=False)
    if args.head_fit:report['head_fit_sha256']=digest(args.head_fit)
    heldout=fixtures[len(cases['calibration']):]
    for bf16 in (False,True):
        label='initial_bf16' if bf16 else 'initial_fp32'
        report['generations'][label]=generate(model,vae,cases['generations'],contexts,args.output,label,production_bf16=bf16)
        if args.prototype:
            for case in cases['generations']:
                reference=torch.load(args.prototype/f'sample_{"bf16" if bf16 else "fp32"}_{case["label"]}.pt',map_location='cpu',weights_only=True)
                actual=torch.load(args.output/f'{label}_{case["label"]}.pt',map_location='cpu',weights_only=True)
                error=float((actual-reference).square().mean())
                assert error<1e-7,(label,case['label'],error)
                report['generations'][label][case['label']]['prototype_latent_mse']=error
    report['evaluations']['initial']=evaluate(model,vae,heldout,contexts,args.output,'initial',save_single=False)
    model.cpu();torch.cuda.empty_cache()
    trainer=fixture_trainer(model,vae,config);trainer.vae_identity=c['declared_vae'];trainer.bundle_vae=True
    del c;gc.collect()
    adapter=AnimaFullParameterAdapter(trainer)
    checkpoint=args.artifact_dir/f'native{layout.channels}_clean_step_{step}.safetensors'
    if checkpoint.exists():raise ValueError('Keep prior converted checkpoint')
    checkpoint=adapter.write_checkpoint(step,int(source_state.get('epoch',0)),checkpoint)
    source_optimizer=Path(source['source']).with_name(Path(source['source']).name.replace('.safetensors','_optimizer.pt'))
    assert digest(source_optimizer)==source['source_optimizer_sha256']
    saved,optimizer_receipt=migrate_optimizer(torch.load(source_optimizer,map_location='cpu',weights_only=False))
    optimizer_path=args.artifact_dir/f'native{layout.channels}_clean_step_{step}_optimizer.pt';torch.save(saved,optimizer_path)
    state=args.artifact_dir/f'native{layout.channels}_clean_step_{step}_state.json';shutil.copy2(source['state'],state)
    report.update(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),optimizer=str(optimizer_path),
        optimizer_sha256=digest(optimizer_path),state=str(state),state_sha256=digest(state),optimizer_migration=optimizer_receipt)
    restored=load_anima_dit(str(checkpoint),dtype=torch.float32,latent_channels=layout.channels).float().eval().requires_grad_(False).cuda()
    set_attention_backend(restored,'sdpa',AttentionMode.INFERENCE)
    assert predicts_clean(restored) and not hasattr(restored.vae_latent_bridge,'output_noise')
    model=restored;del restored;trainer.transformer=trainer.transformer_original=model;gc.collect()
    generate(model,vae,cases['generations'][:1],contexts,args.output,'reloaded')
    label=cases['generations'][0]['label']
    actual=torch.load(args.output/f'reloaded_{label}.pt',map_location='cpu',weights_only=True)
    expected=torch.load(args.output/f'initial_fp32_{label}.pt',map_location='cpu',weights_only=True)
    error=float((actual-expected).square().mean());assert error<1e-8,error
    report['reload_latent_mse']=error
    model.requires_grad_(True).train()
    optimizer=bnb.optim.AdamW8bit(adapter.arch_param_groups(),lr=config['learning_rate'],
        betas=(config['optimizer_beta1'],config['optimizer_beta2']),eps=config['optimizer_epsilon'],weight_decay=config['optimizer_weight_decay'])
    class Restore(BaseTrainer):
        def setup_trainable_parameters(self):raise AssertionError('restore only')
        def save_checkpoint(self,*a,**k):raise AssertionError('restore only')
        def load_checkpoint(self,*a,**k):raise AssertionError('restore only')
    owner=Restore.__new__(Restore);owner.__dict__.update(vars(trainer))
    owner._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
    assert owner._load_one_optimizer_state(optimizer,saved,'native clean migration')
    by_name={name:saved['state'][key] for names,group in zip(saved['_sushi_param_names'],saved['param_groups'])
        for name,key in zip(names,group['params']) if key in saved['state']}
    kept=elements=0
    for name,p in model.named_parameters():
        previous=by_name.get('transformer.'+name)
        if previous is None:continue
        kept+=1
        for key,value in previous.items():
            current=optimizer.state[p][key]
            if torch.is_tensor(value):
                assert torch.equal(value.cpu(),current.cpu()),(name,key)
                elements+=value.numel()
            else:assert value==current
    assert kept==len(optimizer_receipt['kept'])
    report['optimizer_restore']=dict(states=kept,tensor_elements=elements,bit_identical=True)
    del saved,by_name;gc.collect()
    save_json(args.output/'migration.json',report)
    model.enable_gradient_checkpointing();configure(model,config)
    set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
    clipper=FusedGradClipper(config['fused_grad_clip_factor'],config['fused_grad_clip_warmup_steps'])
    clipper.name_parameters({id(p):name for name,p in model.named_parameters()})
    generator=torch.Generator(device='cuda').manual_seed(817263)
    samples=fixtures[:len(cases['calibration'])]
    started=time.monotonic()
    for update in range(1,args.updates+1):
        case=samples[(update-1+(update-1)//8)%len(samples)]
        sigma=(torch.rand(1,device='cuda',generator=generator)+(update-1)%8)/8
        if update==1:sigma.zero_()
        if update==2:sigma.fill_(1e-5)
        clean=case['clean'].cuda()
        trainer._active_mnt_noise=torch.randn(clean.shape,device='cuda',dtype=torch.bfloat16,generator=generator)
        context=context_on_device(contexts[case['label']],torch.bfloat16)
        optimizer.zero_grad(set_to_none=True)
        loss,prediction_loss,_=train_step(trainer,clean,context['prompt_embeds'],context,timesteps=sigma)
        assert torch.isfinite(loss)
        loss.backward()
        assert model.vae_latent_bridge.output_time.grad is not None
        for group in optimizer.param_groups:
            for parameter in group['params']:clipper.clip(parameter,optimizer)
        clipper.take_step_summary()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['max_grad_norm'],error_if_nonfinite=True)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        report['training_updates'].append(dict(update=update,sigma=float(sigma),sample_mse=float(prediction_loss),gradient_norm=float(norm)))
        if update%10==0:
            save_json(args.output/'migration.json',report);print('UPDATE',report['training_updates'][-1],flush=True)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    report['evaluations']['trained']=evaluate(model,vae,heldout,contexts,args.output,'trained',save_single=False)
    for bf16 in (False,True):
        label='trained_bf16' if bf16 else 'trained_fp32'
        report['generations'][label]=generate(model,vae,cases['generations'],contexts,args.output,label,production_bf16=bf16)
    report.update(complete=True,short_training_updates=args.updates,short_training_seconds=time.monotonic()-started,
        production_candidate_has_no_canary_updates=True,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    assert digest(source['source'])==source['source_sha256']
    assert digest(checkpoint)==report['checkpoint_sha256']
    save_json(args.output/'migration.json',report)
    print('CLEAN_MIGRATION_VALIDATED',flush=True)


if __name__=='__main__':main()
