"""Copied native64 migration with R fitted into existing spatial heads; no body update."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('migration','cases','params','companion','output','artifact-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--fit',type=Path,required=True)
    parser.add_argument('--captures',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:print(json.dumps(vars(args),default=str,indent=2));return
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'backend')]
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from core.models.anima.anima_loader import load_anima_components,load_anima_dit
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.target_channel_io import fuse
    from core.models.anima.native_io_conversion import migrate_optimizer
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.attention import AttentionMode
    from examples.anima_direct_native_support import digest,shared_digest,forward,evaluate,generate,save_json,fixture_trainer
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=True);args.artifact_dir.mkdir(parents=True,exist_ok=True)
    assert not (args.output/'probe.json').exists()
    source=json.loads(args.migration.read_text())
    assert digest(source['source'])==source['source_sha256']
    fit=torch.load(args.fit,map_location='cpu',weights_only=True)
    assert fit['source_sha256']==source['source_sha256']
    if torch.cuda.mem_get_info()[0]<24*2**30:raise RuntimeError('Spatial R generation probe requires24 GiB free GPU memory')
    c=load_anima_components(source['source'],companion_path=str(args.companion),
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae=c['transformer'],c['vae'];del c['text_encoder'];gc.collect()
    model.float().eval().requires_grad_(False).cuda();vae.float().eval().requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    new_global=('anima_partition_global_adapter.input_halo','anima_partition_global_adapter.input_bias',
        'anima_partition_global_adapter.input_noise')
    before=shared_digest(model,extra_exclude=new_global)
    fuse(model,model.vae_latent_bridge)
    pair=model.vae_latent_bridge
    assert fit['center'].shape==model.final_layer.linear.weight.shape and fit['halo'].shape==pair.output_halo.shape
    assert torch.isfinite(fit['center']).all() and torch.isfinite(fit['halo']).all()
    with torch.no_grad():
        model.final_layer.linear.weight.add_(fit['center'].to(model.final_layer.linear.weight))
        pair.output_halo.add_(fit['halo'].to(pair.output_halo))
        pair.output_noise.zero_();pair.output_noise.requires_grad_(False)
    pair.remove_output_noise()
    assert shared_digest(model,extra_exclude=new_global)==before
    assert not hasattr(pair,'output_noise') and not hasattr(pair,'input')
    contexts=torch.load(args.migration.parent/'contexts.pt',map_location='cpu',weights_only=True)
    fixtures=torch.load(args.migration.parent/'fixtures.pt',map_location='cpu',weights_only=True)
    selection=json.loads(args.cases.read_text())
    config=json.loads(args.params.read_text(encoding='utf-8-sig'))
    report=dict(source_sha256=source['source_sha256'],source_step=133852,fit_sha256=digest(args.fit),
        architecture='Anima flat28 patch2 N1024 D2048 / native IO64 / Qwen2.1 VAE64ch16x B64x1x64x64 / no old16 activation',
        spatial_and_input_corrections_retained=True,output_R_physically_removed=True,shared_trunk_bit_identical=True,
        shared_sha256=before,offline_updates=0,production_promoted=False,generations={},complete=False)
    from examples.anima_output_R_spatial_fit import predict
    cached=torch.load(args.captures or args.fit.parent/'source_hidden.pt',map_location='cpu',weights_only=True)
    captures=torch.load(args.migration.parent/'distillation.pt',map_location='cpu',weights_only=True)
    assert cached['source_sha256']==source['source_sha256']
    errors=[]
    with torch.no_grad():
        for index in (0,2,5):
            record=captures[index]
            for offset,(key,old) in enumerate(record['predictions'].items()):
                row=cached['records'][2*index+offset]
                expected=old-row['target'][:,:,None]+predict(row['hidden'],fit['center'],fit['halo'])[:,:,None]
                actual=forward(model,record['state'].cuda(),record['sigma'],contexts[key]).cpu()
                errors.append(float((actual-expected).square().mean()))
    assert max(errors)<1e-7,errors
    report['fitted_readout_closure_mse']=errors
    print('FIT_CLOSURE',errors,flush=True)
    del cached,captures
    report['evaluations']=evaluate(model,vae,fixtures[len(selection['calibration']):],contexts,args.output,'spatial_fit')
    save_json(args.output/'probe.json',report)
    for bf16 in (False,True):
        label='bf16' if bf16 else 'fp32'
        report['generations'][label]=generate(model,vae,selection['generations'],contexts,args.output,label,production_bf16=bf16)
        save_json(args.output/'probe.json',report)
    model.cpu();gc.collect();torch.cuda.empty_cache()
    trainer=fixture_trainer(model,vae,config);trainer.vae_identity=c['declared_vae'];trainer.bundle_vae=True
    checkpoint=AnimaFullParameterAdapter(trainer).write_checkpoint(133852,0,args.artifact_dir/'native64_step_133852.safetensors')
    original_optimizer=Path(source['source']).with_name(Path(source['source']).name.replace('.safetensors','_optimizer.pt'))
    assert digest(original_optimizer)==source['source_optimizer_sha256']
    payload,report['optimizer_migration']=migrate_optimizer(torch.load(original_optimizer,map_location='cpu',weights_only=False))
    optimizer_path=args.artifact_dir/'native64_step_133852_optimizer.pt';torch.save(payload,optimizer_path)
    del payload;gc.collect()
    state_path=args.artifact_dir/'native64_step_133852_state.json';shutil.copy2(source['state'],state_path)
    loaded=load_anima_dit(str(checkpoint),dtype=torch.float32,latent_channels=64).float().eval().requires_grad_(False).cuda()
    assert not hasattr(loaded.vae_latent_bridge,'output_noise')
    set_attention_backend(loaded,'sdpa',AttentionMode.INFERENCE)
    generate(loaded,vae,selection['generations'][:1],contexts,args.output,'reloaded')
    label=selection['generations'][0]['label']
    assert torch.equal(torch.load(args.output/f'fp32_{label}.pt',map_location='cpu',weights_only=True),
        torch.load(args.output/f'reloaded_{label}.pt',map_location='cpu',weights_only=True))
    report.update(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),optimizer=str(optimizer_path),
        optimizer_sha256=digest(optimizer_path),state=str(state_path),state_sha256=digest(state_path),
        saved_generation_bit_identical=True,complete=True)
    assert digest(source['source'])==source['source_sha256']
    save_json(args.output/'probe.json',report);print('COMPLETE',args.output,flush=True)


if __name__=='__main__':main()
