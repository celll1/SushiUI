"""Refine plain native IO conditioning and ridge with cached teacher exposures."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('migration','cases','params','companion','output','artifact-dir'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--floors',type=float,nargs='+',default=[0.,.1,.2,.4])
    p.add_argument('--ridges',type=float,nargs='+',default=[1e-6,1e-4,1e-2])
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:print(json.dumps(vars(a),default=str,indent=2));return
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'backend')]
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.native_io_conversion import condition_input,RidgeProjection,output_features
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from examples.anima_direct_native_support import digest,shared_digest,forward,evaluate,generate,save_json,fixture_trainer
    torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    prior=json.loads(a.migration.read_text());assert prior['complete'] and digest(prior['checkpoint'])==prior['checkpoint_sha256']
    a.output.mkdir(parents=True,exist_ok=True);a.artifact_dir.mkdir(parents=True,exist_ok=True)
    target=a.artifact_dir/'native64_step_133852.safetensors';assert not target.exists()
    c=load_anima_components(prior['checkpoint'],companion_path=str(a.companion),dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    m,vae=c['transformer'],c['vae'];del c['text_encoder'];gc.collect()
    m.float().eval().requires_grad_(False).cuda();vae.float().eval().requires_grad_(False)
    set_attention_backend(m,'sdpa',AttentionMode.INFERENCE)
    fixtures=torch.load(a.migration.parent/'fixtures.pt',weights_only=True,map_location='cpu')
    contexts=torch.load(a.migration.parent/'contexts.pt',weights_only=True,map_location='cpu')
    records=torch.load(a.migration.parent/'distillation.pt',weights_only=True,map_location='cpu')
    cases=json.loads(a.cases.read_text());config=json.loads(a.params.read_text(encoding='utf-8-sig'))
    heldout=fixtures[len(cases['calibration']):]
    original=m.x_embedder.proj[1].weight.detach().clone()
    report=dict(prior,conditioning_trials=[],complete=False,refit_parent=prior['checkpoint'])
    best=None;captured={}
    hook=m.final_layer.linear.register_forward_pre_hook(lambda module,inputs:captured.update(features=inputs[0].detach()))
    with torch.no_grad():
        for floor in a.floors:
            weight,conditioning=condition_input(original,floor);m.x_embedder.proj[1].weight.copy_(weight)
            fit=RidgeProjection()
            for record in records:
                for key,target_value in record['predictions'].items():
                    forward(m,record['state'].cuda(),record['sigma'],contexts[key])
                    fit.add(captured['features'],output_features(target_value.cuda()))
            for ridge in a.ridges:
                m.final_layer.linear.weight.copy_(fit.finish(ridge).float())
                scores=evaluate(m,vae,heldout,contexts,a.output,f'floor{floor:g}_ridge{ridge:g}',save_single=False)
                mean=sum(row['velocity_mse'] for values in scores.values() for row in values)/sum(map(len,scores.values()))
                singular=torch.linalg.svdvals(m.final_layer.linear.weight.float())
                trial=dict(conditioning=conditioning,ridge=ridge,mean_velocity_mse=mean,evaluations=scores,
                    output_head_max_gain=float(singular.max()),output_head_min_gain=float(singular.min()))
                report['conditioning_trials'].append(trial);save_json(a.output/'migration.json',report)
                print('CANDIDATE',trial,flush=True)
                if best is None or mean<best['score']:
                    best=dict(score=mean,trial=trial,input=weight.clone(),output=m.final_layer.linear.weight.detach().clone())
            del fit
        m.x_embedder.proj[1].weight.copy_(best['input']);m.final_layer.linear.weight.copy_(best['output'])
    hook.remove();captured.clear();del records,best['input'],best['output'],original
    report['selected_conditioning']=best['trial'];report['ridge']=best['trial']['ridge']
    report['evaluations']['converted']=evaluate(m,vae,heldout,contexts,a.output,'converted')
    for bf16 in (False,True):
        label='converted_bf16' if bf16 else 'converted_fp32'
        report['generations'][label]=generate(m,vae,cases['generations'],contexts,a.output,label,production_bf16=bf16)
    m.cpu();gc.collect();torch.cuda.empty_cache()
    assert shared_digest(m)==prior['shared_sha256_before']
    trainer=fixture_trainer(m,vae,config);trainer.vae_identity=c['declared_vae'];trainer.bundle_vae=True
    checkpoint=AnimaFullParameterAdapter(trainer).write_checkpoint(133852,0,target)
    opt=target.with_name(target.stem+'_optimizer.pt');state=target.with_name(target.stem+'_state.json')
    shutil.copy2(prior['optimizer'],opt);shutil.copy2(prior['state'],state)
    for name in ('fixtures.pt','contexts.pt','distillation.pt'):
        shutil.copy2(a.migration.parent/name,a.output/name)
    for image in a.migration.parent.glob('*.png'):
        if image.name.startswith('before_') or image.name.endswith(('_teacher.png','_vae.png')):shutil.copy2(image,a.output/image.name)
    report.update(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),optimizer=str(opt),optimizer_sha256=digest(opt),
        state=str(state),state_sha256=digest(state),complete=True)
    save_json(a.output/'migration.json',report);print('COMPLETE',flush=True)


if __name__=='__main__':main()
