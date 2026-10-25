"""Matched full-network comparison; explicit execution requires an idle GPU window."""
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

PROFILES=(('current',None,None),('epsilon',1e-10,None),('coarse',None,.01),('combined',1e-10,.01))

def write(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(path)

def idle():
    for endpoint in ('training/active','generation/status'):
        with urlopen('http://127.0.0.1:8000/api/v1/'+endpoint,timeout=40) as response:data=json.load(response)
        assert not data['is_running'] if endpoint.startswith('training') else data['status'] in ('idle','completed','error','cancelled'),data

def check_general(manifest):
    for row in manifest['records']:
        assert row['rating']=='general'
        with urlopen(f'http://127.0.0.1:8000/api/v1/datasets/{row["dataset_id"]}/items/{row["item_id"]}',timeout=40) as response:current=json.load(response)
        from agent_image_policy import admit_general
        admit_general(current,row['image_path'])
        assert hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()==row['image_sha256']

def singleton_condition(row):
    result={}
    for key,dimensions in {'prompt_embeds':3,'source_mask':2,'t5_input_ids':2,'t5_attn_mask':2}.items():
        value=row[key]
        if value.ndim==dimensions-1:value=value.unsqueeze(0)
        if value.ndim!=dimensions or value.shape[0]!=1:
            raise ValueError(f'Expected one encoded condition row: {key}')
        result[key]=value
    return result


def run(args):
    idle()
    import torch
    from PIL import Image
    import numpy as np
    from safetensors.torch import save_file
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_pipeline_ops import encode_prompts_batched,vae_encode_image,vae_decode_latents,sample_txt2img
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima.partition_global import metadata as global_metadata
    from core.models.anima.residual_unet import restore_topology,model_topology_metadata,native_config
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.training.base_trainer import BaseTrainer
    from core.training.optimizer_factory import OptimizerFactory
    from core.training.multiscale_optimizer import KEY,split_epsilon_groups
    from core.rewiring.multiscale_spec import override_coarse_scale
    from core.rewiring.spec import canonical_json
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    protected=json.loads(args.protected.read_text(encoding='utf-8'))
    manifest=json.loads((args.evidence/'general-dataset-manifest-private.json').read_text(encoding='utf-8'))
    check_general(manifest)
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    receipt=dict(complete=False,phase='loading',source_step=protected['step'],profiles=[],release=None,
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,updates_per_profile=args.updates,batch_size=4,
        data='80 current-API general images, 64 fit/16 trial-holdout, fixed1024square; trial holdout may have appeared in previous production',
        scope='All942 production-owned trainables and source named moments; native BF16 flow objective, uniform sigma, fixed0.1 CFG drop, clip1; no other augmentation; one bounded trial',
        source_files=[{k:v for k,v in r.items() if k!='path'}|{'name':Path(r['path']).name} for r in protected['files']],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(output/'receipt.json',receipt)
    def progress(phase,**kwargs):
        receipt.update(phase=phase,progress=kwargs,updated_utc=time.time());write(output/'receipt.json',receipt)
        print(phase,kwargs,flush=True)
    checkpoint=next(r['path'] for r in protected['files'] if r['path'].endswith('.safetensors'))
    optimizer_path=next(r['path'] for r in protected['files'] if r['path'].endswith('_optimizer.pt'))
    import yaml
    production=yaml.safe_load((args.evidence/'production-config-original.yaml').read_text(encoding='utf-8'))['config']['process'][0]
    config=production['train'];sampling=production['sample']
    assert config['timestep_sampling']['distribution']=='uniform' and config['timestep_sampling']['min_timestep']==0 and config['timestep_sampling']['max_timestep']==1
    assert config['max_grad_norm']==1 and config['cfg_uncond_drop_rate']==.1 and config['optimizer']=='adamw8bit'
    assert config['guidance_loss_weight']==config['reconstruction_loss_weight']==0
    assert production['dtype']=={'weight':'fp32','training':'bf16','vae':'fp32','save':'fp32'}
    components=load_anima_components(checkpoint,companion_path=production['model']['name_or_path'],device='cpu',
        dit_dtype=torch.float32,te_dtype=torch.float32,vae_dtype=torch.float32)
    model,vae,te=(components[k] for k in ('transformer','vae','text_encoder'))
    source_spec=copy.deepcopy(model._residual_unet_spec)
    initial={k:v.detach().cpu() for k,v in model.state_dict().items()}
    initial_cnn={k:v.clone() for k,v in model.rewiring_multiscale.state_dict().items()}
    payload=torch.load(optimizer_path,map_location='cpu',mmap=True,weights_only=True)
    assert payload['_sushi_opt_class']=='AdamW8bit' and len(payload['state'])==942
    named={'transformer.'+n:p for n,p in model.named_parameters()}
    owned=[n for names in payload['_sushi_param_names'] for n in names]
    assert len(owned)==len(set(owned))==942 and set(owned)<=named.keys()
    model.requires_grad_(False)
    for n in owned:named[n].requires_grad_(True)
    receipt['optimizer_groups']=[{k:v for k,v in group.items() if k!='params'}|{'parameters':len(group['params'])} for group in payload['param_groups']]
    receipt['precision']=dict(weights=sorted({str(p.dtype) for p in model.parameters()}),training_inputs='BF16',autocast='BF16',text_encoder=str(next(te.parameters()).dtype),vae=str(next(vae.parameters()).dtype))
    # Encode the same admitted source pixels and captions once, before the arms.
    quality_prompts=[
        'a scenic mountain lake at sunrise, pine forest, detailed landscape, no people',
        'a ceramic teapot and fresh oranges on a wooden table, soft window light, still life',
        'an adult woman wearing a winter coat and scarf, portrait, city park, fully clothed',
        'a small stone cottage beside a river, flowering garden, watercolor illustration, no people']
    if args.reuse_encoded is not None:
        previous=json.loads((args.reuse_encoded.parent/'receipt.json').read_text(encoding='utf-8'))
        assert previous['source_step']==protected['step']
        assert previous['precision']==receipt['precision'],'Encoded component precision mismatch'
        assert previous['fixture_sha256']==hashlib.sha256((args.evidence/'general-dataset-manifest-sanitized.json').read_bytes()).hexdigest()
        encoded=torch.load(args.reuse_encoded,map_location='cpu',weights_only=True)
        assert encoded['quality_prompts']==quality_prompts
        latents,conditions=encoded['latents'],encoded['conditions']
        assert len(latents)==80 and len(conditions)==85
        receipt['reused_encoded_sha256']=hashlib.sha256(args.reuse_encoded.read_bytes()).hexdigest()
        del encoded
    else:
        pixel_path=args.pixels
        pixels=torch.load(pixel_path,map_location='cpu',weights_only=True)
        assert pixels.shape==(80,3,1024,1024)
        latents=[];conditions=[]
        vae.cuda().eval().requires_grad_(False)
        for i,pixel in enumerate(pixels):
            progress('encoding_general_latents',item=i+1,total=80)
            torch.manual_seed(185010+i);torch.cuda.manual_seed_all(185010+i)
            image=Image.fromarray(pixel.permute(1,2,0).numpy())
            with torch.no_grad():latent=vae_encode_image(vae,image,'cuda',next(vae.parameters()).dtype).squeeze(2)
            assert torch.isfinite(latent).all();latents.append(latent.cpu())
        vae.cpu();del pixels,latent,image;gc.collect();torch.cuda.empty_cache()
        te.cuda().eval().requires_grad_(False)
        prompts=[r['caption'] for r in manifest['records']]
        quality_prompts=[
            'a scenic mountain lake at sunrise, pine forest, detailed landscape, no people',
            'a ceramic teapot and fresh oranges on a wooden table, soft window light, still life',
            'an adult woman wearing a winter coat and scarf, portrait, city park, fully clothed',
            'a small stone cottage beside a river, flowering garden, watercolor illustration, no people']
        all_prompts=prompts+['']+quality_prompts
        for start in range(0,len(all_prompts),4):
            progress('encoding_general_captions',item=start,total=len(all_prompts))
            with torch.no_grad():rows=encode_prompts_batched(te,components['tokenizer'],components['t5_tokenizer'],all_prompts[start:start+4],device='cuda')
            conditions.extend([{k:v.detach().cpu() for k,v in row.items()} for row in rows])
        te.cpu();del te,rows;gc.collect();torch.cuda.empty_cache()
        torch.save({'latents':latents,'conditions':conditions,'quality_prompts':quality_prompts},output/'encoded-inputs.pt')
    conditions=[singleton_condition(row) for row in conditions]
    receipt['fixture_sha256']=hashlib.sha256((args.evidence/'general-dataset-manifest-sanitized.json').read_bytes()).hexdigest()
    receipt['general_revalidated_utc']=time.time()
    fit=[r['index'] for r in manifest['records'] if r['role']=='train']
    holdout=[r['index'] for r in manifest['records'] if r['role']=='holdout']
    selection=torch.Generator().manual_seed(185040)
    batches=[]
    while len(batches)<args.updates:
        order=torch.randperm(len(fit),generator=selection).tolist()
        batches.extend([[fit[j] for j in order[i:i+4]] for i in range(0,len(order),4)])
    batches=batches[:args.updates]
    receipt['batch_schedule_sha256']=hashlib.sha256(json.dumps(batches).encode()).hexdigest()
    def collate(indices,dropped=None):
        rows=[conditions[80 if dropped is not None and dropped[j] else i] for j,i in enumerate(indices)]
        result={}
        for key in rows[0]:
            length=max(row[key].shape[1] for row in rows)
            padded=[]
            for row in rows:
                value=row[key]
                if value.shape[1]!=length:
                    shape=list(value.shape);shape[1]=length-value.shape[1]
                    value=torch.cat((value,torch.zeros(shape,dtype=value.dtype)),dim=1)
                padded.append(value)
            result[key]=torch.cat(padded).cuda()
        return result
    def example(indices,seed,sigma=None,dropout=False):
        rng=torch.Generator(device='cuda').manual_seed(seed)
        clean=torch.cat([latents[i] for i in indices]).cuda().to(torch.bfloat16)
        noise=torch.randn(clean.shape,device='cuda',dtype=clean.dtype,generator=rng)
        sigmas=torch.rand(len(indices),device='cuda',generator=rng).to(clean) if sigma is None else torch.full((len(indices),),sigma,device='cuda',dtype=clean.dtype)
        dropped=(torch.rand(len(indices),device='cuda',generator=rng)<.1).cpu().tolist() if dropout else None
        condition=collate(indices,dropped)
        weight=sigmas[:,None,None,None]
        args=dict(x=((1-weight)*clean+weight*noise).unsqueeze(2),timesteps=sigmas,context=condition['prompt_embeds'],
            padding_mask=torch.zeros(len(indices),1,*clean.shape[-2:],device='cuda',dtype=clean.dtype),
            target_input_ids=condition['t5_input_ids'],target_attention_mask=condition['t5_attn_mask'],source_attention_mask=condition['source_mask'])
        return args,noise-clean
    def validation():
        model.eval();values=[]
        with torch.no_grad():
            for sigma in (.1,.3,.6,.9):
                for j in range(0,len(holdout),4):
                    inputs,target=example(holdout[j:j+4],185100+j,sigma)
                    with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(**inputs).squeeze(2)
                    loss=(prediction.float()-target.float()).square().mean((1,2,3))
                    assert torch.isfinite(loss).all();values.extend(loss.cpu().tolist())
        return {'mean':sum(values)/len(values),'per_fixture':values,'fixture_count':len(values)}
    def trainer_and_optimizer(epsilon,scale,saved=payload):
        trainer=SimpleNamespace(config={KEY:epsilon,'multiscale_coarse_scale':scale},trains_base_weights=True,is_anima=True,is_moss_image=False,
            transformer=model,blocks_to_swap=0,num_optimizer_groups=0,device=torch.device('cuda'),log_prefix='[comparison]')
        trainer._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
        trainer._optimizer_state_entry_fits_param=BaseTrainer._optimizer_state_entry_fits_param
        trainer._load_optimizer_state_by_parameter_name=BaseTrainer._load_optimizer_state_by_parameter_name.__get__(trainer)
        groups=[dict(group,params=[named[n] for n in names]) for group,names in zip(saved['param_groups'],saved['_sushi_param_names'],strict=True)]
        groups=split_epsilon_groups(trainer,groups,'adamw8bit')
        opt=OptimizerFactory.create_optimizer('adamw8bit',groups,learning_rate=7.5e-7,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        assert BaseTrainer._load_one_optimizer_state(trainer,opt,copy.deepcopy(saved),'matched production optimizer')
        assert len(opt.state)==942 and not trainer._optimizer_state_partially_fresh
        return trainer,opt
    def cpu_payload(trainer,opt):
        def move(x):
            if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
            if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
            if isinstance(x,list):return [move(v) for v in x]
            if isinstance(x,tuple):return tuple(move(v) for v in x)
            return x
        state=move(opt.state_dict());mapping=trainer._build_ema_param_name_map()
        state['_sushi_param_names']=[[mapping[id(p)] for p in g['params']] for g in opt.param_groups]
        state['_sushi_opt_class']=type(opt).__name__
        assert len(state['state'])==942
        assert all(torch.isfinite(v).all() for row in state['state'].values() for v in row.values() if isinstance(v,torch.Tensor) and v.is_floating_point())
        return state
    def generate(label):
        model.eval();model.zero_grad(set_to_none=True);set_attention_backend(model,'flash',AttentionMode.INFERENCE)
        vae.cuda();images=[]
        for index,prompt in enumerate(quality_prompts):
            progress('generation',label=label,case=index)
            cond={k:v.cuda() for k,v in conditions[81+index].items()};uncond={k:v.cuda() for k,v in conditions[80].items()}
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                latent=sample_txt2img(model,AnimaFlowMatchScheduler(),cond,uncond,
                    height=sampling['height'],width=sampling['width'],num_inference_steps=sampling['sample_steps'],
                    guidance_scale=sampling['guidance_scale'],generator=torch.Generator(device='cuda').manual_seed(sampling['seed']+index),device='cuda',dtype=torch.bfloat16,spectrum_params={})
            assert torch.isfinite(latent).all()
            image=vae_decode_latents(vae,latent)[0];path=output/f'{label}-case{index}.png';image.save(path)
            array=np.asarray(image,dtype=np.float32)
            images.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_std=float(array.std()),finite=True))
            torch.save(latent.cpu(),output/f'{label}-case{index}-latent.pt')
        vae.cpu();gc.collect();torch.cuda.empty_cache();return images
    model.cuda();model.enable_gradient_checkpointing()
    named={'transformer.'+n:p for n,p in model.named_parameters()}
    model._training_gradient_checkpointing_blocks=config['dit_gradient_checkpointing_blocks']
    model._training_gradient_checkpointing_policy=config['dit_gradient_checkpointing_policy']
    receipt['sampling']={k:sampling[k] for k in ('height','width','sample_steps','guidance_scale','seed')}
    receipt['quality_prompts']=quality_prompts
    receipt['initial_images']=generate('source-current')
    for label,epsilon,scale in PROFILES:
        idle();progress('reset_profile',label=label)
        model.load_state_dict(initial,strict=True)
        spec=override_coarse_scale(source_spec,dict(config,multiscale_coarse_scale=scale,training_method='full_finetune'))
        restore_topology(model,spec)
        set_attention_backend(model,'flash',AttentionMode.TRAINING)
        profile=dict(label=label,epsilon=epsilon,coarse_scale=scale,restored=942,fresh=0,steps=[],validation=[])
        receipt['profiles'].append(profile)
        profile['validation'].append(dict(step=0,**validation()))
        if label=='coarse':profile['initial_images']=generate('source-coarse')
        trainer,opt=trainer_and_optimizer(epsilon,scale)
        set_attention_backend(model,'flash',AttentionMode.TRAINING)
        activation=[];hooks=[];observed=set()
        for stage in (6,13,21):
            module=model.rewiring_multiscale.regions['middle'].steps[str(stage)]
            def observe(m,inputs,output,stage=stage):
                if stage in observed:return
                observed.add(stage)
                from torch.nn import functional as F
                with torch.no_grad():
                    fine,coarse,condition=inputs
                    first=m.conv1(F.silu(m.normalize(m.norm1,fine)))
                    semantic=m.coarse(coarse.to(m.coarse.weight.dtype))
                    temporal=m.condition(F.silu(condition.to(m.condition.weight.dtype)))
                    rms=lambda v:float(v.float().square().mean().sqrt())
                    difference=output.detach().float()-fine.detach().float()
                    activation.append(dict(stage=stage,fine_dtype=str(fine.dtype),fine_rms=rms(fine),
                        conv1_rms=rms(first),coarse_raw_rms=rms(semantic),coarse_scaled_rms=rms(semantic*m.coarse_scale),
                        time_rms=rms(temporal),realized_residual_rms=rms(difference),
                        changed_fraction=float((difference!=0).float().mean())))
            hooks.append(module.register_forward_hook(observe))
        profile['activation']=activation
        torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        for step,indices in enumerate(batches):
            if step%16==0:idle()
            torch.manual_seed(187000+step);torch.cuda.manual_seed_all(187000+step)
            model.train();opt.zero_grad(set_to_none=True)
            inputs,target=example(indices,186000+step,dropout=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(**inputs).squeeze(2)
            loss=(prediction.float()-target.float()).square().mean();assert torch.isfinite(loss)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([named[n] for n in owned],1.,error_if_nonfinite=True)
            row=dict(step=step+1,loss=float(loss.detach()),gradient_norm=float(norm),clipped=bool(norm>1))
            if step in (0,args.updates-1):
                row['cnn_gradients']={n:dict(rms=float(p.grad.float().square().mean().sqrt()),finite=bool(torch.isfinite(p.grad).all()))
                    for n,p in model.rewiring_multiscale.named_parameters() if p.grad is not None and ('.6.' in n or '.13.' in n or '.21.' in n)}
            opt.step();profile['steps'].append(row)
            if step==0:
                for handle in hooks:handle.remove()
                assert len(activation)==3
            del inputs,target,prediction,loss
            if step+1 in (32,64,args.updates):
                opt.zero_grad(set_to_none=True);profile['validation'].append(dict(step=step+1,**validation()))
            progress('training',label=label,step=step+1,loss=row['loss'])
        torch.cuda.synchronize();profile['train_and_validation_seconds']=time.perf_counter()-started
        profile['peak_allocated']=torch.cuda.max_memory_allocated();profile['peak_reserved']=torch.cuda.max_memory_reserved()
        opt.zero_grad(set_to_none=True)
        final={k:v.detach().cpu().clone() for k,v in model.rewiring_multiscale.state_dict().items()}
        profile['cnn_changes']={k:dict(changed=int(torch.count_nonzero(final[k]-v)),parameters=v.numel(),
            delta_rms=float((final[k].double()-v.double()).square().mean().sqrt()),finite=bool(torch.isfinite(final[k]).all())) for k,v in initial_cnn.items()}
        assert all(row['finite'] for row in profile['cnn_changes'].values())
        progress('saving_candidate',label=label)
        state=cpu_payload(trainer,opt);torch.save(state,output/f'{label}-optimizer.pt')
        profile['optimizer_finite']=True
        del opt,trainer;gc.collect();torch.cuda.empty_cache()
        restored_trainer,restored_opt=trainer_and_optimizer(epsilon,scale,saved=state)
        restored_records=0
        for group_names,group in zip(state['_sushi_param_names'],state['param_groups'],strict=True):
            for name,index in zip(group_names,group['params'],strict=True):
                live=restored_opt.state[named[name]]
                for key,value in state['state'][index].items():
                    if isinstance(value,torch.Tensor):
                        assert torch.equal(live[key].detach().cpu(),value),('moment roundtrip',name,key)
                    else:assert live[key]==value,('scalar roundtrip',name,key)
                restored_records+=1
        profile['saved_optimizer_roundtrip']={'restored':restored_records,'fresh':0,'moments_bitwise_equal':True}
        del live,norm
        del restored_trainer,restored_opt;gc.collect();torch.cuda.empty_cache()
        weights={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
        assert all(torch.isfinite(v).all() for v in weights.values() if v.is_floating_point())
        save_file(weights,str(output/f'{label}.safetensors'),metadata=dict(transformer_config=canonical_json(native_config(model.config)),
            **model_topology_metadata(model),**global_metadata(model),comparison_probe_only='true',source_step=str(protected['step']),profile=label))
        del weights,state,final;gc.collect()
        profile['images']=generate(label)
        progress('profile_complete',label=label)
    model.cpu();vae.cpu();del model,vae,components,initial,payload,named,latents,conditions
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
    torch._C._cuda_clearCublasWorkspaces()
    gc.collect();torch.cuda.empty_cache()
    receipt.update(complete=True,phase='complete',release={'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved()})
    write(output/'receipt.json',receipt)
    print('FOUR_PROFILE_COMPLETE',receipt['release'],flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('evidence','protected','pixels','output'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--reuse-encoded',type=Path)
    parser.add_argument('--updates',type=int,default=128)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    assert args.updates>=128
    if not args.execute:
        print(json.dumps({'dry_run':True,'profiles':PROFILES,'updates_each':args.updates,'output':str(args.output)}));return
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    run(args)

if __name__=='__main__':main()
