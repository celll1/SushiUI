"""Verify a saved velocity checkpoint before a parent-hybrid continuation."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


def save(path, payload):
    Path(path).write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','cases','output','artifacts'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps(vars(args),default=str,indent=2));return
    from urllib.request import urlopen
    with urlopen('http://127.0.0.1:8000/api/v1/training/active',timeout=15) as response:
        if json.load(response)['is_running']:raise RuntimeError('Stop training cooperatively before rollback verification')
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'backend')]
    import torch
    import bitsandbytes as bnb
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components,load_anima_dit
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler,calculate_shift_anima
    from core.models.anima.residual_unet import configure_training_topology,native_config
    from core.models.anima.vae_alignment import split_passthrough_io
    from core.models.anima.checkpointing import configure
    from core.models.components.target_channel_io import predicts_clean
    from core.rewiring.spec import build_spec,OPERATORS
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.rewiring.transition import prepare_optimizer,branch_name
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.base_trainer import BaseTrainer
    from core.training.ops import anima_ops
    from examples.anima_direct_native_support import fixture_trainer,context_on_device
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if torch.cuda.mem_get_info()[0]<30*2**30:raise RuntimeError('Require30 GiB free GPU memory')
    args.output.mkdir(parents=True,exist_ok=True);args.artifacts.mkdir(parents=True,exist_ok=True)
    if (args.output/'report.json').exists():raise FileExistsError('Preserve preceding rollback verification')
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    for record in manifest['files'].values():assert digest(record['copy'])==record['sha256']
    state=json.loads(Path(manifest['files']['state']['copy']).read_text(encoding='utf-8'))
    assert state['global_step']==manifest['source_step'] and not state.get('occurrence_gradients')
    cases=json.loads(args.cases.read_text(encoding='utf-8'))
    c=load_anima_components(manifest['files']['checkpoint']['copy'],companion_path=manifest['companion'],
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae,encoder=c['transformer'],c['vae'],c.pop('text_encoder')
    if predicts_clean(model):raise ValueError('Rollback source must already predict velocity')
    assert model.in_channels==model.out_channels==80 and getattr(model,'latent_detail_refiner',None) is None
    assert model.vae_latent_bridge.declaration['new_channels']==64
    assert model.vae_latent_bridge.declaration['new_scale']==16
    encoder.cuda().eval().requires_grad_(False);contexts={}
    with torch.no_grad():
        for case in cases:
            for text in (case['positive'],case['negative']):
                if text not in contexts:
                    result=ops.encode_prompt(encoder,c['tokenizer'],c['t5_tokenizer'],text,device='cuda',dtype=torch.bfloat16)
                    contexts[text]={k:v.cpu() for k,v in result.items()}
    encoder.cpu();del encoder;gc.collect();torch.cuda.empty_cache()
    torch.save(contexts,args.output/'contexts.pt')
    model.float().cuda().eval();vae.float().eval().requires_grad_(False)
    split_passthrough_io(model)
    model.requires_grad_(False)
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    report=dict(source_step=manifest['source_step'],source_sha256=manifest['files']['checkpoint']['sha256'],
        prediction='velocity, eps_minus_x0',loss='unweighted velocity MSE; finite at sigma0; no sigma division',
        architecture='Anima TE/DiT28 D2048, internal80, existing spatial bridge/estimated-noise R retained, refiner OFF',
        vae='Qwen2.1 C64 / W,H stride16 / normalized native[1,64,1,64,64]',
        precision='FP32 weights/state/CFG/Euler/VAE, BF16 autocast/input, SDPA; training SplitLinear IO layout',
        steps=40,cfg=3.5,shift=float(calculate_shift_anima(4096)),generations={},predictions={},complete=False,
        production_promoted=False,no_head_or_loss_conversion=True)

    @torch.no_grad()
    def generate(label,selected):
        model.eval();set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
        rows=[]
        for case in selected:
            positive=context_on_device(contexts[case['positive']],torch.bfloat16)
            negative=context_on_device(contexts[case['negative']],torch.bfloat16)
            start=time.monotonic()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                latent=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),positive,negative,1024,1024,40,3.5,
                    torch.Generator(device='cuda').manual_seed(case['seed']),'cuda',torch.bfloat16,
                    advanced_cfg={'cfg_schedule_type':'constant'},spectrum_params={})
            seconds=time.monotonic()-start
            assert latent.shape==(1,64,1,64,64) and torch.isfinite(latent).all()
            stem=label+'_'+case['label'];torch.save(latent.cpu(),args.output/(stem+'.pt'))
            vae.cuda();ops.vae_decode_latents(vae,latent.float())[0].convert('RGB').save(args.output/(stem+'.png'))
            vae.cpu();torch.cuda.empty_cache()
            row=dict(case,seconds=seconds)
            if label!='before':
                baseline=torch.load(args.output/('before_'+case['label']+'.pt'),weights_only=True)
                row['latent_mse']=float((latent.cpu()-baseline).square().mean())
            rows.append(row);print('GENERATED',label,case['label'],row.get('latent_mse'),flush=True)
        report['generations'][label]=rows;save(args.output/'report.json',report)

    context=context_on_device(contexts[cases[0]['positive']],torch.float32)
    noisy=torch.randn((1,64,1,64,64),generator=torch.Generator().manual_seed(871)).cuda()
    predictions={}

    @torch.no_grad()
    def prediction_checks(label):
        for bf16 in (False,True):
            dtype=torch.bfloat16 if bf16 else torch.float32
            for sigma in (.0625,.25,.75,1.):
                kwargs=dict(x=noisy.to(dtype),timesteps=torch.tensor([sigma],device='cuda',dtype=dtype),
                    context=context['prompt_embeds'].to(dtype),padding_mask=torch.zeros(1,1,64,64,device='cuda',dtype=dtype),
                    target_input_ids=context['t5_input_ids'],target_attention_mask=context['t5_attn_mask'],source_attention_mask=context['source_mask'])
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):value=model(**kwargs).float().cpu()
                key=f'{"bf16" if bf16 else "fp32"}_{sigma}'
                if label=='before':predictions[key]=value
                else:
                    difference=value-predictions[key]
                    report['predictions'][key]=dict(mse=float(difference.square().mean()),max_abs=float(difference.abs().max()),
                        relative_rms=float(difference.square().mean().sqrt()/predictions[key].square().mean().sqrt()))
        save(args.output/'report.json',report)

    prediction_checks('before');generate('before',cases)
    before=dict(model.named_parameters())
    shared_hash=hashlib.sha256()
    for name,p in sorted(before.items()):
        shared_hash.update(name.encode());shared_hash.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    source_hash=shared_hash.hexdigest()
    base=build_spec('anima',[dict(name='main',block_count=28)],
        [dict(id='middle',stream='main',parent=None,start_block=6,end_block=22,down_factor=[2,2],
              **dict(OPERATORS,up='nearest',position_policy='parent_average'))],native_config(model))
    config=dict(manifest['source_config'],training_method='full_finetune',dit_structure_transition=True,
                vae_swap_token_policy='preserve_nd',dit_rewiring_mode='configure',
                dit_rewiring_spec=default_hybrid_spec(base,{'main':2048}),latent_refiner='off')
    configure_training_topology(model,config,resuming=True)
    after=dict(model.named_parameters());assert all(after[n] is p for n,p in before.items())
    actual_hash=hashlib.sha256()
    for name,p in sorted(before.items()):
        actual_hash.update(name.encode());actual_hash.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    assert actual_hash.hexdigest()==source_hash
    report.update(shared_parameter_sha256=source_hash,shared_parameter_tensors=len(before),
        new_parameters=sum(p.numel() for n,p in after.items() if n not in before),topology=model._residual_unet_spec,
        structure_transition=model._dit_structure_transition)
    save(args.output/'target_config.json',config)
    prediction_checks('parent')
    counts=[];hooks=[b.register_forward_pre_hook(lambda m,a:counts.append(a[0].shape[2]*a[0].shape[3])) for b in model.blocks]
    generate('parent',cases)
    for hook in hooks:hook.remove()
    assert counts[:28]==[4096]*6+[1024]*16+[4096]*6
    report['block_tokens']=counts[:28]
    # Save the untouched conversion, then test a disposable training continuation.
    trainer=fixture_trainer(model,vae,config);trainer.vae_identity=c['declared_vae'];trainer.bundle_vae=True
    adapter=AnimaFullParameterAdapter(trainer)
    candidate=args.artifacts/f'velocity_parent_step_{manifest["source_step"]}.safetensors'
    if candidate.exists():raise FileExistsError(candidate)
    model.cpu();torch.cuda.empty_cache()
    candidate=Path(adapter.write_checkpoint(manifest['source_step'],state['epoch'],candidate))
    optimizer_path=candidate.with_name(candidate.stem+'_optimizer.pt')
    state_path=candidate.with_name(candidate.stem+'_state.json')
    shutil.copy2(manifest['files']['optimizer']['copy'],optimizer_path)
    shutil.copy2(manifest['files']['state']['copy'],state_path)
    report.update(checkpoint=str(candidate),checkpoint_sha256=digest(candidate),optimizer=str(optimizer_path),
                  optimizer_sha256=digest(optimizer_path),state=str(state_path),state_sha256=digest(state_path))
    save(args.output/'report.json',report)
    del model,before,after,predictions,c;gc.collect()
    model=load_anima_dit(str(candidate),dtype=torch.float32,latent_channels=64).float().cuda().eval()
    split_passthrough_io(model)
    trainer.transformer=trainer.transformer_original=model
    assert not predicts_clean(model) and model.in_channels==80
    assert model._residual_unet_spec==report['topology']
    generate('reloaded',cases[:1])
    first=cases[0]['label']
    reloaded=torch.load(args.output/('reloaded_'+first+'.pt'),weights_only=True)
    parent=torch.load(args.output/('parent_'+first+'.pt'),weights_only=True)
    reload_mse=float((reloaded-parent).square().mean());assert reload_mse<1e-8,reload_mse
    report['reload_latent_mse']=reload_mse
    model.requires_grad_(True).train()
    optimizer=bnb.optim.AdamW8bit(adapter.arch_param_groups(),lr=config['learning_rate'],
        betas=(config['optimizer_beta1'],config['optimizer_beta2']),eps=config['optimizer_epsilon'],weight_decay=config['optimizer_weight_decay'])
    saved=torch.load(optimizer_path,map_location='cpu',weights_only=False)
    class Owner(BaseTrainer):
        def setup_trainable_parameters(self):raise AssertionError('restore only')
        def save_checkpoint(self,*a,**k):raise AssertionError('restore only')
        def load_checkpoint(self,*a,**k):raise AssertionError('restore only')
    owner=Owner.__new__(Owner);owner.__dict__.update(vars(trainer))
    owner._build_ema_param_name_map=lambda:{id(p):'transformer.'+n for n,p in model.named_parameters()}
    # The saved candidate is already converted; record the actual source seam for this check.
    model._dit_structure_transition=report['structure_transition']
    prepared=prepare_optimizer(owner,[optimizer],[saved])[0]
    assert owner._load_one_optimizer_state(optimizer,prepared,'velocity parent rollback')
    by_name={name:prepared['state'][key] for names,group in zip(prepared['_sushi_param_names'],prepared['param_groups'])
             for name,key in zip(names,group['params']) if key in prepared['state']}
    restored=0;elements=0
    for name,p in model.named_parameters():
        previous=by_name.get('transformer.'+name)
        if previous is None:continue
        restored+=1
        for key,value in previous.items():
            current=optimizer.state[p][key]
            if torch.is_tensor(value):
                assert torch.equal(value.cpu(),current.cpu()),(name,key);elements+=value.numel()
            else:assert value==current
    assert restored==len(by_name)
    report['optimizer_restore']=dict(states=restored,tensor_elements=elements,bit_identical=True,
                                     new_states=sum(p not in optimizer.state for g in optimizer.param_groups for p in g['params']))
    del saved,prepared,by_name;gc.collect()
    fixtures=torch.load(root/'outputs/audits/anima_direct64_migration_20261019/conversion_ridge01/fixtures.pt',weights_only=True)
    fixture_contexts=torch.load(root/'outputs/audits/anima_direct64_migration_20261019/conversion_ridge01/contexts.pt',weights_only=True)
    model.enable_gradient_checkpointing();configure(model,config);set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
    report['canary']=[]
    for update,sigma in enumerate((0.,.25),1):
        fixture=fixtures[update-1];clean=fixture['clean'].cuda();aux=context_on_device(fixture_contexts[fixture['label']],torch.bfloat16)
        trainer._active_mnt_noise=torch.randn(clean.shape,device='cuda',dtype=torch.bfloat16,
            generator=torch.Generator(device='cuda').manual_seed(900+update))
        optimizer.zero_grad(set_to_none=True)
        loss,_,_=anima_ops.train_step(trainer,clean,aux['prompt_embeds'],aux,timesteps=torch.tensor([sigma],device='cuda'))
        assert torch.isfinite(loss);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['max_grad_norm'],error_if_nonfinite=True)
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        report['canary'].append(dict(update=update,sigma=sigma,velocity_mse=float(loss.detach()),gradient_norm=float(norm)))
        print('CANARY',report['canary'][-1],flush=True)
    report.update(complete=True,production_candidate_has_no_canary_updates=True,
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    assert digest(candidate)==report['checkpoint_sha256']
    save(args.output/'report.json',report)
    print('VELOCITY_ROLLBACK_VERIFIED',flush=True)


if __name__=='__main__':main()
