"""Load actual saved models and use the regular single-prompt512 encoder."""
import gc
import hashlib
import json
import shutil
from pathlib import Path
import sys
import time
from probe_cnn_scale_epsilon import idle
from urllib.request import urlopen

def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)

def run(args):
    idle()
    protected=json.loads(args.protected.read_text(encoding='utf-8'))
    for row in protected['files']:
        with Path(row['path']).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==row['sha256']
    for endpoint,key in (('params','params'),('sample-config','sample')):
        with urlopen('http://127.0.0.1:8000/api/v1/training/runs/185/'+endpoint,timeout=40) as response:actual=json.load(response)
        assert (actual['config'] if key=='sample' else actual)==protected[key]
    trial=json.loads((args.trial/'receipt.json').read_text(encoding='utf-8'))
    assert trial['complete'] and trial['release']=={'allocated':0,'reserved':0}
    assert len(trial['profiles'])==4 and all(len(profile['steps'])==128 for profile in trial['profiles'])
    output=args.output;output.mkdir(exist_ok=False)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    from core.models.anima.anima_loader import load_anima_components,load_anima_dit
    from core.models.anima.anima_pipeline_ops import encode_prompt,sample_txt2img,vae_decode_latents
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.residual_unet import restore_topology
    from core.rewiring.multiscale_spec import override_coarse_scale
    from core.attention import AttentionMode
    import numpy as np
    import yaml
    torch.set_num_threads(4)
    production=yaml.safe_load(args.production_config.read_text(encoding='utf-8'))['config']['process'][0]
    sampling=production['sample']
    original=next(row['path'] for row in protected['files'] if row['path'].endswith('.safetensors'))
    components=load_anima_components(original,companion_path=production['model']['name_or_path'],device='cpu',
        dit_dtype=torch.float32,te_dtype=torch.float32,vae_dtype=torch.float32)
    base=components.pop('transformer');vae=components['vae'];te=components['text_encoder']
    vae.eval().requires_grad_(False);te.cuda().eval().requires_grad_(False)
    prompts=trial['quality_prompts'];contexts=[]
    for prompt in ['']+prompts:
        with torch.no_grad():encoded=encode_prompt(te,components['tokenizer'],components['t5_tokenizer'],prompt,device='cuda',dtype=torch.bfloat16)
        assert encoded['prompt_embeds'].shape[:2]==encoded['t5_input_ids'].shape==(1,512)
        contexts.append({key:value.detach().cpu() for key,value in encoded.items()})
    te.cpu();del encoded,te;gc.collect();torch.cuda.empty_cache()
    receipt=dict(complete=False,source_step=protected['step'],trial_receipt_sha256=hashlib.sha256((args.trial/'receipt.json').read_bytes()).hexdigest(),
        scope='Actual saved checkpoint reload, regular encode_prompt512, same four safe prompts/seeds/sampling; no training or real dataset image opens',
        prompt_length=512,text_encoder_dtype='torch.float32',vae_dtype='torch.float32',weight_dtype='torch.float32',profiles=[],
        sampling={key:sampling[key] for key in ('width','height','sample_steps','guidance_scale','seed')},quality_prompts=prompts)
    def progress(**fields):
        receipt['progress']=fields;receipt['utc']=time.time();write(output/'receipt.json',receipt);print('CANONICAL_QUALITY',fields,flush=True)
    reused={}
    if args.reuse_source_quality is not None:
        previous=json.loads((args.reuse_source_quality/'receipt.json').read_text(encoding='utf-8'))
        for key in ('trial_receipt_sha256','prompt_length','text_encoder_dtype','vae_dtype','weight_dtype','sampling','quality_prompts'):
            assert previous[key]==receipt[key],key
        reused={p['label']:p for p in previous['profiles'] if p['label'] in ('source-current','source-coarse')}
        assert len(reused)==2
        for profile in reused.values():
            assert len(profile['images'])==4 and profile['actual_native_checkpoint_loaded']
            for item in profile['images']:
                source=args.reuse_source_quality/item['file']
                assert hashlib.sha256(source.read_bytes()).hexdigest()==item['sha256']
                shutil.copyfile(source,output/source.name)
                latent=source.with_name(source.stem+'-latent.pt')
                value=torch.load(latent,map_location='cpu',weights_only=True)
                assert torch.isfinite(value).all()
                shutil.copyfile(latent,output/latent.name)
                del value
        receipt['reused_source_receipt_sha256']=hashlib.sha256((args.reuse_source_quality/'receipt.json').read_bytes()).hexdigest()
    vae.cuda()
    for label in ('source-current','source-coarse','current','epsilon','coarse','combined'):
        idle()
        if label in reused:
            if label=='source-current':del base
            receipt['profiles'].append(dict(reused[label],reused_verified_images=True))
            progress(label=label,complete=True,reused=True)
            continue
        if label=='source-current':model=base;del base
        else:
            path=original if label=='source-coarse' else str((args.candidate_artifacts or args.trial)/f'{label}.safetensors')
            model=load_anima_dit(path,device='cpu',dtype=torch.float32)
        if label=='source-coarse':
            spec=override_coarse_scale(model._residual_unet_spec,dict(production['train'],training_method='full_finetune',multiscale_coarse_scale=.01))
            restore_topology(model,spec)
        expected=.01 if label in ('source-coarse','coarse','combined') else 1.
        actual={step.coarse_scale for region in model.rewiring_multiscale.regions.values() for step in region.steps.values()}
        assert actual=={expected},(label,actual)
        model.cuda().eval().requires_grad_(False);set_attention_backend(model,'flash',AttentionMode.INFERENCE)
        profile=dict(label=label,coarse_scale=expected,actual_native_checkpoint_loaded=True,images=[])
        receipt['profiles'].append(profile)
        for case in range(4):
            progress(label=label,case=case)
            cond={key:value.cuda() for key,value in contexts[case+1].items()};null={key:value.cuda() for key,value in contexts[0].items()}
            torch.manual_seed(63724);torch.cuda.manual_seed_all(63724)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                latent=sample_txt2img(model,AnimaFlowMatchScheduler(),cond,null,height=sampling['height'],width=sampling['width'],
                    num_inference_steps=sampling['sample_steps'],guidance_scale=sampling['guidance_scale'],
                    generator=torch.Generator(device='cuda').manual_seed(sampling['seed']+case),device='cuda',dtype=torch.bfloat16,spectrum_params={})
            assert torch.isfinite(latent).all()
            image=vae_decode_latents(vae,latent)[0];path=output/f'{label}-case{case}.png';image.save(path)
            array=np.asarray(image,dtype=np.float32)
            profile['images'].append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_std=float(array.std()),finite=True))
            torch.save(latent.cpu(),output/f'{label}-case{case}-latent.pt')
            del cond,null,latent,image,array
        model.cpu();del model;gc.collect();torch.cuda.empty_cache()
        progress(label=label,complete=True)
    vae.cpu();del vae,components,contexts;gc.collect()
    return receipt

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('protected','production-config','trial','output'):parser.add_argument('--'+field,type=Path,required=True)
    parser.add_argument('--candidate-artifacts',type=Path)
    parser.add_argument('--reuse-source-quality',type=Path)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print(json.dumps({'dry_run':True,'scope':'6 saved-model states x4 regular512-prompt cases, no training','output':str(args.output)}));raise SystemExit(0)
    result=run(args)
    import torch
    gc.collect();torch.cuda.synchronize();torch._C._cuda_clearCublasWorkspaces();torch.cuda.empty_cache()
    result.update(complete=True,release={'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved()},utc=time.time())
    write(args.output/'receipt.json',result)
    assert result['release']=={'allocated':0,'reserved':0},result['release']
    print('CANONICAL_ACTUAL_RELOAD_24_IMAGES_COMPLETE',result['release'],flush=True)
