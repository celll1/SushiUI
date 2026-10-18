"""Opt-in real Anima checkpoint transitions, named moments and short full-FT matrix."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def render_detail_matrices(output,report):
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
    groups=[('initial_matrix',['a_flat','b_nd_flat','c_unet','d_flat_roundtrip']),
            ('continuation_matrix',['e_unet_trained','f_flat_trained','g_flat_continued'])]
    cases=[('portrait',611809507),('landscape',918273645)]
    w,h,gap,header,caption=736,448,12,144,120
    for name,stages in groups:
        canvas=Image.new('RGB',(len(stages)*(w+gap)+gap,header+2*(h+caption+gap)),'#171b21')
        draw=ImageDraw.Draw(canvas)
        for i,line in enumerate(('Anima step102624 base | all cells: Qwen2.1 VAE 64ch / 16x, native normalized latent [1,64,1,56,92]',
            '1472x896 | D2048, patch2 | F=5152 tokens, C=1288 tokens | U-Net: 2 fine / 24 coarse / 2 fine blocks',
            'Refiner OFF | SDXL-like = learned spatial + skip modules | Euler40, CFG3.5, shift3 | same FP32 CPU noise per row',
            'BF16 DiT / FP32 weights, sampling state and full VAE decode | continuation: 8 full-FT updates per phase, 4 real captioned crops')):
            draw.text((gap,8+i*30),line,font=font,fill='white')
        for row,(case,seed) in enumerate(cases):
            for col,stage in enumerate(stages):
                x=gap+col*(w+gap);y=header+row*(h+caption+gap)
                draw.text((x,y),report['stages'][stage]['label'],font=font,fill='white')
                nd='N5152 x28' if stage=='b_nd_flat' else 'N5152 x2 / N1288 x24 / N5152 x2' if stage in ('c_unet','e_unet_trained') else 'N1288 x28'
                for i,line in enumerate((nd+'; D2048; patch2','VAE: Qwen2.1 64ch/16x; latent 64x1x56x92',case+' | seed '+str(seed))):
                    draw.text((x,y+28*(i+1)),line,font=font,fill='#c4d0df')
                with Image.open(output/(case+'_'+stage+'.png')) as image:
                    canvas.paste(image.convert('RGB').resize((w,h),Image.Resampling.LANCZOS),(x,y+caption))
        canvas.save(output/(name+'.png'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--companion',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--updates',type=int,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        print(vars(args));return
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root),str(root/'backend')]
    os.environ['HF_HUB_OFFLINE']='1'
    import numpy as np
    import torch
    import bitsandbytes as bnb
    from PIL import Image,ImageOps,ImageDraw,ImageFont
    from core.attention import AttentionMode
    from core.models.anima.anima_attention import set_attention_backend
    from core.models.anima.anima_loader import load_anima_components
    from core.models.anima.anima_scheduler import AnimaFlowMatchScheduler
    from core.models.anima import anima_pipeline_ops as ops
    from core.models.anima.residual_unet import configure_training_topology,default_topology,native_config
    from core.rewiring.hybrid_spec import default_hybrid_spec
    from core.training.base_trainer import BaseTrainer
    from core.training.adapters.anima_adapter import AnimaFullParameterAdapter
    from core.training.local_refiner import detach
    from core.models.components.latent_adapter import NormalizedFrameVAE
    from examples.vae_swap_token_lift_probe import PROMPTS
    from examples.anima_training_sample_audit import image_metrics
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(8138)
    args.output.mkdir(parents=True,exist_ok=True)
    previous=json.loads((args.output/'report.json').read_text(encoding='utf-8')) if (args.output/'report.json').exists() else {}
    report=dict(checkpoint=str(args.checkpoint),D=2048,vae='Qwen2.1 64ch/16x, per-channel normalized',
        latent=[1,64,1,56,92],resolution=[1472,896],patch=2,refiner='OFF in every cell',
        sampler='Euler40 CFG3.5 shift3; shared CPU FP32 noise; SDPA BF16 compute; FP32 state/weights/full VAE decode',
        stages={},training=[],comparisons={},scope='Short continuation verifies conversion mechanics; it is not a convergence or image-quality trial.')
    def save():
        (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    components=load_anima_components(str(args.checkpoint),companion_path=args.companion,
        dit_dtype=torch.float32,te_dtype=torch.bfloat16,vae_dtype=torch.float32)
    model,vae,encoder=(components[k] for k in ('transformer','vae','text_encoder'))
    model.float().eval().requires_grad_(False)
    vae.float().eval().requires_grad_(False)
    encoder.cuda().eval().requires_grad_(False)
    def encode(prompt):
        return ops.encode_prompt(encoder,components['tokenizer'],components['t5_tokenizer'],prompt,device='cuda',dtype=torch.bfloat16)
    contexts={case['name']:encode(case['prompt']) for case in PROMPTS}
    uncond=encode('')
    files=sorted(p for p in args.dataset.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.webp') and p.with_suffix('.txt').exists())[:4]
    if len(files)<2:raise ValueError('Need at least two captioned dataset images')
    training_contexts=[encode(p.with_suffix('.txt').read_text(encoding='utf-8').strip()) for p in files]
    encoder.cpu();torch.cuda.empty_cache()
    vae.cuda()
    clean=[]
    with torch.no_grad():
        for path in files:
            with Image.open(path) as image:
                image=ImageOps.fit(image.convert('RGB'),(512,512),method=Image.Resampling.LANCZOS)
                pixels=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1)[None].float().cuda()/127.5-1
                pixels=torch.cat((pixels,torch.ones_like(pixels[:,:1])),dim=1)
                value=vae.encode(pixels if isinstance(vae,NormalizedFrameVAE) else pixels[:,:,None]).latent_dist.mode()
                clean.append((value[:,:,0] if value.ndim==5 else value).float())
    vae.cpu();torch.cuda.empty_cache()
    class ProbeTrainer(BaseTrainer):
        def load_checkpoint(self,*a,**k):raise NotImplementedError
        def save_checkpoint(self,*a,**k):raise NotImplementedError
        def setup_trainable_parameters(self,*a,**k):raise NotImplementedError
    trainer=ProbeTrainer.__new__(ProbeTrainer)
    trainer.transformer=model
    trainer.config=dict(training_method='full_finetune',latent_refiner='off',learning_rate=7.5e-7,
        vae_swap_io_lr_factor=10.,vae_swap_bridge_lr_factor=1.,anima_llm_adapter_lr_factor=2e-7/7.5e-7)
    trainer.model_path=str(args.checkpoint)
    trainer.output_dir=args.checkpoint.parent
    trainer.run_name=args.checkpoint.stem.rsplit('_step_',1)[0]
    trainer.device=torch.device('cuda');trainer.log_prefix='[TransitionProbe]'
    trainer.learning_rate=7.5e-7;trainer.unet_lr=None
    trainer.use_ema=False;trainer.optimizer_state_host_resident=False
    detach(trainer,model)
    model.cuda()
    set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    latents={}
    raw_randn=torch.randn
    stage_order=[]
    def stage(key,label):
        model.eval().requires_grad_(False)
        if key in ('a_flat','b_nd_flat','c_unet','d_flat_roundtrip') and previous.get('checkpoint')==str(args.checkpoint) and key in previous.get('stages',{}):
            paths=[args.output/(case['name']+'_'+key+'.pt') for case in PROMPTS]
            if all(path.is_file() for path in paths):
                for case,path in zip(PROMPTS,paths):latents[case['name']+'_'+key]=torch.load(path,weights_only=True)
                report['stages'][key]=previous['stages'][key];stage_order.append(key);save()
                print('CACHED',key,flush=True);return
        count=[]
        handles=[b.register_forward_pre_hook(lambda m,a:count.append(int(a[0].shape[2]*a[0].shape[3]))) for b in model.blocks]
        for case in PROMPTS:
            noise=raw_randn((1,64,1,56,92),generator=torch.Generator().manual_seed(case['seed']))
            def shared_noise(*shape,**kwargs):return noise.to(device=kwargs['device'],dtype=kwargs['dtype']).clone()
            with patch.object(torch,'randn',side_effect=shared_noise),patch.object(ops,'calculate_shift_anima',return_value=3.),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                value=ops.sample_txt2img(model,AnimaFlowMatchScheduler(),contexts[case['name']],uncond,
                    896,1472,40,3.5,torch.Generator(device='cuda').manual_seed(case['seed']),'cuda',torch.bfloat16,spectrum_params={})
            latents[case['name']+'_'+key]=value.cpu()
            torch.save(value.cpu(),args.output/(case['name']+'_'+key+'.pt'))
            if handles:
                for h in handles:h.remove()
                handles=[]
            print('GENERATED',key,case['name'],flush=True)
        report['stages'][key]=dict(label=label,block_N=count[:28],D=2048,topology=getattr(model,'_residual_unet_spec',None))
        stage_order.append(key);save()
    def convert(policy,spec):
        trainer.config.update(dit_structure_transition=True,vae_swap_token_policy=policy,dit_rewiring_mode='configure',dit_rewiring_spec=spec)
        configure_training_topology(model,trainer.config,resuming=True)
        report.setdefault('transitions',[]).append(deepcopy(model._dit_structure_transition))
    stage('a_flat','A: source flat ssDiT, N1288 x28')
    convert('preserve_nd',None)
    stage('b_nd_flat','B: ND-preserving flat, N5152 x28')
    spec=default_topology(native_config(model),alignment=model.vae_latent_bridge.declaration)
    spec=default_hybrid_spec(spec,{'main':2048})
    convert('preserve_nd',spec)
    stage('c_unet','C: ND + U-Net + SDXL, 2F/24C/2F, init')
    convert('target_native',None)
    stage('d_flat_roundtrip','D: flattened immediately, N1288 x28')
    assert all(torch.equal(latents[c['name']+'_a_flat'],latents[c['name']+'_d_flat_roundtrip']) for c in PROMPTS)
    convert('preserve_nd',spec)
    model.train().requires_grad_(True)
    model.enable_gradient_checkpointing()
    adapter=AnimaFullParameterAdapter(trainer)
    def optimizer_groups():
        groups=adapter.arch_param_groups()
        for group in groups:
            if group['name']=='llm_adapter':group['component']='adapter'
        return groups
    trainer.optimizer=bnb.optim.AdamW8bit(optimizer_groups(),lr=7.5e-7,weight_decay=.01)
    source_step=int(args.checkpoint.stem.rsplit('_step_',1)[1])
    assert trainer.load_optimizer_state(source_step)
    report['optimizer_initial']=deepcopy(model._dit_structure_transition.get('optimizer'))
    def update(phase):
        model.train().requires_grad_(True)
        set_attention_backend(model,'sdpa',AttentionMode.TRAINING)
        for i in range(args.updates):
            index=i%len(clean)
            z=clean[index];context=training_contexts[index]
            noise=raw_randn(z.shape,device='cuda',dtype=torch.float32)
            sigma=torch.tensor([.2+.6*((i*7)%11)/10],device='cuda')
            state=(1-sigma[:,None,None,None])*z+sigma[:,None,None,None]*noise
            trainer.optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                prediction=model(state[:, :,None].bfloat16(),sigma.bfloat16(),context['prompt_embeds'],
                    padding_mask=torch.zeros(1,1,32,32,device='cuda',dtype=torch.bfloat16),target_input_ids=context['t5_input_ids'],
                    target_attention_mask=context['t5_attn_mask'],source_attention_mask=context['source_mask'])[:, :,0].float()
                loss=(prediction-(noise-z)).square().mean()
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):raise RuntimeError('Nonfinite training update')
            trainer.optimizer.step();trainer.optimizer.zero_grad(set_to_none=True)
            record=dict(phase=phase,update=i+1,loss=float(loss.detach()),gradient_norm=float(norm),image=str(files[index]))
            report['training'].append(record);save();print('UPDATE',record,flush=True)
        set_attention_backend(model,'sdpa',AttentionMode.INFERENCE)
    update('ND U-Net SDXL')
    stage('e_unet_trained',f'E: ND U-Net SDXL, +{args.updates} FT updates')
    name_map=trainer._build_ema_param_name_map()
    payload=trainer.optimizer.state_dict()
    payload['_sushi_param_names']=[[name_map[id(p)] for p in g['params']] for g in trainer.optimizer.param_groups]
    payload['_sushi_opt_class']=type(trainer.optimizer).__name__
    # Release the old optimizer's GPU ownership only after its named payload is captured.
    trainer.optimizer=None;gc.collect()
    convert('target_native',None)
    model.requires_grad_(True)
    trainer.optimizer=bnb.optim.AdamW8bit(optimizer_groups(),lr=7.5e-7,weight_decay=.01)
    from core.rewiring.transition import prepare_optimizer
    prepared=prepare_optimizer(trainer,[trainer.optimizer],[payload])[0]
    assert trainer._load_one_optimizer_state(trainer.optimizer,prepared,'probe learned U-Net -> flat')
    report['optimizer_flatten']=deepcopy(model._dit_structure_transition['optimizer'])
    del payload,prepared;gc.collect();torch.cuda.empty_cache()
    stage('f_flat_trained','F: flatten E, keep trained DiT + moments')
    update('flat ssDiT')
    stage('g_flat_continued',f'G: flat ssDiT, +{args.updates} more FT updates')
    trainer.optimizer=None;model.cpu();gc.collect();torch.cuda.empty_cache()
    vae.cuda()
    images={}
    with torch.no_grad():
        for key,latent in latents.items():
            image=ops.vae_decode_latents(vae,latent.cuda())[0].convert('RGB')
            image.save(args.output/(key+'.png'));images[key]=image
    for case in PROMPTS:
        for first,second in [('a_flat','b_nd_flat'),('a_flat','c_unet'),('a_flat','d_flat_roundtrip'),('c_unet','e_unet_trained'),('e_unet_trained','f_flat_trained'),('f_flat_trained','g_flat_continued')]:
            a,b=(case['name']+'_'+s for s in (first,second))
            report['comparisons'][a+'__'+b]=dict(latent_mse=float((latents[a]-latents[b]).square().mean()),rgb=image_metrics(images[a],images[b]))
    report['peak_vram_bytes']=torch.cuda.max_memory_allocated();save()
    w,h,gap,header,caption=460,280,12,130,100
    canvas=Image.new('RGB',(len(stage_order)*(w+gap)+gap,header+len(PROMPTS)*(h+caption+gap)),'#171b21')
    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    for i,line in enumerate(('Anima step102624 | Qwen2.1 VAE 64ch/16x | normalized native latent B64x1x56x92 (1472x896)',
        'D2048; patch2. F=N5152, C=N1288. U-Net=2 fine / 24 coarse / 2 fine blocks; SDXL-like zero-init spatial/skip modules.',
        'Refiner OFF throughout | Euler40 CFG3.5 shift3 | same CPU FP32 noise per row | SDPA BF16; FP32 state, weights, full VAE decode',
        f'Full-FT continuation: {args.updates} updates per phase; 4 real captioned 512x512 crops; AdamW8bit moments retained; LR7.5e-7 (IO x10).')):
        draw.text((gap,8+i*27),line,font=font,fill='white')
    for row,case in enumerate(PROMPTS):
        for col,key in enumerate(stage_order):
            x=gap+col*(w+gap);y=header+row*(h+caption+gap)
            draw.text((x,y),report['stages'][key]['label'],font=font,fill='white')
            draw.text((x,y+25),'N: '+str(report['stages'][key]['block_N'][:3])+' ... D2048',font=font,fill='#c4d0df')
            draw.text((x,y+50),case['name']+' | seed '+str(case['seed']),font=font,fill='#c4d0df')
            draw.text((x,y+75),'VAE64ch/16x; latent64x56x92; patch2',font=font,fill='#c4d0df')
            canvas.paste(images[case['name']+'_'+key].resize((w,h),Image.Resampling.LANCZOS),(x,y+caption))
    canvas.save(args.output/'matrix.png')
    render_detail_matrices(args.output,report)
    print('FINISHED',args.output,flush=True)


if __name__=='__main__':main()
